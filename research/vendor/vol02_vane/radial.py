"""Phase-insensitive, data-validated fractional readout correction for radial MRI."""

from dataclasses import dataclass, replace
import math
import logging
from numbers import Real

import torch

from ._spokes import spoke_layout


@torch.no_grad()
def radial_density_weights(trajectory):
    """Fast radial quadrature for (...,2,readout,spoke) trajectories.

    Returns (...,readout,1), shared over spokes within each bin/echo. Readouts
    must share a straight radial grid, as in stack-of-stars acquisitions.
    Asymmetric/partial readouts use their physical radius instead of assuming
    that k=0 lies at the middle sample. Established symmetric-readout weights
    are retained exactly, including the half-sample quadrature convention.
    No raw-data copies or GPU-to-host transfers are needed.
    """
    if (not isinstance(trajectory, torch.Tensor) or trajectory.ndim < 4
            or trajectory.shape[-3] != 2 or trajectory.shape[-2] < 2
            or trajectory.shape[-1] < 1 or not trajectory.is_floating_point()):
        raise ValueError("trajectory must be real (...,2,readout,spoke)")
    ray = trajectory[..., 0]
    n = ray.shape[-1]
    step = (ray[..., -1] - ray[..., 0]) / (n - 1)
    tiny = torch.finfo(ray.dtype).tiny
    center = -(ray[..., 0] * step).sum(-1) / step.square().sum(-1).clamp_min(tiny)
    radius = ray.square().sum(-2).sqrt()
    # Give the finite central k-space cell nonzero area, rather than
    # discarding the DC measurement at the continuous Jacobian's zero.
    cell_radius = step.square().sum(-1).sqrt()[..., None] / 2
    physical = torch.maximum(radius, cell_radius) / radius.amax(-1, keepdim=True).clamp_min(tiny)
    symmetric = (center - (n - 1) / 2).abs() <= .501
    legacy = torch.linspace(-1, 1, n, device=ray.device, dtype=ray.dtype).abs()
    return torch.where(symmetric[..., None], legacy, physical)[..., None]


@dataclass(frozen=True)
class ReadoutCalibration:
    shift: torch.Tensor
    center_index: int | torch.Tensor
    fit_before: torch.Tensor
    fit_after: torch.Tensor
    validation_before: torch.Tensor
    validation_after: torch.Tensor
    candidate_shifts: torch.Tensor
    fit_costs: torch.Tensor
    validation_costs: torch.Tensor
    shift_dims: tuple[int, ...] = ()
    accepted: torch.Tensor | None = None
    validation_shift: torch.Tensor | None = None
    signal_ratio: torch.Tensor | None = None
    reasons: tuple[str, ...] = ()
    metric: str = "complex"
    coil_shifts: torch.Tensor | None = None
    coil_reliable: torch.Tensor | None = None
    coil_agreement: torch.Tensor | None = None

    @property
    def improves_validation(self):
        return bool((self.validation_after < self.validation_before).all())


def shift_radial_readouts(data, shift, *, readout_dim=-2, bin_dim=1, shift_dims=None):
    """Return y_corrected[n] = y[n + shift] using a Fourier phase ramp.

    Positive shift moves features toward lower sample indices. This is a
    circular, band-limited fractional shift along readout, with no image-space
    smoothing, phase alignment between bins, or input mutation. Data normally
    has shape (slice,bin,echo,coil,readout,spoke), or the earlier five-dimensional
    single-echo layout (slice,bin,coil,readout,spoke).
    shift may be a scalar or a vector with one value per bin along bin_dim.
    Pass a ReadoutCalibration to reuse its echo/bin axes automatically. For a
    raw multidimensional shift tensor, shift_dims specifies its data axes in
    tensor-axis order, e.g. (1,2) for (bin,echo) shifts on (S,T,E,C,N,R).
    All readouts are transformed together, without centering copies or bin loops.
    """
    if data.dtype not in (torch.complex64, torch.complex128) or data.ndim < 1:
        raise ValueError("data must be a complex64/128 tensor")
    if not isinstance(readout_dim, int) or not -data.ndim <= readout_dim < data.ndim:
        raise ValueError("readout_dim must index a data axis")
    dim = readout_dim % data.ndim
    n = data.shape[dim]
    if n < 2:
        raise ValueError("readout must contain at least two samples")
    if isinstance(shift, ReadoutCalibration):
        if shift_dims is None:
            shift_dims = shift.shift_dims
        shift = shift.shift
    shift = torch.as_tensor(shift, device=data.device, dtype=data.real.dtype)
    if not shift.numel() or not torch.isfinite(shift).all():
        raise ValueError("shift must contain finite offsets in readout samples")
    shape = [1] * data.ndim
    shape[dim] = n
    frequencies = torch.fft.fftfreq(n, device=data.device, dtype=data.real.dtype).reshape(shape)
    shift_shape = [1] * data.ndim
    if shift_dims is None and shift.numel() > 1:
        if shift.ndim != 1:
            raise ValueError("multidimensional shifts require shift_dims")
        if (not isinstance(bin_dim, int) or not -data.ndim <= bin_dim < data.ndim
                or bin_dim % data.ndim == dim or data.shape[bin_dim] != shift.numel()):
            raise ValueError("bin_dim must be distinct from readout_dim and match the shift vector")
        shift_dims = (bin_dim,)
    if shift_dims:
        if (len(shift_dims) != shift.ndim
                or any(not isinstance(d, int) or not -data.ndim <= d < data.ndim for d in shift_dims)):
            raise ValueError("shift_dims must provide one valid data axis per shift axis")
        axes = tuple(d % data.ndim for d in shift_dims)
        if len(set(axes)) != len(axes) or dim in axes:
            raise ValueError("shift_dims must be distinct and exclude the readout axis")
        for axis, count in zip(axes, shift.shape):
            if data.shape[axis] != count:
                raise ValueError("shift shape must match the specified data axes")
            shift_shape[axis] = count
        shift = shift.permute(sorted(range(len(axes)), key=lambda i: axes[i]))
    elif shift.numel() != 1:
        raise ValueError("non-scalar shifts require shift_dims")
    phase = torch.exp(-2j * math.pi * frequencies * shift.reshape(shift_shape))
    projection = torch.fft.ifft(data, dim=dim)
    return torch.fft.fft(projection * phase, dim=dim)


def _nominal_centers(data, trajectory, center_index):
    n = data.shape[-2]
    if trajectory is None:
        center = n // 2 if center_index is None else center_index
        if (
            isinstance(center, bool)
            or not isinstance(center, int)
            or not 0 <= center < n
        ):
            raise ValueError("center_index must be a nominal readout sample index")
        return torch.full(data.shape[1:3], center, device=data.device), center
    if center_index is not None:
        raise ValueError("provide trajectory or center_index, not both")
    if not isinstance(trajectory, torch.Tensor):
        raise ValueError("trajectory must be a torch tensor")
    if trajectory.ndim == 4:
        trajectory = trajectory.unsqueeze(1)
    if (
        trajectory.shape != (*data.shape[1:3], 2, *data.shape[-2:])
        or trajectory.device != data.device
        or not trajectory.is_floating_point()
        or not torch.isfinite(trajectory).all()
    ):
        raise ValueError(
            "trajectory must be finite (T,E,2,N,R), or (T,2,N,R) for one echo"
        )
    # Bipolar even-length readouts have centers n//2 and n//2-1 after reversal.
    # A shared center index silently adds a one-sample error to the second echo.
    start = trajectory[..., 0, :]
    step = (trajectory[..., -1, :] - start) / (n - 1)
    denominator = step.square().sum(2)
    if not (denominator > 0).all():
        raise ValueError("trajectory must have nonzero readout extent")
    crossings = -(start * step).sum(2) / denominator
    centers = crossings.mean(-1)
    if (
        not ((crossings - centers[..., None]).abs() < 1e-3).all()
        or not ((centers >= 0) & (centers <= n - 1)).all()
    ):
        raise ValueError("trajectory must share a nominal center within each bin/echo")
    centers = torch.where(
        (centers - centers.round()).abs() < 1e-3, centers.round(), centers
    )
    centers = centers.to(dtype=data.real.dtype)
    return centers, centers.clone()


def _calibration_subset(data, slices, spokes):
    # Keep original even/odd pairs, evenly distributed over the acquisition.
    # Taking a strided subset first would otherwise leak fit rays into holdout.
    for value in (slices, spokes):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 2
        ):
            raise ValueError("calibration limits must be integers >=2 or None")
    if spokes is not None and spokes < 8:
        raise ValueError("calibration_spokes must be >=8 or None")
    if slices is not None and data.shape[0] > slices:
        indices = (
            torch.linspace(0, data.shape[0] - 1, slices, device=data.device)
            .round()
            .long()
        )
        data = data.index_select(0, indices)
    if spokes is not None and data.shape[-1] > spokes:
        pairs = (
            torch.linspace(0, data.shape[-1] // 2 - 1, spokes // 2, device=data.device)
            .round()
            .long()
        )
        indices = torch.stack((2 * pairs, 2 * pairs + 1), -1).flatten()
        data = data.index_select(-1, indices)
    return data


def _refined_minimum(costs, shifts):
    best = costs.argmin(-1)
    interior = (best > 0) & (best < len(shifts) - 1)
    safe = best.clamp(1, len(shifts) - 2)
    left, middle, right = (
        costs.gather(-1, (safe + delta).unsqueeze(-1)).squeeze(-1)
        for delta in (-1, 0, 1)
    )
    curvature = left - 2 * middle + right
    identifiable = torch.isfinite(curvature) & (
        curvature > torch.finfo(costs.dtype).eps
    )
    fraction = (
        0.5 * (left - right) / curvature.clamp_min(torch.finfo(costs.dtype).eps)
    ).clamp(-0.5, 0.5)
    shift = shifts[safe] + fraction.to(shifts.dtype) * (shifts[1] - shifts[0])
    return shift.nan_to_num(), interior, identifiable


def _join_slice_calibrations(results):
    fields = (
        "shift", "fit_before", "fit_after", "validation_before", "validation_after",
        "fit_costs", "validation_costs", "accepted", "validation_shift", "signal_ratio",
    )
    return replace(
        results[0],
        **{name: torch.cat([getattr(result, name) for result in results], dim=0)
           for name in fields},
        **{name: (None if getattr(results[0], name) is None else
                  torch.cat([getattr(result, name) for result in results], dim=0))
           for name in ("coil_shifts", "coil_reliable", "coil_agreement")},
        reasons=tuple(reason for result in results for reason in result.reasons),
    )


@torch.no_grad()
def estimate_radial_readout_shift(
    data,
    *,
    center_index=None,
    max_shift=3.0,
    grid_step=0.05,
    per_bin=False,
    per_slice=False,
    per_echo=True,
    echo_dim=2,
    trajectory=None,
    metric="magnitude",
    calibration_slices=12,
    calibration_spokes=64,
    calibration_slice_fraction=1.0,
    spoke_counts=None,
    robust=True,
    strict=True,
):
    """Fit independent echo offsets, sharing across bins unless per_bin=True.

    per_slice=True retains independent slice/echo fits and their held-out
    validation, sharing across respiratory bins unless per_bin=True.
    calibration_slices then limits the simultaneous slice batch instead of
    subsampling slices. Returned shift_dims includes the original slice axis (0).
    This option is for fully sampled hybrid-z data: slice-dependent readout
    shifts do not commute with a partial-Fourier kz sampling projector. Use
    strict=False to retain zero corrections for unreliable individual slices.

    Input is complex (S,T,C,N,R) or (S,T,E,C,N,R). The default magnitude
    consistency score ignores spoke-dependent constant phase, which can bias a
    complex fit in bipolar acquisitions. It does not alter that phase in the
    output. metric='complex' selects the previous complex-consistency objective.
    Supply trajectory=(T,E,2,N,R) to locate the nominal center of each echo,
    including the one-sample center change of reversed even-length readouts.
    Without trajectory, all echoes use center_index (default N//2).

    Even rays fit a bounded shift; odd rays independently estimate and validate
    it. Robust calibration masks extreme central-energy spikes/dropouts and
    requires signal above the readout-edge noise floor. Defaults use at most 12
    evenly spaced slices and 64 rays per bin/echo, retaining even/odd pairs.
    None disables either sampling limit. All data are corrected on application.
    calibration_slice_fraction selects a centered fraction of the input slab
    before sampling slices. Symmetric bounds round outward to whole slices.
    The default 1.0 uses the full input slab; only estimation is restricted.
    spoke_counts=(T,) excludes trailing padding from the calibration prefix.
    Shared fits omit phases with fewer than eight valid rays; per-bin fits
    require eight per phase. Application still corrects every acquired ray.

    accepted identifies reliable, nontrivial shifts with held-out improvement
    and agreement within 0.25 samples (or two grid steps). Unreliable/centered
    groups return zero shifts and explicit reasons, without borrowing an offset
    from a different echo. strict=True additionally rejects a signal-free,
    boundary or unidentifiable fit. Shapes/shift_dims match the original API.
    This remains a scalar offset model, not a full gradient/trajectory model.
    With robust magnitude fitting, independently identifiable receivers must
    also support the common delay. This prevents a bright receiver subset from
    validating the same phase/gain-dependent bias in both spoke splits.
    """
    if (
        data.ndim not in (5, 6)
        or data.dtype not in (torch.complex64, torch.complex128)
        or not all(data.shape)
        or data.shape[-1] < 8
        or data.shape[-2] < 4
    ):
        raise ValueError(
            "data must be nonempty complex (S,T,C,N,R) or (S,T,E,C,N,R), with N>=4 and R>=8"
        )
    if any(
        not isinstance(value, bool) for value in (per_bin, per_slice, per_echo, robust, strict)
    ):
        raise ValueError("per_bin, per_slice, per_echo, robust and strict must be boolean")
    if metric not in ("magnitude", "complex"):
        raise ValueError("metric must be 'magnitude' or 'complex'")
    if per_slice and calibration_slices is not None:
        if (isinstance(calibration_slices, bool) or not isinstance(calibration_slices, int)
                or calibration_slices < 2):
            raise ValueError("calibration limits must be integers >=2 or None")
        if data.shape[0] > calibration_slices:
            return _join_slice_calibrations([
                estimate_radial_readout_shift(
                    data[start:start + calibration_slices], center_index=center_index,
                    max_shift=max_shift, grid_step=grid_step, per_bin=per_bin,
                    per_slice=True, per_echo=per_echo, echo_dim=echo_dim, trajectory=trajectory,
                    metric=metric, calibration_slices=None, calibration_spokes=calibration_spokes,
                    calibration_slice_fraction=calibration_slice_fraction, spoke_counts=spoke_counts,
                    robust=robust, strict=strict,
                ) for start in range(0, data.shape[0], calibration_slices)
            ])
    multiple = data.ndim == 6
    if multiple:
        if (
            not isinstance(echo_dim, int)
            or echo_dim % 6 not in (1, 2, 3)
            or not -6 <= echo_dim < 6
        ):
            raise ValueError(
                "echo_dim must leave (slice,bin,coil,readout,spoke) after removal"
            )
        echo_dim %= 6
        bin_dim = 2 if echo_dim == 1 else 1
        data = data.movedim(echo_dim, 2)
    else:
        bin_dim = 1
        data = data.unsqueeze(2)
    per_echo = per_echo and multiple
    shift_dims = (((0,) if per_slice else ()) + ((bin_dim,) if per_bin else ())
                  + ((echo_dim,) if per_echo else ()))
    if not torch.isfinite(data).all():
        raise ValueError("calibration data must be finite")
    if (
        not math.isfinite(max_shift)
        or not math.isfinite(grid_step)
        or max_shift <= 0
        or grid_step <= 0
    ):
        raise ValueError("max_shift and grid_step must be finite and positive")
    half_steps = math.ceil(max_shift / grid_step)
    if not 2 <= half_steps <= 2048:
        raise ValueError("search must have between 5 and 4097 grid points")
    if spoke_counts is not None:
        layout = spoke_layout(spoke_counts, data.shape[1], data.shape[-1], data)
        if layout is not None:
            eligible = [t for t, count in enumerate(layout.counts) if count >= 8]
            if not eligible or (per_bin and len(eligible) != data.shape[1]):
                raise ValueError("Readout calibration needs at least 8 valid spokes per fitted phase")
            if len(eligible) != data.shape[1]:
                selected = torch.tensor(eligible, device=data.device)
                data = data.index_select(1, selected)
                if trajectory is not None:
                    trajectory = trajectory.index_select(0, selected)
            common = min(layout.counts[t] for t in eligible)
            data = data[..., :common]
            if trajectory is not None:
                trajectory = trajectory[..., :common]
    n = data.shape[-2]
    centers, center_index = _nominal_centers(data, trajectory, center_index)
    if (
        isinstance(calibration_slice_fraction, bool)
        or not isinstance(calibration_slice_fraction, Real)
        or not math.isfinite(calibration_slice_fraction)
        or not 0 < calibration_slice_fraction <= 1
    ):
        raise ValueError("calibration_slice_fraction must be in (0, 1]")
    margin = int(data.shape[0] * (1 - calibration_slice_fraction) / 2)
    if per_slice and calibration_slice_fraction != 1.0:
        raise ValueError("per_slice calibration requires calibration_slice_fraction=1")
    if margin:
        logging.info("Radial calibration slab: central %d of %d slices before subsampling",
                     data.shape[0] - 2 * margin, data.shape[0])
        data = data[margin:-margin]
    data = _calibration_subset(data, None if per_slice else calibration_slices, calibration_spokes)
    reduction = tuple(
        d for d in range(5) if not ((d == 0 and per_slice) or (d == 1 and per_bin)
                                  or (d == 2 and per_echo))
    )
    amplitude = torch.maximum(
        data.real.abs().amax((*reduction, 5), keepdim=True),
        data.imag.abs().amax((*reduction, 5), keepdim=True),
    )
    has_signal = amplitude.squeeze(tuple(sorted((*reduction, 5)))) > 0
    if strict and not has_signal.all():
        raise ValueError("calibration has no signal in one or more fitted groups")
    data = data / torch.where(amplitude > 0, amplitude, 1)
    radius = math.ceil(max_shift) + 3
    low, high = (
        max(0, int(centers.min()) - radius),
        min(n, int(centers.max()) + radius + 1),
    )
    core = data[..., low:high, :]
    central_power = core.abs().square().mean(-2)
    weights = torch.ones_like(central_power)
    if robust:
        median = central_power.median(-1, keepdim=True).values
        weights = ((central_power > 0) & (central_power <= 25 * median)).to(
            weights.dtype
        )
        # A channel with fewer than three usable rays in either split cannot
        # contribute an independent fit/validation comparison.
        usable = (weights[..., ::2].sum(-1) >= 3) & (weights[..., 1::2].sum(-1) >= 3)
        weights *= usable[..., None]
    edge = max(1, n // 8)
    noise_power = (
        data[..., :edge, :].abs().square().mean(-2)
        + data[..., -edge:, :].abs().square().mean(-2)
    ) / 2
    if robust:
        # Reject noise-dominated slice/bin/echo/coil channels independently.
        # Otherwise several empty coils can hide a useful weak-echo channel.
        channel_signal = (central_power * weights).sum(-1)
        channel_noise = (noise_power * weights).sum(-1)
        informative = (channel_signal > 0) & (channel_signal >= 2 * channel_noise)
        weights *= informative[..., None]
    signal_power = (central_power * weights).double().sum(reduction)
    noise_power = (noise_power * weights).double().sum(reduction)
    signal_ratio = signal_power / noise_power.clamp_min(torch.finfo(torch.float64).tiny)
    projection = torch.fft.fftshift(
        torch.fft.ifft(torch.fft.ifftshift(data, dim=-2), dim=-2, norm="ortho"), dim=-2
    )
    positions = torch.arange(n, device=data.device, dtype=data.real.dtype) - n // 2
    anchor_phase = torch.exp(
        -2j * math.pi * (centers - n // 2)[..., None] * positions / n
    )
    projection = projection * anchor_phase[None, :, :, None, :, None]
    shifts = torch.linspace(
        -max_shift,
        max_shift,
        2 * half_steps + 1,
        device=data.device,
        dtype=data.real.dtype,
    )

    def center_cost(centers, offset, *, return_coils=False):
        if metric == "magnitude":
            centers = centers.abs()
        weight = weights[..., offset::2, None]
        mean = (centers * weight).sum(-2, keepdim=True) / weight.sum(
            -2, keepdim=True
        ).clamp_min(1)
        residual = centers - mean
        axes = tuple(d for d in reduction if not (return_coils and
                     (d == 3 or (d == 2 and not per_echo))))
        energy = (centers.abs().square() * weight).double().sum(axes)
        variance = (residual.abs().square() * weight).double().sum(axes)
        cost = torch.where(
            energy > 0,
            variance / energy.clamp_min(torch.finfo(torch.float64).tiny),
            float("inf"),
        )
        if not return_coils:
            return cost
        pooled_energy = energy.sum(-2)
        pooled_variance = variance.sum(-2)
        if not per_echo:
            # Explicit echo pooling has the same constraints as folding echoes
            # into receivers, including the common-delay consistency check.
            pooled_energy = pooled_energy.sum(-2)
            pooled_variance = pooled_variance.sum(-2)
            cost = cost.flatten(-3, -2)
        pooled = torch.where(pooled_energy > 0,
            pooled_variance/pooled_energy.clamp_min(torch.finfo(torch.float64).tiny),
            float("inf"))
        return pooled, cost

    def score(candidates, offset, *, paired=False, return_coils=False):
        if paired:
            shape = (data.shape[0] if per_slice else 1, data.shape[1] if per_bin else 1,
                     data.shape[2] if per_echo else 1)
            samples = candidates.reshape(shape)
            phase = torch.exp(
                -2j * math.pi * positions[:, None, None, None] * samples[None] / n
            )
            centers = torch.einsum(
                "stecnr,nste->stecr", projection[..., offset::2], phase
            )
            return center_cost(centers[..., None], offset)
        costs, coil_costs = [], []
        for start in range(0, len(candidates), 32):
            samples = candidates[start : start + 32]
            phase = torch.exp(-2j * math.pi * positions[:, None] * samples[None] / n)
            centers = torch.einsum(
                "stecnr,nq->stecrq", projection[..., offset::2], phase
            )
            value = center_cost(centers, offset, return_coils=return_coils)
            if return_coils:
                pooled, individual = value
                costs.append(pooled)
                coil_costs.append(individual)
            else:
                costs.append(value)
        result = torch.cat(costs, dim=-1)
        return (result, torch.cat(coil_costs, dim=-1)) if return_coils else result

    check_coils = robust and metric == "magnitude" and data.shape[3] > 1
    if check_coils:
        fit_costs, coil_fit_costs = score(shifts, 0, return_coils=True)
        validation_costs, coil_validation_costs = score(shifts, 1, return_coils=True)
    else:
        fit_costs, validation_costs = score(shifts, 0), score(shifts, 1)
    proposed, interior, identifiable = _refined_minimum(fit_costs, shifts)
    validation_shift, valid_interior, valid_identifiable = _refined_minimum(
        validation_costs, shifts
    )
    if strict and not interior.all():
        raise ValueError(
            "best shift is at the search boundary; widen max_shift or check the data"
        )
    if strict and not identifiable.all():
        raise ValueError("no identifiable readout-centering minimum")
    zero = shifts.new_zeros(1)
    fit_before, validation_before = score(zero, 0)[..., 0], score(zero, 1)[..., 0]
    fit_after = score(proposed, 0, paired=True)[..., 0]
    validation_after = score(proposed, 1, paired=True)[..., 0]
    agreement = (proposed - validation_shift).abs() <= max(0.25, 2 * grid_step)
    improvement = (fit_after < 0.98 * fit_before) & (
        validation_after < 0.98 * validation_before
    )
    nontrivial = proposed.abs() > grid_step / 2
    signal_ok = has_signal & (
        (signal_ratio >= 2) if robust else torch.ones_like(has_signal)
    )
    accepted = (
        signal_ok
        & interior
        & identifiable
        & valid_interior
        & valid_identifiable
        & agreement
        & improvement
        & nontrivial
    )
    coil_shifts = coil_reliable = coil_agreement = None
    coil_consistent = torch.ones_like(accepted)
    if check_coils:
        coil_fit, coil_inside, coil_identifiable = _refined_minimum(coil_fit_costs, shifts)
        coil_val, val_inside, val_identifiable = _refined_minimum(coil_validation_costs, shifts)
        tolerance = max(.25, 2 * grid_step)
        coil_reliable = (coil_inside & val_inside & coil_identifiable & val_identifiable &
                         ((coil_fit-coil_val).abs() <= tolerance))
        coil_shifts = (coil_fit+coil_val)/2
        agreeing = coil_reliable & ((coil_shifts-proposed[..., None]).abs() <= 2*tolerance)
        available = coil_reliable.sum(-1)
        coil_agreement = agreeing.sum(-1)/available.clamp_min(1)
        # Delay is shared by receivers. Two spoke splits can reproduce the same
        # coil-dependent bias, so they do not validate that physical assumption.
        # Require a two-thirds consensus when multiple coils can fit independently;
        # retain the existing behavior for a single informative receiver.
        coil_consistent = (available < 2) | (3*agreeing.sum(-1) >= 2*available)
        rejected = accepted & ~coil_consistent
        if rejected.any():
            logging.info("Scalar radial calibration rejected %d receive-coil disagreements; proposed shifts %s ADC samples",
                         int(rejected.sum()), proposed[rejected].tolist())
        accepted &= coil_consistent
    reasons = []
    flags = torch.stack(
        (
            has_signal,
            signal_ok,
            interior & valid_interior,
            identifiable & valid_identifiable,
            agreement,
            nontrivial,
            improvement,
            coil_consistent,
            accepted,
        ),
        -1,
    )
    for row in flags.reshape(-1, 9).cpu().tolist():
        reason = next(
            (
                name
                for good, name in zip(
                    row[:8],
                    (
                        "no_signal",
                        "low_signal",
                        "boundary",
                        "unidentifiable",
                        "split_disagreement",
                        "already_centered",
                        "no_validation_improvement",
                        "coil_disagreement",
                    ),
                )
                if not good
            ),
            "accepted",
        )
        reasons.append(reason)
    shift = torch.where(accepted, proposed, torch.zeros_like(proposed))
    return ReadoutCalibration(
        shift,
        center_index,
        fit_before,
        torch.where(accepted, fit_after, fit_before),
        validation_before,
        torch.where(accepted, validation_after, validation_before),
        shifts,
        fit_costs,
        validation_costs,
        shift_dims,
        accepted,
        validation_shift,
        signal_ratio,
        tuple(reasons),
        metric,
        coil_shifts,
        coil_reliable,
        coil_agreement,
    )


def correct_radial_spokes(
    data,
    *,
    per_bin=False,
    per_slice=False,
    center_index=None,
    max_shift=3.0,
    grid_step=0.05,
    per_echo=True,
    echo_dim=2,
    trajectory=None,
    metric="magnitude",
    calibration_slices=12,
    calibration_spokes=64,
    calibration_slice_fraction=1.0,
    spoke_counts=None,
    robust=True,
    strict=False,
):
    """Fit and apply validated shifts, independently per echo by default.

    Unreliable or already-centered groups keep their original offset (zero
    correction); inspect accepted/reasons on the returned calibration. One weak
    echo no longer prevents a reliable echo from being corrected. strict=True
    instead raises if any group fails held-out validation. Invalid arguments or
    nonfinite data always raise. Calibration is detached; application retains
    gradients. Input and trajectory remain unchanged. See the estimator for
    sampling, metric and confidence criteria.
    """
    calibration = estimate_radial_readout_shift(
        data,
        per_bin=per_bin,
        per_slice=per_slice,
        per_echo=per_echo,
        echo_dim=echo_dim,
        center_index=center_index,
        max_shift=max_shift,
        grid_step=grid_step,
        trajectory=trajectory,
        metric=metric,
        calibration_slices=calibration_slices,
        calibration_spokes=calibration_spokes,
        calibration_slice_fraction=calibration_slice_fraction,
        spoke_counts=spoke_counts,
        robust=robust,
        strict=strict,
    )
    if strict and not calibration.improves_validation:
        raise ValueError(
            "Readout correction did not improve held-out consistency in every fitted group"
        )
    level = (
        logging.WARNING
        if any(
            reason not in ("accepted", "already_centered")
            for reason in calibration.reasons
        )
        else logging.INFO
    )
    logging.log(
        level,
        "Radial correction: fitted axes %s, shifts %s samples, outcomes %s",
        calibration.shift_dims,
        calibration.shift.tolist(),
        calibration.reasons,
    )
    if not calibration.shift.any():
        return data.clone(), calibration
    return shift_radial_readouts(data, calibration), calibration
