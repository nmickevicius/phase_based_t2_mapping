"""Validated radial-intersection trajectory calibration (RING).

The symmetric 2-D delay matrix is expressed in ADC sample units. Calibration
is shared over respiratory states, independent across echoes and, by default,
hybrid-z slices. Raw complex samples are never resampled or phase-aligned.
"""

from dataclasses import dataclass, replace
import logging
import math

import torch
from ._cancel import check_cancelled
from ._spokes import spoke_layout
from .radial import (
    ReadoutCalibration,
    estimate_radial_readout_shift,
    shift_radial_readouts,
)


RING_CALIBRATION_REVISION = "coherence-energy-origin-coil-validation-v3"


@dataclass(frozen=True)
class RingCalibration:
    parameters: torch.Tensor  # (slice or 1, echo, xx/yy/xy), ADC samples
    accepted: torch.Tensor
    validation_parameters: torch.Tensor
    geometric_error: torch.Tensor
    pair_counts: torch.Tensor
    per_slice: bool
    scalar: ReadoutCalibration | None = None
    proposed_parameters: torch.Tensor | None = None
    parameter_standard_error: torch.Tensor | None = None
    search_origin: torch.Tensor | None = None

    def diagnostics(self):
        """Small, JSON-ready calibration record, independent of raw data."""

        def values(tensor):
            def finite(value):
                if isinstance(value, list):
                    return [finite(item) for item in value]
                return (
                    None
                    if isinstance(value, float) and not math.isfinite(value)
                    else value
                )

            return None if tensor is None else finite(tensor.tolist())

        return dict(
            revision=RING_CALIBRATION_REVISION,
            per_slice=self.per_slice,
            units="ADC samples",
            ring_accepted=self.accepted.tolist(),
            ring_proposed_parameters=values(self.proposed_parameters),
            ring_parameter_standard_error=values(self.parameter_standard_error),
            ring_search_origin=values(self.search_origin),
            ring_parameters=self.parameters.tolist(),
            ring_validation_parameters=self.validation_parameters.tolist(),
            ring_geometric_error=values(self.geometric_error),
            ring_pair_counts=self.pair_counts.tolist(),
            scalar_fallback_shift=None
            if self.scalar is None
            else self.scalar.shift.tolist(),
            scalar_validation_before=values(
                None if self.scalar is None else self.scalar.validation_before
            ),
            scalar_validation_after=values(
                None if self.scalar is None else self.scalar.validation_after
            ),
            scalar_reasons=None if self.scalar is None else list(self.scalar.reasons),
            scalar_coil_shifts=values(None if self.scalar is None else self.scalar.coil_shifts),
            scalar_coil_reliable=values(None if self.scalar is None else self.scalar.coil_reliable),
            scalar_coil_agreement=values(None if self.scalar is None else self.scalar.coil_agreement),
        )

    def apply_data(self, data):
        """Shift only rejected slice/echo groups; accepted RING samples stay exact.

        Reuse together with apply(trajectory), including for unbinned data.
        Both calibrations are independent of respiratory-bin membership.
        """
        if self.scalar is None or not bool(self.scalar.shift.any()):
            return data
        single = data.ndim == 5
        raw = data.unsqueeze(2) if single else data
        if raw.ndim != 6:
            raise ValueError("RING data must be (S,T,E,C,N,R) or (S,T,C,N,R)")
        shifts = self.scalar.shift.reshape(-1, raw.shape[2]).expand(raw.shape[0], -1)
        selected = shifts != 0
        # Gather just the fallback groups, avoiding FFTs over successful RING fits.
        groups = raw.permute(0, 2, 1, 3, 4, 5)
        corrected = shift_radial_readouts(
            groups[selected], shifts[selected], shift_dims=(0,)
        )
        result = raw.clone()
        result.permute(0, 2, 1, 3, 4, 5)[selected] = corrected
        return result.squeeze(2) if single else result

    def apply(self, trajectory):
        """Return corrected (S,T,E,2,N,R), or shared (T,E,2,N,R)."""
        single = trajectory.ndim == 4
        omega = trajectory.unsqueeze(1) if single else trajectory
        if (
            omega.ndim != 5
            or omega.shape[2] != 2
            or omega.shape[1] != self.parameters.shape[1]
        ):
            raise ValueError("RING requires matching (T,E,2,N,R) trajectory")
        step = (omega[..., -1, :] - omega[..., 0, :]) / (omega.shape[-2] - 1)
        length = step.square().sum(2, keepdim=True).sqrt()
        direction = step / length.clamp_min(torch.finfo(step.dtype).tiny)
        xx, yy, xy = self.parameters.unbind(-1)
        dx, dy = direction.unbind(2)
        delta = torch.stack(
            (
                xx[:, None, :, None] * dx + xy[:, None, :, None] * dy,
                xy[:, None, :, None] * dx + yy[:, None, :, None] * dy,
            ),
            3,
        )
        result = omega[None] + (delta * length[None]).unsqueeze(-2)
        if not self.per_slice:
            result = result[0]
        return result.squeeze(2 if self.per_slice else 1) if single else result


def _energy_origin(raw, trajectory, counts):
    """Translation-covariant readout coordinate, independently for each slice.

    Adjacent ordered IFFT coefficients give the continuous first energy moment.
    Do not include the Nyquist wrap: it breaks fractional-shift covariance.
    Bound FFT scratch by ray batches, including for long unbinned acquisitions.
    """
    s, _, _, n, _ = raw.shape
    moment_sum = raw.new_zeros(s)
    population = 0
    for phase, count in enumerate(counts):
        for start in range(0, count, 64):
            check_cancelled()
            rays = raw[:, phase, :, :, start : min(count, start + 64)]
            ray = trajectory[phase, :, :, start : min(count, start + 64)]
            step = (ray[:, -1] - ray[:, 0]) / (n - 1)
            centers = -(ray[:, 0] * step).sum(0) / step.square().sum(0).clamp_min(1e-20)
            projection = torch.fft.fftshift(torch.fft.ifft(rays, dim=-2), dim=-2)
            moment = (projection[:, :, 1:] * projection[:, :, :-1].conj()).sum((1, 2))
            energy = projection.abs().square().sum((1, 2)).clamp_min(1e-20)
            moment_sum += (
                moment / energy * torch.exp(-2j * math.pi * centers / n)
            ).sum(-1)
            population += rays.shape[-1]
    average = moment_sum / max(population, 1)
    origin = average.angle() * n / (2 * math.pi)
    usable = torch.isfinite(origin) & (origin.abs() < 6) & (average.abs() > 1e-6)
    return torch.where(usable, origin, 0), average.abs()


def _fit_intersections(
    raw, trajectory, counts, split, radius, oversampling, *, origin=None
):
    """Coherence intersections, near-in-time partners, and a robust tensor fit."""
    s, t, c, n, _ = raw.shape
    dtype, device = raw.real.dtype, raw.device
    if origin is None:
        origin, _ = _energy_origin(raw, trajectory, counts)
    frequency = torch.fft.fftfreq(n, device=device, dtype=dtype)
    offsets = (
        torch.arange(
            -round(radius * oversampling),
            round(radius * oversampling) + 1,
            device=device,
            dtype=dtype,
        )
        / oversampling
    )
    designs, targets, flags = [], [], []
    # Share a bounded calibration budget across phases; never pair distinct states.
    limit = max(4, 128 // max(1, sum(count >= 8 for count in counts)))
    for phase in range(t):
        check_cancelled()
        index = torch.arange(split, counts[phase], 2, device=device)
        if index.numel() < 4:
            continue
        if index.numel() > limit:
            index = index[
                torch.linspace(0, index.numel() - 1, limit, device=device)
                .round()
                .long()
            ]
        ray = trajectory[phase].index_select(-1, index)
        step = (ray[:, -1] - ray[:, 0]) / (n - 1)
        length = step.square().sum(0).sqrt()
        if not bool((length > 0).all()) or not torch.allclose(
            length, length[:1].expand_as(length), rtol=1e-4, atol=1e-7
        ):
            raise ValueError("RING requires nonzero common ADC spacing on valid spokes")
        if not torch.allclose(
            ray[:, 1:] - ray[:, :-1],
            step[:, None].expand(-1, n - 1, -1),
            rtol=1e-3,
            atol=1e-6,
        ):
            raise ValueError("RING requires straight, uniformly sampled readouts")
        direction = step / length
        centers = -(ray[:, 0] * step).sum(0) / length.square()
        dot = direction.T @ direction
        dot.fill_diagonal_(2)
        # Minimize temporal separation among near-orthogonal candidates.
        quality = (index[:, None] - index[None]).abs().to(dtype)
        quality.masked_fill_(dot.abs() >= 0.25, float("inf"))
        other = quality.argmin(1)
        first = torch.arange(index.numel(), device=device)
        keep = torch.isfinite(quality[first, other])
        pairs = torch.stack(
            (
                torch.minimum(first[keep], other[keep]),
                torch.maximum(first[keep], other[keep]),
            ),
            -1,
        ).unique(dim=0)
        if not len(pairs):
            continue
        first, other = pairs.unbind(-1)
        rays = raw[:, phase].index_select(-1, index).permute(0, 3, 1, 2)
        rays = rays / rays.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-20)
        projection = torch.fft.ifft(rays, dim=-1)
        # Keep the complete projection support. A fixed cutoff makes off-center
        # anatomy angle-dependent, destroying the equality at true intersections.
        projection *= torch.exp(-2j * math.pi * origin[:, None, None, None] * frequency)
        basis = torch.exp(
            -2j
            * math.pi
            * frequency[None, :, None]
            * (centers[:, None, None] + offsets[None, None])
        )
        samples = projection @ basis
        left, right = samples[:, first], samples[:, other]
        p1, p2 = left.abs().square().sum(-2), right.abs().square().sum(-2)
        # Invariant to independent nonzero complex gains of the two readouts.
        cost = 1 - (left.mH @ right).abs().square() / (
            p1[..., :, None] * p2[..., None, :]
        ).clamp_min(1e-20)
        q = offsets.numel()
        minimum = cost.flatten(-2).argmin(-1)
        i, j = minimum // q, minimum % q
        si = torch.arange(s, device=device)[:, None]
        pi = torch.arange(len(first), device=device)[None]

        def at(a, b):
            return cost[si, pi, a, b]

        f0 = at(i, j)
        im, ip = (i - 1).clamp_min(0), (i + 1).clamp_max(q - 1)
        jm, jp = (j - 1).clamp_min(0), (j + 1).clamp_max(q - 1)
        di = (
            0.5
            * (at(im, j) - at(ip, j))
            / (at(im, j) - 2 * f0 + at(ip, j)).clamp_min(1e-8)
        )
        dj = (
            0.5
            * (at(i, jm) - at(i, jp))
            / (at(i, jm) - 2 * f0 + at(i, jp)).clamp_min(1e-8)
        )
        ai = origin[:, None] + offsets[i] + di.clamp(-0.5, 0.5) / oversampling
        aj = origin[:, None] + offsets[j] + dj.clamp(-0.5, 0.5) / oversampling
        ni, nj = direction[:, first].T, direction[:, other].T
        delta = ni - nj
        zero = torch.zeros_like(delta[:, 0])
        a = torch.stack(
            (
                torch.stack((delta[:, 0], zero, delta[:, 1]), -1),
                torch.stack((zero, delta[:, 1], delta[:, 0]), -1),
            ),
            1,
        )
        valid = (
            (i > 0)
            & (i < q - 1)
            & (j > 0)
            & (j < q - 1)
            & (p1[si, pi, i] > 1e-12)
            & (p2[si, pi, j] > 1e-12)
        )
        designs.append(a)
        targets.append(aj[..., None] * nj - ai[..., None] * ni)
        flags.append(valid)
    if not designs:
        return (
            raw.real.new_zeros(s, 3),
            raw.real.new_full((s,), float("inf")),
            torch.zeros(s, device=device, dtype=torch.long),
            raw.real.new_full((s,), float("inf")),
        )
    a = torch.cat(designs).double()[None].expand(s, -1, -1, -1)
    b, valid = torch.cat(targets, 1).double(), torch.cat(flags, 1)
    weight = valid.double()
    eye = torch.eye(3, device=device, dtype=torch.float64)
    for _ in range(4):
        gram = torch.einsum("sp,spij,spik->sjk", weight, a, a)
        rhs = torch.einsum("sp,spij,spi->sj", weight, a, b)
        ridge = gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1) * 1e-10
        fit = torch.linalg.solve(gram + ridge[:, None, None] * eye, rhs)
        error = (torch.einsum("spij,sj->spi", a, fit) - b).norm(dim=-1)
        median = (
            error.masked_fill(~valid, float("nan"))
            .nanmedian(-1)
            .values.nan_to_num(0.01)
            .clamp_min(0.01)
        )
        weight = valid * (2.5 * median[:, None] / error.clamp_min(1e-8)).clamp_max(1)
    covariance = (median / 1.1774).square()[:, None, None] * torch.linalg.pinv(gram)
    standard_error = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt().amax(-1)
    spectrum = torch.linalg.eigvalsh(gram)
    full_rank = spectrum[:, 0] > spectrum[:, -1].clamp_min(1e-20) * 1e-8
    standard_error = standard_error.masked_fill(
        (valid.sum(-1) < 3) | ~full_rank, float("inf")
    )
    return fit.to(dtype), median.to(dtype), valid.sum(-1), standard_error.to(dtype)


@torch.no_grad()
def calibrate_ring(
    data,
    trajectory,
    *,
    spoke_counts=None,
    per_slice=True,
    slice_batch_size=4,
    scalar_fallback=False,
    calibration_slice_fraction=1.0,
):
    """Fit full xx/yy/xy delays with independent interleave validation.

    data is (S,T,E,C,N,R) or (S,T,C,N,R). Invalid/weak fits keep the nominal
    trajectory. With scalar_fallback, independently validated scalar shifts
    replace rejected fits via apply_data(); use BOTH apply_data and apply.
    Slice fits also support approximate postprocess PF on the full encoded
    slab. Exact joint kz sampling projectors require per_slice=False.
    """
    if data.ndim == 5:
        data, trajectory = data.unsqueeze(2), trajectory.unsqueeze(1)
    if (
        data.ndim != 6
        or not data.is_complex()
        or not all(data.shape)
        or trajectory.shape != (*data.shape[1:3], 2, *data.shape[-2:])
        or not trajectory.is_floating_point()
        or trajectory.device != data.device
        or not torch.isfinite(data).all()
        or not torch.isfinite(trajectory).all()
    ):
        raise ValueError(
            "RING requires finite matching complex (S,T,E,C,N,R) and real (T,E,2,N,R)"
        )
    if (
        not isinstance(per_slice, bool)
        or not isinstance(scalar_fallback, bool)
        or isinstance(slice_batch_size, bool)
        or not isinstance(slice_batch_size, int)
        or slice_batch_size < 1
    ):
        raise ValueError(
            "per_slice must be boolean and slice_batch_size a positive integer"
        )
    if (
        isinstance(calibration_slice_fraction, bool)
        or not isinstance(calibration_slice_fraction, (int, float))
        or not math.isfinite(calibration_slice_fraction)
        or not 0 < calibration_slice_fraction <= 1
        or (per_slice and calibration_slice_fraction != 1)
    ):
        raise ValueError(
            "calibration_slice_fraction must be in (0,1], and equal one for per-slice RING"
        )
    layout = spoke_layout(spoke_counts, data.shape[1], data.shape[-1], data)
    counts = layout.counts if layout else (data.shape[-1],) * data.shape[1]
    source = data
    if not per_slice and calibration_slice_fraction < 1:
        width = max(1, math.ceil(data.shape[0] * calibration_slice_fraction))
        start = (data.shape[0] - width) // 2
        source = data[start : start + width]
    if not per_slice and source.shape[0] > 12:
        indices = (
            torch.linspace(0, source.shape[0] - 1, 12, device=data.device)
            .round()
            .long()
        )
        source = source.index_select(0, indices)
    parameters, validations, errors, populations, precisions, origins = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for start in range(0, source.shape[0], slice_batch_size):
        fits, vals, errs, nums, ses, centers = [], [], [], [], [], []
        for echo in range(data.shape[2]):
            block = source[start : start + slice_batch_size, :, echo]
            origin, _ = _energy_origin(block, trajectory[:, echo], counts)
            fit, error, count, se = _fit_intersections(
                block, trajectory[:, echo], counts, 0, 3.0, 16, origin=origin
            )
            validation, validation_error, validation_count, validation_se = (
                _fit_intersections(
                    block, trajectory[:, echo], counts, 1, 3.0, 16, origin=origin
                )
            )
            fits.append(fit)
            vals.append(validation)
            errs.append(torch.maximum(error, validation_error))
            nums.append(torch.minimum(count, validation_count))
            ses.append(torch.maximum(se, validation_se))
            centers.append(origin)
        parameters.append(torch.stack(fits, 1))
        validations.append(torch.stack(vals, 1))
        errors.append(torch.stack(errs, 1))
        populations.append(torch.stack(nums, 1))
        precisions.append(torch.stack(ses, 1))
        origins.append(torch.stack(centers, 1))
    fit, val, error, count = (
        torch.cat(values) for values in (parameters, validations, errors, populations)
    )
    se, origin = torch.cat(precisions), torch.cat(origins)
    if not per_slice:
        reliable = (
            (count >= 6) & (error < 0.75) & (se < 0.12) & torch.isfinite(fit).all(-1)
        )
        fit = (
            fit.masked_fill(~reliable[..., None], float("nan"))
            .nanmedian(0, keepdim=True)
            .values.nan_to_num()
        )
        val = (
            val.masked_fill(~reliable[..., None], float("nan"))
            .nanmedian(0, keepdim=True)
            .values.nan_to_num()
        )
        error = (
            error.masked_fill(~reliable, float("nan"))
            .nanmedian(0, keepdim=True)
            .values.nan_to_num(float("inf"))
        )
        count = torch.where(reliable, count, 0).sum(0, keepdim=True)
        se = (
            se.masked_fill(~reliable, float("nan"))
            .nanmedian(0, keepdim=True)
            .values.nan_to_num(float("inf"))
        )
        origin = origin.median(0, keepdim=True).values
    accepted = (
        (count >= 6)
        & (error < 0.75)
        & (se < 0.12)
        & ((fit - val).abs().amax(-1) < 0.25)
        & (fit.abs().amax(-1) < 3)
        & torch.isfinite(fit).all(-1)
    )
    parameters = torch.where(accepted[..., None], (fit + val) / 2, 0)
    logging.info(
        "RING: %d/%d slice/echo fits accepted; %s ADC samples",
        int(accepted.sum()),
        accepted.numel(),
        parameters.tolist(),
    )
    scalar = None
    enough_scalar = data.shape[-2] >= 4 and data.shape[-1] >= 8 and max(counts) >= 8
    if scalar_fallback and not bool(accepted.all()) and not enough_scalar:
        logging.info(
            "RING scalar fallback: insufficient valid spokes; rejected groups remain unchanged"
        )
    if scalar_fallback and not bool(accepted.all()) and enough_scalar:
        scalar = estimate_radial_readout_shift(
            data,
            trajectory=trajectory,
            spoke_counts=spoke_counts,
            per_slice=per_slice,
            per_echo=True,
            strict=False,
            calibration_slice_fraction=calibration_slice_fraction,
        )
        mask = accepted if per_slice else accepted[0]
        scalar = replace(scalar, shift=scalar.shift.masked_fill(mask, 0))
        logging.info(
            "RING scalar fallback: %d applied, %d left unchanged after scalar validation; shifts %s ADC samples",
            int((scalar.shift != 0).sum()),
            int((~mask & (scalar.shift == 0)).sum()),
            scalar.shift.tolist(),
        )
    return RingCalibration(
        parameters,
        accepted,
        val,
        error,
        count,
        per_slice,
        scalar,
        (fit + val) / 2,
        se,
        origin,
    )
