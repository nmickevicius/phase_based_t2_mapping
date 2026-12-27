"""Fit one 2D slice, with RF phase cycles on the first array axis.

This file handles shapes, batching and failure masks. The method modules only
see independent pixel profiles, so they cannot accidentally pool neighbors.
All relaxation times returned by the API are in seconds.
"""

from dataclasses import dataclass, field
from math import degrees, isfinite, radians

import torch

from ._numerics import Failure
from ._optimization import nlls
from .config import PhaseAcquisition
from .configurations import miracle_nonuniform, oracle_nonuniform
from .methods.celf import celf
from .methods.lore_gn import lore_gn
from .methods.miracle import miracle
from .methods.oracle import oracle
from .methods.phase import phase_algebraic, phase_bounded, phase_sampson
from .methods.planet import planet_phase_selected
from .methods.svnn import svnn
from .methods.varpro import varpro

METHODS = ("phase", "miracle", "varpro", "planet", "celf", "lore_gn", "oracle", "svnn")
LABELS = (
    "Phase-Based",
    "MIRACLE",
    "VARPRO",
    "PLANET",
    "CELF",
    "LORE-GN",
    "ORACLE",
    r"SVNN$_{\mathrm{complex}}$",
)


@dataclass(frozen=True)
class Scan:
    """Timing in seconds; flip and RF phase increments in degrees.

    RF phases describe the *measured* cycles in their data-array order. A common
    RF origin is absorbed into unknown off-resonance. No samples are interpolated.
    The signal convention is s=P(1-E2 exp(i(theta-phi)))/(1-q cos(theta-phi)).
    Conjugate scanner images first if their phase convention is the opposite one.
    """

    tr: float
    te: float
    flip_degrees: float
    phase_degrees: tuple[float, ...]
    _exact_radians: tuple[float, ...] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self):
        values = (self.tr, self.te, self.flip_degrees, *self.phase_degrees)
        if not all(isfinite(v) for v in values):
            raise ValueError("Scan parameters must be finite")
        if not 0 < self.tr or not 0 <= self.te <= self.tr:
            raise ValueError("Require TR > 0 and 0 <= TE <= TR, in seconds")
        if not 0 < self.flip_degrees < 180 or len(self.phase_degrees) < 4:
            raise ValueError("Require 0 < flip < 180 degrees and at least four cycles")
        phase = torch.tensor(self.phase_degrees, dtype=torch.float64)
        delta = torch.remainder(phase[:, None] - phase[None, :], 360)
        duplicate = (torch.minimum(delta, 360 - delta) < 1e-8).fill_diagonal_(False)
        if duplicate.any():
            raise ValueError("RF phases must be distinct modulo 360 degrees")

    def protocol(self):
        return PhaseAcquisition(
            tr=self.tr,
            te=self.te,
            flip=radians(self.flip_degrees),
            cycles=len(self.phase_degrees),
            phase_radians=self._exact_radians
            if self._exact_radians is not None
            else tuple(radians(p - self.phase_degrees[0]) for p in self.phase_degrees),
        )

    @classmethod
    def from_radians(cls, tr, te, flip_degrees, phase_radians):
        """Keep an existing RF-angle array without a round trip through degrees.

        This is useful when reproducing an optimization result exactly: a unit
        conversion can change a near-converged stopping decision by roundoff.
        """
        phases = tuple(float(p) for p in phase_radians)
        scan = cls(tr, te, flip_degrees, tuple(degrees(p) for p in phases))
        object.__setattr__(scan, "_exact_radians", tuple(p - phases[0] for p in phases))
        return scan

    @property
    def uniform(self):
        # The native configuration algorithms require an ordered uniform grid.
        p = torch.tensor(self.phase_degrees, dtype=torch.float64)
        expected = torch.arange(len(p), dtype=torch.float64) * (360 / len(p))
        error = torch.remainder(p - p[0] - expected + 180, 360) - 180
        return bool((error.abs() < 1e-7).all())


@dataclass
class T2Map:
    """A map and its failure bit mask. Outside-ROI pixels have NaN T2.

    Failure bits can be combined (e.g., conditioning and relaxation failure).
    The ROI is kept separately: an unrequested pixel is not a failed fit.
    """

    t2: torch.Tensor
    failure: torch.Tensor
    mask: torch.Tensor
    method: str
    metadata: dict

    @property
    def valid(self):
        return self.mask & (self.failure == 0) & torch.isfinite(self.t2)

    @property
    def t2_ms(self):
        return 1000 * self.t2


def _inputs(data, scan, mask, complex_input):
    if not isinstance(data, torch.Tensor) or data.ndim != 3:
        raise ValueError("Expected a torch Tensor with shape [cycles, height, width]")
    if data.device.type != "cpu":
        raise ValueError(
            "This release uses CPU tensors, including CELF's SciPy dictionary lookup"
        )
    if complex_input != data.is_complex():
        raise ValueError(
            "Supply complex images"
            if complex_input
            else "Supply real phase angles in radians"
        )
    if data.shape[0] != len(scan.phase_degrees):
        raise ValueError("The number of images must equal the RF schedule length")
    if mask is None:
        mask = torch.ones(data.shape[1:], dtype=torch.bool)
    if (
        not isinstance(mask, torch.Tensor)
        or mask.shape != data.shape[1:]
        or mask.dtype != torch.bool
        or mask.device.type != "cpu"
    ):
        raise ValueError("mask must be a CPU boolean Tensor with shape [height, width]")
    profiles = data.permute(1, 2, 0)[mask]
    return profiles.to(torch.complex128 if complex_input else torch.float64), mask


def _empty(mask, method, **metadata):
    return T2Map(
        torch.full(mask.shape, torch.nan, dtype=torch.float64),
        torch.zeros(mask.shape, dtype=torch.int32),
        mask.clone(),
        method,
        metadata,
    )


def _store(result, indices, estimate, max_t2_ms):
    value, flag = estimate.t2.double(), estimate.failure.clone()
    flag |= ((flag == 0) & ~torch.isfinite(value)).to(torch.int32) * int(
        Failure.NONFINITE
    )
    flag |= (value <= 0).to(torch.int32) * int(Failure.RELAXATION)
    if max_t2_ms is not None:
        flag |= (~torch.isfinite(value)).to(torch.int32) * int(Failure.NONFINITE)
        flag |= (value * 1000 > max_t2_ms).to(torch.int32) * int(Failure.T2_CEILING)
    result.t2.view(-1)[indices] = torch.where(flag == 0, value, torch.nan)
    result.failure.view(-1)[indices] = flag


def _settings(batch_size, max_t2_ms):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_t2_ms is not None and (not isfinite(max_t2_ms) or max_t2_ms <= 0):
        raise ValueError("max_t2_ms must be positive or None")


def _finite_profiles(profiles, indices, result):
    """Keep one bad complex pixel from interrupting a neighboring fit batch."""
    good = torch.isfinite(profiles).all(-1) & (profiles.abs().amax(-1) > 0)
    result.failure.view(-1)[indices[~good]] = int(Failure.NONFINITE)
    return profiles[good], indices[good], good


@torch.no_grad()
def fit_phase(
    angles,
    scan,
    *,
    mask=None,
    batch_size=2048,
    angular=True,
    weight_limit=10.0,
    max_t2_ms=2000,
):
    """Fit from phase angles alone, never from magnitudes or noise weights.

    Set angular=False for the basic homogeneous SVD control. The default runs
    its bounded angular-sensitivity reweighting once, followed by a second SVD.
    weight_limit caps squared row gain; None reproduces unbounded angular SVD.
    """
    _settings(batch_size, max_t2_ms)
    if (
        angular
        and weight_limit is not None
        and (not isfinite(weight_limit) or weight_limit < 1)
    ):
        raise ValueError("weight_limit must be finite and >= 1, or None")
    profiles, mask = _inputs(angles, scan, mask, complex_input=False)
    variant = "bounded_angular_svd" if weight_limit is not None else "angular_svd"
    result = _empty(
        mask,
        "phase",
        available=True,
        variant=variant if angular else "basic_svd",
        weight_limit=weight_limit if angular else None,
    )
    indices = mask.flatten().nonzero(as_tuple=True)[0]
    for start in range(0, len(profiles), batch_size):
        batch = profiles[start : start + batch_size]
        estimate = (
            phase_bounded(batch, scan.protocol(), max_gain=weight_limit)
            if angular and weight_limit is not None
            else phase_sampson(batch, scan.protocol())
            if angular
            else phase_algebraic(batch, scan.protocol())
        )
        _store(result, indices[start : start + batch_size], estimate, max_t2_ms)
    return result


@torch.no_grad()
def fit_t2(
    images,
    scan,
    *,
    methods=METHODS,
    mask=None,
    b1=None,
    checkpoint_path=None,
    batch_size=2048,
    max_iter=250,
    max_t2_ms=2000,
    normalize=True,
    configuration="auto",
    celf_crossing="algebraic",
    phase_weight_limit=10.0,
):
    """Fit selected methods to complex images of one slice.

    `b1` is the measured relative transmit field [height, width], needed only
    for SVNN. Missing B1 stays missing. Bundled SVNN weights support the ten
    tested schedules at a nominal flip of 15 degrees; other scans need their
    own checkpoints. These checks prevent silent use of a mismatched network.

    The phase estimator receives torch.angle(images) before any amplitude
    normalization. Other estimators use per-pixel profile RMS normalization
    by default, matching the experimental comparisons. It is a numerical scale
    change, not spatial denoising. Set normalize=False for already normalized
    input. Preprocessing and coil combination belong upstream of this function.
    """
    _settings(batch_size, max_t2_ms)
    profiles, mask = _inputs(images, scan, mask, complex_input=True)
    methods = tuple(methods)
    if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose unique methods from {METHODS}")
    if configuration not in ("auto", "native", "nonuniform"):
        raise ValueError("configuration must be auto, native or nonuniform")
    if configuration == "native" and not scan.uniform:
        raise ValueError("Native MIRACLE/ORACLE need an ordered uniform RF grid")
    if celf_crossing not in ("algebraic", "pairs"):
        raise ValueError("celf_crossing must be algebraic or pairs")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if "svnn" in methods:
        if (
            not isinstance(b1, torch.Tensor)
            or b1.shape != mask.shape
            or b1.is_complex()
            or b1.device.type != "cpu"
        ):
            raise ValueError("SVNN requires a real CPU B1 Tensor [height, width]")
        if checkpoint_path is None:
            raise ValueError("SVNN requires a declared schedule-specific checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        b1_values = b1[mask].double()
    angles = images.angle() if "phase" in methods else None
    if normalize and any(method != "phase" for method in methods):
        scale = (
            profiles.abs()
            .square()
            .mean(-1)
            .sqrt()
            .clamp_min(torch.finfo(torch.float64).tiny)
        )
        profiles = profiles / scale[:, None]
    indices = mask.flatten().nonzero(as_tuple=True)[0]
    acq = scan.protocol()
    nonuniform = configuration == "nonuniform" or (
        configuration == "auto" and not scan.uniform
    )
    outputs = {}
    for method in methods:
        if method == "phase":
            outputs[method] = fit_phase(
                angles,
                scan,
                mask=mask,
                batch_size=batch_size,
                weight_limit=phase_weight_limit,
                max_t2_ms=max_t2_ms,
            )
            continue
        result = _empty(
            mask,
            method,
            available=not (method == "planet" and acq.cycles < 6),
            variant=("nonuniform" if nonuniform else "native")
            if method in ("miracle", "oracle")
            else celf_crossing
            if method == "celf"
            else method,
        )
        outputs[method] = result
        if not result.metadata["available"]:
            result.failure[mask] = int(Failure.GEOMETRY)
            result.metadata["reason"] = "PLANET requires at least six samples"
            continue
        for start in range(0, len(profiles), batch_size):
            y, locations, good = _finite_profiles(
                profiles[start : start + batch_size],
                indices[start : start + batch_size],
                result,
            )
            if not len(y):
                continue
            if method == "miracle":
                estimate = (
                    miracle_nonuniform(y, acq, bandwidth="full")
                    if nonuniform
                    else miracle(y, acq)
                )
            elif method == "oracle":
                estimate = oracle_nonuniform(y, acq) if nonuniform else oracle(y, acq)
            elif method == "varpro":
                estimate = varpro(y, acq, max_iter=max_iter)
            elif method == "lore_gn":
                estimate = lore_gn(y, acq, max_iter=max_iter)
            elif method == "planet":
                estimate = planet_phase_selected(y, acq)
            elif method == "celf":
                estimate = celf(y, acq, expanded=True, crossing=celf_crossing)
            else:
                estimate = svnn(
                    y, b1_values[start : start + batch_size][good], acq, checkpoint
                )
            _store(result, locations, estimate, max_t2_ms)
    return outputs


@torch.no_grad()
def fit_reference(
    images, scan, *, mask=None, batch_size=1024, max_iter=250, max_t2_ms=2000
):
    """Five-start physical NLLS reference using the same map/failure convention."""
    _settings(batch_size, max_t2_ms)
    profiles, mask = _inputs(images, scan, mask, complex_input=True)
    scale = (
        profiles.abs()
        .square()
        .mean(-1)
        .sqrt()
        .clamp_min(torch.finfo(torch.float64).tiny)
    )
    profiles = profiles / scale[:, None]
    result = _empty(mask, "nlls", available=True)
    indices = mask.flatten().nonzero(as_tuple=True)[0]
    for start in range(0, len(profiles), batch_size):
        y, locations, _ = _finite_profiles(
            profiles[start : start + batch_size],
            indices[start : start + batch_size],
            result,
        )
        if not len(y):
            continue
        estimate = nlls(
            y,
            scan.protocol(),
            max_iter=max_iter,
            multistart=True,
        )
        _store(result, locations, estimate, max_t2_ms)
    return result
