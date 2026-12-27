"""MIRACLE: uniform-grid Fourier modes and alternating golden-section searches.

Nguyen and Bieri, MRM 78:518-526 (2017), doi:10.1002/mrm.26384.
Search procedure follows the public FastRelax-DL implementation, with stable
algebraic configuration ratios and explicit convergence/boundary diagnostics.
All times are seconds. No Fourier alias correction is applied.
"""

import math

import torch

from .._numerics import Failure, failures, finish
from ..config import Acquisition

MIRACLE_REVISION = "configuration_gss_mode_init_v2"


def configuration_initialization(f0, f1, fm1, flip, tr):
    """Invert the same continuous-mode ratios to seed the alternating search.

    No reference T1/T2, alias correction, ellipse fitting, or noise correction
    enters this initialization. Invalid/out-of-search-domain seeds fall back to 1 s.
    """
    r, b = f1 / f0, fm1 / f0
    e = (r + b) / (1 + r * b)
    q = 2 * r / (1 + r.square())
    c = torch.cos(flip)
    e1 = (e * (1 + c - e * q * c) - q) / (e * (1 + c - e * q) - q * c)
    t1 = -tr / torch.log(e1)
    valid = (r > 0) & (r < 1) & (e > 0) & (e < 1) & (e1 > 0) & (e1 < 1)
    valid &= torch.isfinite(t1) & (t1 > 2e-6) & (t1 < 5 - 2e-6)
    return torch.where(valid, t1, torch.ones_like(t1)), valid


def configuration_ratios(t1, t2, flip, tr):
    """Return F1/F0 and |F-1|/(|F0|-|F1|), at a common echo time."""
    e1, e2 = torch.exp(-tr / t1), torch.exp(-tr / t2)
    c = torch.cos(flip)
    p = 1 - e1 * c - e2.square() * (e1 - c)
    q = e2 * (1 - e1) * (1 + c)
    # (p-q)(p+q) avoids subtraction of squared near-equal quantities.
    root = ((p - q) * (p + q)).clamp_min(0).sqrt()
    r = q / (p + root)
    ratio = (e2 - r) / ((1 - e2 * r) * (1 - r))
    return r, ratio


def golden(objective, like, upper=5.0, tolerance=1e-6):
    """Batched bounded scalar minimization, same interval and precision as source."""
    a, b = torch.zeros_like(like), torch.full_like(like, upper)
    c = (math.sqrt(5) - 1) / 2
    x1, x2 = c * a + (1 - c) * b, (1 - c) * a + c * b
    f1, f2 = objective(x1), objective(x2)
    for _ in range(math.ceil(math.log(tolerance / upper) / math.log(c))):
        left = f1 < f2
        a, b = torch.where(left, a, x1), torch.where(left, x2, b)
        nx1, nx2 = c * a + (1 - c) * b, (1 - c) * a + c * b
        xx = torch.where(left, nx1, nx2)
        fx = objective(xx)
        x1, x2 = torch.where(left, nx1, x2), torch.where(left, x1, nx2)
        f1, f2 = torch.where(left, fx, f2), torch.where(left, f1, fx)
    return torch.where(f1 < f2, x1, x2)


def miracle(
    y,
    acq=Acquisition(),
    max_iter=1000,
    b1=None,
    initialization="configurations",
    search_tolerance=1e-9,
    modes=None,
):
    """Original uniform-grid solver, or explicit externally extracted [-1,0,1] modes.

    Supplying modes is reserved for labeled extraction-method adaptations;
    it does not make their mode estimates exact continuous configurations.
    """
    if modes is None:
        ph = acq.phases(y)
        expected = torch.arange(acq.cycles, dtype=ph.dtype, device=ph.device) * (
            2 * torch.pi / acq.cycles
        )
        if not torch.allclose(
            torch.exp(1j * (ph - ph[0])),
            torch.exp(1j * expected),
            atol=1e-10,
            rtol=1e-10,
        ):
            raise ValueError("MIRACLE requires an ordered, uniform RF phase grid")
        yy = y.conj()
        f0 = yy.mean(-1).abs()
        f1 = (yy * torch.exp(1j * ph)).mean(-1).abs()
        fm1 = (yy * torch.exp(-1j * ph)).mean(-1).abs()
    else:
        if modes.shape != (*y.shape[:-1], 3) or not modes.is_complex():
            raise ValueError("Supply complex [-1,0,1] configuration modes matching y")
        fm1, f0, f1 = modes.abs().unbind(-1)
    target1, target2 = f1 / f0, fm1 / (f0 - f1)
    flip = torch.ones_like(f0) * acq.flip
    if b1 is not None:
        flip = flip * b1
    if initialization == "configurations":
        t1, seed_valid = configuration_initialization(f0, f1, fm1, flip, acq.tr)
    elif initialization == "fixed":
        t1, seed_valid = torch.ones_like(f0), torch.zeros_like(f0, dtype=torch.bool)
    else:
        raise ValueError("Unknown MIRACLE initialization: " + initialization)
    initial_t1 = t1.clone()
    t2 = torch.zeros_like(f0)
    iterations = torch.zeros_like(f0, dtype=torch.int32)
    converged = torch.zeros_like(f0, dtype=torch.bool)
    for _ in range(max_iter):
        active = ~converged
        if not active.any():
            break
        a1, af, r1, r2 = t1[active], flip[active], target1[active], target2[active]
        t2_new = golden(
            lambda t, a1=a1, af=af, r2=r2: (
                configuration_ratios(a1, t, af, acq.tr)[1] - r2
            ).abs(),
            a1,
            tolerance=search_tolerance,
        )
        t1_new = golden(
            lambda t, t2_new=t2_new, af=af, r1=r1: (
                configuration_ratios(t, t2_new, af, acq.tr)[0] - r1
            ).abs(),
            a1,
            tolerance=search_tolerance,
        )
        done = ((t1_new - a1).abs() <= 1e-6) & ((t2_new - t2[active]).abs() <= 1e-6)
        t1[active], t2[active] = t1_new, t2_new
        iterations[active] += 1
        converged[active] = done
    boundary = (t1 <= 2e-6) | (t1 >= 5 - 2e-6) | (t2 <= 2e-6) | (t2 >= 5 - 2e-6)
    r1, r2 = configuration_ratios(t1, t2, flip, acq.tr)
    fail = failures(
        t2,
        (
            ~torch.isfinite(y).all(-1) | ~torch.isfinite(target1 + target2),
            Failure.NONFINITE,
        ),
        ((f0 <= f1) | (f1 <= 0) | (fm1 <= 0), Failure.RELAXATION),
        (~converged, Failure.OPTIMIZER),
        (boundary, Failure.SEARCH_BOUNDARY),
    )
    return finish(
        t2,
        fail,
        t1=t1,
        raw_t2=t2,
        iterations=iterations,
        boundary=boundary,
        mode_magnitudes=torch.stack((fm1, f0, f1), -1),
        ratio_residuals=torch.stack((r1 - target1, r2 - target2), -1),
        initial_t1=initial_t1,
        configuration_seed_valid=seed_valid,
    )
