"""Uniform-grid ORACLE: configuration ratios and fixed-point alias correction.

The nonuniform extension lives in configurations.py, where the sampling
operator is explicit. Both versions recover E2, then use T2=-TR/log(E2).
"""

import torch

from .._numerics import Failure, failures, finish
from ..config import Acquisition


def oracle(y, acq=Acquisition(), max_iter=1000, percent=1e-6):
    """Author fixed point alias correction, capped and with explicit failure status.

    Conjugate signal to the authors' numerator convention. Use raw complex DFT
    modes in the fixed point equations to preserve arbitrary common receive phase.
    """
    ph = acq.phases(y)
    yy = y.conj()
    c0 = yy.mean(-1)
    c1 = (yy * torch.exp(1j * ph)).mean(-1)
    cm = (yy * torch.exp(-1j * ph)).mean(-1)
    rho, chi = c1 / c0, cm / c0
    z = rho.clone()
    best = torch.full_like(c0.real, torch.inf)
    za, aa, bb = z.clone(), c0.clone(), cm.clone()
    active = torch.ones_like(best, dtype=torch.bool)
    count = torch.zeros_like(best, dtype=torch.int32)
    n = acq.cycles
    for _ in range(max_iter):
        zz = rho - (chi - z ** (n - 1)) / (1 - z.abs() ** (2 * n - 2)) * (
            1 - z.abs().square()
        ) * z.conj() ** (n - 2)
        a = (c0 - cm * zz.conj() ** (n - 1)) / (1 - zz.abs() ** (2 * n - 2))
        b = (cm - c0 * zz ** (n - 1)) / (1 - zz.abs() ** (2 * n - 2))
        xi = 100 * torch.sqrt(
            (
                (a + b * zz.conj() ** (n - 1) - c0).abs().square()
                + (a * zz + b * zz.conj() ** (n - 2) - c1).abs().square()
                + (a * zz ** (n - 1) + b - cm).abs().square()
            )
            / (c0.abs().square() + c1.abs().square() + cm.abs().square())
        )
        improve = active & (xi < best)
        za, aa, bb, best = (
            torch.where(improve, v, old)
            for v, old in ((zz, za), (a, aa), (b, bb), (xi, best))
        )
        count += active.to(torch.int32)
        z = torch.where(active, zz, z)
        active = active & (xi >= percent) & torch.isfinite(xi)
        if not active.any():
            break
    aa = aa * (1 - za**n)
    bb = bb * (1 - za.conj() ** n)
    r = za.abs()
    # Corrected continuous modes c0=A, cm1=B, c1=A*z.
    ratio = bb.abs() / aa.abs()
    e = (r + ratio) / (1 + r * ratio)
    f = failures(
        e,
        ((e <= 0) | (e >= 1), Failure.RELAXATION),
        ((best >= percent) | (~torch.isfinite(best)), Failure.OPTIMIZER),
        (r >= 1, Failure.DENOMINATOR),
    )
    return finish(
        -acq.tr / torch.log(e),
        f,
        iterations=count,
        alias_error_percent=best,
        e2=e,
        z=za,
    )
