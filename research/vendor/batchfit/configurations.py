"""Nonuniform configuration extraction and sampling-aware ORACLE.

The exact small inverse Fourier matrix replaces an FFT at N <= 20. Its
continuous-mode interpretation is bandlimited for MIRACLE. ORACLE uses the
exact geometric-tail sampling kernel, without a Fourier-series truncation.
"""

import torch

from ._numerics import Failure, failures, finish


def mode_transform(phases, rtol=1e-12, bandwidth="low"):
    """Inverse nonuniform Fourier LS; either three modes or a full N-mode basis."""
    n = len(phases)
    if bandwidth == "low":
        orders = torch.tensor([-1, 0, 1], dtype=phases.dtype, device=phases.device)
    elif bandwidth == "full":
        orders = torch.arange(
            -(n // 2), n - n // 2, dtype=phases.dtype, device=phases.device
        )
    else:
        raise ValueError("Unknown bandwidth")
    synthesis = torch.exp(-1j * phases[:, None] * orders[None, :])
    singular = torch.linalg.svdvals(synthesis)
    if singular[-1] <= singular[0] * rtol:
        raise ValueError("RF phase schedule has a rank-deficient Fourier matrix")
    inverse = torch.linalg.pinv(synthesis, rtol=rtol)
    selected = torch.stack(
        [inverse[torch.where(orders == k)[0][0]] for k in (-1, 0, 1)]
    )
    covariance = selected @ selected.mH
    return selected, {
        "fourier_condition": singular[0] / singular[-1],
        "mode_noise_covariance_unit_input": covariance,
        "mode_noise_variance_relative_to_uniform": n * covariance.diagonal().real,
        "orders": orders,
    }


def configuration_modes(y, acq, bandwidth="low"):
    transform, diagnostics = mode_transform(acq.phases(y), bandwidth=bandwidth)
    return y.conj() @ transform.mT, transform, diagnostics


def geometric_kernel(z, phases, transform):
    """Exact sampled Fourier images of both infinite geometric mode families.

    f(phi) = A/(1-z exp(-i phi)) + B exp(i phi)/(1-z* exp(i phi)).
    Modes: c_k=A z^k for k>=0, c_-j=B (z*)^(j-1) for j>=1.
    """
    e = torch.exp(1j * phases)
    positive = 1 / (1 - z[..., None] * e.conj())
    negative = e / (1 - z.conj()[..., None] * e)
    return positive @ transform.mT, negative @ transform.mT


def mode_amplitudes(z, modes, phases, transform):
    positive, negative = geometric_kernel(z, phases, transform)
    cm, c0, _ = modes.unbind(-1)
    determinant = (
        positive[..., 1] * negative[..., 0] - negative[..., 1] * positive[..., 0]
    )
    a = (c0 * negative[..., 0] - cm * negative[..., 1]) / determinant
    b = (cm * positive[..., 1] - c0 * positive[..., 0]) / determinant
    return a, b, positive, negative


def oracle_nonuniform(y, acq, max_iter=1000, percent=1e-6, relaxation=0.5):
    """Sampling-aware ORACLE fixed point; prototype, not author-code parity.

    On a zero-origin uniform grid and relaxation=1 this reduces algebraically
    to the existing ORACLE fixed point. No NLLS reference or spatial data enter.
    """
    if not 0 < relaxation <= 1:
        raise ValueError("relaxation must be in (0,1]")
    modes, transform, diagnostics = configuration_modes(y, acq)
    phases = acq.phases(y)
    _cm, c0, c1 = modes.unbind(-1)
    rho = c1 / c0
    z = rho.clone()
    best = torch.full_like(c0.real, torch.inf)
    best_z, best_a, best_b = z.clone(), c0.clone(), modes[..., 0].clone()
    active = torch.ones_like(best, dtype=torch.bool)
    count = torch.zeros_like(best, dtype=torch.int32)
    for _ in range(max_iter):
        a, b, hp, hm = mode_amplitudes(z, modes, phases, transform)
        fixed = (
            rho
            - (a / c0) * (hp[..., 2] - z * hp[..., 1])
            - (b / c0) * (hm[..., 2] - z * hm[..., 1])
        )
        candidate = (1 - relaxation) * z + relaxation * fixed
        aa, bb, cp, cm = mode_amplitudes(candidate, modes, phases, transform)
        predicted = aa[..., None] * cp + bb[..., None] * cm
        error = (
            100
            * (
                (predicted - modes).abs().square().sum(-1)
                / modes.abs().square().sum(-1)
            ).sqrt()
        )
        improve = active & (error < best)
        best_z, best_a, best_b, best = [
            torch.where(improve, new, old)
            for new, old in (
                (candidate, best_z),
                (aa, best_a),
                (bb, best_b),
                (error, best),
            )
        ]
        count += active.to(torch.int32)
        z = torch.where(active, candidate, z)
        active &= (error >= percent) & torch.isfinite(error)
        if not active.any():
            break
    r = best_z.abs()
    ratio = best_b.abs() / best_a.abs()
    e2 = (r + ratio) / (1 + r * ratio)
    flag = failures(
        e2,
        ((e2 <= 0) | (e2 >= 1), Failure.RELAXATION),
        ((best >= percent) | ~torch.isfinite(best), Failure.OPTIMIZER),
        (r >= 1, Failure.DENOMINATOR),
        (~torch.isfinite(y).all(-1), Failure.NONFINITE),
    )
    phase = torch.exp(1j * phases)
    profile = best_a[..., None] / (1 - best_z[..., None] * phase.conj()) + best_b[
        ..., None
    ] * phase / (1 - best_z.conj()[..., None] * phase)
    profile_residual = (
        (profile - y.conj()).abs().square().sum(-1) / y.abs().square().sum(-1)
    ).sqrt()
    return finish(
        -acq.tr / torch.log(e2),
        flag,
        iterations=count,
        alias_error_percent=best,
        e2=e2,
        z=best_z,
        continuous_modes=torch.stack((best_b, best_a, best_a * best_z), -1),
        measured_modes=modes,
        profile_relative_residual=profile_residual,
        **diagnostics,
    )


def miracle_nonuniform(y, acq, bandwidth="full", **kwargs):
    """MIRACLE with a bandlimited inverse nonuniform Fourier transform.

    The default N-mode interpolant accounts for more nuisance harmonics than
    the low-three-mode control. Neither is an exact continuous-mode correction.
    """
    from .methods.miracle import miracle

    modes, _, diagnostics = configuration_modes(y, acq, bandwidth=bandwidth)
    result = miracle(y, acq, modes=modes, **kwargs)
    result.diagnostics.update(diagnostics)
    result.diagnostics["extraction"] = f"{bandwidth}_inverse_nonuniform_fourier"
    return result
