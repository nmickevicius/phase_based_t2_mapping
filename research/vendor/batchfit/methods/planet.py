"""PLANET ellipse fitting and analytic T1/T2 recovery, with explicit failures.

The ellipse-specific algebraic fit uses the stable reduced 3x3 generalized
eigenproblem (Halir-Flusser). Geometry and parameter readout follow PLANET,
MRM 79:711-722, doi:10.1002/mrm.26717. This is an adapted implementation,
not a claim of parity with the original authors' pipeline.
"""

import math

import torch

from .._numerics import Failure, failures, finish


def t1_from_e_q(e, q, flip, tr):
    ca = math.cos(flip)
    e1 = (e * (1 + ca - e * q * ca) - q) / (e * (1 + ca - e * q) - q * ca)
    t1 = -tr / torch.log(e1)
    failure = failures(
        e1,
        ((e1 <= 0) | (e1 >= 1), Failure.RELAXATION),
        (~torch.isfinite(t1), Failure.NONFINITE),
    )
    return torch.where(failure == 0, t1, torch.nan), failure, e1


def ellipse_geometry(y):
    """Direct ellipse-specific least squares, with translation/isotropic scaling."""
    if y.shape[-1] < 6:
        raise ValueError("PLANET requires at least six distinct samples")
    mean = y.mean(-1)
    scale = (y - mean[..., None]).abs().square().mean(-1).sqrt()
    finite = torch.isfinite(y).all(-1) & (scale > 0)
    z = (y - mean[..., None]) / scale[..., None]
    # Keep invalid samples out of LAPACK, retaining their failure bitmask.
    z = torch.where(finite[..., None], z, torch.zeros_like(z))
    x, v = z.real, z.imag
    d1 = torch.stack((x * x, x * v, v * v), -1)
    d2 = torch.stack((x, v, torch.ones_like(x)), -1)
    trans = -torch.linalg.pinv(d2, rtol=1e-12) @ d1
    residual = d1 + d2 @ trans
    reduced = residual.mT @ residual
    cinv = torch.tensor(
        [[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]],
        dtype=x.dtype,
        device=x.device,
    )
    eigenvalue, eigenvector = torch.linalg.eig(cinv @ reduced)
    vectors = eigenvector.real
    discriminant = (
        4 * vectors[..., 0, :] * vectors[..., 2, :] - vectors[..., 1, :].square()
    )
    real = eigenvector.imag.abs().amax(-2) < 1e-8
    eligible = real & (discriminant > 1e-12)
    cost = torch.einsum("...ij,...jk->...ik", residual, vectors).square().sum(
        -2
    ) / discriminant.clamp_min(1e-30)
    index = torch.where(eligible, cost, torch.inf).argmin(-1)
    quadratic = torch.gather(
        vectors, -1, index[..., None, None].expand(*index.shape, 3, 1)
    ).squeeze(-1)
    linear = (trans @ quadratic[..., None]).squeeze(-1)
    # Positive quadratic form convention.
    sign = torch.where(quadratic[..., 0] + quadratic[..., 2] < 0, -1.0, 1.0)
    quadratic, linear = quadratic * sign[..., None], linear * sign[..., None]
    qa, qb, qc = quadratic.unbind(-1)
    matrix = torch.stack((qa, qb / 2, qb / 2, qc), -1).reshape(*qa.shape, 2, 2)
    center = -0.5 * (
        torch.linalg.pinv(matrix, rtol=1e-12) @ linear[..., :2, None]
    ).squeeze(-1)
    fcenter = linear[..., 2] + 0.5 * (linear[..., :2] * center).sum(-1)
    lam, axes = torch.linalg.eigh(matrix)
    radii_squared = -fcenter[..., None] / lam
    minor_axis = axes[..., :, 1]
    # Restore the original origin: isotropic normalization preserves axis angles.
    center = center * scale[..., None] + torch.stack((mean.real, mean.imag), -1)
    projection = (center * minor_axis).sum(-1)
    minor_axis = minor_axis * torch.where(projection < 0, -1.0, 1.0)[..., None]
    radial_center = projection.abs()
    orthogonal_center = (
        -center[..., 0] * minor_axis[..., 1] + center[..., 1] * minor_axis[..., 0]
    )
    minor = torch.sqrt(radii_squared[..., 1]) * scale
    major = torch.sqrt(radii_squared[..., 0]) * scale
    singular = torch.linalg.svdvals(d2)
    failure = failures(
        scale,
        (~finite, Failure.NONFINITE),
        (~eligible.any(-1), Failure.GEOMETRY),
        ((lam <= 0).any(-1) | (radii_squared <= 0).any(-1), Failure.GEOMETRY),
        (singular[..., -1] <= singular[..., 0] * 1e-12, Failure.RANK),
        (
            (radial_center <= minor) | (~torch.isfinite(minor + major + radial_center)),
            Failure.GEOMETRY,
        ),
    )
    return (
        minor,
        major,
        radial_center,
        failure,
        {
            "minor": minor,
            "major": major,
            "radial_center": radial_center,
            "orthogonal_center": orthogonal_center,
            "rotation": torch.atan2(minor_axis[..., 1], minor_axis[..., 0]),
            "eigenvalue": eigenvalue.real,
        },
    )


def planet(y, acq, t1_guess=1.0):
    """PLANET with nominal-FA branch selection from a fixed T1 guess.

    The guess selects the above/below-Ernst branch, not a fitted-value prior.
    It is never obtained from the NLLS reference. T2 and T1 validity are saved
    separately because T1 additionally depends on the supplied flip angle.
    """
    minor, major, center, failure, diagnostics = ellipse_geometry(y)
    sign = -1.0 if acq.flip > math.acos(math.exp(-acq.tr / t1_guess)) else 1.0
    q = (
        sign * center * minor
        + major * torch.sqrt(center.square() - minor.square() + major.square())
    ) / (center.square() + major.square())
    e = major / (q * major + center * torch.sqrt(1 - q.square()))
    failure |= failures(
        e,
        ((e <= 0) | (e >= 1), Failure.RELAXATION),
        ((q <= 0) | (q >= 2 * e / (1 + e.square())), Failure.DENOMINATOR),
    )
    t2 = -acq.tr / torch.log(e)
    failure |= failures(t2, (~torch.isfinite(t2), Failure.NONFINITE))
    t1, t1_failure, e1 = t1_from_e_q(e, q, acq.flip, acq.tr)
    t1_failure |= failure
    diagnostics.update(
        t1=torch.where(t1_failure == 0, t1, torch.nan),
        t1_failure=t1_failure,
        e1=e1,
        e2=e,
        q=q,
        t1_guess_seconds=t1_guess,
        branch_sign=sign,
    )
    return finish(t2, failure, **diagnostics)


def planet_phase_selected(y, acq):
    """Evaluate both ellipse branches, selecting by measured complex profiles.

    Analytic inversion of ellipse coordinates gives theta for each branch; a
    complex scalar amplitude is eliminated by linear LS. No NLLS reference,
    known vial value or nonlinear optimizer is used for branch selection.
    """
    candidates = [planet(y, acq, t1_guess=1e6), planet(y, acq, t1_guess=1e-6)]
    scores = []
    for candidate in candidates:
        d = candidate.diagnostics
        rotated = y * torch.exp(-1j * d["rotation"])[..., None]
        u = (
            d["branch_sign"]
            * (rotated.real - d["radial_center"][..., None])
            / d["minor"][..., None]
        )
        v = (rotated.imag - d["orthogonal_center"][..., None]) / d["major"][..., None]
        q, e = d["q"], d["e2"]
        cosine = (q[..., None] + u) / (1 + q[..., None] * u)
        sine = -v * (1 - q[..., None] * cosine) / torch.sqrt(1 - q * q)[..., None]
        theta = torch.angle(
            (torch.complex(cosine, sine) * torch.exp(1j * acq.phases(y))).sum(-1)
        )
        phase = theta[..., None] - acq.phases(y)
        basis = (1 - e[..., None] * torch.exp(1j * phase)) / (
            1 - q[..., None] * torch.cos(phase)
        )
        amplitude = (basis.conj() * y).sum(-1) / basis.abs().square().sum(-1)
        score = (y - amplitude[..., None] * basis).abs().square().sum(
            -1
        ) / y.abs().square().sum(-1)
        good = candidate.valid & torch.isfinite(score)
        scores.append(torch.where(good, score, torch.inf))
    choose_below = scores[1] < scores[0]
    first, second = candidates
    diagnostics = {}
    for key, value in first.diagnostics.items():
        if isinstance(value, torch.Tensor):
            selector = choose_below.reshape(
                *choose_below.shape, *((1,) * (value.ndim - choose_below.ndim))
            )
            diagnostics[key] = torch.where(selector, second.diagnostics[key], value)
    diagnostics.update(branch_below=choose_below, branch_scores=torch.stack(scores, -1))
    return finish(
        torch.where(choose_below, second.t2, first.t2),
        torch.where(choose_below, second.failure, first.failure),
        **diagnostics,
    )
