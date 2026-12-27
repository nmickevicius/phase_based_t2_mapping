"""Shared nonlinear least squares for complex bSSFP profiles.

LM solves a damped linear approximation, then accepts only cost-reducing
steps. The five-parameter NLLS reference and three-parameter variable-projection
fit share this solver. Physical bounds are expressed by logistic coordinates,
so the Jacobian includes the corresponding chain rule. Each row is a pixel.
"""

import torch

from ._initialization import (
    joint_initialization,
    physical_initialization,
    physical_validity,
)
from ._numerics import (
    Failure,
    failures,
    finish,
    ls,
)
from .config import Acquisition
from .signal import signal, stack_jac, stack_real


def lm(y, initial, evaluate, max_iter=100, tol=1e-9):
    """Independent LM fits, compacting converged samples out of every solve.

    evaluate(parameters, observations) must operate independently per sample.
    Compaction preserves the stopping criteria, damping, starts, and fit objective.
    """
    batch_shape = initial.shape[:-1]
    p = initial.reshape(-1, initial.shape[-1]).clone()
    y = y.reshape(-1, y.shape[-1])
    s, j = evaluate(p, y)
    residual = y - s
    cost = residual.square().sum(-1)
    damping = torch.full_like(cost, 1e-3)
    converged = torch.zeros_like(cost, dtype=torch.bool)
    iterations = torch.zeros_like(cost, dtype=torch.int32)
    evaluations = torch.ones_like(iterations)
    norm_y = y.norm(dim=-1).clamp_min(1e-15)
    energy_y = y.square().sum(-1) + 1e-30
    eye = torch.eye(p.shape[-1], dtype=p.dtype, device=p.device)
    for _ in range(max_iter):
        indices = torch.nonzero(~converged, as_tuple=True)[0]
        if not indices.numel():
            break
        ja, ra = j[indices], residual[indices]
        scale = torch.linalg.vector_norm(ja, dim=-2).clamp_min(1e-15)
        js = ja / scale[..., None, :]
        grad = (js.mT @ ra[..., None]).squeeze(-1)
        done = grad.abs().amax(-1) <= tol * norm_y[indices]
        converged[indices[done]] = True
        indices = indices[~done]
        if not indices.numel():
            break
        js, scale, ra = js[~done], scale[~done], ra[~done]
        aug = torch.cat((js, damping[indices].sqrt()[..., None, None] * eye), -2)
        rhs = torch.cat((ra, torch.zeros_like(p[indices])), -1)
        # Positive damping makes the augmented matrix full column rank.
        # LAPACK gels uses QR, avoiding an unnecessary SVD on every LM step.
        if torch.isfinite(aug).all() and torch.isfinite(rhs).all():
            step = (
                torch.linalg.lstsq(aug, rhs[..., None], driver="gels").solution.squeeze(
                    -1
                )
                / scale
            )
        else:
            step = ls(aug, rhs)[0] / scale
        candidate = p[indices] + step
        ss, jj = evaluate(candidate, y[indices])
        rr = y[indices] - ss
        cc = rr.square().sum(-1)
        accept = torch.isfinite(cc) & (cc < cost[indices])
        small = step.norm(dim=-1) <= tol * (p[indices].norm(dim=-1) + tol)
        negligible = (cost[indices] - cc).abs() <= tol * tol * energy_y[indices]
        converged[indices] |= accept & (small | negligible)
        accepted = indices[accept]
        p[accepted] = candidate[accept]
        residual[accepted] = rr[accept]
        j[accepted] = jj[accept]
        cost[accepted] = cc[accept]
        damping[indices] = torch.where(
            accept, damping[indices] / 3, damping[indices] * 10
        ).clamp(1e-14, 1e16)
        iterations[indices] += 1
        evaluations[indices] += 1
    return (
        p.reshape(*batch_shape, p.shape[-1]),
        cost.reshape(batch_shape),
        converged.reshape(batch_shape),
        iterations.reshape(batch_shape),
        evaluations.reshape(batch_shape),
    )


def logit(x):
    # Only initialization is brought into the optimizer's open feasible set.
    return torch.logit(x.clamp(1e-6, 1 - 1e-6))


def from_unconstrained(u):
    e = torch.sigmoid(u[..., 4])
    fraction = torch.sigmoid(u[..., 2])
    bound = 2 * e / (1 + e * e)
    q = fraction * bound
    p = torch.stack((u[..., 0], u[..., 1], q, u[..., 3], e), -1)
    return p, e, fraction, bound


def nlls(y, acq=Acquisition(), init=None, max_iter=100, multistart=True):
    init = init or joint_initialization(y, acq)
    p0 = physical_initialization(init)
    pr, pi, q, theta, e = p0.unbind(-1)
    e = torch.nan_to_num(e, nan=0.9).clamp(0.01, 0.999)
    qfraction = torch.nan_to_num(q / (2 * e / (1 + e * e)), nan=0.5)
    starts = [torch.stack((pr, pi, logit(qfraction), theta, logit(e)), -1)]
    if multistart:
        # Independent acquisition-only initializations, no tissue truth supplied.
        for offset in (0.0, torch.pi / 2, torch.pi, 3 * torch.pi / 2):
            qstart, estart = torch.full_like(pr, 0.6), torch.full_like(pr, 0.9)
            pp = torch.stack(
                (
                    torch.ones_like(pr),
                    torch.zeros_like(pr),
                    qstart,
                    torch.full_like(pr, offset),
                    estart,
                ),
                -1,
            )
            basis = signal(pp, acq)
            P = (basis.conj() * y).sum(-1) / basis.abs().square().sum(-1)
            starts.append(
                torch.stack(
                    (
                        P.real,
                        P.imag,
                        logit(qstart / (2 * estart / (1 + estart * estart))),
                        pp[..., 3],
                        logit(estart),
                    ),
                    -1,
                )
            )

    def evaluate(u, observations):
        p, e, frac, bound = from_unconstrained(u)
        s, j = signal(p, acq, True)
        # Chain rule for q=logistic(u2)*2E/(1+E^2), E=logistic(u4).
        je = (
            j[..., 4]
            + j[..., 2] * (frac * 2 * (1 - e * e) / (1 + e * e).square())[..., None]
        ) * (e * (1 - e))[..., None]
        jq = j[..., 2] * (bound * frac * (1 - frac))[..., None]
        j = torch.stack((j[..., 0], j[..., 1], jq, j[..., 3], je), -1)
        return stack_real(s), stack_jac(j)

    initial = torch.stack(starts, 0)
    yy = stack_real(y).expand(len(starts), *stack_real(y).shape)
    u, cost, converged, it, ev = lm(yy, initial, evaluate, max_iter)
    # Prefer converged feasible solutions; retain failure if all starts failed.
    score = torch.where(converged, cost, torch.inf)
    all_failed = ~converged.any(0)
    score = torch.where(all_failed[None], cost, score)
    idx = score.argmin(0)

    def gather(a):
        return torch.gather(a, 0, idx[None, ..., None].expand(1, *a.shape[1:])).squeeze(
            0
        )

    best = gather(u)
    p = from_unconstrained(best)[0]
    selected_cost = torch.gather(cost, 0, idx[None]).squeeze(0)
    selected_it = torch.gather(it, 0, idx[None]).squeeze(0)
    f = physical_validity(p) | failures(selected_cost, (all_failed, Failure.OPTIMIZER))
    _, rankf, cond = ls(
        stack_jac(signal(p, acq, True)[1]), torch.zeros_like(stack_real(y))
    )
    f |= rankf
    return finish(
        -acq.tr / torch.log(p[..., 4]),
        f,
        p=p,
        iterations=selected_it,
        function_evaluations=ev.sum(0),
        residual_squared=selected_cost,
        condition=cond,
        start_costs=cost,
        converged_starts=converged,
    )


def configuration_basis(u, acq):
    """Bieri Eq. 12 after conjugating our observations. u=(logit(A),theta)."""
    decay = torch.sigmoid(u[..., 0])
    theta = u[..., 1]
    ph = acq.phases(u)
    h = torch.exp(1j * (theta[..., None] - ph))
    A = decay[..., None]
    fm = h.conj() / (1 - A * h.conj())
    fp = 1 / (1 - A * h)
    F = torch.stack((fm, fp), -1)
    da = decay * (1 - decay)
    dA = (
        torch.stack(
            (h.conj().square() / (1 - A * h.conj()).square(), h / (1 - A * h).square()),
            -1,
        )
        * da[..., None, None]
    )
    dt = torch.stack(
        (
            -1j * h.conj() / (1 - A * h.conj()).square(),
            1j * A * h / (1 - A * h).square(),
        ),
        -1,
    )
    return F, torch.stack((dA, dt), -1)


def varpro(y, acq=Acquisition(), max_iter=100, multistart=False):
    yy = y.conj()
    ph = acq.phases(y)
    c0, c1 = yy.mean(-1), (yy * torch.exp(1j * ph)).mean(-1)
    z = c1 / c0
    start = torch.stack((logit(z.abs()), torch.angle(z)), -1)
    starts = [start]
    if multistart:
        for angle in (0.0, torch.pi / 2, torch.pi, 3 * torch.pi / 2):
            starts.append(
                torch.stack(
                    (torch.zeros_like(z.real), torch.full_like(z.real, angle)), -1
                )
            )
    yexpanded = yy.expand(len(starts), *yy.shape)

    def evaluate(u, observations):
        F, dF = configuration_basis(u, acq)
        # Complex SVD, two linear coefficients eliminated for each candidate z.
        pinv = torch.linalg.pinv(F, rtol=1e-12)
        complex_y = torch.complex(
            observations[..., : acq.cycles], observations[..., acq.cycles :]
        )
        coeff = (pinv @ complex_y[..., None]).squeeze(-1)
        s = (F @ coeff[..., None]).squeeze(-1)
        r = complex_y - s
        cols = []
        for k in range(2):
            d = dF[..., k]
            w = (d @ coeff[..., None]).squeeze(-1)
            projected = (F @ pinv @ w[..., None]).squeeze(-1)
            extra = (pinv.mH @ d.mH @ r[..., None]).squeeze(-1)
            cols.append(w - projected + extra)
        return stack_real(s), stack_jac(torch.stack(cols, -1))

    u, cost, converged, it, ev = lm(
        stack_real(yexpanded), torch.stack(starts, 0), evaluate, max_iter
    )
    scores = torch.where(converged, cost, torch.inf)
    failed = ~converged.any(0)
    scores = torch.where(failed[None], cost, scores)
    idx = scores.argmin(0)
    u = torch.gather(u, 0, idx[None, ..., None].expand(1, *u.shape[1:])).squeeze(0)
    F, _ = configuration_basis(u, acq)
    coeff = (torch.linalg.pinv(F, rtol=1e-12) @ yy[..., None]).squeeze(-1)
    # Paper leaves complex noisy B recovery unspecified. Use signed real(B),
    # and retain imag(B) diagnostically. No absolute-value replacement.
    ratio = coeff[..., 0] / coeff[..., 1]
    B = ratio.real
    A = torch.sigmoid(u[..., 0])
    e = (B - A) / (A * B - 1)
    f = failures(
        e, ((e <= 0) | (e >= 1), Failure.RELAXATION), (failed, Failure.OPTIMIZER)
    )
    return finish(
        -acq.tr / torch.log(e),
        f,
        iterations=torch.gather(it, 0, idx[None]).squeeze(0),
        function_evaluations=ev.sum(0),
        ratio=ratio,
        decay=A,
        theta=u[..., 1],
        residual_squared=cost.amin(0),
    )
