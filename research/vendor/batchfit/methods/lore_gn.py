"""LORE-GN, Bjork et al. MRM 72:880-892 (2014), doi:10.1002/mrm.24986.

Ordinary six-real-parameter linear LS (Eqs. 12-15), followed by unconstrained
Gauss-Newton with Armijo backtracking (Eqs. 16-19). Uses this repository's
conjugate signal convention. The complex S0 amplitude retains the paper's
theta-dependent echo phase in the GN parameterization.
"""

import torch

from .._initialization import linearized_parameters, physical_validity
from .._numerics import Failure, failures, finish, ls
from ..config import Acquisition
from ..signal import signal, stack_jac, stack_real


def lore_initialization(y, acq):
    x, fail, condition = linearized_parameters(y, acq)
    P, Q = torch.complex(x[..., 0], x[..., 1]), torch.complex(x[..., 2], x[..., 3])
    ratio = Q / P
    theta = torch.angle(ratio)
    q = torch.linalg.vector_norm(x[..., 4:6], dim=-1)
    S0 = P * torch.exp(1j * theta * acq.te / acq.tr)
    u = torch.stack((S0.real, S0.imag, q, theta, ratio.abs()), -1)
    return u, fail, condition


def evaluate(u, acq):
    """Paper parameterization in the repository's conjugate phase convention."""
    rot = torch.exp(-1j * u[..., 3] * acq.te / acq.tr)
    P = torch.complex(u[..., 0], u[..., 1]) * rot
    p = torch.stack((P.real, P.imag, u[..., 2], u[..., 3], u[..., 4]), -1)
    s, j = signal(p, acq, True)
    j = torch.stack(
        (
            j[..., 0] * rot[..., None],
            j[..., 1] * rot[..., None],
            j[..., 2],
            j[..., 3] - 1j * acq.te / acq.tr * s,
            j[..., 4],
        ),
        -1,
    )
    return s, j, p


def lore_gn(y, acq=Acquisition(), max_iter=200):
    shape = y.shape[:-1]
    yy = y.reshape(-1, y.shape[-1])
    u, initial_failure, condition = lore_initialization(yy, acq)
    u = torch.nan_to_num(u)
    initial = u.clone()
    observed = stack_real(yy)
    s, j, _ = evaluate(u, acq)
    residual = observed - stack_real(s)
    cost = residual.square().sum(-1)
    initial_cost = cost.clone()
    converged = torch.zeros_like(cost, dtype=torch.bool)
    precision_limited = torch.zeros_like(converged)
    stopped = initial_failure != 0
    iterations = torch.zeros_like(cost, dtype=torch.int32)
    for _ in range(max_iter):
        ix = torch.nonzero(~stopped, as_tuple=True)[0]
        if not ix.numel():
            break
        jac = stack_jac(j[ix])
        rr = residual[ix]
        grad = (jac.mT @ rr[..., None]).squeeze(-1)
        done = grad.norm(dim=-1) < 1e-8
        converged[ix[done]] = True
        stopped[ix[done]] = True
        ix, jac, rr, grad = ix[~done], jac[~done], rr[~done], grad[~done]
        if not ix.numel():
            continue
        step, rank_fail, _ = ls(jac, rr)
        slope = (grad * step).sum(-1).clamp_min(0)
        predicted = (jac @ step[..., None]).squeeze(-1).square().sum(-1)
        eps = torch.finfo(u.dtype).eps
        floor = 32 * eps * (cost[ix] + eps * observed[ix].square().sum(-1))
        at_precision = (rank_fail == 0) & (predicted <= floor)
        converged[ix[at_precision]] = True
        precision_limited[ix[at_precision]] = True
        stopped[ix[at_precision]] = True
        pending = (rank_fail == 0) & ~at_precision
        accepted = torch.zeros_like(pending)
        scale = torch.ones_like(slope)
        for _ in range(40):
            ii = torch.nonzero(pending, as_tuple=True)[0]
            if not ii.numel():
                break
            candidate = u[ix[ii]] + scale[ii, None] * step[ii]
            ss, jj, _ = evaluate(candidate, acq)
            residual_new = observed[ix[ii]] - stack_real(ss)
            cost_new = residual_new.square().sum(-1)
            ok = torch.isfinite(cost_new) & (
                cost_new <= cost[ix[ii]] - 0.5 * scale[ii] * slope[ii]
            )
            chosen, dest = ii[ok], ix[ii[ok]]
            u[dest], j[dest] = candidate[ok], jj[ok]
            residual[dest], cost[dest] = residual_new[ok], cost_new[ok]
            accepted[chosen], pending[chosen] = True, False
            scale[ii[~ok]] *= 0.5
        stopped[ix[~accepted]] = True
        iterations[ix] += 1
    _, j, p = evaluate(u, acq)
    gradient_norm = (stack_jac(j).mT @ residual[..., None]).squeeze(-1).norm(dim=-1)
    # Equivalent negative-a, negative-b optimum, paper Eq. 20.
    mirror = (p[:, 2] < 0) & (p[:, 4] < 0)
    p[mirror, 2] *= -1
    p[mirror, 4] *= -1
    p[mirror, 3] += torch.pi
    _, rank_fail, final_condition = ls(stack_jac(j), torch.zeros_like(observed))
    fail = initial_failure | rank_fail | physical_validity(p)
    fail |= failures(cost, (~converged, Failure.OPTIMIZER))

    def restore(x):
        return x.reshape(shape + x.shape[1:])

    return finish(
        restore(-acq.tr / torch.log(p[:, 4])),
        restore(fail),
        p=restore(p),
        initial=restore(initial),
        iterations=restore(iterations),
        residual_squared=restore(cost),
        initial_residual_squared=restore(initial_cost),
        condition=restore(final_condition),
        initial_condition=restore(condition),
        gradient_norm=restore(gradient_norm),
        precision_limited=restore(precision_limited),
    )
