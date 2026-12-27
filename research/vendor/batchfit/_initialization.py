"""A common linear starting point for nonlinear complex-signal fits."""

from dataclasses import dataclass

import torch

from ._numerics import Failure, failures, ls
from .config import Acquisition
from .signal import stack_jac, stack_real


def linearized_parameters(y, acq):
    """Solve s=P-Q exp(-i phi)+a s cos(phi)+b s sin(phi).

    CELF retains the intercept P. LORE-GN uses all six real coefficients
    to construct its nonlinear starting point. They share this same solve.
    """
    phase = acq.phases(y)
    one = torch.ones_like(y)
    ex = torch.exp(-1j * phase) * one
    design = torch.stack(
        (one, 1j * one, -ex, -1j * ex, y * torch.cos(phase), y * torch.sin(phase)), -1
    )
    return ls(stack_jac(design), stack_real(y))


@dataclass
class JointInitialization:
    x: torch.Tensor
    failure: torch.Tensor
    condition: torch.Tensor
    beta: torch.Tensor
    d: torch.Tensor


def joint_initialization(y, acq=Acquisition()):
    ph = acq.phases(y)
    z = y * torch.exp(0.5j * ph)
    basis = torch.stack((torch.ones_like(ph), -torch.cos(ph), -torch.sin(ph)), -1)
    a = stack_real(z)[..., :, None] * torch.cat((basis, basis), 0)
    half = torch.stack((torch.cos(ph / 2), torch.sin(ph / 2)), -1)
    zero = torch.zeros_like(half)
    k = torch.cat((torch.cat((half, zero), -1), torch.cat((zero, half), -1)), 0)
    qa, ra = torch.linalg.qr(a, mode="reduced")
    kp = k - qa @ (qa.mT @ k)
    _, singular, vh = torch.linalg.svd(kp, full_matrices=False)
    beta = vh[..., -1, :]
    rhs = (qa.mT @ k @ beta[..., None]).squeeze(-1)
    d, f, cond = ls(ra, rhs)
    sign = torch.where(d[..., 0] < 0, -1.0, 1.0)
    d, beta = d * sign[..., None], beta * sign[..., None]
    d0 = d[..., 0]
    v1 = torch.complex(beta[..., 0], beta[..., 2])
    v2 = torch.complex(beta[..., 1], beta[..., 3])
    P, Q = (v1 - 1j * v2) / (2 * d0), (-v1 - 1j * v2) / (2 * d0)
    x = torch.stack(
        (d[..., 1] / d0, d[..., 2] / d0, P.real, P.imag, Q.real, Q.imag), -1
    )
    f = f | failures(
        d0,
        (d0 <= 0, Failure.DENOMINATOR),
        (singular[..., -2] < singular[..., 0] * 1e-12, Failure.RANK),
    )
    return JointInitialization(x, f, cond, beta, d)


def physical_initialization(init):
    a, b, pr, pi, qr, qi = init.x.unbind(-1)
    P, Q = torch.complex(pr, pi), torch.complex(qr, qi)
    ratio = Q / P
    theta = torch.angle(ratio)
    q = (torch.complex(a, b) * torch.exp(-1j * theta)).real
    return torch.stack((pr, pi, q, theta, ratio.abs()), -1)


def physical_validity(p):
    pr, pi, q, _theta, e = p.unbind(-1)
    return failures(
        e,
        ((e <= 0) | (e >= 1), Failure.RELAXATION),
        ((q <= 0) | (q >= 2 * e / (1 + e * e)), Failure.DENOMINATOR),
        (pr.square() + pi.square() == 0, Failure.NONFINITE),
    )
