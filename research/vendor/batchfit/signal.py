"""Excitation-referenced convention: phi = theta - RF increment.
TE and receive phase are common across phase cycles. Internal leading axes
are independent pixel batches. The public API only accepts one 2D slice.

Parameters p = [Re(P), Im(P), q, theta, E2]. Here P is the complex numerator
scale, q controls the real denominator, theta is off-resonance phase per TR,
and E2=exp(-TR/T2). The Jacobian columns follow this same order.
"""

import torch

from .config import Acquisition


def stack_real(z):
    return torch.cat((z.real, z.imag), dim=-1)


def stack_jac(j):
    return torch.cat((j.real, j.imag), dim=-2)


def physical_parameters(t1, t2, m0, alpha, df, coil, acq=Acquisition()):
    e1, e2 = torch.exp(-acq.tr / t1), torch.exp(-acq.tr / t2)
    ca = torch.cos(alpha)
    a = m0 * (1 - e1) * torch.sin(alpha)
    b = e2 * (e1 - 1) * (1 + ca)
    c = 1 - e1 * ca - (e1 - ca) * e2.square()
    kappa = coil * torch.exp(-acq.te / t2) * torch.exp(2j * torch.pi * df * acq.te)
    p = kappa * a / c
    return torch.stack((p.real, p.imag, -b / c, 2 * torch.pi * df * acq.tr, e2), -1)


def signal_abc(t1, t2, m0, alpha, df, coil, acq=Acquisition()):
    e1, e2 = torch.exp(-acq.tr / t1), torch.exp(-acq.tr / t2)
    a = m0 * (1 - e1) * torch.sin(alpha)
    b = e2 * (e1 - 1) * (1 + torch.cos(alpha))
    c = 1 - e1 * torch.cos(alpha) - (e1 - torch.cos(alpha)) * e2.square()
    phi = (2 * torch.pi * df * acq.tr)[..., None] - acq.phases(t1)
    kappa = coil * torch.exp(-acq.te / t2) * torch.exp(2j * torch.pi * df * acq.te)
    return (
        (kappa * a)[..., None]
        * (1 - e2[..., None] * torch.exp(1j * phi))
        / (b[..., None] * torch.cos(phi) + c[..., None])
    )


def signal(p, acq=Acquisition(), jacobian=False):
    P = torch.complex(p[..., 0], p[..., 1])[..., None]
    q, theta, e = (p[..., i, None] for i in (2, 3, 4))
    phi = theta - acq.phases(p)
    ex, co, si = torch.exp(1j * phi), torch.cos(phi), torch.sin(phi)
    d = 1 - q * co
    n = 1 - e * ex
    s = P * n / d
    if not jacobian:
        return s
    j = torch.stack(
        (
            n / d,
            1j * n / d,
            s * co / d,
            (-1j * P * e * ex - q * s * si) / d,
            -P * ex / d,
        ),
        -1,
    )
    return s, j


def relaxed(x, acq=Acquisition(), jacobian=False):
    a, b, pr, pi, qr, qi = x.unbind(-1)
    P, Q = torch.complex(pr, pi), torch.complex(qr, qi)
    ph = acq.phases(x)
    co, si, ex = torch.cos(ph), torch.sin(ph), torch.exp(-1j * ph)
    d = 1 - a[..., None] * co - b[..., None] * si
    s = (P[..., None] - Q[..., None] * ex) / d
    if not jacobian:
        return s
    one = torch.ones_like(s)
    j = torch.stack(
        (
            s * co / d,
            s * si / d,
            one / d,
            1j * one / d,
            -ex * one / d,
            -1j * ex * one / d,
        ),
        -1,
    )
    return s, j


def eta_constraint(x):
    a, b, pr, pi, qr, qi = x.unbind(-1)
    pp, qq = pr.square() + pi.square(), qr.square() + qi.square()
    total = pp + qq
    eta = (pp - qq) / total
    zero = torch.zeros_like(a)
    g = torch.stack(
        (
            zero,
            zero,
            4 * pr * qq / total.square(),
            4 * pi * qq / total.square(),
            -4 * qr * pp / total.square(),
            -4 * qi * pp / total.square(),
        ),
        -1,
    )
    real, imag = qr * pr + qi * pi, qi * pr - qr * pi
    c = a * imag - b * real
    h = torch.stack(
        (
            imag,
            -real,
            a * qi - b * qr,
            -a * qr - b * qi,
            -a * pi - b * pr,
            a * pr - b * pi,
        ),
        -1,
    )
    return eta, c, g, h


def quadrature(P, Q):
    v1, v2 = P - Q, 1j * (P + Q)
    return torch.stack((v1.real, v2.real, v1.imag, v2.imag), -1).reshape(*P.shape, 2, 2)


def bloch_signal(t1, t2, m0, alpha, df, coil, acq=Acquisition()):
    """Independent affine Bloch fixed point, RF rotation about y.

    Free precession is Rz(-phi); transverse readout is Mx+iMy.
    """
    t1, t2, m0, alpha, df, coil = torch.broadcast_tensors(t1, t2, m0, alpha, df, coil)
    t1, t2, m0, alpha, df = (v.real for v in (t1, t2, m0, alpha, df))
    phi = (2 * torch.pi * df * acq.tr)[..., None] - acq.phases(t1)
    co, si = torch.cos(phi), torch.sin(phi)
    z, o = torch.zeros_like(co), torch.ones_like(co)
    rz = torch.stack((co, si, z, -si, co, z, z, z, o), -1).reshape(*phi.shape, 3, 3)
    ca, sa = (
        torch.cos(alpha)[..., None].expand_as(co),
        torch.sin(alpha)[..., None].expand_as(co),
    )
    ry = torch.stack((ca, z, sa, z, o, z, -sa, z, ca), -1).reshape(*phi.shape, 3, 3)
    decay = torch.stack(
        (torch.exp(-acq.tr / t2), torch.exp(-acq.tr / t2), torch.exp(-acq.tr / t1)), -1
    )
    evolution = ry @ (decay[..., None, :, None] * rz)
    rec = torch.stack(
        (
            torch.zeros_like(m0),
            torch.zeros_like(m0),
            m0 * (1 - torch.exp(-acq.tr / t1)),
        ),
        -1,
    )
    rhs = (ry @ rec[..., None, :, None]).squeeze(-1)
    fixed = torch.linalg.solve(
        torch.eye(3, dtype=t1.dtype, device=t1.device) - evolution, rhs
    )
    k = coil * torch.exp(-acq.te / t2) * torch.exp(2j * torch.pi * df * acq.te)
    return k[..., None] * torch.complex(fixed[..., 0], fixed[..., 1])
