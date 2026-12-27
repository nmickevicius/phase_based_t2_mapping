"""CELF Eq. 8, 15-31, with documented repairs to the author implementation.

PyTorch geometry and fitting; exact Euclidean dictionary search via SciPy cKDTree.
The nominal-angle dictionary is shared by ideal and nominal B1 cases. B1 only
enters T1 recovery (Eq. 31), so their T2 results are identical by construction.
"""

from functools import lru_cache

import numpy as np
import torch
from scipy.spatial import cKDTree

from .._initialization import linearized_parameters
from .._numerics import Failure, failures, finish, ls
from ..config import Acquisition

DEFAULT_FLIP = np.deg2rad(20)


@lru_cache(maxsize=8)
def dictionary(tr=0.007, flip=DEFAULT_FLIP, expanded=False):
    t1 = torch.arange(50, 5001, 5, dtype=torch.float64) / 1000
    t2 = (
        torch.cat(
            (
                torch.arange(10, 501, dtype=torch.float64),
                torch.arange(505, 1501, 5, dtype=torch.float64),
            )
        )
        / 1000
    )
    if expanded:
        t1 = torch.cat(
            (
                torch.arange(1, 50, dtype=torch.float64) / 1000,
                t1,
                torch.arange(5025, 10001, 25, dtype=torch.float64) / 1000,
            )
        )
        t2 = torch.cat(
            (
                torch.arange(1, 10, 0.5, dtype=torch.float64) / 1000,
                t2,
                torch.arange(1525, 10001, 25, dtype=torch.float64) / 1000,
            )
        )
    t1, t2 = torch.meshgrid(t1, t2, indexing="ij")
    e1, e = torch.exp(-tr / t1), torch.exp(-tr / t2)
    ca = np.cos(flip)
    q = e * (1 - e1) * (1 + ca) / (1 - e1 * ca - (e1 - ca) * e.square())
    minor = (e - q).abs() / (1 - q.square())
    major = e / torch.sqrt(1 - q.square())
    center = (1 - e * q) / (1 - q.square())
    props = torch.stack((minor, major, center), -1).reshape(-1, 3).numpy()
    pars = torch.stack((t1, t2, e, q), -1).reshape(-1, 4).numpy()
    boundary = (
        ((t1 == t1.min()) | (t1 == t1.max()) | (t2 == t2.min()) | (t2 == t2.max()))
        .ravel()
        .numpy()
    )
    return cKDTree(props), pars, boundary


def cross_point(y):
    """Chord intersection; assumes the second half is opposite the first half."""
    n = y.shape[-1]
    if n < 4 or n % 2:
        raise ValueError(
            "CELF center construction requires an even number of ordered opposite pairs"
        )
    half = n // 2
    x, v = y.real, y.imag
    a = torch.stack((v[..., half:] - v[..., :half], x[..., :half] - x[..., half:]), -1)
    b = x[..., :half] * v[..., half:] - x[..., half:] * v[..., :half]
    cp, f, cond = ls(a, b)
    return torch.complex(cp[..., 0], cp[..., 1]), f, cond


def cross_point_algebraic(y, acq):
    """Estimate the same crossing point from actual RF angles by linear LS.

    s = P - Q exp(-i phi) + a s cos(phi) + b s sin(phi).
    P,Q are complex and a,b real. This is the LORE linearization, used only
    for its intercept P; CELF's subsequent ellipse/dictionary stages are retained.
    """
    if y.shape[-1] < 4 or y.shape[-1] != acq.cycles:
        raise ValueError(
            "Algebraic CELF requires at least four samples matching the RF schedule"
        )
    parameters, flag, condition = linearized_parameters(y, acq)
    return torch.complex(parameters[..., 0], parameters[..., 1]), flag, condition


def opposite_pairs(phases):
    """Find measured antipodes without assuming even N or a particular ordering."""
    tolerance = max(1e-10, 32 * torch.finfo(phases.dtype).eps)
    separation = torch.angle(torch.exp(1j * (phases[None, :] - phases[:, None]))).abs()
    return torch.nonzero(
        torch.triu((separation - torch.pi).abs() <= tolerance, diagonal=1),
        as_tuple=False,
    )


def cross_point_paired(y, acq):
    """Use all complete measured opposite pairs, allowing extra unpaired samples."""
    if y.shape[-1] != acq.cycles or y.shape[-1] < 4:
        raise ValueError(
            "CELF measurements must match the RF schedule and contain at least four samples"
        )
    pairs = opposite_pairs(acq.phases(y))
    if len(pairs) < 2:
        raise ValueError(
            "Native CELF needs at least two measured opposite pairs; use crossing='algebraic' otherwise"
        )
    paired = torch.cat((y[..., pairs[:, 0]], y[..., pairs[:, 1]]), -1)
    return cross_point(paired)


def geometry(rot, center_upper=1.0):
    """Normalized cross-point = 1. Returns (minor,major,center), fit diagnostics."""
    x, y = rot.real, rot.imag
    d0 = torch.stack(((x - 1).square(), y.square()), -1)
    d1 = torch.stack((2 * (x - 1), torch.zeros_like(x)), -1)
    d0c, d1c = d0 - d0.mean(-2, keepdim=True), d1 - d1.mean(-2, keepdim=True)
    c0 = d0c.mT @ d0c
    c1 = -d0c.mT @ d1c - d1c.mT @ d0c
    c2 = d1c.mT @ d1c

    def cost(gamma):
        c = c0 + gamma[..., None, None] * c1 + gamma.square()[..., None, None] * c2
        return (
            c[..., 0, 1] + torch.sqrt((c[..., 0, 0] * c[..., 1, 1]).clamp_min(0))
        ) / 2

    # Stable stationary point of lambda_max=(C01+sqrt(C00*C11))/2.
    # C00=a*g^2+b*g+c; C01 is linear, C11 is constant. This is
    # algebraically equivalent to the supplementary quadratic, without its
    # division by near-zero t3 that breaks noiseless author-code fits.
    a, b, c = c2[..., 0, 0], c1[..., 0, 0], c0[..., 0, 0]
    d, slope = c0[..., 1, 1], c1[..., 0, 1]
    variance = c - b.square() / (4 * a)
    denom = a * (a * d - slope.square())
    gamma = -b / (2 * a) - slope * torch.sqrt(variance.clamp_min(0) / denom)
    fallback = (~torch.isfinite(gamma)) | (denom <= 0) | (variance < -1e-12 * c.abs())
    gamma = gamma.clamp(-0.5, center_upper - 1)
    # Public fallback references undefined tunneling tolerances. Replace with a
    # global 65-point bracket and bounded golden search, preserving its objective.
    if fallback.any():
        grid = torch.linspace(
            -0.5, center_upper - 1, 65, dtype=x.dtype, device=x.device
        )
        vals = torch.stack([cost(g) for g in grid], -1)
        idx = vals.argmin(-1)
        lo, hi = grid[(idx - 1).clamp_min(0)], grid[(idx + 1).clamp_max(64)]
        ratio = (5**0.5 - 1) / 2
        for _ in range(40):
            left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            choose = cost(left) < cost(right)
            hi, lo = torch.where(choose, right, hi), torch.where(choose, lo, left)
        gamma = torch.where(fallback, (lo + hi) / 2, gamma)
    c = c0 + gamma[..., None, None] * c1 + gamma.square()[..., None, None] * c2
    ratio = torch.sqrt(c[..., 1, 1] / c[..., 0, 0])
    u0, u1 = torch.sqrt(ratio) / 2, 1 / (2 * torch.sqrt(ratio))
    h = (
        -((d0 - gamma[..., None, None] * d1) * torch.stack((u0, u1), -1)[..., None, :])
        .sum(-1)
        .mean(-1)
    )
    g = h - gamma.square() * u0
    minor, major = torch.sqrt(-g / u0), torch.sqrt(-g / u1)
    props = torch.stack((minor, major, 1 + gamma), -1)
    s = torch.linalg.svdvals(
        torch.cat((d0, -d1[..., :1], torch.ones_like(x)[..., None]), -1)
    )
    f = failures(
        g,
        ((g >= 0) | (u0 <= 0) | (u1 <= 0) | (minor > major), Failure.GEOMETRY),
        (s[..., -2] < s[..., 0] * 1e-12, Failure.RANK),
        (~torch.isfinite(props).all(-1), Failure.NONFINITE),
    )
    return props, f, fallback


def celf(y, acq=Acquisition(), b1=None, expanded=False, crossing="pairs"):
    """Voxelwise CELF; expanded=True explicitly adapts its acquisition domain.

    The default retains the historical published bounds. The expanded option
    broadens only the center interval and dictionary, without spatial pooling.
    """
    if crossing == "pairs":
        cp, cf, cond = cross_point_paired(y, acq)
    elif crossing == "algebraic":
        cp, cf, cond = cross_point_algebraic(y, acq)
    else:
        raise ValueError("Unknown CELF crossing-point method: " + crossing)
    rot = y * torch.exp(-1j * torch.angle(cp))[..., None]
    normalized = rot / cp.abs().clamp_min(1e-50)[..., None]
    normalized = torch.where(
        (cf == 0)[..., None], normalized, torch.ones_like(normalized)
    )
    # The author's center interval [0.5,1] is not valid below the Ernst angle.
    # At nominal alpha, all E1,E2 in (0,1) give center <=1/(1-cos(alpha)).
    center_upper = 1 / (1 - np.cos(acq.flip)) if expanded else 1.0
    props, gf, fallback = geometry(normalized, center_upper)
    # Repair undefined 'cent' in author symmetryCheck by testing after fitting.
    mid = (rot + rot.roll(-1, -1)) / 2
    angles = torch.atan(
        mid.imag / (mid.real - props[..., 2, None] * cp.abs()[..., None])
    )
    singular = (angles.abs() <= np.deg2rad(12)).sum(-1) >= 2
    out = identify(props, acq, b1, expanded=expanded)
    out.failure |= cf | gf
    out.t2 = torch.where(out.failure == 0, out.t2, torch.nan)
    out.diagnostics.update(
        rotated=rot,
        cross_point=cp.abs(),
        complex_cross_point=cp,
        crossing_method=crossing,
        properties=props,
        singular=singular,
        fallback=fallback,
        condition=cond,
        aggregated=torch.zeros_like(singular),
        expanded_domain=expanded,
    )
    return out


def identify(props, acq, b1=None, expanded=False):
    tree, pars, boundary = dictionary(acq.tr, acq.flip, expanded)
    good = torch.isfinite(props).all(-1)
    safe = torch.where(good[..., None], props, torch.zeros_like(props))
    distance, index = tree.query(safe.detach().cpu().numpy())
    selected = torch.as_tensor(pars[index], dtype=props.dtype, device=props.device)
    _t1, t2, e, q = selected.unbind(-1)
    alpha = acq.flip if b1 is None else acq.flip * b1
    ca = np.cos(alpha) if isinstance(alpha, float) else torch.cos(alpha)
    e1 = (e * (1 + ca - e * q * ca) - q) / (e * (1 + ca - e * q) - q * ca)
    recovered_t1 = -acq.tr / torch.log(e1)
    bf = torch.as_tensor(boundary[index], device=props.device)
    f = failures(e, (~good, Failure.GEOMETRY), (bf, Failure.DICTIONARY_BOUNDARY))
    # T1 recovery is ancillary; T2 validity does not depend on a B1-only T1 failure.
    return finish(
        t2,
        f,
        t1=recovered_t1,
        e2=e,
        q=q,
        dict_distance=torch.as_tensor(distance, device=props.device),
        dictionary_boundary=bf,
    )
