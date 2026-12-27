"""Shared failure flags, result objects and scaled SVD least squares.

Every solver reports a bit mask rather than replacing failed estimates by a
plausible number. The SVD rescales columns before solving, because amplitude
and dimensionless relaxation columns can have very different units.
"""

from dataclasses import dataclass, field
from enum import IntFlag

import torch


class Failure(IntFlag):
    NONFINITE = 1
    RELAXATION = 2
    DENOMINATOR = 4
    RANK = 8
    CONDITION = 16
    OPTIMIZER = 32
    GEOMETRY = 64
    DICTIONARY_BOUNDARY = 128
    ORIENTATION = 256
    SINGULARITY = 512
    SEARCH_BOUNDARY = 1024
    T2_CEILING = 2048


@dataclass
class Estimate:
    t2: torch.Tensor
    failure: torch.Tensor
    diagnostics: dict = field(default_factory=dict)

    @property
    def valid(self):
        return self.failure == 0


def failures(like, *checks):
    out = torch.zeros_like(like, dtype=torch.int32)
    for bad, reason in checks:
        out = out | (bad.to(torch.int32) * int(reason))
    return out


def finish(t2, failure, **diagnostics):
    failure = failure | ((~torch.isfinite(t2)).to(torch.int32) * int(Failure.NONFINITE))
    return Estimate(torch.where(failure == 0, t2, torch.nan), failure, diagnostics)


def ls(a, b, rtol=1e-12):
    """Column-scaled SVD solve, including per-sample rank/condition diagnostics.

    Invalid matrices are sanitized only to keep batched linalg running and are flagged.
    """
    finite = torch.isfinite(a).all(dim=(-2, -1)) & torch.isfinite(b).all(dim=-1)
    aa, bb = torch.nan_to_num(a), torch.nan_to_num(b)
    scale = torch.linalg.vector_norm(aa, dim=-2).clamp_min(torch.finfo(a.dtype).tiny)
    u, s, vh = torch.linalg.svd(aa / scale[..., None, :], full_matrices=False)
    rank = (s > s[..., :1] * rtol).sum(-1)
    inv = torch.where(s > s[..., :1] * rtol, 1 / s, 0)
    coeff = (u.mH @ bb[..., None]).squeeze(-1) * inv
    sol = (vh.mH @ coeff[..., None]).squeeze(-1) / scale
    cond = s[..., 0] / s[..., -1]
    fail = failures(
        cond,
        (~finite, Failure.NONFINITE),
        (rank < a.shape[-1], Failure.RANK),
        (cond > 1e10, Failure.CONDITION),
    )
    return sol, fail, cond


def eta_t2(eta, acq):
    return acq.tr / torch.atanh(eta)
