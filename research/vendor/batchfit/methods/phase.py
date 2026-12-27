"""Phase-only angular SVD: two small null-space fits per pixel.

The first SVD estimates a 2x2 quadrature matrix. Its angular sensitivity
sets the row weights for a second SVD. Only measured angles enter these
weights; low signal magnitude never changes a pixel or a sample weight.
The bounded variant limits the gain of nearly singular angular directions.
"""

from math import isfinite

import torch

from .._numerics import Failure, failures, finish
from ..config import Acquisition


def phase_design(angles, acq):
    if angles.is_complex():
        raise ValueError("Provide real-valued phase angles, not complex signal data")
    ph = acq.phases(angles)
    beta = angles + ph / 2
    c, s = torch.cos(ph / 2), torch.sin(ph / 2)
    return torch.stack(
        (
            -torch.sin(beta) * c,
            -torch.sin(beta) * s,
            torch.cos(beta) * c,
            torch.cos(beta) * s,
        ),
        -1,
    )


def phase_algebraic(angles, acq=Acquisition(), reweight=0.0, max_gain=None):
    if max_gain is not None and (
        not isfinite(max_gain) or max_gain < 1 or reweight != 1
    ):
        raise ValueError(
            "max_gain requires angular reweighting and a finite value >= 1"
        )
    design = phase_design(angles, acq)
    _, singular, vh = torch.linalg.svd(torch.nan_to_num(design), full_matrices=False)
    g = vh[..., -1, :].reshape(*angles.shape[:-1], 2, 2)
    diagnostics = {}
    if reweight:
        ph = acq.phases(angles)
        t = torch.stack((torch.cos(ph / 2), torch.sin(ph / 2)), -1)
        projected = torch.einsum("...ij,kj->...ki", g, t)
        norm2 = projected.square().sum(-1).clamp_min(1e-20)
        # Unbounded angular normalization uses 1 / ||G0 t_j||. Near the
        # quadrature's short axis this can amplify one phase discrepancy by
        # orders of magnitude. Limit its squared gain relative to the mean
        # geometry, using this pixel's angles and RF schedule only.
        mean_norm2 = norm2.mean(-1, keepdim=True)
        floor = mean_norm2 / max_gain if max_gain is not None else norm2.new_zeros(())
        denominator = norm2.clamp_min(floor)
        diagnostics = {
            "initial_g": g,
            "squared_row_gain": mean_norm2 / denominator,
            "bounded_rows": norm2 < floor,
        }
        weighted = design / denominator.pow(reweight / 2)[..., None]
        _, singular, vh = torch.linalg.svd(
            torch.nan_to_num(weighted), full_matrices=False
        )
        g = vh[..., -1, :].reshape(*angles.shape[:-1], 2, 2)
    eta = 2 * torch.linalg.det(g) / g.square().sum((-2, -1))
    flag = failures(
        eta,
        (~torch.isfinite(angles).all(-1), Failure.NONFINITE),
        ((eta <= 0) | (eta >= 1), Failure.RELAXATION),
        (singular[..., -2] < singular[..., 0] * 1e-12, Failure.RANK),
    )
    return finish(acq.tr / torch.atanh(eta), flag, g=g, eta=eta, **diagnostics)


def phase_sampson(angles, acq=Acquisition()):
    """One angular-sensitivity reweighting of the algebraic phase-only SVD.

    Exactly two small SVDs per voxel. Weights use phase geometry, never image
    magnitude, and are frozen at the first estimate. No spatial operations.
    """
    return phase_algebraic(angles, acq, reweight=1.0)


def phase_bounded(angles, acq=Acquisition(), max_gain=10.0):
    """Bound the angular row gain while retaining a two-SVD, phase-only fit.

    The default caps the squared gain at ten relative to the mean predicted
    geometry. This is an explicit robustness setting, not an inferred noise
    variance or a tissue prior. Exact noiseless profiles retain the same null
    vector under any finite positive row scaling. No cycles are discarded.
    """
    return phase_algebraic(angles, acq, reweight=1.0, max_gain=max_gain)
