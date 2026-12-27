"""Batch-frequency drift from real phase angles only.

The caller supplies phase angles, RF increments and batch identities. There is
no interface for signal magnitudes, complex samples or a manufacturer target.
Spatial labels, when supplied, merely balance the shared field calibration;
no relaxation value is shared between pixels.
"""

import numpy as np
import torch

from .scan import Scan
from .phase import phase_bounded


def quadrature_parameters(g):
    """Recover E2*exp(i theta) without knowing a quadrature matrix's scale/sign.

    If a=G00+iG10 and b=G01+iG11 then a=P(1-Q), b=iP(1+Q).
    Consequently Q=-(a+i*b)/(a-i*b), with Q=E2 exp(i theta).
    A batch-specific complex multiplier cancels from this ratio.
    """
    a = torch.complex(g[..., 0, 0], g[..., 1, 0])
    b = torch.complex(g[..., 0, 1], g[..., 1, 1])
    return -(a + 1j * b) / (a - 1j * b)


def profile_parameters(angles, rf_radians, tr_s):
    """Recover Q, receive phase and T2 using phases alone on an actual schedule."""
    if torch.as_tensor(angles).is_complex():
        raise ValueError("Provide real phase angles")
    angles = torch.as_tensor(angles, dtype=torch.float64)
    rf = np.asarray(rf_radians, float)
    scan = Scan.from_radians(tr_s, tr_s / 2, 20, rf)
    fit = phase_bounded(angles, scan.protocol())
    q = quadrature_parameters(fit.diagnostics["g"]) * np.exp(1j * rf[0])
    ok = (fit.failure == 0) & torch.isfinite(q) & (abs(q) < 1)
    numerator = 1 - q[:, None] * torch.exp(-1j * torch.tensor(rf))
    # Model normalization below uses only parameters inferred from phase.
    # It is not a measured signal magnitude or an amplitude-dependent weight.
    unit = numerator / abs(numerator).clamp_min(1e-15)
    beta = (torch.exp(1j * angles) * unit.conj()).mean(-1).angle()
    return q.numpy(), beta.numpy(), fit.t2.numpy(), ok.numpy()


def estimate(angles, rf_radians, batch_ids, tr_s, groups=None):
    """Noniterative shared drift, relative to batch zero, from independent fits.

    One circular mean per supplied spatial group, then an equal-group circular
    mean. Grouping can be omitted for equal-pixel weighting. Selection depends
    only on finite phase and phase-fit physical validity, never magnitude.
    """
    if torch.as_tensor(angles).is_complex():
        raise ValueError("Provide phase angles, not complex measurements")
    angles = torch.as_tensor(angles, dtype=torch.float64)
    rf = np.asarray(rf_radians, float)
    batches = np.asarray(batch_ids, int)
    if angles.ndim != 2 or angles.shape[1] != len(rf) or len(rf) != len(batches):
        raise ValueError(
            "Expected phase angles [pixels, samples] and matching schedules"
        )
    group = np.zeros(len(angles), int) if groups is None else np.asarray(groups)
    if len(group) != len(angles):
        raise ValueError("Group labels must match pixels")
    ids = np.unique(batches)
    if ids[0] != 0:
        raise ValueError("Batch zero must fix the frequency gauge")
    parameters, rotations, accepted = [], [], []
    for batch in ids:
        idx = np.flatnonzero(batches == batch)
        if len(idx) < 4:
            raise ValueError(
                "At least four phase samples per independent batch are needed"
            )
        q, beta, _, ok = profile_parameters(angles[:, idx], rf[idx], tr_s)
        parameters.append(q)
        rotations.append(beta)
        accepted.append(ok)
    q = np.stack(parameters, -1)
    beta = np.stack(rotations, -1)
    ok = np.stack(accepted, -1)
    theta = np.angle(q)
    per_group = []
    offsets, beta_offsets = [0.0], [0.0]
    for j, batch in enumerate(ids[1:], 1):
        relative = np.exp(1j * (theta[:, j] - theta[:, 0]))
        rotation = np.exp(1j * (beta[:, j] - beta[:, 0]))
        means, rotations = [], []
        for label in np.unique(group):
            use = (group == label) & ok[:, 0] & ok[:, j]
            if np.count_nonzero(use) < 3:
                continue
            mean = relative[use].mean()
            rot = rotation[use].mean()
            if min(abs(mean), abs(rot)) < 1e-12:
                continue
            means.append(mean / abs(mean))
            rotations.append(rot / abs(rot))
            per_group.append(
                {
                    "group": int(label),
                    "batch": int(batch),
                    "pixels": int(use.sum()),
                    "delta_radians": float(np.angle(mean)),
                    "beta_radians": float(np.angle(rot)),
                    "phase_concentration": float(abs(mean)),
                }
            )
        if not means:
            raise ValueError(f"No acceptable phase-only estimates for batch {batch}")
        offsets.append(float(np.angle(np.mean(means))))
        beta_offsets.append(float(np.angle(np.mean(rotations))))
    return {
        "batch_ids": ids.tolist(),
        "delta_radians": np.asarray(offsets),
        "beta_radians": np.asarray(beta_offsets),
        "theta_per_pixel": theta,
        "accepted": ok,
        "per_group": per_group,
    }


def predicted_phase(q, beta, rf_radians):
    """Predict phase without a signal amplitude model."""
    return beta[:, None] + np.angle(
        1 - q[:, None] * np.exp(-1j * np.asarray(rf_radians))
    )


def correction(calibration, batch_ids, echo_fraction=-0.5, use_receive_phase=False):
    """Return corrected RF increments' offsets and angles to subtract from data.

    With use_receive_phase, the independently phase-estimated total P rotation
    is removed. Otherwise use echo_fraction=-1/2 in the archived convention;
    the positive physical TE/TR ratio alone does not specify this phase sign.
    The caller forms phi_corrected=phi-delta and psi_corrected=psi-rotation.
    """
    lookup = {b: j for j, b in enumerate(calibration["batch_ids"])}
    j = np.array([lookup[int(b)] for b in batch_ids])
    delta = calibration["delta_radians"][j]
    rotation = (
        calibration["beta_radians"][j] if use_receive_phase else echo_fraction * delta
    )
    return delta, rotation
