"""Two-observation T2 estimates from phases and calibrated nuisance fields.

All inputs are real angles. No amplitudes, noise weights derived from signal
magnitude, spatial pooling of T2, or reference relaxation values enter here.
"""

import numpy as np
import torch

DTYPE = torch.float64


def inputs(angles, rf):
    angles = torch.as_tensor(angles)
    if angles.is_complex():
        raise ValueError("Provide real phase angles, never complex samples")
    angles = angles.to(DTYPE)
    rf = torch.as_tensor(np.asarray(rf), dtype=DTYPE)
    if angles.shape[-1] != 2 or rf.shape != (2,):
        raise ValueError("Expected two measured angles and two RF increments")
    if abs(float(torch.cos(rf[1] - rf[0])) + 1) > 1e-10:
        raise ValueError("This exact inversion requires an antipodal RF pair")
    return angles, rf


def finish(t2, finite, singular, physical, max_t2_s):
    """Keep the uncapped result for tail diagnostics; never fold negative T2."""
    code = torch.zeros_like(t2, dtype=torch.int16)
    code = torch.where(~finite, 1, code)
    code = torch.where(finite & singular, 2, code)
    code = torch.where(finite & ~singular & ~physical, 3, code)
    if max_t2_s is not None:
        code = torch.where((code == 0) & (t2 > max_t2_s), 4, code)
    return {
        "t2": torch.where(code == 0, t2, torch.nan),
        "failure": code,
        "uncapped_t2": torch.where(finite & ~singular & physical, t2, torch.nan),
    }


def known_theta(angles, theta, rf, tr_s, max_t2_s=2.0, phase_difference_variance=None):
    """Noise-free exact inversion, with an optional small-noise bias diagnostic.

    u = -sin(theta-phi0)*cot(psi0-psi1) = sinh(TR/T2).
    The optional correction uses independently supplied phase-difference noise
    variance. It is second-order, not exactly unbiased, and is not applied to
    measured data when their thermal phase-noise variance is unknown.
    """
    angles, rf = inputs(angles, rf)
    theta = torch.as_tensor(theta)
    if theta.is_complex():
        raise ValueError("Theta must be a real angle")
    theta = theta.to(DTYPE)
    delta = angles[..., 0] - angles[..., 1]
    h = torch.sin(theta - rf[0])
    sd, cd = torch.sin(delta), torch.cos(delta)
    singular = (abs(h) < 1e-10) | (abs(sd) < 1e-14)
    finite = torch.isfinite(angles).all(-1) & torch.isfinite(theta)
    u = -h * cd / sd
    v = torch.asinh(u)
    t2 = tr_s / v
    physical = torch.isfinite(t2) & (u > 0) & (t2 > 0)
    out = finish(t2, finite, singular, physical, max_t2_s)
    out["h"] = h
    out["sinh_tr_t2"] = u
    if phase_difference_variance is not None:
        variance = torch.as_tensor(phase_difference_variance, dtype=DTYPE)
        if torch.any(variance < 0):
            raise ValueError("Noise variance must be nonnegative")
        up = h / sd.square()
        upp = -2 * h * cd / sd.pow(3)
        vp = up / torch.sqrt(1 + u.square())
        vpp = upp / torch.sqrt(1 + u.square()) - u * up.square() / (1 + u.square()).pow(
            1.5
        )
        second = tr_s * (2 * vp.square() / v.pow(3) - vpp / v.square())
        corrected = t2 - 0.5 * variance * second
        corrected_out = finish(
            corrected, finite, singular, physical & (corrected > 0), max_t2_s
        )
        out["second_order_t2"] = corrected_out["t2"]
        out["second_order_failure"] = corrected_out["failure"]
    return out
