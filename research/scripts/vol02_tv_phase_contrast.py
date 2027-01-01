"""Regularize the measured dual-cycle phase contrast before T2 inversion."""
from importlib import import_module

import numpy as np

from calculate_brain_v02_drift_3d import (
    BATCH, MAX_T2_MS, PAIR, RF, TR, dual, phase_drift, phases, profile, wrap,
)
from calculate_brain_v02_slice96 import package as fitting_package

phase_tv3d = import_module('.phase_tv3d', fitting_package.__name__).phase_tv3d
TV_CONFIG = dict(lam=0.005, eps=0.01, maxiter=1200)
TV_METHODS = {'dual_zero_tv': 'N=2 TV (theta=0)', 'dual_known_tv': 'N=2 TV (estimated theta)'}


def fit_tv_dual(combined, coords, folds, timing, sign, drift, spacing, *, apply_drift):
    """Use the baseline nuisance calibration and unchanged cycle magnitudes."""
    spans, times = timing
    relative_time = (times - times[PAIR].mean()) / spans[-1, 1]
    schedule = np.column_stack((-RF, relative_time))
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    origin, end = coords.min(axis=0), coords.max(axis=0) + 1
    crop = tuple(slice(int(low), int(high)) for low, high in zip(origin, end, strict=True))
    shape = tuple(end - origin)
    signal = np.zeros((2, *shape), dtype=np.complex128)
    theta_volume = np.full(shape, np.nan)
    for record in drift:
        slope = np.deg2rad(record['theta_change_deg']) if apply_drift else 0.
        indices_in_fold = np.flatnonzero(folds == record['fold'])
        for start in range(0, len(indices_in_fold), BATCH):
            indices = indices_in_fold[start:start + BATCH]
            angles = sign * phases(combined, coords, indices)
            initial, _, _, valid = phase_drift.profile_parameters(angles[:, other], RF[other], TR)
            if not valid.any():
                continue
            locations = coords[indices[valid]]
            calibration, _ = profile(angles[valid][:, other], initial[valid], schedule[other], slope)
            theta, e2 = calibration[:, 0], calibration[:, 1]
            pair = combined[(slice(None), *locations.T)][PAIR].astype(np.complex128)
            if sign < 0:
                pair = pair.conj()
            if apply_drift:
                phase = theta[:, None] - RF[PAIR]
                moving = 1 - e2[:, None] * np.exp(1j * (phase + slope * relative_time[PAIR]))
                static = 1 - e2[:, None] * np.exp(1j * phase)
                pair *= np.exp(-1j * np.angle(moving * static.conj()).T)
            location = tuple((locations - origin).T)
            signal[(slice(None), *location)] = pair
            theta_volume[location] = theta

    support = np.isfinite(theta_volume)
    branch = 'drift-corrected' if apply_drift else 'no-drift'
    print(f'TV {branch}: optimizing crop {shape} with {support.sum():,} calibration-eligible voxels', flush=True)
    delta, result = phase_tv3d(signal[1], signal[0], support, spacing, **TV_CONFIG)
    valid = np.isfinite(delta)
    expected = support & np.isfinite(signal).all(axis=0) & (np.abs(signal) > 0).all(axis=0)
    gradient_inf_norm = float(np.max(np.abs(result.jac)))
    if (not result.success or not np.isfinite(result.fun) or not np.isfinite(gradient_inf_norm)
            or not np.array_equal(valid, expected)):
        raise RuntimeError(
            f'TV {branch} failed validation after {result.nit}/{TV_CONFIG["maxiter"]} iterations: '
            f'{result.message}; objective={result.fun:g}, gradient_inf_norm={gradient_inf_norm:g}, '
            f'evaluations={result.nfev}, support_matches={np.array_equal(valid, expected)}'
        )
    observed = np.angle(signal[0][valid] * np.conj(signal[1][valid]))
    change = wrap(delta[valid] - observed)
    qc = dict(success=bool(result.success), status=int(result.status), message=str(result.message),
              iterations=int(result.nit), evaluations=int(result.nfev), objective=float(result.fun),
              gradient_inf_norm=gradient_inf_norm, crop_origin=origin.tolist(),
              crop_shape=list(shape), calibration_eligible=int(support.sum()), tv_support=int(valid.sum()),
              circular_change_rms_rad=float(np.sqrt(np.mean(change**2))),
              circular_abs_change_p95_rad=float(np.quantile(np.abs(change), .95)))
    del result, signal
    denoised = delta[valid]
    fit_angles = np.column_stack((denoised, np.zeros_like(denoised)))
    volumes = {}
    for name, theta in (('dual_zero_tv', 0.), ('dual_known_tv', theta_volume[valid])):
        fitted = dual.known_theta(fit_angles, theta, RF[PAIR], TR, max_t2_s=MAX_T2_MS / 1000)
        volume = np.full(combined.shape[1:], np.nan, np.float32)
        volume[crop][valid] = 1000 * fitted['t2'].numpy()
        volumes[name] = volume
    print(f'TV {branch}: converged after {qc["iterations"]} iterations', flush=True)
    return volumes, qc
