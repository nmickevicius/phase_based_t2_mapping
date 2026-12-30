"""Compare phase-difference corrections on measured Cartesian slice 96."""
import json
import os
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize_scalar

from calculate_brain_v01_coils import measurement_bounds
from calculate_brain_v02_dual_diagnosis import RF, PAIR, TR, MAX_T2_MS, calculate, dual, wrap
from calculate_brain_v02_roi_phase import as_image, select_rois

METHODS = ('held_pair_out', 'phase_corrected', 'linear_drift')
MAX_TOTAL_DRIFT = np.pi
MDH_TICK_S = .0025


def block_times(raw):
    """Time each reconstructed volume by the midpoint of its ADC readout span."""
    per_block = 120 * 168
    spans = []
    with raw.open('rb') as stream:
        start, end = measurement_bounds(stream, 1)
        stream.seek(start)
        dma, _, first_counter, _ = struct.unpack('<4I', stream.read(16))
        dma &= 0x1ffffff
        if not dma or start + len(RF) * per_block * dma > end:
            raise ValueError('Invalid Cartesian acquisition range for block timing')
        for index in range(len(RF)):
            stamps = []
            for readout in (index * per_block, (index + 1) * per_block - 1):
                stream.seek(start + dma * readout)
                raw_dma, _, counter, stamp = struct.unpack('<4I', stream.read(16))
                if raw_dma & 0x1ffffff != dma or counter != first_counter + readout:
                    raise ValueError('Timestamp header is not on the expected ADC readout')
                stamps.append(stamp)
            spans.append(stamps)
    stamps = np.array(spans, dtype=np.int64)
    if np.any(np.diff(stamps.ravel()) <= 0):
        raise ValueError('Expected strictly increasing raw volume endpoint timestamps')
    spans_s = (stamps - stamps[0, 0]) * MDH_TICK_S
    midpoints = spans_s.mean(axis=1)
    return spans_s, midpoints


def profile(angles, initial, schedule, slope):
    """Profile per-voxel midpoint theta, E2, and constant receive phase."""
    observed = np.exp(1j * angles)
    theta = np.angle(initial)
    e2 = np.clip(np.abs(initial), .001, .9999)
    schedule = schedule[:, 0] + slope * schedule[:, 1]
    beta = np.angle(np.sum(observed * np.exp(-1j * np.angle(
        1 - e2[:, None] * np.exp(1j * (theta[:, None] + schedule)))), axis=1))
    params = np.column_stack((theta, e2, beta))

    def evaluate(parameters):
        rotation = np.exp(1j * (parameters[:, 0, None] + schedule))
        decay = parameters[:, 1, None]
        numerator = 1 - decay * rotation
        mismatch = np.exp(1j * (np.angle(numerator) + parameters[:, 2, None])) * observed.conj()
        loss = np.sum(np.abs(mismatch - 1)**2, axis=1)
        ratio = -rotation / numerator
        jac = np.stack(((1j * decay * ratio).imag, ratio.imag, np.ones_like(ratio.real)), axis=-1)
        return loss, mismatch.imag, jac

    loss, residual, jac = evaluate(params)
    damp = np.full(len(params), .01)
    identity = np.eye(3)
    for _ in range(60):
        normal = np.einsum('vki,vkj->vij', jac, jac)
        gradient = np.einsum('vki,vk->vi', jac, residual)
        step = np.linalg.solve(normal + damp[:, None, None] * identity, gradient[..., None])[..., 0]
        trial = params - step
        trial[:, 1] = np.clip(trial[:, 1], .001, .9999)
        next_loss, next_residual, next_jac = evaluate(trial)
        accept = next_loss < loss
        change = np.where(accept, loss - next_loss, 0.)
        params = np.where(accept[:, None], trial, params)
        loss = np.where(accept, next_loss, loss)
        residual = np.where(accept[:, None], next_residual, residual)
        jac = np.where(accept[:, None, None], next_jac, jac)
        damp = np.clip(np.where(accept, damp * .4, damp * 4), 1e-7, 1e7)
        if np.max(change) < 1e-10 and np.max(np.abs(step)) < 1e-5:
            break
    return params, loss


def fit_drift(signals, details, angles, mask, initial, valid, timing):
    spans, midpoints = timing
    anchor = midpoints[PAIR].mean()
    scan_span = spans[-1, 1]
    normalized = (midpoints - anchor) / scan_span
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    schedule = np.column_stack((-RF[other], normalized[other]))
    measured = angles[:, PAIR]
    offset = np.full(len(angles), np.nan)
    theta_mid = offset.copy()
    decay = offset.copy()
    fold_summary = []
    for fold in np.unique(signals['folds']):
        train = np.flatnonzero(valid & (signals['folds'] != fold))
        target = np.flatnonzero(valid & (signals['folds'] == fold))
        if len(train) < 20 or not len(target):
            raise ValueError(f'Insufficient phase-valid voxels in drift fold {fold}')
        sample = train[np.linspace(0, len(train) - 1, min(384, len(train)), dtype=int)]
        selected = angles[np.ix_(sample, other)]

        def objective(slope):
            _, loss = profile(selected, initial[sample], schedule, slope)
            return float(loss.mean() / len(other))

        grid = np.linspace(0, MAX_TOTAL_DRIFT, 19)
        losses = np.array([objective(slope) for slope in grid])
        best = int(np.argmin(losses))
        candidate = minimize_scalar(objective, method='bounded', options={'xatol': 1e-5},
                                    bounds=(grid[max(0, best - 1)], grid[min(best + 1, len(grid) - 1)]))
        slope, loss = float(grid[best]), float(losses[best])
        if candidate.success and candidate.fun < loss:
            slope, loss = float(candidate.x), float(candidate.fun)
        params, _ = profile(angles[np.ix_(target, other)], initial[target], schedule, slope)
        theta_mid[target] = wrap(params[:, 0])
        decay[target] = params[:, 1]
        phase = theta_mid[target, None] - RF[PAIR]
        e2 = params[:, 1, None]
        moving = 1 - e2 * np.exp(1j * (phase + slope * normalized[PAIR]))
        midpoint = 1 - e2 * np.exp(1j * phase)
        offset[target] = wrap(np.angle(moving[:, 0] * moving[:, 1].conj())
                              - np.angle(midpoint[:, 0] * midpoint[:, 1].conj()))
        fold_summary.append(dict(fold=int(fold), training_voxels=int(len(sample)),
                                 target_voxels=int(len(target)),
                                 theta_change_deg=float(np.rad2deg(slope)),
                                 frequency_change_hz=slope / (2 * np.pi * TR),
                                 frequency_slope_hz_per_min=60 * slope / (2 * np.pi * TR * scan_span),
                                 zero_drift_loss=float(losses[0]), fit_loss=loss,
                                 at_search_limit=bool(slope < 1e-5 or MAX_TOTAL_DRIFT - slope < 1e-5),
                                 search_grid_theta_change_deg=np.rad2deg(grid).tolist(),
                                 search_grid_loss=losses.tolist(),
                                 median_pair_correction_deg=float(np.rad2deg(np.median(offset[target])))))
    adjusted = measured.copy()
    adjusted[:, 0] -= offset
    result = dual.known_theta(adjusted, theta_mid, RF[PAIR], TR, max_t2_s=MAX_T2_MS / 1000)
    signals.update(linear_drift=1000 * result['t2'].numpy(), failure_linear_drift=result['failure'].numpy(),
                   drift_pair_correction_deg=np.rad2deg(offset), drift_theta_mid_deg=np.rad2deg(theta_mid))
    details.update(linear_drift_folds=fold_summary, block_spans_elapsed_s=spans.tolist(),
                   block_midpoints_elapsed_s=midpoints.tolist(), pair_midpoint_elapsed_s=float(anchor),
                   mdh_tick_s=MDH_TICK_S, rf_cycle_degrees=np.rad2deg(RF).round(6).tolist(),
                   roi_provenance='Reproduces original corrected ROI composite selection; no ranking by linear drift.',
                   prior_roi_composite_entry='4e617abe-9923-4a9d-ae02-f40c1114f78f')
    return decay


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    raw = Path(inputs['observations'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    timing = block_times(raw)

    def extra_fit(signals, details, angles, mask, initial, valid):
        fit_drift(signals, details, angles, mask, initial, valid, timing)

    signals, mask, rms, spacing, details = calculate(raw, output, extra_fit=extra_fit)
    selected = select_rois(signals, mask, rms, details)
    keys = ('roi', 'row', 'column', 'radius')
    rois = [{key: item[key] for key in keys}
            for group in ('candidates', 'retained_white_matter')
            for item in selected[group] if 'phase_corrected' in item['methods']]
    details['rois'] = rois
    fields = ('reference12', *METHODS, 'drift_pair_correction_deg', 'drift_theta_mid_deg')
    images = {name: as_image(mask, signals[name]) for name in fields}
    for key in (f'failure_{method}' for method in METHODS):
        images[key] = as_image(mask, signals[key], fill=-1).astype(np.int16)
    np.savez_compressed(output / 'drift-maps.npz', mask=mask, spacing=spacing, **images)
    (output / 'drift-fit.json').write_text(json.dumps(details, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
