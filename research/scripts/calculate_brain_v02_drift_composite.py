"""Reproduce the exploratory ROIs and calculate four drift-aware maps."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_exploratory import METHODS, select
from calculate_brain_v02_dual_diagnosis import FLIP, FOUR, MAX_T2_MS, PAIR, RF, TE, TR, dual, maps, wrap
from calculate_brain_v02_linear_drift import as_image, block_times, calculate, fit_drift, profile


ROI_SOURCE = '5fa9d55c-fa03-45fe-a121-65337ca3e729'


def t2_ms(decay):
    values = np.full_like(decay, np.nan)
    interior = (decay > .001 + 1e-8) & (decay < .9999 - 1e-8)
    values[interior] = -1e3 * TR / np.log(decay[interior])
    return np.where(values <= MAX_T2_MS, values, np.nan)


def fit_panels(signals, details, angles, mask, initial, valid, timing):
    decay = fit_drift(signals, details, angles, mask, initial, valid, timing)
    signals['nonlinear'] = t2_ms(decay)
    theta = np.deg2rad(signals['drift_theta_mid_deg'])
    spans, times = timing
    relative_times = (times - times[PAIR].mean()) / spans[-1, 1]
    schedule = np.column_stack((-RF, relative_times))
    fitted_decay = np.full_like(decay, np.nan)
    adjusted_four = np.full((len(decay), len(FOUR)), np.nan)
    for record in details['linear_drift_folds']:
        voxels = np.flatnonzero(valid & (signals['folds'] == record['fold']))
        slope = np.deg2rad(record['theta_change_deg'])
        start = decay[voxels] * np.exp(1j * theta[voxels])
        params, _ = profile(angles[voxels], start, schedule, slope)
        fitted_decay[voxels] = params[:, 1]
        phase = theta[voxels, None] - RF[FOUR]
        static = 1 - decay[voxels, None] * np.exp(1j * phase)
        moving = 1 - decay[voxels, None] * np.exp(1j * (phase + slope * relative_times[FOUR]))
        shift = np.angle(moving * static.conj())
        adjusted_four[voxels] = wrap(angles[np.ix_(voxels, FOUR)] - shift)
    signals['reference_fit12'] = t2_ms(fitted_decay)
    four_images = np.stack([as_image(mask, values) for values in adjusted_four.T])
    valid_four = np.isfinite(four_images).all(axis=0)
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF[FOUR])
    fitted_four = maps.fit_phase(torch.from_numpy(four_images), scan, mask=torch.from_numpy(valid_four),
                                 max_t2_ms=MAX_T2_MS)
    signals['corrected4'] = fitted_four.t2_ms.numpy()[mask]
    adjusted_pair = angles[:, PAIR].copy()
    adjusted_pair[:, 0] -= np.deg2rad(signals['drift_pair_correction_deg'])
    zero = dual.known_theta(adjusted_pair, np.zeros_like(theta), RF[PAIR], TR,
                            max_t2_s=MAX_T2_MS / 1000)
    signals['corrected_zero'] = 1000 * zero['t2'].numpy()


def main():
    raw = Path(json.loads(os.environ['STILLTEX_INPUTS'])['observations'])
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    timing = block_times(raw)

    def extra_fit(signals, details, angles, mask, initial, valid):
        fit_panels(signals, details, angles, mask, initial, valid, timing)

    signals, mask, _, spacing, details = calculate(raw, out, extra_fit=extra_fit)
    original_images = {name: as_image(mask, signals[name])
                       for name in ('nonlinear', 'reference12', *METHODS)}
    rois, _, screen = select(original_images, mask)
    if not rois:
        raise ValueError('No ROIs reproduced by the original exploratory selection')
    panels = {name: as_image(mask, signals[name]) for name in
              ('reference_fit12', 'corrected4', 'corrected_zero', 'linear_drift')}
    np.savez_compressed(out / 'drift-composite-maps.npz', mask=mask, spacing=spacing, **panels)
    diagnostics = dict(rois=rois, roi_source_entry=ROI_SOURCE, roi_screening=screen,
                       linear_drift_folds=details['linear_drift_folds'],
                       block_midpoints_elapsed_s=details['block_midpoints_elapsed_s'],
                       reference='All twelve measured phases, nonlinear fit with the cross-fitted ten-cycle slope held fixed.',
                       correction='Midpoint correction calibrated on the ten cycles excluding ±90°. Both N=2 inversions use the same corrected pair.',
                       coverage={name: int(np.isfinite(values).sum()) for name, values in panels.items()})
    (out / 'drift-composite-fit.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
