"""Refit Vol02 from raw data; compare fits inside an external HD-BET mask."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_3d import (BASELINE_BANDS, SAGITTAL_SHIFT, calibrate, combine,
                                         fit_volume, prep, raw_signal_screen, scout_planes, select_rois)
from vol02_mask_grid import load_mask
from vol02_volume_recon import read_geometry

METHODS = ('phase4', 'dual_zero', 'dual_known')


def main():
    torch.set_num_threads(1)
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    raw = Path(inputs['observations'])
    config, geometry = read_geometry(raw)
    shape = tuple(config['native'][axis] for axis in config['order'])
    brain = load_mask(inputs['brain-mask'], geometry, shape)
    combined, geometry, timing = combine(raw)
    spacing = np.array(geometry['spacing_mm'])
    foreground = prep(combined)
    coords = np.argwhere(foreground)
    blocks = np.floor(coords * spacing / 30).astype(int)
    folds = (blocks[:, 0] + 2 * blocks[:, 1] + 3 * blocks[:, 2]) % 4
    sign, _, drift = calibrate(combined, coords, folds, timing)
    display_fits = fit_volume(combined, coords, folds, timing, sign, drift)
    signal_core, _ = raw_signal_screen(combined, foreground, spacing)
    rois, _ = select_rois(display_fits, foreground, spacing, signal_core,
                         reference_range=(40., 120.), target_bands=BASELINE_BANDS)
    planes = scout_planes(foreground, rois, spacing)
    sagittal = next(plane for plane in planes if plane['name'] == 'sagittal')
    axis = sagittal['axis']
    direction = 1 if sagittal['index'] >= (brain.shape[axis] - 1) / 2 else -1
    sagittal['index'] += direction * SAGITTAL_SHIFT
    if not 0 <= sagittal['index'] < brain.shape[axis]:
        raise ValueError('Sagittal offset leaves the acquired grid')
    del display_fits
    estimates = fit_volume(combined, coords, folds, timing, sign, drift,
                           apply_drift=False, include_varpro=True)
    fitted = ('varpro4', *METHODS)
    valid = {name: np.isfinite(estimates[name]) for name in fitted}
    common = brain & np.logical_and.reduce(list(valid.values()))
    if not common.any():
        raise ValueError('No brain voxels have finite estimates for all four fits')
    info = dict(reference='N=4 VARPRO from the same acquisition', drift_correction=False, tv=False,
                voxel_selection='HD-BET mask intersected with finite T2 fits for all four methods; no additional T2 range or cutoff',
                sign='phase-based estimate minus N=4 VARPRO, in ms',
                brain_mask_voxels=int(brain.sum()), common_voxels=int(common.sum()),
                nonfinite_within_brain={name: int(np.count_nonzero(brain & ~valid[name])) for name in fitted},
                planes=planes, spacing_mm=spacing.tolist())
    reference = estimates['varpro4'][common].astype(np.float64)
    arrays = {key: estimates[key][common].astype(np.float64) - reference for key in METHODS}
    arrays.update({f"mask_{spec['name']}": np.take(brain, spec['index'], axis=spec['axis']) for spec in planes})
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    np.savez_compressed(output / 'vol02-brain-agreement.npz', **arrays,
                        metadata=np.array(json.dumps(info, allow_nan=False)))


if __name__ == '__main__':
    main()
