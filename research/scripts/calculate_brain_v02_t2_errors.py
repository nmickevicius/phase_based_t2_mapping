"""Refit Vol02 and quantify full fit-foreground agreement with the figure's N=12 map."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_3d import calibrate, fit_volume, prep
from vol02_volume_recon import combine

METHODS = {
    'phase4': 'N=4',
    'dual_zero': 'N=2 (theta=0)',
    'dual_known': 'N=2 (estimated theta; figure label Known theta)',
}
REFERENCE_LIMIT_MS = 200.0


def metrics(estimate, reference, eligible_count):
    count = int(reference.size)
    result = dict(paired_voxels=count, excluded_eligible_voxels=eligible_count - count,
                  eligible_fraction=count / eligible_count, mape_percent=None, rmse_ms=None)
    if count:
        reference = reference.astype(np.float64)
        error = estimate.astype(np.float64) - reference
        result['mape_percent'] = float(100 * np.mean(np.abs(error) / reference))
        result['rmse_ms'] = float(np.sqrt(np.mean(np.square(error))))
    return result


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ['STILLTEX_INPUTS']).items()}
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    raw = inputs['observations']

    torch.set_num_threads(1)
    combined, geometry, timing = combine(raw)
    foreground = prep(combined)
    coords = np.argwhere(foreground)
    blocks = np.floor(coords * np.asarray(geometry['spacing_mm']) / 30).astype(int)
    folds = (blocks[:, 0] + 2 * blocks[:, 1] + 3 * blocks[:, 2]) % 4
    sign, _, drift = calibrate(combined, coords, folds, timing)
    volumes = fit_volume(combined, coords, folds, timing, sign, drift, apply_drift=False)
    del combined

    reference = volumes['reference12']
    ref_valid = np.isfinite(reference) & (reference > 0)
    eligible = foreground & ref_valid & (reference < REFERENCE_LIMIT_MS)
    eligible_count = int(eligible.sum())
    if not eligible_count:
        raise ValueError('No fit-foreground voxels have a finite N=12 T2 strictly between 0 and 200 ms')

    paired = {name: eligible & np.isfinite(volumes[name]) for name in METHODS}
    common = np.logical_and.reduce(list(paired.values()))
    report = dict(
        comparison='Full fit-foreground agreement with the shared-data N=12 reference; not absolute accuracy',
        figure_entry='37be465c-c194-49cd-be16-49401d206616',
        branch='No linear phase-drift correction; theta estimated from complementary cycles where used',
        eligibility='Original fit foreground across the full volume, without an anatomical brain mask, and finite reference T2 with 0 < T2 < 200 ms',
        primary='Paired finite voxels separately for each method; no threshold on estimated T2 beyond the original fit validity rules',
        sensitivity='Common subset of eligible voxels with all three estimates finite',
        mape_definition='100 * mean(abs(estimate_ms - reference_ms) / reference_ms)',
        rmse_definition='sqrt(mean((estimate_ms - reference_ms)^2))',
        volume_shape=list(foreground.shape), axis_order=geometry['axis_order'], spacing_mm=geometry['spacing_mm'],
        anatomical_scope="Not brain-only; eligible foreground may include scalp and other nonbrain tissue",
        fit_foreground_voxels=int(foreground.sum()),
        foreground_voxels_without_positive_finite_reference=int((foreground & ~ref_valid).sum()),
        foreground_voxels_with_reference_at_or_above_200_ms=int((foreground & ref_valid & (reference >= REFERENCE_LIMIT_MS)).sum()),
        eligible_voxels=eligible_count, common_paired_voxels=int(common.sum()),
        methods=[dict(method=label, method_key=name,
                      method_specific=metrics(volumes[name][paired[name]], reference[paired[name]], eligible_count),
                      common_voxels=metrics(volumes[name][common], reference[common], eligible_count))
                 for name, label in METHODS.items()],
    )
    (out / 'vol02-fit-foreground-t2-error-summary.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
