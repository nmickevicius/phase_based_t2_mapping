"""Calculate common-voxel signed T2 error histograms from raw Scan04."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_3d import calibrate, fit_volume, prep
from calculate_brain_v02_t2_errors import METHODS, REFERENCE_LIMIT_MS, metrics
from vol02_volume_recon import combine

CUTOFF_MS = 250
BIN_WIDTH_MS = 5


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    torch.set_num_threads(1)
    combined, geometry, timing = combine(Path(inputs['observations']))
    foreground = prep(combined)
    coords = np.argwhere(foreground)
    blocks = np.floor(coords * np.asarray(geometry['spacing_mm']) / 30).astype(int)
    folds = (blocks[:, 0] + 2 * blocks[:, 1] + 3 * blocks[:, 2]) % 4
    sign, _, drift = calibrate(combined, coords, folds, timing)
    volumes = fit_volume(combined, coords, folds, timing, sign, drift, apply_drift=False)
    del combined

    reference_map = volumes['reference12']
    eligible = foreground & np.isfinite(reference_map) & (reference_map > 0) & (reference_map < REFERENCE_LIMIT_MS)
    common = eligible.copy()
    for key in METHODS:
        common &= np.isfinite(volumes[key]) & (volumes[key] <= CUTOFF_MS)
    count = int(common.sum())
    if not count:
        raise ValueError('No eligible voxels survived the common 250 ms cutoff')
    eligible_count = int(eligible.sum())
    reference = reference_map[common].astype(np.float64)
    edges = np.arange(-CUTOFF_MS, CUTOFF_MS + BIN_WIDTH_MS + 1, BIN_WIDTH_MS) - BIN_WIDTH_MS / 2
    methods = []
    for key, label in METHODS.items():
        estimate = volumes[key][common].astype(np.float64)
        error = estimate - reference
        counts, _ = np.histogram(error, bins=edges)
        if counts.sum() != count:
            raise ValueError(f'{key}: signed error outside the declared histogram bins')
        methods.append(dict(
            key=key, method=label, counts=counts.tolist(),
            median_error_ms=float(np.median(error)),
            signed_error_percentile_05_ms=float(np.percentile(error, 5)),
            signed_error_percentile_95_ms=float(np.percentile(error, 95)),
            fraction_within_10_ms=float(np.mean(np.abs(error) <= 10)),
            **metrics(estimate, reference, eligible_count),
        ))
    summary = dict(
        comparison_entry='3655710d-01f0-4e92-ae90-dfb557020959',
        scope='Original unmasked fit foreground; no linear phase-drift correction',
        difference='method minus N=12 reference T2 in ms',
        reference_limit_ms_exclusive=REFERENCE_LIMIT_MS, method_ceiling_ms_inclusive=CUTOFF_MS,
        eligible_voxels=eligible_count, common_voxels=count, bin_edges_ms=edges.tolist(), methods=methods,
    )
    (out / 'vol02-t2-histogram-counts.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
