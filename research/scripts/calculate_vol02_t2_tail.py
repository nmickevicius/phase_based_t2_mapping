"""Quantify high-estimate tails in the Vol02 no-drift fit foreground."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_3d import MAX_T2_MS, calibrate, fit_volume, prep
from calculate_brain_v02_t2_errors import METHODS, REFERENCE_LIMIT_MS, metrics
from vol02_volume_recon import combine

CEILINGS_MS = (200, 250, 275, 300, 500)
PRIMARY_CEILING_MS = 300
QUANTILES = (50, 90, 95, 99, 100)
ERROR_BANDS_MS = (10, 25, 50)


def fraction(part, total):
    return float(part / total) if total else None


def percentiles(values):
    if not values.size:
        return None
    return {str(p): float(v) for p, v in zip(QUANTILES, np.percentile(values, QUANTILES))}


def distribution(estimate, reference):
    error = estimate - reference
    absolute = np.abs(error)
    relative = absolute / reference
    squared = np.square(error)
    summary = dict(
        estimate_ms_percentiles=percentiles(estimate),
        absolute_error_ms_percentiles=percentiles(absolute),
        median_signed_error_ms=float(np.median(error)) if error.size else None,
        within_error_band_fraction={str(ms): fraction(np.count_nonzero(absolute <= ms), error.size)
                                    for ms in ERROR_BANDS_MS},
        positive_error_squared_error_fraction=fraction(squared[error > 0].sum(), squared.sum()),
    )
    summary['high_estimate_tail'] = []
    for ceiling in CEILINGS_MS:
        high = estimate > ceiling
        count = int(high.sum())
        summary['high_estimate_tail'].append(dict(
            ceiling_ms=ceiling,
            high_estimate_voxels=count,
            fraction_of_pairs=fraction(count, error.size),
            fraction_of_sum_squared_error=fraction(squared[high].sum(), squared.sum()),
            fraction_of_sum_absolute_percent_error=fraction(relative[high].sum(), relative.sum()),
        ))
    return summary


def summarize(estimate, reference, selection, eligible_count):
    return metrics(estimate[selection], reference[selection], eligible_count)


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
    reference = reference_map[eligible].astype(np.float64)
    eligible_count = int(reference.size)
    if not eligible_count:
        raise ValueError('No eligible no-drift N=12 reference voxels')
    estimates = {key: volumes[key][eligible].astype(np.float64) for key in METHODS}
    finite = {key: np.isfinite(values) for key, values in estimates.items()}
    common = np.logical_and.reduce(list(finite.values()))
    common_capped = {ceiling: common & np.logical_and.reduce([values <= ceiling for values in estimates.values()])
                     for ceiling in CEILINGS_MS}
    report = dict(
        baseline_entry='fe2d4ed8-0157-4c8b-a2db-c1a923dc059f',
        figure_entry='37be465c-c194-49cd-be16-49401d206616',
        scope='Full original fit foreground; no anatomical brain mask; no linear phase-drift correction',
        eligibility='Finite positive N=12 reference strictly below 200 ms; nonbrain tissue may be included',
        original_fit_ceiling_ms=MAX_T2_MS,
        primary_sensitivity_ceiling_ms=PRIMARY_CEILING_MS,
        exploratory_ceilings_ms=list(CEILINGS_MS),
        censoring='Exclude finite estimates strictly above each ceiling; do not clip estimates or refit. Ceilings are exploratory, not physiological validity limits.',
        common_capped_definition='Same eligible voxels for every method: all three fits finite and at or below the ceiling',
        summary='Descriptive agreement with a shared-data reference; no hypothesis tests',
        eligible_voxels=eligible_count,
        common_baseline_voxels=int(common.sum()),
        methods=[],
    )
    for key, label in METHODS.items():
        estimate = estimates[key]
        paired = finite[key]
        row = dict(method_key=key, method=label, censored=[])
        for name, selection in (('method_specific', paired), ('common', common)):
            row[f'baseline_{name}'] = summarize(estimate, reference, selection, eligible_count)
            row[f'distribution_{name}'] = distribution(estimate[selection], reference[selection])
        for ceiling in CEILINGS_MS:
            kept = paired & (estimate <= ceiling)
            row['censored'].append(dict(
                ceiling_ms=ceiling,
                method_specific=summarize(estimate, reference, kept, eligible_count),
                method_specific_removed_high=int(paired.sum() - kept.sum()),
                common=summarize(estimate, reference, common_capped[ceiling], eligible_count),
                common_removed_high_any_method=int(common.sum() - common_capped[ceiling].sum()),
            ))
        report['methods'].append(row)
    (out / 'vol02-t2-tail-summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
