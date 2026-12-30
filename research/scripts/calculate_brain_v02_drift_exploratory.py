"""Exploratory T2-targeted ROIs against the pair-excluded nonlinear drift fit."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.ndimage import distance_transform_edt

from calculate_brain_v02_linear_drift import (
    METHODS, TR, MAX_T2_MS, as_image, block_times, calculate, fit_drift,
)

TARGETS = {50: 12, 100: 20}
RADIUS = 2
BUFFER = 2
LONG_T2_MS = 180
PER_TARGET = 4


def select(images, mask):
    reference = images['nonlinear']
    corrected = images['linear_drift']
    common = np.logical_and.reduce([np.isfinite(images[key]) for key in ('nonlinear', *METHODS)])
    brainlike = (mask & np.isfinite(reference) & (reference < LONG_T2_MS)
                 & np.isfinite(images['reference12']) & (images['reference12'] < LONG_T2_MS))
    distance = distance_transform_edt(np.pad(brainlike, 1))[1:-1, 1:-1]
    safe = distance > BUFFER
    rr, cc = np.ogrid[-RADIUS:RADIUS+1, -RADIUS:RADIUS+1]
    offsets = np.argwhere(rr**2 + cc**2 <= RADIUS**2) - RADIUS
    candidates = {target: [] for target in TARGETS}
    centre_ok = distance > BUFFER + RADIUS
    for row, column in np.argwhere(centre_ok):
        loc = tuple((offsets + [row, column]).T)
        if not (safe[loc] & common[loc]).all():
            continue
        ref, pair = reference[loc], corrected[loc]
        mean_ref, mean_pair = float(ref.mean()), float(pair.mean())
        sd_ref, sd_pair = float(ref.std(ddof=1)), float(pair.std(ddof=1))
        rmse = float(np.sqrt(np.mean((pair - ref)**2)))
        for target, tolerance in TARGETS.items():
            if max(abs(mean_ref - target), abs(mean_pair - target)) > tolerance:
                continue
            score = rmse + sd_pair + .5 * sd_ref + .5 * abs(mean_ref - target)
            candidates[target].append(dict(target_ms=target, row=int(row), column=int(column),
                                           radius=RADIUS, score_ms=score, selection_rmse_ms=rmse,
                                           selection_pair_sd_ms=sd_pair, selection_reference_sd_ms=sd_ref))
    selected = []
    for target in sorted(TARGETS, key=lambda value: (len(candidates[value]), value)):
        ordered = sorted(candidates[target], key=lambda item: (item['score_ms'], item['row'], item['column']))
        count = 0
        for item in ordered:
            if any((item['row'] - prior['row'])**2 + (item['column'] - prior['column'])**2
                   <= (2 * RADIUS + 1)**2 for prior in selected):
                continue
            count += 1
            selected.append(dict(item, roi=f'{target}-{count}'))
            if count == PER_TARGET:
                break
    selected.sort(key=lambda item: item['target_ms'])
    screening = dict(target_windows_ms={target: [target - width, target + width]
                                        for target, width in TARGETS.items()},
                     candidates={key: len(values) for key, values in candidates.items()},
                     selected={target: sum(item['target_ms'] == target for item in selected)
                               for target in TARGETS}, requested_per_target=PER_TARGET,
                     exclusion_buffer_voxels=BUFFER, long_t2_exclusion_ms=LONG_T2_MS,
                     roi_radius_voxels=RADIUS,
                     selection='Both means must meet target window; rank by RMSE + pair SD + 0.5 fit SD + 0.5 absolute fit mean deviation from target. Non-overlapping disks with a gap; no threshold relaxation.',
                     limitation='Long T2, invalid fits, and foreground-edge exclusion are CSF proxies, not anatomical segmentation. Selection favors agreement and low spread by design; not validation or a noise measurement.')
    return selected, mask & ~safe, screening


def main():
    raw = Path(json.loads(os.environ['STILLTEX_INPUTS'])['observations'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    timing = block_times(raw)

    def extra_fit(signals, details, angles, mask, initial, valid):
        decay = fit_drift(signals, details, angles, mask, initial, valid, timing)
        nonlinear = np.full_like(decay, np.nan)
        interior = (decay > .001 + 1e-8) & (decay < .9999 - 1e-8)
        nonlinear[interior] = -1e3 * TR / np.log(decay[interior])
        signals['nonlinear'] = np.where(nonlinear <= MAX_T2_MS, nonlinear, np.nan)

    signals, mask, rms, spacing, details = calculate(raw, output, extra_fit=extra_fit)
    images = {key: as_image(mask, signals[key]) for key in ('nonlinear', 'reference12', *METHODS)}
    rois, excluded, screening = select(images, mask)
    details.pop('roi_provenance', None)
    details.pop('prior_roi_composite_entry', None)
    details.update(rois=rois, roi_screening=screening,
                   reference='Direct nonlinear fit T2=-TR/log(E2), using the ten cycles other than ±90° and the same fitted drift as the corrected pair inversion.')
    np.savez_compressed(output / 'drift-exploratory-maps.npz', mask=mask, spacing=spacing,
                        rms=rms, excluded=excluded, **images)
    (output / 'drift-exploratory-fit.json').write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
