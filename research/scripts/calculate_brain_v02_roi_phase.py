"""Compare the proposed phase offset on the same measured Vol02 ROIs."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.ndimage import distance_transform_edt

from calculate_brain_v02_dual_diagnosis import calculate
from calculate_brain_v02_roi_comparison import ROIS, roi_disks

RADIUS = 2
METHODS = ('baseline', 'held_pair_out', 'phase_corrected')
MAX_GAP = 10
MAX_SD = 20


def as_image(mask, values, fill=np.nan):
    image = np.full(mask.shape, fill, dtype=float)
    image[mask] = values
    return image


def spaced(ordered, limit=None):
    selected = []
    for item in ordered:
        if all((item['row'] - other['row'])**2 + (item['column'] - other['column'])**2 >= 100
               for other in selected):
            selected.append(item)
            if limit is not None and len(selected) >= limit:
                break
    return selected


def summarize_roi(row, column, radius, region, images):
    common = region & np.logical_and.reduce([np.isfinite(image) for image in images.values()])
    measured = {name: image[common] for name, image in images.items()}
    result = dict(row=int(row), column=int(column), radius=radius,
                  voxels=int(region.sum()), common_voxels=int(common.sum()),
                  coverage={name: int((region & np.isfinite(image)).sum()) for name, image in images.items()})
    if common.sum() < 2:
        return dict(result, reference_mean=None, reference_sd=None, methods={})
    reference = measured['reference12']
    mean = float(reference.mean())
    metrics = {}
    for method in METHODS:
        values = measured[method]
        bias = float(values.mean()) - mean
        spread = float(values.std(ddof=1))
        metrics[method] = dict(mean=float(values.mean()), sd=spread, bias=bias,
                               voxel_rmse=float(np.sqrt(np.mean((values - reference)**2))),
                               qualifies=bool(common.sum() == region.sum() and abs(bias) <= MAX_GAP
                                              and spread <= MAX_SD and 90 <= mean <= 110))
    return dict(result, reference_mean=mean, reference_sd=float(reference.std(ddof=1)), methods=metrics)


def select_rois(signals, mask, rms, calibration):
    images = {key: as_image(mask, signals[key]) for key in ('reference12', *METHODS)}
    reference = images['reference12']
    distance = distance_transform_edt(mask)
    old_masks = roi_disks(mask.shape, ROIS)
    avoid = np.any(old_masks, axis=0)
    low_signal, high_signal = np.quantile(rms[mask], [.10, .95])
    screened = []
    offsets = np.argwhere(roi_disks((5, 5), (('', '', '', 2, 2, RADIUS),))[0]) - 2
    for row, column in np.argwhere((distance >= 3) & (distance <= 12)):
        if not (RADIUS <= row < mask.shape[0] - RADIUS and RADIUS <= column < mask.shape[1] - RADIUS):
            continue
        indices = tuple((offsets + [row, column]).T)
        t2 = reference[indices]
        if (avoid[indices].any() or not np.isfinite(t2).all() or t2.min() < 50 or t2.max() > 160
                or not 90 <= t2.mean() <= 110 or t2.std(ddof=1) > 30
                or not low_signal <= np.median(rms[indices]) <= high_signal):
            continue
        region = roi_disks(mask.shape, (('', '', '', row, column, RADIUS),))[0]
        item = summarize_roi(row, column, RADIUS, region, images)
        screened.append(dict(item, selection_mean=float(t2.mean())))
    neutral = spaced(sorted(screened, key=lambda item: (abs(item['selection_mean'] - 100),
                                                        item['row'], item['column'])))
    available = [item for item in screened if item['common_voxels'] == item['voxels']]
    def rank(item):
        return min((not result['qualifies'], abs(result['bias']) + result['sd'], method)
                   for method, result in item['methods'].items() if method != 'baseline')

    ranked = spaced(sorted(available, key=lambda item: (*rank(item)[:2],
                                                        abs(item['selection_mean'] - 100),
                                                        item['row'], item['column'])), limit=5)
    candidates = [dict(item, roi=f'C{index}', best_variant=rank(item)[2])
                  for index, item in enumerate(ranked, 1)]
    white_matter = [dict(summarize_roi(row, column, radius, region, images), roi=label)
                    for (label, tissue, _, row, column, radius), region in zip(ROIS, old_masks, strict=True)
                    if tissue == 'WM']
    matched = [item for item in neutral if item['common_voxels'] == item['voxels']]
    agreement = {}
    for method in METHODS:
        biases = np.array([item['methods'][method]['bias'] for item in matched])
        agreement[method] = dict(rois=len(matched), mean_bias=float(biases.mean()) if matched else None,
                                 mae=float(np.abs(biases).mean()) if matched else None,
                                 rmse=float(np.sqrt(np.mean(biases**2))) if matched else None,
                                 qualifying_screen_centers=sum(item['methods'][method]['qualifies']
                                                               for item in available))
    summary = dict(candidates=candidates, retained_white_matter=white_matter, neutral_rois=neutral,
                   screened_centers=len(screened), complete_centers=len(available),
                   neutral_centers=len(neutral), neutral_complete_centers=len(matched),
                   agreement=agreement, calibration=calibration)
    return summary


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    signals, mask, rms, spacing, calibration = calculate(Path(inputs['observations']), output)
    summary = select_rois(signals, mask, rms, calibration)
    (output / 'roi-phase-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                                    encoding='utf-8')
    panels = {name: as_image(mask, signals[name])
              for name in ('reference12', 'reference4', 'zero', 'phase_corrected')}
    np.savez_compressed(output / 'roi-phase-maps.npz', rms=rms, spacing=spacing,
                        mask=mask, **panels)


if __name__ == '__main__':
    main()
