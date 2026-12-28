"""Search measured Vol02 slice 96 for compact, low-spread T2 ROIs."""
import csv
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.ndimage import distance_transform_edt

from calculate_brain_v02_roi_comparison import ROIS, calculate_maps, roi_disks
from calculate_brain_v02_slice96 import MAX_T2_MS

RADIUS = 2
TARGET_MS = 100
MAX_SPREAD_MS = 20
MAX_CANDIDATES = 5
FIELDS = ("roi", "status", "center_row_0", "center_column_0", "radius_voxels", "roi_voxels",
          "paired_voxels", "n12_mean_ms", "n12_sd_ms", "n2_mean_ms", "n2_sd_ms", "eligible")


def select(t2, rms, mask):
    old_masks = roi_disks(mask.shape, ROIS)
    avoid = np.any(old_masks, axis=0)
    distance = distance_transform_edt(mask)
    offsets = np.argwhere(roi_disks((5, 5), ((None, None, None, 2, 2, RADIUS),))[0]) - 2
    reference, dual = t2["phase"], t2["dual12"]
    paired = mask & np.isfinite(reference) & np.isfinite(dual) & (reference > 0) & (dual > 0)
    low_signal, high_signal = np.quantile(rms[mask], [.10, .95])
    candidates = []
    for row, col in np.argwhere((distance >= 3) & (distance <= 12)):
        if not (RADIUS <= row < mask.shape[0] - RADIUS and RADIUS <= col < mask.shape[1] - RADIUS):
            continue
        coordinates = tuple((offsets + [row, col]).T)
        if avoid[coordinates].any() or not paired[coordinates].all():
            continue
        n12, n2 = reference[coordinates], dual[coordinates]
        if n12.min() < 50 or n12.max() > 160 or n2.max() >= MAX_T2_MS:
            continue
        mean12, sd12 = float(n12.mean()), float(n12.std(ddof=1))
        mean2, sd2 = float(n2.mean()), float(n2.std(ddof=1))
        if not (80 <= mean12 <= 120 and sd12 <= 30
                and low_signal <= np.median(rms[coordinates]) <= high_signal):
            continue
        score = abs(mean12 - TARGET_MS) + sd2
        candidates.append((sd2 > MAX_SPREAD_MS, score, int(row), int(col), mean12, sd12, mean2, sd2))
    selected = []
    selected_masks = []
    for above, _, row, col, mean12, sd12, mean2, sd2 in sorted(candidates):
        if any((row - item[2])**2 + (col - item[3])**2 < 10**2 for item in selected):
            continue
        label = f"C{len(selected) + 1}"
        selected.append((label, "peripheral candidate", row, col, RADIUS, len(offsets),
                         len(offsets), mean12, sd12, mean2, sd2, not above))
        selected_masks.append(roi_disks(mask.shape, ((label, None, None, row, col, RADIUS),))[0])
        if len(selected) == MAX_CANDIDATES:
            break
    for (label, tissue, _, row, col, radius), roi in zip(ROIS, old_masks, strict=True):
        if tissue != "WM":
            continue
        common = roi & np.isfinite(reference) & np.isfinite(dual)
        n12, n2 = reference[common], dual[common]
        details = (float(n12.mean()), float(n12.std(ddof=1)), float(n2.mean()),
                   float(n2.std(ddof=1))) if common.sum() >= 2 else (None,) * 4
        selected.append((label, "unchanged white-matter ROI", row, col, radius, int(roi.sum()),
                         int(common.sum()), *details, None))
        selected_masks.append(roi)
    return selected, np.stack(selected_masks), len(candidates), sum(not entry[0] for entry in candidates)


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    t2, rms, mask, spacing = calculate_maps(Path(inputs["observations"]), output)
    rows, roi_masks, screened, passed = select(t2, rms, mask)
    np.savez_compressed(output / "roi-search-maps.npz", **t2, rms=rms, spacing_mm=spacing,
                        roi_masks=roi_masks)
    with (output / "roi-search-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"{passed} of {screened} screened candidate centers meet the N=2 spread criterion "
          f"of {MAX_SPREAD_MS} ms before spatial deduplication.")


if __name__ == "__main__":
    main()
