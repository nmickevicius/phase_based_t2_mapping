"""Render an uncorrected dual-cycle comparison with anatomical ROI means."""
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun
from render_brain_v02_slice96 import DUAL, draw

STEM = "vol02_slice96_dual_pc_roi"
STYLE = {"GM": ("#B34E00", "o", "Cortical gray matter"), "WM": ("#00738A", "s", "White matter")}


def summarize(data):
    rows = []
    x_map, y_map = data["phase"], data["dual12"]
    valid = np.isfinite(x_map) & np.isfinite(y_map)
    keys = ("labels", "tissues", "descriptions", "center_rows", "center_cols", "radii", "roi_masks")
    for label, tissue, name, row, col, radius, roi in zip(*(data[key] for key in keys), strict=True):
        paired = valid & roi
        x_values, y_values = x_map[paired], y_map[paired]
        count = len(x_values)
        measures = (float(x_values.mean()), float(x_values.std(ddof=1)),
                    float(y_values.mean()), float(y_values.std(ddof=1))) if count >= 2 else (None,) * 4
        rows.append((label, tissue, name, row, col, radius, int(roi.sum()), count, *measures))
    return rows


def scatter_panel(rows, axis):
    shown = [row for row in rows if row[7] >= 2]
    if not shown:
        raise ValueError("No anatomical ROI contains at least two paired valid estimates")
    low = min(0, *(min(row[8] - row[9], row[10] - row[11]) for row in shown))
    high = max(200, *(max(row[8] + row[9], row[10] + row[11]) for row in shown))
    limits = (25 * np.floor(low / 25), 25 * np.ceil(high / 25))
    axis.plot(limits, limits, ":", color="#666666", label="Identity", zorder=1)
    seen = set()
    offsets = {"CG1": (-10, 11), "CG2": (10, 11), "CG3": (12, -4),
               "WM1": (-10, -11), "WM2": (12, 2), "WM3": (9, -9)}
    for label, tissue, _, _, _, _, _, _, x, x_sd, y, y_sd in shown:
        color, marker, tissue_name = STYLE[tissue]
        axis.errorbar(x, y, xerr=x_sd, yerr=y_sd, color=color, fmt=marker, capsize=3,
                      markersize=6, alpha=.9, label=tissue_name if tissue not in seen else None)
        seen.add(tissue)
        offset = offsets[label]
        axis.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=10,
                      ha="right" if offset[0] < 0 else "left", va="center", color=color)
    axis.set(xlim=limits, ylim=limits, xlabel=r"N=12 $T_2$ (ms)", ylabel=r"N=2 $T_2$ (ms)",
             title=r"ROI mean $\pm$ SD")
    axis.set_box_aspect(1)
    axis.set_axisbelow(True)
    axis.grid(alpha=.35, linewidth=.7)
    axis.legend(loc="best", fontsize=12)


def overlay(run, data):
    from matplotlib import pyplot as plt

    rms, spacing = data["rms"], data["spacing_mm"]
    fig, axis = plt.subplots(figsize=(8, 8), layout="constrained")
    positive = rms[np.isfinite(rms) & (rms > 0)]
    axis.imshow(rms, cmap="gray", interpolation="nearest", vmin=0,
                vmax=np.quantile(positive, .99), aspect=spacing[0] / spacing[1])
    for label, tissue, row, col, radius, roi in zip(data["labels"], data["tissues"], data["center_rows"],
                                                   data["center_cols"], data["radii"], data["roi_masks"], strict=True):
        color = "orange" if tissue == "GM" else "cyan"
        axis.contour(roi.astype(float), levels=[.5], colors=[color], linewidths=1.5)
        axis.text(col + radius + 2, row, label, color=color, va="center", fontsize=13)
    axis.set(xlabel="Column (zero-based)", ylabel="Row (zero-based)")
    run.export(fig, "vol02_slice96_roi_overlay")


def main():
    run = FigureRun()
    with np.load(run.inputs["maps"], allow_pickle=False) as data:
        rows = summarize(data)
        run.table(f"{STEM}_summary.csv", ("roi", "tissue", "visual_label", "center_row_0", "center_column_0",
                  "radius_voxels", "roi_voxels", "paired_voxels", "n12_mean_ms", "n12_sd_ms", "n2_mean_ms",
                  "n2_sd_ms"), rows)
        draw(run, data, DUAL, 2, (15, 8), True, STEM, scatter=True,
             scatter_drawer=lambda _run, axis, _maps, _stem: scatter_panel(rows, axis))
        overlay(run, data)


if __name__ == "__main__":
    main()
