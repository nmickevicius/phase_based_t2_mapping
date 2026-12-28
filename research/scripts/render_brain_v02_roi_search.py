"""Show candidate and retained white-matter ROIs on the measured slice."""
import csv
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun
from render_brain_v02_slice96 import DUAL, draw

STEM = "vol02_slice96_roi_search"
COLORS = {"True": "#aa4100", "False": "#757575", "": "#006b82"}
GROUPS = {"True": "Low-spread candidate", "False": "Above spread threshold", "": "Retained WM"}


def scatter(axis, rows):
    shown = [item for item in rows if item["n12_mean_ms"]]
    high = max([200] + [float(item[f"{fit}_mean_ms"]) + float(item[f"{fit}_sd_ms"])
                        for item in shown for fit in ("n12", "n2")])
    high = 25 * np.ceil(high / 25)
    axis.plot([0, high], [0, high], ":", label="Identity", color=".5")
    seen = set()
    for item in shown:
        group = item["eligible"]
        mean12, sd12, mean2, sd2 = (float(item[key]) for key in
                                   ("n12_mean_ms", "n12_sd_ms", "n2_mean_ms", "n2_sd_ms"))
        axis.errorbar(mean12, mean2, xerr=sd12, yerr=sd2, fmt="s" if not group else "o",
                      color=COLORS[group], capsize=3, label=GROUPS[group] if group not in seen else None)
        seen.add(group)
        axis.annotate(item["roi"], (mean12, mean2), xytext=(5, 5), textcoords="offset points",
                      fontsize=9, color=COLORS[group])
    axis.set(xlim=(0, high), ylim=(0, high), xlabel=r"N=12 $T_2$ (ms)", ylabel=r"N=2 $T_2$ (ms)",
             title=r"ROI mean $\pm$ SD")
    axis.set_box_aspect(1)
    axis.grid(alpha=.3)
    axis.legend(loc="best", fontsize=10)


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt

    with run.inputs["summary"].open(encoding="utf-8", newline="") as handle:
        table = csv.DictReader(handle)
        rows = list(table)
        run.table(f"{STEM}.csv", table.fieldnames, [item.values() for item in rows])
    with np.load(run.inputs["maps"], allow_pickle=False) as data:
        rms, spacing = data["rms"], data["spacing_mm"]
        fig, axis = plt.subplots(figsize=(8, 8), layout="constrained")
        axis.imshow(rms, cmap="gray", interpolation="nearest", vmin=0,
                    vmax=np.quantile(rms[np.isfinite(rms) & (rms > 0)], .99),
                    aspect=spacing[0] / spacing[1])
        for item, roi in zip(rows, data["roi_masks"], strict=True):
            group = item["eligible"]
            color = {"True": "orange", "False": "lightgray", "": "cyan"}[group]
            axis.contour(roi, levels=[.5], colors=[color], linewidths=1.3)
            axis.text(int(item["center_column_0"]) + int(item["radius_voxels"]) + 2,
                      int(item["center_row_0"]), item["roi"], color=color, va="center", fontsize=11,
                      bbox={"facecolor": "black", "alpha": .65, "edgecolor": "none", "pad": 1})
        axis.set(xlabel="Column (zero-based)", ylabel="Row (zero-based)")
        run.export(fig, f"{STEM}_overlay")
        draw(run, data, DUAL, 2, (15, 8), True, STEM, scatter=True,
             scatter_drawer=lambda _run, axis, _maps, _stem: scatter(axis, rows))


if __name__ == "__main__":
    main()
