"""Replot the selected measured voxel and archived raw/corrected T2 maps."""
import json

import numpy as np

from figure_io import FigureRun

BATCH_STYLES = (("#0072B2", "o"), ("#009E73", "s"), ("#8C6BB1", "^"), ("#808080", "D"))
VIEWS = ("raw", "corrected")


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    records = json.loads(run.inputs["voxels"].read_text(encoding="utf-8"))["examples"]
    if len(records) != 3 or {record["tbp"] for record in records} != {2, 4, 8}:
        raise ValueError("Expected one archived voxel example for each of TBP 2, 4 and 8")
    with np.load(run.inputs["panels"], allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files if "rounded_curve" not in key}
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 23, "axes.labelsize": 21,
                         "xtick.labelsize": 15, "ytick.labelsize": 15})
    fig = plt.figure(figsize=(24, 9.3))
    outer = fig.add_gridspec(1, 3, left=.048, right=.94, bottom=.085, top=.83, wspace=.14)
    cmap = plt.colormaps["inferno"].with_extremes(bad="black")
    summary = []
    map_axes = []
    for group, record in enumerate(records):
        tbp = record["tbp"]
        grid = outer[0, group].subgridspec(2, 2, wspace=.10, hspace=.30)
        locus = np.concatenate([data[f"tbp{tbp}_{view}_{kind}"]
                                for view in VIEWS for kind in ("points", "curve")])
        half = .625 * max(np.ptp(locus.real), np.ptp(locus.imag))
        real = (locus.real.min() + locus.real.max()) / 2
        imag = (locus.imag.min() + locus.imag.max()) / 2
        box = outer[0, group].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, .965, f"TBP {tbp}", ha="center", va="top", fontsize=29)
        for column, view in enumerate(VIEWS):
            axis = fig.add_subplot(grid[0, column])
            points = data[f"tbp{tbp}_{view}_points"]
            for batch, (color, marker) in enumerate(BATCH_STYLES):
                selected = points[data["batches"] == batch]
                axis.scatter(selected.real, selected.imag, color=color, marker=marker, s=28,
                             edgecolors="white", linewidths=.35, zorder=3)
            axis.set(aspect="equal", xlim=(real - half, real + half), ylim=(imag - half, imag + half),
                     xlabel="Real Signal", ylabel="Imaginary Signal" if column == 0 else "")
            axis.set_title("Uncorrected" if view == "raw" else "Corrected", pad=26)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.tick_params(axis="y", labelleft=column == 0)
            axis.grid(alpha=.2)
            estimate = record[f"{view}_phase_t2_ms"]
            axis.text(.5, 1.025, f"$T_2 = {estimate:.1f}$ ms", transform=axis.transAxes,
                      ha="center", va="bottom", fontsize=16)
            axis = fig.add_subplot(grid[1, column])
            map_axes.append(axis)
            values = np.where(data["display_labels"] > 0, data[f"tbp{tbp}_{view}_map_ms"], np.nan)
            image = axis.imshow(values, cmap=cmap, vmin=0, vmax=150, interpolation="nearest")
            axis.set(xlim=(20, 110), ylim=(110, 20), xticks=[], yticks=[])
            axis.plot(record["column"], record["row"], "s", ms=9, mfc="none", mec="#0072B2", mew=1.8)
            summary.append((tbp, view, record["row"], record["column"], estimate))
    fig.canvas.draw()
    box = map_axes[0].get_position()
    bar_axis = fig.add_axes([.95, box.y0, .009, box.height])
    fig.colorbar(image, cax=bar_axis, label=r"$T_2$ (ms)", ticks=range(0, 151, 25))
    handles = [Line2D([], [], ls="", marker=marker, color=color, label=f"Batch {batch}")
               for batch, (color, marker) in enumerate(BATCH_STYLES, start=1)]
    handles.append(Line2D([], [], ls="", marker="s", mfc="none", mec="#0072B2",
                          label="Selected voxel"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    run.export(fig, "figure_phase_correction_scatter_tbp")
    run.table("selected_voxel.csv", ["tbp", "view", "row_zero_based", "column_zero_based", "t2_ms"], summary)
    run.provenance(method="Redraw archived scatter-only measured panels",
                   map_limits_ms=[0, 150], batch_count=4, refit=False)


if __name__ == "__main__":
    main()
