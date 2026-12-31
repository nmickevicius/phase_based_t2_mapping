"""Render the batch comparisons without changing the underlying fits."""
import json
import sys

sys.dont_write_bytecode = True
import numpy as np

from analyze_slice_profile_tbp import analyze as analyze_tbp
from batch_fit_report import write_statistical_report
from batch_fit_stats import rank_batches, summarize_maps
from figure_io import FigureRun

NAMES = dict(phase="Phase-based", miracle="MIRACLE", varpro="VARPRO", planet="PLANET",
             slice_profile_fit="Slice Profile Fit", lore_gn="LORE-GN", oracle="ORACLE", svnn=r"SVNN$_{\rm complex}$")
STYLES = {8: ("#0072B2", "o"), 4: ("#B34E00", "s"), 2: ("#60499C", "^")}
ACCENT = "#0072B2"


def draw_scatter(fig, grid, rows, count, batch, *, annotate, compact=False):
    from matplotlib.lines import Line2D

    methods = [(method, title) for method, title in NAMES.items()
               if count != 4 or method != "planet"]
    for index, (method, title) in enumerate(methods):
        row_index, column_index = divmod(index, 4)
        axis = fig.add_subplot(grid[row_index, column_index])
        selected = [row for row in rows if row["n"] == count and row["batch"] == batch
                    and row["method"] == method and row["eligible"]]
        axis.plot([0, 400], [0, 400], ":", color="0.52", lw=1.4, zorder=0)
        for fit_index, (tbp, (color, marker)) in enumerate(STYLES.items()):
            points = [row for row in selected if row["tbp"] == tbp and np.isfinite(row["estimate_ms"])]
            if points:
                axis.errorbar([row["reference_ms"] for row in points], [row["estimate_ms"] for row in points],
                              xerr=[row["reference_sd_ms"] for row in points],
                              yerr=[row["pixel_sd_ms"] for row in points],
                              fmt=marker, color=color, ms=2.6 if compact else 5,
                              capsize=1.2 if compact else 2, elinewidth=.65 if compact else .8, alpha=.85)
            subset = [row for row in points if 0 <= row["reference_ms"] <= 400]
            x_values = np.asarray([row["reference_ms"] for row in subset])
            y_values = np.asarray([row["estimate_ms"] for row in subset])
            score = "n/a"
            if len(subset) >= 3 and np.ptp(x_values) > 0:
                slope, intercept = np.linalg.lstsq(np.column_stack([x_values, np.ones_like(x_values)]),
                                                   y_values, rcond=None)[0]
                axis.plot([0, 400], [intercept, slope * 400 + intercept], color=color,
                          lw=.85 if compact else 1.25, alpha=.8)
                if annotate and np.ptp(y_values) > 0:
                    total = np.sum((y_values - y_values.mean())**2)
                    residual = np.sum((y_values - (slope * x_values + intercept))**2)
                    score = f"{1 - residual / total:.2f}"
            if annotate:
                axis.text(.045, .97 - .104 * fit_index, rf"TBP {tbp}: $R^2$ = {score}",
                          transform=axis.transAxes, ha="left", va="top", color=color,
                          fontsize=8.5 if compact else 14, zorder=5)
        axis.set(xlim=(0, 400), ylim=(0, 400), xticks=[0, 200, 400], yticks=[0, 200, 400])
        axis.set_title(title, pad=4 if compact else 11, fontsize=10 if compact else None,
                       color=ACCENT if method == "phase" else "0.12")
        axis.tick_params(labelbottom=row_index == 1, labelleft=column_index == 0,
                         length=3 if compact else 4, pad=2 if compact else 5,
                         labelsize=8.5 if compact else 15)
        axis.set_aspect("equal", adjustable="box")
        axis.set_axisbelow(True)
        axis.grid(color="0.92", linewidth=.75)
        for name in ("top", "right"):
            axis.spines[name].set_visible(False)
        for name in ("bottom", "left"):
            axis.spines[name].set_color("0.64")
    handles = [Line2D([], [], color=color, marker=marker, label=rf"TBP ${tbp}$")
               for tbp, (color, marker) in STYLES.items()]
    handles.append(Line2D([], [], color="0.52", ls=":", label="Identity"))
    return handles


def scatter(run, rows, count, batch):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(18, 10.5))
    grid = fig.add_gridspec(2, 4, left=.105, right=.965, bottom=.135, top=.80,
                           wspace=.38, hspace=.40)
    handles = draw_scatter(fig, grid, rows, count, batch, annotate=(count, batch) == (8, 2))
    fig.text(.535, .958, rf"$N={count}$ phase cycles",
             ha="center", va="top", fontsize=28)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.535, .88), ncol=4,
               frameon=False, fontsize=17, columnspacing=2.3, handletextpad=.6)
    fig.text(.535, .055, r"Manufacturer reference $T_2$ (ms)", ha="center", va="center", fontsize=21)
    fig.text(.035, .465, r"Fitted vial mean $T_2$ (ms)", ha="center", va="center", rotation=90, fontsize=21)
    run.export(fig, f"scatter_batch{batch}_n{count}_all_tbp_linear")


def draw_maps(fig, grid, bar_box, fits, batch, *, compact=False):
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import StrMethodFormatter

    count_index = fits["counts"].tolist().index(8)
    batch_index = fits["batches"].tolist().index(batch)
    methods = fits["methods"].tolist()
    tbps = fits["tbps"].tolist()
    display = fits["display_labels"] > 0
    values = fits["t2_ms"][count_index, batch_index]
    rows, columns = np.nonzero(display)
    crop = (columns.min() - 3, columns.max() + 3, rows.max() + 3, rows.min() - 3)
    cmap = plt.colormaps["inferno"].with_extremes(bad="#101010")
    norm = LogNorm(vmin=5, vmax=1000)
    ticks = [5, 10, 20, 50, 100, 250, 500, 1000]
    for row_index, (tbp, tbp_maps) in enumerate(zip(tbps, values, strict=True)):
        for column_index, (method, map_values) in enumerate(zip(methods, tbp_maps, strict=True)):
            slot = grid[row_index, column_index]
            axis = fig.add_subplot(slot)
            axis.imshow(np.where(display, map_values, np.nan), cmap=cmap, norm=norm,
                        interpolation="nearest")
            axis.set(xlim=crop[:2], ylim=crop[2:], xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row_index == 0:
                title_size = 6.5 if compact and method == "slice_profile_fit" else (9 if compact else 19)
                axis.set_title(NAMES[method], fontsize=title_size, pad=4 if compact else 10,
                               color=ACCENT if method == "phase" else "0.12")
            if column_index == 0:
                box = slot.get_position(fig)
                fig.text(box.x0 - (.009 if compact else .017), (box.y0 + box.y1) / 2, rf"TBP ${tbp}$",
                         ha="right", va="center", fontsize=9 if compact else 20)
            if method == "phase":
                axis.add_patch(Rectangle((0, 0), 1, 1, transform=axis.transAxes, clip_on=False,
                                         fill=False, edgecolor=ACCENT, linewidth=1 if compact else 1.6))
    bar_axis = fig.add_axes(bar_box)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar_axis,
                       extend="both", ticks=ticks, format=StrMethodFormatter("{x:g}"))
    bar.minorticks_off()
    bar.set_label(r"$T_2$ (ms, log scale)", fontsize=9 if compact else 19, labelpad=4 if compact else 12)
    bar.ax.tick_params(labelsize=8.5 if compact else 16, pad=2 if compact else 5)


def maps(run, fits, batch):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(24, 10))
    grid = fig.add_gridspec(len(fits["tbps"]), len(fits["methods"]), left=.078, right=.914,
                           bottom=.09, top=.84, hspace=.17, wspace=.13)
    fig.text(.493, .956, r"$T_2$ maps across pulse time-bandwidth products", ha="center", fontsize=30)
    fig.text(.493, .908, r"$N=8$ phase cycles",
             ha="center", fontsize=20, color="0.36")
    draw_maps(fig, grid, [.932, .18, .011, .57], fits, batch)
    run.export(fig, "maps_all_tbp_n8_best_batch")


def combined(run, fits, rows, map_batch):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(7.5, 6.5))
    map_grid = fig.add_gridspec(len(fits["tbps"]), len(fits["methods"]), left=.077, right=.883,
                               bottom=.615, top=.955, hspace=.10, wspace=.12)
    scatter_grid = fig.add_gridspec(2, 4, left=.087, right=.968, bottom=.118, top=.557,
                                   hspace=.29, wspace=.22)
    draw_maps(fig, map_grid, [.898, .64, .013, .287], fits, map_batch, compact=True)
    handles = draw_scatter(fig, scatter_grid, rows, 8, 1, annotate=False, compact=True)
    fig.text(.528, .067, r"Manufacturer reference $T_2$ (ms)", ha="center", va="center", fontsize=10)
    fig.text(.025, .337, r"Fitted vial mean $T_2$ (ms)", ha="center", va="center", rotation=90, fontsize=10)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.528, .025), ncol=4,
               frameon=False, fontsize=9, columnspacing=1.4, handletextpad=.5)
    run.export(fig, "phantom_t2_combined_maps_scatter")


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.size": 18, "axes.titlesize": 21, "xtick.labelsize": 15, "ytick.labelsize": 15})
    metadata = json.loads(run.inputs["metadata"].read_text(encoding="utf-8"))
    with np.load(run.inputs["fits"], allow_pickle=False) as data:
        fits = {key: data[key] for key in data.files}
    rows = [row for row in summarize_maps(fits, metadata) if row["n"] in (4, 8)]
    write_statistical_report(run, rows)
    run.provenance(starting_dataset=metadata["starting_dataset"],
                   slice_profile_fit=metadata["slice_profile_fit"])
    ranked_batches = rank_batches(rows)
    for count in (8, 4):
        for batch in fits["batches"].tolist():
            scatter(run, rows, count, batch)
    map_batch = ranked_batches[0]["batch"]
    maps(run, fits, map_batch)
    combined(run, fits, rows, map_batch)
    analyze_tbp(fits, metadata, run.output, include_rmse=True)


if __name__ == "__main__":
    main()
