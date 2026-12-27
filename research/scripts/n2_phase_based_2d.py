"""Rebuild the TBP-4 2D figure from the reproduction stage outputs."""
import csv
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

COLOR = "#B34E00"
PANELS = (("eight", "N=8 Phase-Based"), ("four", "N=4 Phase-Based"),
          ("on_resonance90", r"N=2 ($\theta=0$)"), ("theta8", r"N=2 (Known $\theta$)"))


def load_maps(run):
    with np.load(run.inputs["calculated"], allow_pickle=False) as calculated:
        keys = ("full32", "four", "eight", "on_resonance90", "theta8",
                "analysis_labels", "display_labels")
        maps = {key: calculated[key] for key in keys}
        batch_indices = calculated["phase_indices"].tolist()
        pair_indices = calculated["pair_indices"].tolist()
    if len(batch_indices) != 8 or len(pair_indices) != 2 or not set(pair_indices) <= set(batch_indices):
        raise ValueError("Expected a two-cycle pair included in the fitted eight-cycle batch")
    if any(array.shape != maps["display_labels"].shape for array in maps.values()):
        raise ValueError("Calculated maps and ROI labels must share one 2D grid")
    return maps, batch_indices, pair_indices


def summarize(values, maps, references):
    rows = []
    for reference in references:
        vial = int(reference["vial"])
        roi = maps["analysis_labels"] == vial
        own = roi & np.isfinite(values)
        shared = own & np.isfinite(maps["full32"])
        sample = values[shared] * 1000
        rows.append((vial, int(reference["sphere"]), float(reference["reference_ms"]),
                     float(reference["quoted_sd_ms"]), sample.mean() if len(sample) >= 3 else np.nan,
                     sample.std(ddof=1) if len(sample) >= 3 else np.nan,
                     int(own.sum()), len(sample), int(roi.sum())))
    return rows


def comparison(rows):
    pairs = np.asarray([(row[2], row[4]) for row in rows
                        if 0 <= row[2] <= 400 and np.isfinite(row[4])], dtype=float)
    if len(pairs) < 3 or np.ptp(pairs[:, 0]) == 0:
        raise ValueError("Cannot fit an OLS line to the calculated vial statistics")
    reference, estimate = pairs.T
    slope, intercept = np.linalg.lstsq(np.column_stack((reference, np.ones_like(reference))),
                                       estimate, rcond=None)[0]
    total = np.sum((estimate - estimate.mean())**2)
    residual = np.sum((estimate - slope * reference - intercept)**2)
    eligible = (reference > 0) & (reference < 300)
    rmse = np.sqrt(np.mean((estimate[eligible] - reference[eligible])**2)) if eligible.any() else np.nan
    return slope, intercept, 1 - residual / total if total > 0 else np.nan, rmse, len(pairs), int(eligible.sum())


def draw_comparison(axis, title, rows, metrics):
    slope, intercept, r_squared, rmse, _, _ = metrics
    display = np.asarray(rows)[:, 2:6].T
    axis.plot([0, 400], [0, 400], ":", color="#606060", alpha=.55)
    axis.plot([0, 400], [intercept, 400 * slope + intercept], color=COLOR, lw=1.25)
    axis.errorbar(display[0], display[2], xerr=display[1], yerr=display[3], fmt="s", color=COLOR,
                  mec="#404040", mew=.5, ms=5, capsize=2, elinewidth=.9)
    annotation = (f"$y={slope:.3f}x{intercept:+.2f}$\n$R^2={r_squared:.3f}$\n"
                  rf"$\mathrm{{RMSE}}={rmse:.2f}\ \mathrm{{ms}}$")
    axis.text(.03, .97, annotation, transform=axis.transAxes, ha="left", va="top", color=COLOR,
              fontsize=15, bbox={"facecolor": "white", "edgecolor": "#d8d8d8", "alpha": .94})
    ticks = [0, 100, 200, 300, 400]
    axis.set(xlim=(0, 400), ylim=(0, 400), xticks=ticks, yticks=ticks, title=title,
             xlabel=r"Reference $T_2$ (ms)", ylabel=title + r" $T_2$ (ms)")
    axis.set_box_aspect(1)
    axis.set_axisbelow(True)
    axis.grid(alpha=.5, linewidth=.7)


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    maps, batch_indices, pair_indices = load_maps(run)
    with run.inputs["reference"].open(encoding="utf-8", newline="") as stream:
        references = [row for row in csv.DictReader(stream) if row["primary_reference_valid"] == "True"]
    plt.rcParams.update({"font.size": 19, "axes.titlesize": 22, "axes.labelsize": 18,
                         "xtick.labelsize": 15, "ytick.labelsize": 15})
    fig = plt.figure(figsize=(22, 10.2))
    outer = fig.add_gridspec(1, 2, width_ratios=(1, 1.15), left=.032, right=.98, bottom=.13,
                            top=.94, wspace=.25)
    left = outer[0, 0].subgridspec(2, 3, width_ratios=(1, 1, .052), wspace=.08, hspace=.25)
    right = outer[0, 1].subgridspec(2, 2, wspace=.38, hspace=.42)
    cmap = plt.colormaps["inferno"].with_extremes(bad="black")
    row_table, metrics_table = [], []
    for index, (method, title) in enumerate(PANELS):
        row, column = divmod(index, 2)
        axis = fig.add_subplot(left[row, column])
        values = maps[method]
        masked = np.where(maps["display_labels"] > 0, values * 1000, np.nan)
        image = axis.imshow(masked, cmap=cmap, norm=LogNorm(5, 1000, clip=True), interpolation="nearest")
        axis.set(xlim=(20, 110), ylim=(110, 20), xticks=[], yticks=[], title=title)
        rows = summarize(values, maps, references)
        metrics = comparison(rows)
        draw_comparison(fig.add_subplot(right[row, column]), title, rows, metrics)
        row_table.extend((method, *entry) for entry in rows)
        metrics_table.append((method, *metrics))
    bar = fig.colorbar(image, cax=fig.add_subplot(left[:, 2]), label=r"$T_2$ (ms)")
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000]
    bar.set_ticks(ticks, labels=[str(tick) for tick in ticks])
    fig.legend(handles=[Line2D([], [], color=COLOR, marker="s", ls="", label="TBP 4")],
               loc="lower center", bbox_to_anchor=(.76, .025), frameon=False)
    run.export(fig, "figure_N2_phase_based_2D")
    run.table("vial_statistics.csv", ["method", "vial", "sphere", "reference_mean_ms",
              "reference_sd_ms", "method_mean_ms", "method_sd_ms", "valid_pixels", "common_pixels",
              "roi_pixels"], row_table)
    run.table("comparison_statistics.csv", ["method", "slope", "intercept_ms", "r_squared", "rmse_ms",
              "ols_vial_count", "rmse_vial_count"], metrics_table)
    calculation_qc = json.loads(run.inputs["calculation-qc"].read_text(encoding="utf-8"))
    run.provenance(method="Post-GRAPPA coil-image reproduction and per-vial analysis", tbp=4,
                   reference_temperature_c=21, batch_phase_indices_zero_based=batch_indices,
                   pair_indices_zero_based=pair_indices, rmse_reference_upper_exclusive_ms=300,
                   ols_reference_bounds_ms=[0, 400], theta_calibration="same eight-cycle batch includes pair",
                   calculation_qc=calculation_qc)


if __name__ == "__main__":
    main()
