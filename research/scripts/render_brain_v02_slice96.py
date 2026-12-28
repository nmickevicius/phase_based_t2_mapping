"""Render the eight-method and phase-only comparisons on a common slice."""
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

METHODS = (
    ("phase", "Phase-based"), ("miracle", "MIRACLE"), ("varpro", "VARPRO"),
    ("planet", "PLANET"), ("celf", "CELF"), ("lore_gn", "LORE-GN"),
    ("oracle", "ORACLE"), ("svnn", r"SVNN$_{\mathrm{complex}}$"),
)
DUAL = (
    ("phase", "N=12 Phase-Based"),
    ("phase4", "N=4 Phase-Based"),
    ("dual0", r"N=2 ($\theta=0$)"),
    ("dual12", r"N=2 (Known $\theta$)"),
)


def draw_scatter(run, axis, maps, stem):
    reference = maps["phase"]
    estimate = maps["dual12"]
    paired = maps["mask"].astype(bool) & np.isfinite(reference) & np.isfinite(estimate)
    limits = (0, 200)
    eligible = paired & (reference >= limits[0]) & (reference <= limits[1])
    reference = reference[eligible].astype(float)
    estimate = estimate[eligible].astype(float)
    if reference.size < 2 or np.ptp(reference) == 0:
        raise ValueError("Need at least two distinct N=12 T2 values for the paired scatter fit")

    design = np.column_stack((reference, np.ones_like(reference)))
    slope, intercept = np.linalg.lstsq(design, estimate, rcond=None)[0]
    total = np.sum((estimate - estimate.mean())**2)
    residual = np.sum((estimate - design @ [slope, intercept])**2)
    r_squared = 1 - residual / total if total > 0 else None
    rmse = np.sqrt(np.mean((estimate - reference)**2))
    r_label = f"{r_squared:.3f}" if r_squared is not None else r"\mathrm{undefined}"

    fit_domain = np.array([reference.min(), reference.max()])
    color = "#B34E00"
    axis.scatter(reference, estimate, s=6, color=color, alpha=.25, linewidths=0,
                 rasterized=True)
    axis.plot(limits, limits, ":", color="#606060", label="Identity")
    axis.plot(fit_domain, intercept + slope * fit_domain, color=color, lw=1.5,
              label="Best fit")
    annotation = (f"$y={slope:.3f}x{intercept:+.2f}$\n$R^2={r_label}$\n"
                  rf"$\mathrm{{RMSE}}={rmse:.2f}\ \mathrm{{ms}}$")
    axis.text(.03, .97, annotation, transform=axis.transAxes, ha="left", va="top",
              color=color, fontsize=15,
              bbox={"facecolor": "white", "edgecolor": "#d8d8d8", "alpha": .94})
    axis.set(xlim=limits, ylim=limits, xlabel=r"N=12 $T_2$ (ms)", ylabel=r"N=2 $T_2$ (ms)")
    axis.set_box_aspect(1)
    axis.set_axisbelow(True)
    axis.grid(alpha=.4, linewidth=.7)
    axis.legend(loc="lower right", fontsize=13)
    run.table(f"{stem}_scatter.csv",
              ("finite_pairs_in_mask", "included_pairs", "n12_inclusive_lower_ms", "n12_inclusive_upper_ms",
               "ols_slope", "ols_intercept_ms", "ols_r_squared", "rmse_from_identity_ms"),
              [(int(paired.sum()), reference.size, *limits, slope, intercept, r_squared, rmse)])


def draw(run, maps, panels, columns, size, log, stem, *, scatter=False, scatter_drawer=draw_scatter):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    if scatter:
        fig = plt.figure(figsize=size, layout="constrained")
        layout = fig.add_gridspec(1, 2, width_ratios=(1.5, 1))
        axes = layout[0].subgridspec(2, columns).subplots()
        scatter_drawer(run, fig.add_subplot(layout[1]), maps, stem)
    else:
        fig, axes = plt.subplots(2, columns, figsize=size, layout="constrained")
    norm = LogNorm(5, 1000, clip=True) if log else Normalize(0, 200, clip=True)
    cmap = plt.colormaps["inferno"].with_extremes(bad="black")
    spacing = maps["spacing_mm"]
    for axis, (key, label) in zip(axes.flat, panels, strict=True):
        axis.set_title(label, fontsize=22 if columns == 2 else 16)
        image = axis.imshow(maps[key], cmap=cmap, norm=norm, interpolation="nearest",
                            aspect=spacing[0] / spacing[1])
        axis.set_axis_off()
    bar = fig.colorbar(image, ax=axes, fraction=.038, pad=.025, label=r"$T_2$ (ms)")
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000] if log else [0, 50, 100, 150, 200]
    bar.set_ticks(ticks, labels=[str(tick) for tick in ticks])
    run.export(fig, stem)


def main():
    run = FigureRun()
    with np.load(run.inputs["maps"], allow_pickle=False) as maps:
        draw(run, maps, METHODS, 4, (13, 7), False, "vol02_slice96_n12_linear")
        draw(run, maps, METHODS, 4, (13, 7), True, "vol02_slice96_n12_log")
        draw(run, maps, DUAL, 2, (15, 8), True, "vol02_slice96_dual_pc", scatter=True)
    for name in ("maps", "qc"):
        source = run.inputs[name]
        shutil.copyfile(source, run.output / source.name)


if __name__ == "__main__":
    main()
