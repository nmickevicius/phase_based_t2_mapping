"""Summarize paired phase residuals, fit failures and agreement descriptively."""
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun
from render_brain_v02_slice96 import DUAL, draw as draw_slice96

METHODS = ("zero", "baseline", "held_pair_out", "phase_corrected")


def rows(data):
    geometry = data["geometry"]
    groups = {"all": np.ones_like(geometry, dtype=bool),
              "low_geometry": geometry < .25,
              "intermediate_geometry": (geometry >= .25) & (geometry < .75),
              "high_geometry": geometry >= .75}
    for ref_name in ("reference12", "reference10"):
        reference = data[ref_name]
        eligible = np.isfinite(reference) & (reference >= 0) & (reference <= 200)
        common = np.logical_and.reduce([np.isfinite(data[method]) for method in METHODS[1:]])
        for group, use in groups.items():
            target = eligible & use
            for method in METHODS:
                result = data[method]
                failure = data[f"failure_{method}"]
                own = target & np.isfinite(result)
                shared = own & common
                error = result[shared] - reference[shared]
                yield (ref_name, group, method, int(target.sum()), int(own.sum()),
                       *(int(np.count_nonzero(target & (failure == code))) for code in (1, 2, 3, 4)),
                       int(np.count_nonzero(own & (result > 200))), int(shared.sum()),
                       np.median(error) if error.size else None,
                       np.sqrt(np.mean(error**2)) if error.size else None)


def phase_rows(data):
    before = data["residual_before_deg"]
    after = data["residual_after_deg"]
    folds = data["folds"]
    for fold in (-1, *np.unique(folds)):
        valid = np.isfinite(before) & np.isfinite(after) & ((folds == fold) | (fold == -1))
        for label, residual in (("before", before), ("after", after)):
            values = residual[valid]
            yield ("all" if fold == -1 else int(fold), label, len(values),
                   np.median(abs(values)) if len(values) else None,
                   np.sqrt(np.mean(values**2)) if len(values) else None)


def draw(run, data):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    mask = data["mask"]
    spacing = data["spacing_mm"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    panels = (("reference12", "N=12 Phase-Based"), ("baseline", "N=2 Original"),
              ("phase_corrected", "N=2 Candidate Correction"),
              ("geometry", r"$|\sin(\theta-\phi_0)|$"),
              ("residual_before_deg", "Phase Residual Before"),
              ("residual_after_deg", "Phase Residual After"))
    for index, (axis, (key, title)) in enumerate(zip(axes.flat, panels, strict=True)):
        values = np.full(mask.shape, np.nan)
        values[mask] = data[key]
        norm = LogNorm(5, 1000) if index < 3 else Normalize(0, 1) if index == 3 else Normalize(-20, 20)
        cmap = "inferno" if index < 3 else "viridis" if index == 3 else "coolwarm"
        image = axis.imshow(values, norm=norm, cmap=plt.colormaps[cmap].with_extremes(bad="black"),
                            interpolation="nearest", aspect=spacing[0] / spacing[1])
        axis.set_title(title, fontsize=17)
        axis.set_axis_off()
        if index == 2:
            fig.colorbar(image, ax=axes[0], label=r"$T_2$ (ms)", fraction=.035)
        if index == 3:
            fig.colorbar(image, ax=axis, fraction=.05)
        if index == 5:
            fig.colorbar(image, ax=axes[1, 1:], label="Degrees", fraction=.05, extend="both")
    run.export(fig, "vol02_dual_diagnosis")


def draw_corrected_comparison(run, data):
    mask = data["mask"]
    panels = {"mask": mask, "spacing_mm": data["spacing_mm"]}
    for plot_key, data_key in (("phase", "reference12"), ("phase4", "reference4"),
                               ("dual0", "zero"), ("dual12", "phase_corrected")):
        values = np.full(mask.shape, np.nan)
        values[mask] = data[data_key]
        panels[plot_key] = values
    titles = (*DUAL[:3], ("dual12", r"N=2 (Known $\theta$, Corrected)"))
    draw_slice96(run, panels, titles, 2, (15, 8), True,
                 "vol02_slice96_dual_pc_corrected", scatter=True)


def main():
    run = FigureRun()
    with np.load(run.inputs["diagnosis"], allow_pickle=False) as data:
        run.table("vol02_dual_agreement.csv", ("reference", "geometry_group", "method", "eligible",
                  "valid", "nonfinite", "singular", "nonphysical", "above_cap", "valid_above_200_ms",
                  "shared_pairs", "shared_median_difference_ms", "shared_rmse_from_identity_ms"), rows(data))
        run.table("vol02_dual_phase_residuals.csv", ("fold", "correction", "pairs",
                  "median_absolute_wrapped_residual_deg", "wrapped_residual_rms_deg"), phase_rows(data))
        draw(run, data)
        draw_corrected_comparison(run, data)
    for name in ("diagnosis", "calibration"):
        path = run.inputs[name]
        shutil.copyfile(path, run.output / path.name)


if __name__ == "__main__":
    main()
