"""Recompute the deterministic first-order precision grid (not Monte Carlo)."""
import json

import numpy as np

from figure_io import FigureRun


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter

    settings = json.loads(run.inputs["settings"].read_text(encoding="utf-8"))
    if settings["phase_pair_degrees"] != [90, 270] or not settings["theta_assumed_known_exactly"]:
        raise ValueError("Expected known-theta 90/270-degree settings")
    frequency = np.linspace(*settings["normalized_frequency_range"], 1601)
    ratio = np.geomspace(*settings["ratio_range"], 401)
    phase_sd = settings["phase_sd_degrees_per_image"]
    inverse_ratio = 1 / ratio[:, None]
    cosine = np.abs(np.cos(2 * np.pi * frequency[None, :]))
    sensitivity = inverse_ratio * cosine * np.cosh(inverse_ratio) / (
        np.sinh(inverse_ratio)**2 + cosine**2)
    with np.errstate(divide="ignore"):
        values = np.where(cosine < 1e-14, np.inf,
                          100 * np.sqrt(2) * np.deg2rad(phase_sd) / sensitivity)
    with np.load(run.inputs["archived-grid"], allow_pickle=False) as archive:
        np.testing.assert_allclose(frequency, archive["frequency_times_tr"], atol=1e-14)
        np.testing.assert_allclose(ratio, archive["t2_over_tr"])
        np.testing.assert_allclose(values, archive["relative_t2_sd_percent"], rtol=1e-10)
    run.table("precision_grid.csv", ["t2_over_tr", "delta_f_times_tr", "relative_t2_sd_percent"],
              ((relaxation, offset, sd) for relaxation, row in zip(ratio, values, strict=True)
               for offset, sd in zip(frequency, row, strict=True)))
    plt.rcParams.update({"font.size": 25, "axes.titlesize": 28, "axes.labelsize": 28})
    fig, axis = plt.subplots(figsize=(11, 8.5), layout="constrained")
    low, high = settings["color_limits_percent"]
    image = axis.pcolormesh(frequency, ratio, np.minimum(values, high), cmap="viridis",
                            norm=LogNorm(low, high), shading="auto", rasterized=True)
    axis.set(yscale="log", xlim=(frequency[0], frequency[-1]), ylim=(ratio[0], ratio[-1]),
             xlabel=r"Off-resonance $\Delta f$", ylabel=r"$T_2/TR$",
             title="Dual-Phase-Cycled Noise Sensitivity")
    axis.set_xticks([-.5, -.25, 0, .25, .5], [r"$-\frac{1}{2TR}$", r"$-\frac{1}{4TR}$",
                   "$0$", r"$\frac{1}{4TR}$", r"$\frac{1}{2TR}$"])
    axis.set_yticks([.5, 1, 2, 5, 10, 20, 50, 100])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ticks = [1, 2, 5, 10, 20, 50, 100, 200]
    bar = fig.colorbar(image, ax=axis, ticks=ticks, pad=.015)
    bar.set_ticklabels([str(value) for value in ticks])
    bar.set_label(r"$T_2$ Standard Deviation (%)")
    run.export(fig, "figure_dual_pc_sensitivity")
    run.provenance(method="First-order error propagation", phase_pair_degrees=[90, 270],
                   phase_sd_degrees_per_image=phase_sd, theta_assumed_known_exactly=True,
                   grid_shape=list(values.shape), archived_grid_comparison="assert_allclose passed")


if __name__ == "__main__":
    main()
