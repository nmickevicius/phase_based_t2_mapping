"""Draw the two archived finite-RF Bloch simulations, not measured data."""
import json

import numpy as np

from figure_io import FigureRun


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    metadata = json.loads(run.inputs["simulation-provenance"].read_text(encoding="utf-8"))
    layout = metadata["layout"]
    rows = []
    for tbp in (4, 8):
        with np.load(run.inputs[f"tbp{tbp}"], allow_pickle=False) as archive:
            rows.append((tbp, dict(archive)))
    plt.rcParams.update({"font.size": 17, "axes.titlesize": 22, "axes.labelsize": 20})
    fig = plt.figure(figsize=(20, 12.5))
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1.3, .045),
                            left=.067, right=.91, bottom=.09, top=.93, wspace=.3, hspace=.36)
    cmap = plt.colormaps["viridis"]
    norm = Normalize(0, 360)
    for row, (tbp, data) in enumerate(rows):
        rf, flip, locus = [fig.add_subplot(grid[row, column]) for column in range(3)]
        rf.plot(data["rf_time_s"] * 1000, data["rf_hz"], color="#0072B2", lw=2)
        rf.set(xlabel="Time (ms)", ylabel=r"$|B_1|$ (Hz)", title=f"TBP {tbp} sinc pulse",
               ylim=layout["rf_shared_y_limits_hz"], xlim=(0, 2), xticks=[0, .5, 1, 1.5, 2])
        flip.plot(data["spectrum_frequency_hz"] / 1000, data["rf_signed_flip_degrees"],
                  color="#0072B2", lw=2)
        flip.set(xlabel="Frequency (kHz)", ylabel=r"Flip Angle ($^\circ$)",
                 xlim=layout["frequency_limits_khz"], xticks=[-6, -3, 0, 3, 6],
                 title="Flip Angle Profile" if row == 0 else "")
        for axis in (rf, flip):
            axis.axhline(0, color="#606060", lw=.8, alpha=.6)
        for key, color in (("dense_center_display", "#808080"),
                           ("dense_integral_display", "#606060")):
            signal = np.r_[data[key], data[key][0]]
            locus.plot(signal.real, signal.imag, color=color, alpha=.65, lw=1.2)
        phase = np.mod(data["phase_increments_degrees"], 360)
        for angle, endpoint in zip(phase, data["ray_endpoints"], strict=True):
            locus.plot([0, endpoint.real], [0, endpoint.imag], color=cmap(norm(angle)),
                       alpha=.22, lw=1.1)
        for key, marker, size, label in (("center_normalized", "o", 45, "Slice center"),
                                          ("integral_normalized", "D", 34, "Slice integral")):
            signal = data[key]
            locus.scatter(signal.real, signal.imag, c=phase, cmap=cmap, norm=norm, s=size,
                          marker=marker, edgecolors="#404040", linewidths=.45, label=label,
                          zorder=3)
        locus.scatter([0], [0], marker="+", color="#404040", zorder=4)
        x_limits, y_limits = layout["complex_shared_limits"]
        locus.set(xlim=x_limits, ylim=y_limits, xlabel="Real Signal", ylabel="Imaginary Signal",
                  title="Phase-Cycled bSSFP Signal" if row == 0 else "")
        locus.set_aspect("equal", adjustable="box")
        locus.legend(loc="lower center", ncol=2, fontsize=14, markerscale=1.3)
        for column, axis in enumerate((rf, flip, locus)):
            axis.set_axisbelow(True)
            axis.grid(alpha=.22)
            letter = "abcdef"[3 * row + column]
            axis.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-12, 8),
                          textcoords="offset points", ha="right", va="bottom", weight="bold",
                          fontsize=24, annotation_clip=False)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                       cax=fig.add_subplot(grid[:, 3]), ticks=[0, 90, 180, 270, 360],
                       label=r"Phase Increment ($^\circ$)")
    bar.solids.set_rasterized(False)
    run.export(fig, "figure_distorted_ellipse_slice_profile")
    run.table("simulated_complex_points.csv",
              ["tbp", "phase_degrees", "center_real", "center_imag", "integral_real", "integral_imag"],
              ((tbp, phase, center.real, center.imag, integral.real, integral.imag)
               for tbp, data in rows for phase, center, integral in zip(
                   data["phase_increments_degrees"], data["center_normalized"],
                   data["integral_normalized"], strict=True)))
    run.provenance(method="Redraw archived deterministic finite-RF Bloch simulations",
                   tbp=[4, 8], rf_duration_ms=2, new_simulation=False)


if __name__ == "__main__":
    main()
