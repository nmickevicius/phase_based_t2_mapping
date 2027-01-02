"""Render the no-drift Vol02 TV-vs-VARPRO plate on a linear T2 scale."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun
from render_brain_v02_drift_3d import render_difference_figure, viewports


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    info = json.loads(run.inputs["metadata"].read_text())
    geometry = info["geometry"]
    if geometry["axis_order"] != ["superior", "posterior", "left"]:
        raise ValueError("Unexpected patient axis order")
    spacing = geometry["spacing_mm"]
    specs = info["planes"]
    plt.rcParams["font.serif"] = ["cmr10"]
    with np.load(run.inputs["planes"], allow_pickle=False) as arrays:
        limits = viewports(arrays, specs, spacing)
        for palette in ("inferno", "viridis"):
            render_difference_figure(
                run, arrays, specs, spacing, limits,
                plt.colormaps[palette].with_extremes(bad="black"), Normalize(0, 150, clip=True),
                no_drift=True, tv=True, reference_key="varpro4", t2_ticks=(0, 50, 100, 150),
                scale_suffix=f"-linear150-{palette}",
            )


if __name__ == "__main__":
    main()
