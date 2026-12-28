"""Show signal magnitude on the native voxel grid, without any T2 overlays."""
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator

    with np.load(run.inputs["scout"], allow_pickle=False) as data:
        magnitude = data["rms"]
        mask = data["mask"]
        spacing = data["spacing_mm"]
        index = int(data["axial_index_zero_based"])
    upper = np.quantile(magnitude[mask], .99)
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("No positive finite anatomical scout contrast")
    fig, axis = plt.subplots(figsize=(9, 8), layout="constrained")
    axis.imshow(magnitude, cmap="gray", origin="upper", interpolation="nearest",
                aspect=spacing[0] / spacing[1], vmin=0, vmax=upper)
    axis.set(title=f"Vol02 axial slice {index}: RMS magnitude",
             xlabel="Column (zero-based)", ylabel="Row (zero-based)")
    for coordinate in (axis.xaxis, axis.yaxis):
        coordinate.set_major_locator(MultipleLocator(20))
        coordinate.set_minor_locator(MultipleLocator(5))
    axis.grid(color="white", linewidth=.4, alpha=.24)
    run.export(fig, "vol02_slice96_roi_scout")


if __name__ == "__main__":
    main()
