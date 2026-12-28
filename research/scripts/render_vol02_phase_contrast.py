"""Display wrapped coil-combined phase difference without a model fit."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    out = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    with np.load(inputs["phase-contrast"], allow_pickle=False) as data:
        phases = np.rad2deg(data["phase_rad"])
        slices = data["slices"]
    fig, axes = plt.subplots(1, len(slices), figsize=(10, 4), squeeze=False, layout="constrained")
    cmap = plt.get_cmap("twilight_shifted").with_extremes(bad="black")
    for ax, plane, phase in zip(axes.flat, slices, phases):
        image = ax.imshow(phase, cmap=cmap, vmin=-180, vmax=180, interpolation="nearest")
        ax.set_title(f"Axial slice {int(plane) + 1}")
        ax.set_axis_off()
    fig.suptitle("Coil-combined bSSFP phase difference: raw_007 (+90°) − raw_005 (−90°)")
    fig.supxlabel("Motion-averaged • Nominal RF labels • Low signal masked in black", fontsize=9)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.76, label="Wrapped phase difference (°)",
                 ticks=[-180, -90, 0, 90, 180])
    fig.savefig(out / "vol02-phase-contrast.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
