"""Grayscale phase/background comparisons and normalized phase–magnitude blends."""
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WEIGHTS = (0.0, 0.35, 0.70, 1.0)


def montage(out, filename, title, foot, slices, columns, *, phase_limits=None):
    fig, axes = plt.subplots(len(slices), len(columns), figsize=(12, 9), squeeze=False, layout="constrained")
    cmap = plt.get_cmap("gray").with_extremes(bad="black")
    for column, (heading, stack) in enumerate(columns):
        for row, plane in enumerate(slices):
            ax = axes[row, column]
            artist = ax.imshow(stack[row], cmap=cmap, vmin=phase_limits[0] if phase_limits else 0,
                               vmax=phase_limits[1] if phase_limits else 1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(heading)
            if column == 0:
                ax.set_ylabel(f"Slice {int(plane) + 1}")
    if phase_limits:
        fig.colorbar(artist, ax=axes.ravel().tolist(), shrink=0.75, label="Phase (degrees)")
    fig.suptitle(title)
    fig.supxlabel(foot, fontsize=9)
    fig.savefig(out / filename, dpi=300)
    plt.close(fig)


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    out = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    with np.load(inputs["phase-views"], allow_pickle=False) as data:
        slices = data["slices"]
        unwrapped, background, corrected = (np.rad2deg(data[name]) for name in ("unwrapped", "background", "corrected"))
        magnitude = data["magnitude"]
    prefix = "Motion-averaged abdominal bSSFP • nominal +90° (007) minus −90° (005)"
    shared_limit = max(1., *(np.nanpercentile(np.abs(phase), 98) for phase in (unwrapped, background, corrected)))
    montage(out, "vol02-unwrapped-phase-qc.png", prefix,
            "Shared grayscale window • black outside the grown region • background is a spatial estimate, not measured B₀ drift",
            slices, [("Unwrapped", unwrapped), ("Smooth background", background), ("Background-subtracted", corrected)],
            phase_limits=(-shared_limit, shared_limit))
    phase_limit = max(1., np.nanpercentile(np.abs(corrected), 98))
    magnitude_limit = max(float(np.nanpercentile(magnitude, 99)), np.finfo(float).tiny)
    phase_display = np.clip(0.5 + corrected / (2 * phase_limit), 0, 1)
    magnitude_display = np.clip(magnitude / magnitude_limit, 0, 1)
    columns = [(f"Phase weight {weight:.0%}", (1 - weight) * magnitude_display + weight * phase_display)
               for weight in WEIGHTS]
    montage(out, "vol02-unwrapped-phase-blends.png", prefix,
            f"0% = geometric-mean RSS • 100% = background-subtracted phase (±{phase_limit:.1f}°) • blends are display-only",
            slices, columns)
    shutil.copyfile(inputs["phase-views"], out / "vol02-unwrapped-phase-arrays.npz")
    shutil.copyfile(inputs["phase-qc"], out / "vol02-unwrapped-phase-qc.json")


if __name__ == "__main__":
    main()
