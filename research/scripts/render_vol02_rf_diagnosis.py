"""Render held-out RF-assignment diagnostics from the linked calculation."""
import csv
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_TITLES = ("Proposed labels", "Best alternate labels", "Proposed + phase offsets", "Best labels + offsets")


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    scores = json.loads(inputs["rf-diagnosis"].read_text())
    with (output / "vol02-rf-candidates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        metrics = ("voxels", "omitted_cycle_predictions", "mean_penalized_error_deg",
                   "median_error_deg_valid_predictions", "physical_training_fit_fraction", "physical_directed_n4_fraction")
        writer.writerow(("mode", "scan_0", "scan_plus90", "scan_180", "scan_minus90", "offset_plus90_deg",
                         "offset_180_deg", "offset_minus90_deg", "split", "slice_index", *metrics))
        for candidate in scores["candidates"]:
            for label, values in (("training", candidate["train"]), ("validation", candidate["validation"]),
                                  *(("validation_slice", row) for row in candidate["held_out_slices"])):
                writer.writerow((candidate["mode"], *candidate["scan_order_0_plus90_180_minus90"],
                                 *candidate["offsets_deg"], label, values.get("slice_index"),
                                 *(values[key] for key in metrics)))
    with np.load(inputs["rf-maps"], allow_pickle=False) as data:
        maps, rss, slices = data["t2_ms"], data["rss"], data["slices"]
    figure, axes = plt.subplots(len(slices), 5, squeeze=False, layout="constrained", figsize=(14, 8))
    figure.suptitle("Vol02 RF-label diagnosis — held-out slices; exploratory N=4 T₂ comparisons, not map validation")
    conventional = max(float(np.percentile(rss, 99)), np.finfo(float).tiny)
    for row, index in enumerate(slices):
        axes[row, 0].imshow(rss[row], interpolation="nearest", cmap="gray", vmin=0, vmax=conventional)
        axes[row, 0].set_ylabel(f"Slice {int(index) + 1}")
        for col, values in enumerate(maps[:, row], start=1):
            axes[row, col].set_facecolor("0.15")
            display = axes[row, col].imshow(values, interpolation="nearest", cmap="magma", vmin=0, vmax=200)
    axes[0, 0].set_title("Peak coil RSS")
    for col, (title, candidate) in enumerate(zip(MODEL_TITLES, scores["comparisons"]), start=1):
        order = "/".join(candidate["scan_order_0_plus90_180_minus90"])
        error = candidate["validation"]["mean_penalized_error_deg"]
        axes[0, col].set_title(f"{title}\n{order}\nHeld-out score {error:.1f}°", fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.colorbar(display, ax=axes[:, 1:], shrink=.75, extend="max", label="T₂ (ms; display only)")
    figure.savefig(output / "vol02-rf-diagnosis.png", dpi=300)
    plt.close(figure)
    shutil.copyfile(inputs["rf-diagnosis"], output / "vol02-rf-diagnosis.json")
    shutil.copyfile(inputs["rf-maps"], output / "vol02-rf-comparison-maps.npz")


if __name__ == "__main__":
    main()
