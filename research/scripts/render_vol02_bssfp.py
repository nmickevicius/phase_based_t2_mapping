"""Render the raw-derived Vol02 preview and descriptive coverage summaries."""
import csv
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = (
    ("n4_adjoint", "N=4 adjoint baseline", "eligible_n4"),
    ("n4", "N=4 CG-SENSE", "eligible_n4"),
    ("n2_on_resonance", "N=2, assume on resonance", "eligible_n2"),
    ("n2_n4_theta", "N=2, use N=4 off-resonance", "eligible_n2"),
)


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    qc = json.loads(inputs["calculation-qc"].read_text())
    audit = json.loads(inputs["phase-label-audit"].read_text())
    candidate_fields = ("slice_index", "scan_0", "scan_plus90", "scan_180", "scan_minus90", "proposed",
                        "eligible_voxels", "rank_ok_voxels", "theta_voxels", "median_phase_model_residual",
                        "fraction_physical_eta", "fraction_directed_physical", "fraction_negative_eta", "conditional_near_zero_fraction")
    rows = sorted(audit["candidates"], key=lambda row: (
        -1 if row["slice_index"] is None else row["slice_index"],
        float("inf") if row["median_phase_model_residual"] is None else row["median_phase_model_residual"],
        -(row["fraction_physical_eta"] or 0.), row["scan_0"], row["scan_plus90"]))
    with (output / "vol02-bssfp-phase-labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(inputs["phase-label-audit"], output / "vol02-bssfp-phase-labels.json")
    tr_ms = qc["tr_ms"]
    if tr_ms is None:
        raise ValueError("Document TR to render the requested 0–200 ms range")
    tr_label = f"TR = {tr_ms:g} ms"
    correction = {"RING": "shared RING delay", "validated_scalar_fallback": "shared scalar delay",
                  "uncorrected_no_validated_nonzero_delay": "no validated delay"}[qc["gradient_calibration"]["method"]]
    with np.load(inputs["calculated"], allow_pickle=False) as data:
        rss = np.max(data["rss_by_cycle"], axis=0)
        foreground = data["foreground"]
        cos_theta = data["cos_theta"]
        methods = {name: data[f"{name}_ms"] for name, _, _ in METHODS}
        eligibility = {key: data[key] for key in ("eligible_n4", "eligible_n2")}
        physical = [values[np.isfinite(values)] for values in methods.values()]
        slices = np.linspace(0.3, 0.7, 3) * (rss.shape[0] - 1)
        slices = np.round(slices).astype(int)
        figure, axes = plt.subplots(3, 6, figsize=(15, 8), layout="constrained")
        figure.suptitle(f"Vol02 motion-averaged bSSFP reconstruction comparison — {tr_label}; {correction}\n"
                        "Unbinned; scan-to-RF assignments provisional; N=4-assisted N=2 is not independent")
        for row, plane in enumerate(slices):
            axes[row, 0].imshow(rss[plane], cmap="gray", vmin=0, vmax=qc["rss_p99"], interpolation="nearest")
            axes[row, 0].set_ylabel(f"Slice {plane + 1}/{rss.shape[0]}")
            for col, (name, _, _) in enumerate(METHODS, start=1):
                axes[row, col].set_facecolor("0.15")
                image = axes[row, col].imshow(methods[name][plane], cmap="magma", vmin=0, vmax=200,
                                              interpolation="nearest")
            axes[row, -1].set_facecolor("0.15")
            geometry = axes[row, -1].imshow(np.abs(cos_theta[plane]), vmin=0, vmax=1, cmap="viridis",
                                            interpolation="nearest")
        for axis in axes.flat:
            axis.set_xticks([])
            axis.set_yticks([])
        for axis, title in zip(axes[0], ("Peak coil RSS", *(title for _, title, _ in METHODS), "|cos θ| from N=4")):
            axis.set_title(title, fontsize=9)
        figure.colorbar(image, ax=axes[:, 1:-1], shrink=0.7, ticks=[0, 50, 100, 150, 200],
                        extend="max", label="T₂ (ms; display only)")
        figure.colorbar(geometry, ax=axes[:, -1], shrink=0.7)
        figure.savefig(output / "vol02-bssfp-preview.png", dpi=300)
        plt.close(figure)
        with (output / "vol02-bssfp-summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "units", "four_cycle_foreground_voxels", "eligible_voxels", "finite_voxels",
                             "finite_fraction_of_eligible", "p05", "median", "p95"))
            for (name, _, eligible_key), values in zip(METHODS, physical):
                eligible = int(np.count_nonzero(eligibility[eligible_key]))
                percentiles = np.percentile(values, [5, 50, 95]).tolist() if values.size else (None,) * 3
                writer.writerow((name, "ms", int(foreground.sum()), eligible, values.size,
                                 values.size / eligible if eligible else None, *percentiles))
    shutil.copyfile(inputs["calculated"], output / "vol02-bssfp-maps.npz")
    shutil.copyfile(inputs["calculation-qc"], output / "vol02-bssfp-qc.json")


if __name__ == "__main__":
    main()
