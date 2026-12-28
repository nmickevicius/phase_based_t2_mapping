"""Report full-mask coverage and like-for-like association and agreement."""
import json
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

CASES = [(state, method) for state in ("original", "aligned")
         for method in ("prior_fixed", "fixed_six", "adaptive_six")]


def summary(reference, estimate, use):
    xx = reference[use]
    yy = estimate[use]
    corr = (float(np.corrcoef(xx, yy)[0, 1]) if len(xx) > 1 and np.ptp(xx) and np.ptp(yy)
            else None)
    return dict(pairs=int(use.sum()), pearson_r=corr, r_squared=None if corr is None else corr**2,
                rmse_identity_ms=float(np.sqrt(np.mean((yy - xx)**2))) if len(xx) else None,
                median_bias_ms=float(np.median(yy - xx)) if len(xx) else None)


def compare(data):
    fields = ("reference", "state", "method", "voxel_set", "eligible", "valid", "nonfinite", "singular",
              "nonphysical", "above_cap", "median_geometry", "median_absolute_phase_residual_deg",
              "pairs", "pearson_r", "r_squared", "rmse_identity_ms", "median_bias_ms")
    rows = []
    for label in ("original_reference12", "original_reference6", "aligned_reference6"):
        reference = data[label]
        eligible = np.isfinite(reference) & (reference >= 0) & (reference <= 200)
        common = eligible & np.logical_and.reduce(
            [np.isfinite(data[f"{state}_{method}_t2"]) for state, method in CASES])
        for state, method in CASES:
            prefix = f"{state}_{method}_"
            estimate = data[prefix + "t2"]
            valid = eligible & np.isfinite(estimate)
            failure = data[prefix + "failure"]
            geometry = data[prefix + "geometry"]
            residual = data[prefix + "residual"]
            geometry_values = geometry[eligible & np.isfinite(geometry)]
            residual_values = residual[eligible & np.isfinite(residual)]
            for selection, use in (("all_valid", valid), ("common_all_methods", common)):
                metrics = summary(reference, estimate, use)
                rows.append((label, state, method, selection, int(eligible.sum()), int(valid.sum()),
                             *(int(np.count_nonzero(eligible & (failure == code))) for code in (1, 2, 3, 4)),
                             np.median(geometry_values) if geometry_values.size else None,
                             np.median(abs(residual_values)) if residual_values.size else None,
                             *metrics.values()))
    return fields, rows


def main():
    run = FigureRun()
    with np.load(run.inputs["calculated"], allow_pickle=False) as data:
        fields, rows = compare(data)
    run.table("vol02_dual_followup_agreement.csv", fields, rows)
    headline = [dict(zip(fields, row, strict=True)) for row in rows
                if row[0] == "original_reference12" and row[3] == "common_all_methods"]
    print("Vol02 matched-voxel agreement: " + json.dumps(headline, allow_nan=False, default=float), flush=True)
    for name in ("calculated", "qc"):
        artifact = run.inputs[name]
        shutil.copyfile(artifact, run.output / artifact.name)


if __name__ == "__main__":
    main()
