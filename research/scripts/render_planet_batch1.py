"""Diagnose vial-level leverage and pixel-level PLANET failures."""
import csv
import json
import os
from pathlib import Path

import numpy as np

LOW, HIGH = 0.0, 400.0
VARIANTS = ("selected", "above", "below", "fixed", "varpro")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_summary(values, reducer):
    values = values[np.isfinite(values)]
    return float(reducer(values)) if values.size else np.nan


def fit_line(rows, estimate="selected_mean_ms"):
    reference = np.asarray([row["reference_ms"] for row in rows])
    estimated = np.asarray([row[estimate] for row in rows])
    if reference.size < 3 or np.ptp(reference) == 0:
        return dict(n=reference.size, slope=np.nan, intercept_ms=np.nan, r2=np.nan)
    design = np.column_stack([reference, np.ones_like(reference)])
    slope, intercept = np.linalg.lstsq(design, estimated, rcond=None)[0]
    total = np.sum((estimated - estimated.mean()) ** 2)
    residual = np.sum((estimated - (slope * reference + intercept)) ** 2)
    return dict(n=reference.size, slope=float(slope), intercept_ms=float(intercept),
                r2=float(1 - residual / total) if total > 0 else np.nan)


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    with np.load(inputs["calculated"], allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    references = json.loads(data["references"].item())
    failure_names = json.loads(data["failure_names"].item())
    vial_rows, regression_rows, pixel_rows = [], [], []
    for tbp in data["tbps"].tolist():
        table = []
        scores = [data[f"{tbp}_score_{side}"] for side in ("above", "below")]
        usable_score = np.isfinite(scores[0]) | np.isfinite(scores[1])
        for row_index, (vial, (image_row, image_col)) in enumerate(zip(data["labels"], data["coords"], strict=True)):
            pixel = dict(tbp=tbp, vial=int(vial), image_row=int(image_row), image_col=int(image_col),
                         chosen_below=data[f"{tbp}_chosen_below"][row_index],
                         score_above=scores[0][row_index], score_below=scores[1][row_index],
                         orthogonal_center_ratio=data[f"{tbp}_center_skew"][row_index])
            for method in VARIANTS:
                failure = int(data[f"{tbp}_{method}_fail"][row_index])
                pixel[f"{method}_ms"] = data[f"{tbp}_{method}_ms"][row_index]
                pixel[f"{method}_failure"] = failure
                pixel[f"{method}_failure_names"] = ";".join(name for name, bit in failure_names.items() if failure & bit)
            pixel_rows.append(pixel)
        for ref in references:
            roi = data["labels"] == ref["vial"]
            row = dict(tbp=tbp, **ref, roi_pixels=int(roi.sum()))
            for method in VARIANTS:
                estimates = data[f"{tbp}_{method}_ms"][roi]
                valid = np.isfinite(estimates)
                row.update({f"{method}_mean_ms": finite_summary(estimates, np.mean),
                            f"{method}_median_ms": finite_summary(estimates, np.median),
                            f"{method}_valid_pixels": int(valid.sum()),
                            f"{method}_pixels_above_400": int(np.sum(valid & (estimates > HIGH)))})
            selected = data[f"{tbp}_selected_ms"][roi]
            valid = np.isfinite(selected)
            row["selected_pixel_sd_ms"] = float(selected[valid].std(ddof=1)) if valid.sum() > 1 else np.nan
            row["selected_valid_below_branch"] = int(np.sum(valid & data[f"{tbp}_chosen_below"][roi]))
            row["selected_valid_no_finite_branch_score"] = int(np.sum(valid & ~usable_score[roi]))
            row["median_orthogonal_center_ratio"] = finite_summary(data[f"{tbp}_center_skew"][roi], np.median)
            for name, bit in failure_names.items():
                row[f"selected_failure_{name.lower()}"] = int(np.count_nonzero(data[f"{tbp}_selected_fail"][roi] & bit))
            row["in_reference_window"] = LOW <= row["reference_ms"] <= HIGH
            estimate = row["selected_mean_ms"]
            row["included_in_original"] = bool(row["primary_reference_valid"] and row["in_reference_window"] and np.isfinite(estimate))
            row["visible_point_center"] = bool(row["included_in_original"] and LOW <= estimate <= HIGH)
            table.append(row)
        original = [row for row in table if row["included_in_original"]]
        visible = [row for row in original if row["visible_point_center"]]
        hidden = [row for row in original if not row["visible_point_center"]]
        original_fit = fit_line(original)
        for row in table:
            omitted = fit_line([other for other in original if other is not row])
            row["slope_without_vial"] = omitted["slope"] if row["included_in_original"] else np.nan
            row["slope_change_without_vial"] = row["slope_without_vial"] - original_fit["slope"]
        scenarios = [("original", original, "selected_mean_ms"),
                     ("visible_centers_only", visible, "selected_mean_ms"),
                     ("same_vials_pixel_median", original, "selected_median_ms")]
        for method in VARIANTS[1:]:
            paired = [row for row in original if np.isfinite(row[f"{method}_mean_ms"])]
            scenarios.extend([(f"{method}_on_matched_vials", paired, f"{method}_mean_ms"),
                              (f"selected_matched_to_{method}", paired, "selected_mean_ms")])
        for scenario, rows, estimate in scenarios:
            result = fit_line(rows, estimate)
            regression_rows.append(dict(tbp=tbp, scenario=scenario, **result,
                                        delta_slope_vs_original=result["slope"] - original_fit["slope"],
                                        delta_intercept_vs_original_ms=result["intercept_ms"] - original_fit["intercept_ms"],
                                        vial_ids=";".join(str(row["vial"]) for row in rows),
                                        hidden_original_vials=";".join(str(row["vial"]) for row in hidden)))
        print(f"TBP {tbp}: {len(hidden)}/{len(original)} regression point centers off the y-axis; "
              f"slope {original_fit['slope']:.4g} "
              f"vs {fit_line(visible)['slope']:.4g} on visible centers", flush=True)
        vial_rows.extend(table)
    write_csv(output / "regressions.csv", regression_rows)
    write_csv(output / "vial-influence.csv", vial_rows)
    write_csv(output / "pixel-diagnostics.csv", pixel_rows)
    (output / "settings.json").write_text(json.dumps(dict(
        **json.loads(data["provenance"].item()), axis_limits_ms=[LOW, HIGH],
        original_fit="unweighted vial-level OLS with intercept, eligible and finite, x in range; no y restriction",
        visible_fit="descriptive sensitivity check only; not an accuracy estimate or revised analysis policy",
        matched_vials="same vial IDs, not necessarily the same surviving pixels across fit variants",
        failure_counts="nonexclusive bit flags; nan indicates unavailable quantities",
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
