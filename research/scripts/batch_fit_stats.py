"""Paired vial-level estimates, inference, and descriptive batch ranking."""
from itertools import product

import numpy as np

FAILURE_PENALTY_MS = 2000.0
BOOTSTRAP_SEED = 20261226
BOOTSTRAP_DRAWS = 20000


def summarize_maps(fits, metadata):
    labels = fits["analysis_labels"]
    rows = []
    for ni, count in enumerate(fits["counts"].tolist()):
        for bi, batch in enumerate(fits["batches"].tolist()):
            for ti, tbp in enumerate(fits["tbps"].tolist()):
                estimates = fits["t2_ms"][ni, bi, ti]
                for reference in metadata["reference"]:
                    values = estimates[:, labels == reference["vial"]]
                    for mi, method in enumerate(fits["methods"].tolist()):
                        if not fits["available"][ni, mi]:
                            continue
                        valid = np.isfinite(values[mi])
                        sample = values[mi, valid]
                        ref = reference["reference_ms"]
                        avg = float(sample.mean()) if sample.size else np.nan
                        deviation = abs(avg - ref)
                        coverage = sample.size / valid.size
                        loss = coverage * deviation if sample.size else 0.0
                        loss += (1 - coverage) * FAILURE_PENALTY_MS
                        common = valid & np.isfinite(values[0])
                        common_method = abs(float(values[mi, common].mean()) - ref) if common.any() else np.nan
                        common_phase = abs(float(values[0, common].mean()) - ref) if common.any() else np.nan
                        rows.append(dict(n=count, batch=batch, tbp=tbp, method=method, vial=reference["vial"],
                                         sphere=reference["sphere"], eligible=reference["primary_reference_valid"],
                                         reference_ms=ref, reference_sd_ms=reference["quoted_sd_ms"],
                                         estimate_ms=avg, pixel_sd_ms=float(sample.std(ddof=1)) if sample.size > 1 else np.nan,
                                         valid_pixels=sample.size, roi_pixels=valid.size, failure_fraction=1-coverage,
                                         penalized_absolute_error_ms=loss, shared_valid_pixels=int(common.sum()),
                                         shared_method_error_ms=common_method, shared_phase_error_ms=common_phase))
    return rows


def compare_methods(rows):
    eligible = [row for row in rows if row["eligible"]]
    phase = {(row["n"], row["batch"], row["tbp"], row["vial"]): row for row in eligible if row["method"] == "phase"}
    vials = sorted({key[-1] for key in phase})
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resamples = rng.integers(0, len(vials), size=(BOOTSTRAP_DRAWS, len(vials)))
    signs = np.asarray(list(product((-1, 1), repeat=len(vials))), dtype=np.int8)
    output = []
    for count, method in sorted({(row["n"], row["method"]) for row in eligible if row["method"] != "phase"}):
        candidates = [row for row in eligible if row["n"] == count and row["method"] == method]
        differences = {vial: [] for vial in vials}
        coverage = []
        sensitivity = {vial: [] for vial in vials}
        for row in candidates:
            baseline = phase[count, row["batch"], row["tbp"], row["vial"]]
            differences[row["vial"]].append(row["penalized_absolute_error_ms"] - baseline["penalized_absolute_error_ms"])
            coverage.append((row["failure_fraction"], baseline["failure_fraction"]))
            if row["shared_valid_pixels"] >= 3:
                sensitivity[row["vial"]].append(row["shared_method_error_ms"] - row["shared_phase_error_ms"])
        if any(len(values) != 12 for values in differences.values()):
            raise ValueError("Expected 12 paired batch/TBP cells per eligible vial")
        clustered = np.asarray([np.mean(differences[vial]) for vial in vials])
        effect = float(clustered.mean())
        tail = np.abs((signs @ clustered) / len(vials))
        p = float(np.mean(tail >= abs(effect) - 1e-10))
        low, high = np.quantile(clustered[resamples].mean(axis=1), [.025, .975])
        complete = [np.mean(sensitivity[vial]) for vial in vials if sensitivity[vial]]
        output.append(dict(n=count, comparator=method, vial_count=len(vials), paired_cells=len(candidates),
                           comparator_minus_phase_ms=effect, ci95_low_ms=low, ci95_high_ms=high,
                           p_sign_flip=p, p_holm=np.nan, comparator_failure_fraction=np.mean(coverage, axis=0)[0],
                           phase_failure_fraction=np.mean(coverage, axis=0)[1], shared_valid_vials=len(complete),
                           shared_valid_cells=sum(map(len, sensitivity.values())),
                           shared_valid_difference_ms=float(np.mean(complete)) if complete else np.nan))
    adjusted = 0.0
    for rank, row in enumerate(sorted(output, key=lambda entry: entry["p_sign_flip"])):
        adjusted = max(adjusted, min(1.0, (len(output) - rank) * row["p_sign_flip"]))
        row["p_holm"] = adjusted
    return output


def rank_batches(rows):
    eligible = [row for row in rows if row["eligible"] and row["n"] == 8 and row["method"] == "phase"]
    ranking = []
    for batch in sorted({row["batch"] for row in eligible}):
        selected = [row for row in eligible if row["batch"] == batch]
        ranking.append(dict(batch=batch, penalized_mae_ms=float(np.mean([row["penalized_absolute_error_ms"] for row in selected])),
                            failure_fraction=float(np.mean([row["failure_fraction"] for row in selected])),
                            cells=len(selected)))
    return sorted(ranking, key=lambda row: (row["penalized_mae_ms"], row["batch"]))
