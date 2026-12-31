"""Test phase-based relative accuracy over the measured TBP series."""
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

from batch_fit_stats import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, FAILURE_PENALTY_MS

REFERENCE_LIMIT_MS = 400
MIN_PIXELS = 3
TBPS = (2, 4, 8)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format(value, ".12g") if isinstance(value, float) else value
                             for key, value in row.items()})


def aggregate(cells):
    """Average batches within a vial, so a vial contributes only once."""
    return np.asarray([np.mean(values, axis=0) for values in cells if values], dtype=float)


def method_summary(values, valid, references, batch_count):
    error_cells = [[] for _ in references]
    penalized_cells = [[] for _ in references]
    failure_rates = []
    for vial_index, reference in enumerate(references):
        for batch_index in range(batch_count):
            good = valid[vial_index][batch_index]
            coverage = float(good.mean())
            failure_rates.append(1 - coverage)
            pixels = values[vial_index][batch_index, good]
            absolute_error = 0.0
            if pixels.size:
                signed_error = float(pixels.mean() - reference)
                absolute_error = abs(signed_error)
                if pixels.size >= MIN_PIXELS:
                    error_cells[vial_index].append((signed_error, absolute_error))
            penalized_cells[vial_index].append(coverage * absolute_error
                                                + (1 - coverage) * FAILURE_PENALTY_MS)
    errors = aggregate(error_cells)
    return dict(vials=len(errors), cells=sum(map(len, error_cells)),
                mean_bias_ms=float(errors[:, 0].mean()) if errors.size else None,
                median_bias_ms=float(np.median(errors[:, 0])) if errors.size else None,
                mean_abs_error_ms=float(errors[:, 1].mean()) if errors.size else None,
                median_abs_error_ms=float(np.median(errors[:, 1])) if errors.size else None,
                mean_failure_fraction=float(np.mean(failure_rates)),
                mean_penalized_error_ms=float(aggregate(penalized_cells).mean()))


def matched_errors(comparator, phase, validity, references, batch_count):
    """Use identical pixels for both methods at all three TBPs within each cell."""
    cells = [[] for _ in references]
    shared_fractions = []
    for vial_index, reference in enumerate(references):
        for batch_index in range(batch_count):
            shared = np.all(validity[vial_index][batch_index], axis=0)
            shared_fractions.append(float(shared.mean()))
            if shared.sum() < MIN_PIXELS:
                continue
            phase_error = np.abs(phase[vial_index][batch_index][:, shared].mean(axis=1) - reference)
            method_error = np.abs(comparator[vial_index][batch_index][:, shared].mean(axis=1) - reference)
            cells[vial_index].append(np.stack((method_error, phase_error), axis=-1))
    return aggregate(cells), sum(map(len, cells)), float(np.mean(shared_fractions)), cells


def infer(contrasts):
    size = len(contrasts)
    if size < 2:
        return dict(mean_diff_ms=float(contrasts.mean()) if size else None,
                    median_diff_ms=float(np.median(contrasts)) if size else None,
                    ci95_low_ms=None, ci95_high_ms=None, p_exact=None, p_holm=None)
    statistic = float(contrasts.mean())
    signs = np.asarray(list(product((-1, 1), repeat=size)), dtype=np.int8)
    permutation = np.abs((signs @ contrasts) / size)
    tolerance = 1e-12 * max(1.0, abs(statistic))
    p_value = float(np.mean(permutation >= abs(statistic) - tolerance))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resamples = rng.integers(0, size, size=(BOOTSTRAP_DRAWS, size))
    low, high = np.quantile(contrasts[resamples].mean(axis=1), [0.025, 0.975])
    return dict(mean_diff_ms=statistic, median_diff_ms=float(np.median(contrasts)),
                ci95_low_ms=float(low), ci95_high_ms=float(high), p_exact=p_value, p_holm=None)


def adjust_holm(rows):
    ordered = sorted((row for row in rows if row["p_exact"] is not None), key=lambda row: row["p_exact"])
    adjusted = 0.0
    for index, row in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(rows) - index) * row["p_exact"]))
        row["p_holm"] = adjusted


MAPE_REFERENCE_LIMIT_MS = 300
MAPE_ALPHA = 0.05
MAPE_METHOD_NAMES = {
    "phase": "Phase-based", "miracle": "MIRACLE", "varpro": "VARPRO", "planet": "PLANET",
    "slice_profile_fit": "Slice Profile Fit", "lore_gn": "LORE-GN", "oracle": "ORACLE", "svnn": "SVNN",
}


def export_percent_error_tables(output, rows, methods, metric):
    display = metric.upper()
    description = ("Mean absolute percentage error" if metric == "mape"
                   else "Mean vial-level root-mean-square percentage error")
    support = ("MAPE uses shared valid voxels" if metric == "mape"
               else "RMSE uses voxelwise percentage deviations from the vial reference on shared valid voxels")
    stem = f"tbp_{metric}_table"
    counts = sorted({row["n"] for row in rows})
    lookup = {(row["n"], row["tbp"], row["method"]): row for row in rows}
    headers = [header for count in counts for header in (f"N={count} {display} (%)", f"N={count} adj. p")]
    markdown = [f"### Reference-relative {display} by phase count", "",
                "| TBP | Method | " + " | ".join(headers) + " |",
                "|---:|:---|" + "---:|" * len(headers)]
    group_headers = " & ".join(rf"\multicolumn{{2}}{{c}}{{$N={count}$}}" for count in counts)
    rules = "".join(rf"\cmidrule(lr){{{3 + 2*index}-{4 + 2*index}}}" for index in range(len(counts)))
    latex = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             rf"\caption{{{description} for vials with reference $T_2<300$ ms.}}",
             rf"\label{{tab:tbp-{metric}-under300}}", r"\begin{tabular}{@{}rl" + "rr" * len(counts) + r"@{}}",
             r"\toprule", " & & " + group_headers + r" \\", rules,
             "TBP & Method & " + " & ".join([rf"{display} (\%) & Adj. $p$"] * len(counts)) + r" \\",
             r"\midrule"]
    for tbp in TBPS:
        if tbp != TBPS[0]:
            latex.append(r"\addlinespace")
        for index, method in enumerate(methods):
            tbp_label = str(tbp) if index == 0 else ""
            markdown_cells, latex_cells = [tbp_label, MAPE_METHOD_NAMES[method]], [tbp_label, MAPE_METHOD_NAMES[method]]
            for count in counts:
                row = lookup.get((count, tbp, method))
                if row is None:
                    markdown_cells.extend(("N/A", "—"))
                    latex_cells.extend(("N/A", "---"))
                    continue
                error, adjusted = row[f"{metric}_pct"], row["p_holm"]
                value = "NE" if error is None else f"{error:.2f}"
                p_value = "—" if adjusted is None else f"{adjusted:.4f}"
                latex_p = "---" if adjusted is None else p_value
                if row["phase_significantly_better"]:
                    p_value += "†"
                    latex_p += r"$^{\dagger}$"
                markdown_cells.extend((value, p_value))
                latex_cells.extend((value, latex_p))
            markdown.append("| " + " | ".join(markdown_cells) + " |")
            latex.append(" & ".join(latex_cells) + r" \\")
    markdown.extend([
        "", f"{support} within each condition and weights vials equally. "
        "N = 4 and 8 average independent batch errors; N = 16 pools alternate acquired phases and "
        "N = 32 pools all phases; both align the included batches before fitting.",
        "", "P-values compare each method with phase-based fitting and use Holm adjustment across all "
        f"phase counts and TBPs. † Lower phase-based {display} at adjusted p < 0.05. "
        "—, no test; N/A, method not applicable; NE, no matched estimate.", "",
    ])
    latex.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        rf"{support} and equal vial weights. $N=4,8$ average batch errors; "
        r"$N=16$ pools alternate phases and $N=32$ pools all phases; both correct between-batch phase drift. "
        r"$p$ compares each method with phase-based fitting, Holm-adjusted across phase counts and TBPs. "
        rf"$^{{\dagger}}$Phase-based {display} is lower at adjusted $p<0.05$. "
        r"---, no test; N/A, not applicable; NE, no matched estimate.",
        r"\end{minipage}", r"\end{table}", "",
    ])
    (output / f"{stem}.md").write_text("\n".join(markdown), encoding="utf-8")
    (output / f"{stem}.tex").write_text("\n".join(latex), encoding="utf-8")


def analyze_percent_error(fits, all_refs, output, *, metric):
    selected = [row for row in all_refs if row["primary_reference_valid"]
                and np.isfinite(row["reference_ms"]) and 0 < row["reference_ms"] < MAPE_REFERENCE_LIMIT_MS]
    if len(selected) < 2:
        raise ValueError("Need at least two eligible vials with positive reference T2 below 300 ms")
    labels = fits["analysis_labels"]
    masks = [labels == row["vial"] for row in selected]
    if not all(mask.any() for mask in masks):
        raise ValueError("An eligible reference vial has an empty analysis ROI")
    methods = fits["methods"].tolist()
    tbps = fits["tbps"].tolist()
    maps, failures, available = fits["t2_ms"], fits["failure"], fits["available"]
    active_replicates = fits["active_replicates"]
    rows, tests = [], []
    for count_index, count in enumerate(fits["counts"].tolist()):
        indices = np.flatnonzero(available[count_index]).tolist()
        applicable = [methods[index] for index in indices]
        phase_index = applicable.index("phase")
        for tbp in TBPS:
            tbp_index = tbps.index(tbp)
            active = active_replicates[count_index]
            estimates = maps[count_index, :, tbp_index][active][:, indices]
            flags = failures[count_index, :, tbp_index][active][:, indices]
            shared = np.all((flags == 0) & np.isfinite(estimates) & (estimates > 0), axis=1)
            cells = [[] for _ in selected]
            shared_fractions = []
            for vial_index, (reference, mask) in enumerate(zip(selected, masks, strict=True)):
                target = reference["reference_ms"]
                for batch_index in range(len(estimates)):
                    common = mask & shared[batch_index]
                    shared_fractions.append(common.sum() / mask.sum())
                    if common.sum() >= MIN_PIXELS:
                        matched = estimates[batch_index][:, common]
                        if metric == "mape":
                            errors = 100 * np.abs(matched.mean(axis=1) - target) / target
                        else:
                            percent_deviations = 100 * (matched.astype(np.float64) - target) / target
                            errors = np.sqrt(np.mean(np.square(percent_deviations), axis=1))
                        cells[vial_index].append(errors)
            vial_errors = aggregate(cells)
            if not vial_errors.size:
                vial_errors = np.empty((0, len(applicable)))
            for index, method in enumerate(applicable):
                values = vial_errors[:, index]
                contrasts = values - vial_errors[:, phase_index]
                statistics = {key.removesuffix("_ms") + "_pp" if key.endswith("_ms") else key: value
                              for key, value in infer(contrasts if method != "phase" else contrasts[:0]).items()}
                row = dict(n=count, tbp=tbp, method=method, vials=len(values),
                           paired_cells=sum(map(len, cells)), mean_shared_fraction=float(np.mean(shared_fractions)),
                           **{f"{metric}_pct": float(values.mean()) if values.size else None}, **statistics)
                if metric == "rmse":
                    row.update(eligible_vials=len(selected), excluded_vials=len(selected) - len(values),
                               excluded_cells=len(shared_fractions) - row["paired_cells"])
                rows.append(row)
                if method != "phase":
                    tests.append(row)
    adjust_holm(tests)
    for row in rows:
        row["phase_significantly_better"] = (row["p_holm"] is not None and row["p_holm"] < MAPE_ALPHA
                                               and row["mean_diff_pp"] > 0)
    write_csv(output / f"tbp_{metric}_comparisons.csv", rows)
    export_percent_error_tables(output, rows, methods, metric)
    record = {
        "exclusive_reference_t2_ceiling_ms": MAPE_REFERENCE_LIMIT_MS,
        "eligible_vials": [row["vial"] for row in selected],
        "excluded": [{"vial": row["vial"], "sphere": row["sphere"],
                      "reason": "Workbook provenance exclusion" if not row["primary_reference_valid"]
                      else "Outside positive reference T2 range under MAPE ceiling"}
                     for row in all_refs if row not in selected],
        "estimand": "100 * abs(fitted vial mean T2 - reference T2) / reference T2 per batch and vial; average batches within vials and weight vials equally. Positive comparator-minus-phase differences in percentage points favor phase-based.",
        "support": "Common valid voxels across all applicable methods within each N and TBP. Support can vary across columns. The all-method intersection excludes failed pixels and may select easier-to-fit voxels; this is not whole-map performance. The existing method-error table separately reports coverage for its broader cohort.",
        "inference": "Same two-sided exact vial sign-flip test and pointwise bootstrap as the ms analysis, applied to mean paired MAPE differences. Assumption diagnostics not computed. Holm is a separate family across all MAPE comparators, TBPs and N values, including nonestimable contrasts in the family size. MAPE tests are secondary and are not TBP interactions.",
        "holm_family_size": len(tests), "annotation_adjusted_p_threshold": MAPE_ALPHA,
        "schedule_design": "Four independent fits at N=4 and N=8; one pooled fit per TBP at N=16 (every second recorded phase starting at the first) and N=32 (all phases). Within each pooled subset and TBP, phase-only estimates in the vial ROIs align the constituent batches to batch 1. All methods use the adjusted images and effective RF angles, with schedule-matched SVNN training and nonuniform MIRACLE/ORACLE variants where needed. Offsets are in tbp_phase_alignment.json; statistical uncertainty is conditional on the estimated alignment. No test directly compares phase counts.",
    }

    if metric == "rmse":
        record.update(
            estimand="Within each vial and batch or pooled fit, compute sqrt(mean((100 * (fitted voxel T2 - reference T2) / reference T2)^2)) over shared valid voxels. Average replicate RMSE values within each vial and then weight retained vials equally. Unlike MAPE of the vial mean, this includes within-vial voxel dispersion.",
            inference="Exploratory secondary endpoint. Two-sided exact sign-flip test for zero-centered, independent, sign-symmetric vial contrasts; test statistic and effect size are the mean paired comparator-minus-phase contrast in percentage points. Positive values favor phase-based. No degrees of freedom or assumption diagnostics. Pointwise 95% percentile bootstrap by vial, not simultaneous.",
            adjustment="Separate Holm family for RMSE across applicable comparators, TBPs, and phase counts; planned nonestimable tests count in the family size. Does not control error jointly with MAPE. No tests of interactions or differences between phase counts.",
            estimable_tests=sum(row["p_exact"] is not None for row in tests),
            minimum_shared_pixels=MIN_PIXELS, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        )
        for row in record["excluded"]:
            row["reason"] = row["reason"].replace("MAPE ceiling", "RMSE ceiling")
    return record


def analyze(fits, metadata, output, *, include_rmse=False):

    all_refs = sorted(metadata["reference"], key=lambda row: row["vial"])
    selected = [row for row in all_refs if row["primary_reference_valid"]
                and np.isfinite(row["reference_ms"]) and 0 < row["reference_ms"] < REFERENCE_LIMIT_MS]
    if len(selected) < 2:
        raise ValueError("Need at least two reliably referenced vials below the reference T2 ceiling")
    references = [row["reference_ms"] for row in selected]
    labels = fits["analysis_labels"]
    masks = [labels == row["vial"] for row in selected]
    if not all(mask.any() for mask in masks):
        raise ValueError("An eligible reference vial has an empty analysis ROI")
    counts = fits["counts"].tolist()
    methods = fits["methods"].tolist()
    batches = fits["batches"].tolist()
    tbp_indices = [fits["tbps"].tolist().index(tbp) for tbp in TBPS]
    phase_index = methods.index("phase")
    summary, tests = [], []
    matched_vials = {}
    for count_index, count in enumerate(counts):
        if count not in (4, 8):
            continue
        times = fits["t2_ms"][count_index][:, tbp_indices]
        failures = fits["failure"][count_index][:, tbp_indices]
        valid = (failures == 0) & np.isfinite(times) & (times > 0)
        phase = [times[:, :, phase_index][:, :, mask] for mask in masks]
        phase_valid = [valid[:, :, phase_index][:, :, mask] for mask in masks]
        for method_index, method in enumerate(methods):
            if not fits["available"][count_index, method_index]:
                continue
            estimates = [times[:, :, method_index][:, :, mask] for mask in masks]
            validity = [valid[:, :, method_index][:, :, mask] for mask in masks]
            for tbp_index, tbp in enumerate(TBPS):
                metrics = method_summary([array[:, tbp_index] for array in estimates],
                                         [array[:, tbp_index] for array in validity], references, len(batches))
                summary.append(dict(n=count, method=method, tbp=tbp, **metrics))
            if method == "phase":
                continue
            matched, cell_count, shared_fraction, cells = matched_errors(
                estimates, phase, [left & right for left, right in zip(validity, phase_valid, strict=True)],
                references, len(batches))
            differences = matched[:, :, 0] - matched[:, :, 1] if matched.size else np.empty((0, len(TBPS)))
            matched_vials[f"N{count}-{method}"] = {
                str(row["vial"]): len(values) for row, values in zip(selected, cells, strict=True)
            }
            for contrast, vector in (
                ("tbp2-minus-tbp8", differences[:, 0] - differences[:, 2]),
                ("tbp4-minus-tbp8", differences[:, 1] - differences[:, 2]),
                *((f"tbp{tbp}", differences[:, index]) for index, tbp in enumerate(TBPS)),
            ):
                tests.append(dict(n=count, comparator=method, contrast=contrast,
                                  vials=len(vector), paired_cells=cell_count,
                                  mean_shared_fraction=shared_fraction, **infer(vector)))
    adjust_holm(tests)
    write_csv(output / "tbp_method_errors.csv", summary)
    write_csv(output / "tbp_contrasts.csv", tests)
    alignment = metadata["pooled_phase_alignment"]
    expected = {(count, tbp) for count in (16, 32) for tbp in TBPS}
    if len(alignment) != len(expected) or {(row["n"], row["tbp"]) for row in alignment} != expected:
        raise ValueError("Missing or duplicate pooled phase-alignment record")
    (output / "tbp_phase_alignment.json").write_text(
        json.dumps(alignment, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    methods_record = {
        "slice_profile_fit": metadata["slice_profile_fit"],
        "mape_analysis": analyze_percent_error(fits, all_refs, output, metric="mape"),
        "acquisition": "Measured post-GRAPPA coil images. The primary N=4/N=8 comparisons use independent batch fits, with a fixed within-batch N=4 subset; no interbatch correction is needed for those fits.",
        "estimand": "Absolute deviation in ms of fitted vial mean T2 from manufacturer reference at 21 C. Average batch-level errors within each vial, then weight vials equally.",
        "primary_contrast": "(Comparator minus phase absolute error at TBP 2) minus (Comparator minus phase absolute error at TBP 8); positive values mean the phase-based relative advantage is greater at TBP 2, not necessarily an absolute advantage at TBP 2.",
        "supporting_contrasts": "Difference of differences at TBP 4 versus 8, and comparator-minus-phase at each TBP. Positive per-TBP values favor phase-based.",
        "matching": "For each comparator, vial and batch use the same voxels valid in both methods across all three TBPs. Discard cells with fewer than the minimum shared pixels. Validity requires zero failure, finite positive T2. Retain each vial with any retained batch.",
        "descriptives": "Own-valid voxels per method and TBP, minimum pixels for the unpenalized summaries; mean and median across vial-level signed or absolute errors. Mean failure fraction includes all eligible cells. The descriptive penalized endpoint weights absolute error by valid fraction and charges the recorded penalty for the invalid fraction, including cells with fewer than the minimum voxels.",
        "test": "Two-sided exact vial-level sign-flip test; statistic is the mean vial contrast, H0 centered at zero under independent sign-symmetric vial contrasts. No degrees of freedom. Assumption diagnostics not provided.",
        "interval": "Pointwise 95% percentile bootstrap across vials; exploratory conditional uncertainty, not simultaneous coverage.",
        "adjustment": "One Holm family across all planned direct and interaction contrasts, both phase counts and applicable comparators; nonestimable contrasts count in family size. PLANET unavailable at N=4.",
        "family_size": len(tests), "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "minimum_pixels": MIN_PIXELS, "penalty_ms": FAILURE_PENALTY_MS,
        "exclusive_reference_t2_ceiling_ms": REFERENCE_LIMIT_MS,
        "eligible_vials": [row["vial"] for row in selected],
        "excluded": [{"vial": row["vial"], "sphere": row["sphere"],
                      "reason": "Workbook provenance exclusion" if not row["primary_reference_valid"]
                      else "Outside positive reference T2 range under ceiling"}
                     for row in all_refs if row not in selected],
        "matched_batch_count_per_vial": matched_vials,
        "limits": "TBP is a proxy for slice-profile distortion, not a direct measure or an isolated manipulation. Inference is conditional on successfully matched voxels, one phantom, and this acquisition. No practical superiority margin is specified.",
    }
    if include_rmse:
        methods_record["rmse_analysis"] = analyze_percent_error(fits, all_refs, output, metric="rmse")
    (output / "tbp_test_methods.json").write_text(json.dumps(methods_record, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(Path(inputs["metadata"]).read_text(encoding="utf-8"))
    with np.load(inputs["fits"], allow_pickle=False) as fits:
        analyze(fits, metadata, output)


if __name__ == "__main__":
    main()
