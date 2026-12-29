"""Export the paired phantom comparison as a report and machine-readable table."""
from math import isfinite

from batch_fit_stats import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, FAILURE_PENALTY_MS, compare_methods

METHOD_NAMES = {
    "slice_profile_fit": "Slice Profile Fit", "lore_gn": "LORE-GN", "miracle": "MIRACLE", "oracle": "ORACLE",
    "planet": "PLANET", "svnn": "SVNN (complex)", "varpro": "VARPRO",
}
ALPHA = 0.05


def signed(value):
    return f"{value:+.3f}" if isfinite(value) else "Not estimable"


def describe_tests(lines, results):
    for direction, label in ((1, "Favored phase-based"), (-1, "Favored the comparator")):
        names = [METHOD_NAMES[row["comparator"]] for row in results
                 if row["p_holm"] <= ALPHA and direction * row["comparator_minus_phase_ms"] > 0]
        if names:
            lines.append(f"- **{label} at Holm-adjusted p ≤ {ALPHA:.2f}:** {', '.join(names)}.")
    unresolved = [METHOD_NAMES[row["comparator"]] for row in results if row["p_holm"] > ALPHA]
    if unresolved:
        lines.append(f"- **Did not meet the adjusted threshold:** {', '.join(unresolved)}. "
                     "This does not establish equivalence.")


def write_statistical_report(run, rows):
    comparisons = compare_methods(rows)
    if not comparisons:
        raise ValueError("No paired method comparisons were available for the statistical report")
    fields = tuple(comparisons[0])
    run.table("method_comparisons.csv", fields, ([row[field] for field in fields] for row in comparisons))
    lines = [
        "# Statistical report: phase-based phantom T₂ fitting",
        "",
        "**How to read the results.** Differences are comparator minus phase-based. Positive values "
        "favor phase-based (lower error); negative values favor the comparator. Use Holm-adjusted "
        "p-values for multiplicity-controlled decisions. Intervals are pointwise, not multiplicity-adjusted.",
        "",
    ]
    for count in sorted({row["n"] for row in comparisons}, reverse=True):
        results = [row for row in comparisons if row["n"] == count]
        lines.extend([f"## N = {count} phase cycles", ""])
        if count == 4:
            lines.extend(["PLANET is not applicable at N = 4 and was not tested.", ""])
        describe_tests(lines, results)
        lines.extend([
            "",
            "| Comparator | Vials | Paired cells | Difference (ms) | 95% CI (ms) | Exact p | Holm p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in results:
            lines.append(
                f"| {METHOD_NAMES[row['comparator']]} | {row['vial_count']} | {row['paired_cells']} "
                f"| {signed(row['comparator_minus_phase_ms'])} "
                f"| [{signed(row['ci95_low_ms'])}, {signed(row['ci95_high_ms'])}] "
                f"| {row['p_sign_flip']:.4g} | {row['p_holm']:.4g} |"
            )
        lines.extend([
            "", "**Fit failures and shared-valid-pixel sensitivity**", "",
            "| Comparator | Comparator failure | Phase-based failure | Shared-valid difference (ms) "
            "| Shared cells | Shared vials |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for row in results:
            lines.append(
                f"| {METHOD_NAMES[row['comparator']]} | {row['comparator_failure_fraction']:.1%} "
                f"| {row['phase_failure_fraction']:.1%} | {signed(row['shared_valid_difference_ms'])} "
                f"| {row['shared_valid_cells']} | {row['shared_valid_vials']} |"
            )
        lines.append("")
    lines.extend([
        "## Methods and limitations", "",
        "- **Design.** Fits start from measured post-GRAPPA coil images, not scanner k-space. "
        "The four batches are fit independently across TBP 2, 4, and 8. The N = 4 analysis uses "
        "every other acquired phase, starting at the first within each batch. The comparisons "
        "use all four batches, not just the batch illustrated in the combined map.",
        "- **Slice Profile Fit.** Bounded complex nonlinear least squares using a cubic interpolant "
        "of the Figure 3 finite-RF Bloch signal. Direct audits trigger local refits when the interpolant "
        "misses the prediction tolerance. Final slice-grid checks do not establish T₂ identifiability.",
        "- **Primary outcome.** Each vial's loss within a batch and TBP is the absolute deviation "
        "of its valid-pixel mean from the manufacturer's 21 °C reference, weighted by the valid-pixel "
        f"fraction, plus {FAILURE_PENALTY_MS:g} ms times the failed-pixel fraction. This penalty is "
        "tied to the fit ceiling. Sphere 2 is excluded for documented reference drift.",
        "- **Inference.** Each vial contributes one paired contrast after averaging its 12 batch/TBP cells. "
        f"Pointwise 95% percentile intervals use {BOOTSTRAP_DRAWS:,} vial bootstrap draws "
        f"(seed {BOOTSTRAP_SEED}). Two-sided exact sign-flip tests assume independent, symmetric vial "
        f"contrasts under the null. Holm adjustment covers all {len(comparisons)} tests across N = 4 and N = 8.",
        "- **Sensitivity.** Failure percentages are mean failed-pixel fractions across eligible cells. "
        "The shared-valid analysis compares absolute errors only on pixels both methods fit, requiring "
        "at least three shared pixels per cell. It is descriptive and conditions on successful fits.",
        "- **Scope.** Results are conditional on one phantom, the reference values, and the failure penalty. "
        "Voxels, batches, and TBPs do not provide independent replicates. These comparisons do not "
        "establish generalization to new phantoms or acquisitions.",
        "", "The companion `method_comparisons.csv` contains the unrounded estimates.", "",
    ])
    (run.output / "statistical_report.md").write_text("\n".join(lines), encoding="utf-8")
