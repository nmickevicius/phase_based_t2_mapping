# Manuscript figure regeneration

StillTeX prepares the project-local Python environment from `research/requirements.txt`. Recipes do not install software themselves, use the network, or invoke TeX. Figure files, companion numeric outputs, and provenance land in the run outputs, not `figures/`.

## Figure-to-source index

The four listed legacy PNG exports matched the corresponding existing manuscript PNG byte-for-byte (SHA-256). The new plotting code targets the same data and panels, not byte-identical rendering: it uses Matplotlib mathtext, fixed canvas dimensions and 300-dpi PNG output rather than the old TeX-rendered, tightly cropped 600-dpi export. MRI maps use the original grids with nearest-neighbor display; PDF plots retain vector elements where possible.

| Manuscript figure | Recipe in `research/experiments/` | Legacy PNG and original producer in `pc-bssfp-2d-phantom` | Regeneration scope |
| --- | --- | --- | --- |
| `figure_dual_pc_sensitivity.png` | `dual_pc_sensitivity.json` | `exploratory_two_cycle_phase/results/normalized_sensitivity/figures/precision_90_270_dimensionless.png`; `exploratory_two_cycle_phase/normalized_sensitivity.py` | Recalculate the analytic grid, compare it to the archived grid, and export unclipped SD as CSV, including `inf` where the first-order estimator is singular. The 0.5° SD is per image, with independent phase errors and exactly known off-resonance. |
| `figure_distorted_ellipse_slice_profile.png` | `distorted_ellipse_slice_profile.json` | `rf_slice_profile/combined/figures/rf_bssfp_combined.png`; `plot_rf_bssfp_combined.py` | Replot the saved deterministic **simulation** arrays, not rerun the Bloch solver. The upstream parameters, software version, validation record and original code hashes are in `rf_slice_profile/combined/provenance.json`. |
| `figure_phase_correction_scatter_tbp.png` | `phase_correction_scatter_tbp.json` | `exploratory_phase_only_drift/batch_size_comparison/voxel_examples/figures/correction_examples_2x6_scatter_only.png`; `exploratory_phase_only_drift/illustrate_batch_correction.py` | Replot measured scatter points and saved raw/corrected maps; report the archived selected-voxel estimates. No smoothing, new fits, or raw-data reconstruction. |
| `figure_N2_phase_based_2D.png` | `n2_phase_based_2d.json` | `exploratory_two_cycle_phase/results/tbp4/figures/combined_tbp4_linear_theta8.png`; `exploratory_two_cycle_phase/tbp4_display.py` | Reproduce TBP-4 maps from measured post-GRAPPA coil images, derive the reference values from the manufacturer workbook, and recalculate vial statistics. The calibrated pair uses theta estimated from the same eight-cycle batch that includes the pair. |
| `figure_N2_phase_based_3D.png` | Not registered | No matching source export, 3D acquisition, or verified map bundle identified in the connected resources | Blocked; the manuscript PNG is not a quantitative input. |

## Figure 4 reproduction boundary

`data-20261218-bssfp/reconstruction.h5` is the measured input. The calculation reads `coil_images` plus acquisition metadata and starts after scanner-level GRAPPA. It does not read stored RSS, fitted maps, or archived reference CSV files. The manufacturer workbook is declared separately as reference data. The vendored implementation origins and hashes are in `research/vendor/provenance.json`.

The calculation records the regenerated coil combination and Gibbs-corrected images, RSS, weights, ROI masks and centers, calibrated T₂ maps and failure masks, interpolated references, and quality checks. The results stage computes vial statistics and draws the publication panels from the new calculation outputs. To verify a fresh run in StillTeX, use from-data mode (bypasses intermediate caches) and inspect the new notebook entry and its outputs before replacing any manuscript figure.

### Verified Figure 4 run

StillTeX run `f3261452-6305-41c7-b798-86e140a1e947` completed on December 26, 2026 in `from-data` mode without reusing cached calculations. The notebook entry records the measured HDF5 and reference workbook as inputs, plus five newly generated intermediates. The PNG (6600 × 3060 at 300 dpi), PDF, vial statistics CSV, and comparison statistics CSV match the SHA-256 hashes of the completed archive-based replot `ff6a5ba8-2ecf-49de-9b25-0fec45503351`. This verifies agreement with the replot, not byte identity with the original manuscript PNG or reproduction of scanner-level GRAPPA.

## What is needed for the 3D figure

Connect the original 3D figure-generation code and its inputs. For a figure-level regeneration, the corresponding fitted 3D maps for N=16, N=4, and both N=2 variants, ROI masks/reference values, and the original slice/orientation and display settings would suffice if they include every plotted quantity. To regenerate from measurements, connect the reconstructed 16-cycle 3D SPI data and acquisition/phase-cycle metadata, together with the original reconstruction/fitting settings and reference measurements. Keep the existing 3D PNG as a visual reference only.

The manuscript was not changed or compiled.

## Batch fitting and comparisons

`research/experiments/batch_fit_comparison.json` starts at the linked measured post-GRAPPA `coil_images`. It recalculates preprocessing, masks and fits rather than reading archived fitted maps. Each of the four recorded scans is fit independently, without between-batch drift correction. N=4 uses every other phase starting at each batch's first acquired phase, fixed before fitting; it is not a search over subsets. PLANET is included at N=8 only. SVNN uses the declared original 20° uniform-schedule models (synthetically trained upstream), not archived phantom estimates. The pipeline validates that the model and scan schedules match.

For inference, each eligible vial contributes one paired mean difference per comparator and N, averaging its four batches and three TBPs. The primary loss combines the absolute error of the valid-pixel vial mean (weighted by its valid-pixel fraction) with a 2000 ms loss for the failed fraction, tied to the fit ceiling. This keeps fit failures in the comparison. Sphere 2 is excluded for vendor-documented drift; the eligible vial above 400 ms is included in inference but is outside the scatter window. Positive comparator-minus-phase effects favor Phase-based. Report 95% pointwise vial-bootstrap intervals (20,000 draws, seed 20261226), two-sided exact vial sign-flip p-values under independent symmetric vial contrasts, and Holm-adjusted p-values across both N values. The shared-valid-voxel comparison (at least three shared pixels per cell) is a descriptive sensitivity analysis; both coverage and the number of retained cells are reported. These are conditional, single-phantom comparisons; repeated voxels, TBPs and batches are not independent replicates, and the estimates do not establish generalization to new acquisitions or phantoms.

The recipe exports `statistical_report.md` and `method_comparisons.csv` in Results, alongside the linear scatter grids and combined map plate. The earlier vial statistics and batch rankings remain in the completed StillTeX notebook run `c45c8318-c95d-43f6-a5ea-43e11414e108`. The map batch minimizes the pre-specified N=8 phase-based loss across all eligible vials and TBPs; the same selected batch is shown at all three TBPs, on one shared 5–1,000 ms logarithmic scale. This best-batch display is descriptive and is not used for inference. Plot typography uses the bundled Computer Modern Roman face and Computer Modern mathtext, with large labels and ticks. No external TeX executable or TeX compilation is used.

### TBP accuracy and phase alignment

The `slice_profile_tbp_accuracy.json` recipe uses the measured post-GRAPPA coil images and manufacturer reference workbook. Its MAPE table keeps the independent N=4 and N=8 fits. Pooled N=16 uses alternate recorded phases and N=32 uses all phases. Each pooled fit estimates phase-only drift separately within its own subset and TBP, aligning the included eight-cycle batches to batch 1 before fitting at the resulting effective RF angles. SVNN models for the corrected schedules use simulated bSSFP training profiles only; the evaluated data are measured. The Results artifact `tbp_phase_alignment.json` records drift offsets, effective RF angles, and training settings.
