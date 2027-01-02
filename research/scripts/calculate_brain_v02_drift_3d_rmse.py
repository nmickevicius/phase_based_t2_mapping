"""Raw Vol02 three-plane maps and volumetric percent RMSE."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from calculate_brain_v02_drift_3d import (
    BASELINE_BANDS, COMPACT_RADIUS_MM, FOUR, MAX_LOCAL_RMS_RATIO, MAX_REFERENCE_SD_MS,
    MIN_PAIRED_FRACTION, PRIOR_ROI_RUN, RADIUS_MM, REFERENCE_RANGE_MS, RF,
    SAGITTAL_SHIFT, SIGNAL_CLEARANCE_MM, TARGET_TOLERANCE_MS, TISSUE_SPACING_MM,
    TISSUE_TARGETS_MS, calibrate, combine, fit_volume, metadata_scalar, prep,
    provisional_brain_labels, raw_signal_screen, scout_planes, select_rois, select_tissue_rois,
)

from vol02_tv_phase_contrast import TV_CONFIG, TV_METHODS, fit_tv_dual

REFERENCE_RANGE = (30., 200.)
FIT_LIMIT = 300.
METHODS = {
    'varpro4': 'N=4 VARPRO', 'phase4': 'N=4 Phase-based',
    'dual_zero': 'N=2 (theta=0)', 'dual_known': 'N=2 (Known theta)',
}


def eligible_reference(reference):
    low, high = REFERENCE_RANGE
    return np.isfinite(reference) & (reference >= low) & (reference <= high)


def summarize_branch(volumes, coords, *, reference_key='reference12', compare_tv=False):
    location = tuple(coords.T)
    reference = volumes[reference_key][location]
    eligible = eligible_reference(reference)
    reference = reference[eligible].astype(np.float64)
    methods = ({key: METHODS[key] for key in ('dual_zero', 'dual_known')} | TV_METHODS
               if compare_tv else {key: label for key, label in METHODS.items() if key != reference_key})
    report_ms = compare_tv or reference_key == 'varpro4'
    estimates = {key: volumes[key][location][eligible] for key in methods}
    valid = {key: np.isfinite(values) & (values <= FIT_LIMIT) for key, values in estimates.items()}
    common = np.logical_and.reduce(list(valid.values()))

    def metrics(values, selected):
        count = int(selected.sum())
        result = dict(voxels=count, fraction_of_reference_eligible=count / reference.size if reference.size else None,
                      rmse_percent=None)
        if report_ms:
            result['rmse_ms'] = None
        if count:
            errors_ms = values[selected].astype(np.float64) - reference[selected]
            result['rmse_percent'] = float(100. * np.sqrt(np.mean((errors_ms / reference[selected])**2)))
            if report_ms:
                result['rmse_ms'] = float(np.sqrt(np.mean(errors_ms**2)))
        return result

    summary = dict(
        foreground_voxels=len(coords), reference_eligible_voxels=int(reference.size),
        common_voxels=int(common.sum()),
        methods=[dict(method=key, label=label,
                      excluded_nonfinite=int((~np.isfinite(estimates[key])).sum()),
                      excluded_above_cutoff=int((np.isfinite(estimates[key]) & (estimates[key] > FIT_LIMIT)).sum()),
                      method_specific=metrics(estimates[key], valid[key]),
                      common_support=metrics(estimates[key], common))
                 for key, label in methods.items()],
    )

    if compare_tv:
        matched = []
        for original in ('dual_zero', 'dual_known'):
            regularized = f'{original}_tv'
            paired = valid[original] & valid[regularized]
            baseline = metrics(estimates[original], paired)
            denoised = metrics(estimates[regularized], paired)
            matched.append(dict(
                original_method=original, tv_method=regularized,
                original=baseline, tv=denoised,
                change_rmse_ms=denoised['rmse_ms'] - baseline['rmse_ms'] if paired.any() else None,
                change_rmse_percentage_points=(denoised['rmse_percent'] - baseline['rmse_percent']
                                               if paired.any() else None),
                original_only_voxels=int((valid[original] & ~valid[regularized]).sum()),
                tv_only_voxels=int((valid[regularized] & ~valid[original]).sum()),
            ))
        summary['matched_tv_comparisons'] = matched
    return summary


def tv_reference_summaries(volumes, coords):
    return {key: summarize_branch(volumes, coords, reference_key=key, compare_tv=True)
            for key in ('reference12', 'varpro4')}


def save_brain_agreement(out, brain, rss, planes, estimates):
    from vol02_hdbet import WEIGHTS_SHA256

    methods = ('phase4', 'dual_zero', 'dual_known')
    reference = estimates['varpro4']
    valid = {key: np.isfinite(estimates[key]) for key in ('varpro4', *methods)}
    support = brain & np.logical_and.reduce(tuple(valid.values()))
    if not support.any():
        raise ValueError('No voxels in the HD-BET mask have all four finite estimates')
    standard = reference[support].astype(np.float64)
    arrays = {key: estimates[key][support].astype(np.float64) - standard for key in methods}
    for plane in planes:
        name, index, axis = plane['name'], plane['index'], plane['axis']
        arrays[f'mask_{name}'] = np.take(brain, index, axis=axis)
        arrays[f'rss_{name}'] = np.take(rss, index, axis=axis)
    context = dict(
        reference='N=4 VARPRO', sign='Phase-based minus N=4 VARPRO (ms)',
        scope='No-drift, non-TV fits; common finite support inside the HD-BET mask; no additional range cutoff.',
        theta='Known theta is estimated from complementary cycles, not independently measured.',
        mask_provenance='Fresh HD-BET inference on the reconstructed coil-and-phase-cycle RSS grid; no test-time mirroring.',
        hd_bet_checkpoint_sha256=WEIGHTS_SHA256,
        brain_mask_voxels=int(brain.sum()), common_voxels=int(support.sum()),
        excluded_voxels=int(np.count_nonzero(brain & ~support)),
        nonfinite_within_brain={key: int(np.count_nonzero(brain & ~keep)) for key, keep in valid.items()},
        rss_display_max=float(np.percentile(rss[brain & (rss > 0)], 99)),
        planes=planes,
    )
    np.savez_compressed(out / 'vol02-brain-agreement.npz', **arrays,
                        metadata=np.array(json.dumps(context, default=metadata_scalar, allow_nan=False)))


def main(*, include_brain_agreement=True):
    torch.set_num_threads(1)
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    raw = inputs["observations"]
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    combined, geometry, timing = combine(raw)
    spacing = np.array(geometry["spacing_mm"])
    mask = prep(combined)
    if include_brain_agreement:
        from calculate_vol02_rss import reconstruct_rss
        from vol02_hdbet import extract_brain

        rss, rss_geometry = reconstruct_rss(raw)
        if (rss.shape != mask.shape or rss_geometry['axis_order'] != geometry['axis_order']
                or not np.allclose(rss_geometry['spacing_mm'], spacing, rtol=0, atol=1e-6)):
            raise ValueError('RSS and T2 grids differ')
        brain = extract_brain(rss, rss_geometry, inputs['hd-bet-weights'], out)
        print(f'HD-BET: {int(brain.sum()):,} voxels on the reconstructed RSS grid', flush=True)
    signal_core, raw_core = raw_signal_screen(combined, mask, spacing)
    tissue_labels, compact_masks, segmentation = provisional_brain_labels(combined, mask, spacing, RF)
    coords = np.argwhere(mask)
    blocks = np.floor(coords * spacing / 30).astype(int)
    folds = (blocks[:, 0] + 2 * blocks[:, 1] + 3 * blocks[:, 2]) % 4
    sign, convention_scores, drift = calibrate(combined, coords, folds, timing)
    volumes = fit_volume(combined, coords, folds, timing, sign, drift)
    baseline_rois, _ = select_rois(volumes, mask, spacing, signal_core,
                                   reference_range=(40., 120.), target_bands=BASELINE_BANDS)
    baseline = scout_planes(mask, baseline_rois, spacing)
    planes = [dict(plane) for plane in baseline]
    sagittal = next(plane for plane in planes if plane["name"] == "sagittal")
    axis = sagittal["axis"]
    grid_center = (mask.shape[axis] - 1) / 2
    direction = 1 if sagittal["index"] >= grid_center else -1
    sagittal["index"] += direction * SAGITTAL_SHIFT
    if not 0 <= sagittal["index"] < mask.shape[axis]:
        raise ValueError("Four-slice sagittal offset leaves the acquired grid")
    prior_rois, _ = select_tissue_rois(volumes, mask, spacing, signal_core, raw_core, tissue_labels, compact_masks)
    rois, selection = select_tissue_rois(
        volumes, mask, spacing, signal_core, raw_core, tissue_labels, compact_masks,
        targets=TISSUE_TARGETS_MS, excluded_rois=prior_rois)
    print("Targeted ROI results: " + json.dumps(rois, allow_nan=False, default=metadata_scalar), flush=True)
    selected_means = [roi["full_reference_mean_ms"] for roi in rois]
    baseline_means = [roi["full_reference_mean_ms"] for roi in baseline_rois]
    print(f"Provisional tissue scout: {segmentation['status']}; {selection}", flush=True)
    export = {}
    for plane in planes:
        for name, volume in volumes.items():
            export[f'{name}_{plane["name"]}'] = np.take(volume, plane['index'], axis=plane['axis'])
    metadata = dict(geometry=geometry, planes=planes, rois=rois, tissue_selection=selection, tissue_screen=segmentation,
                    tissue_targets_ms=TISSUE_TARGETS_MS, target_tolerance_ms=TARGET_TOLERANCE_MS,
                    prior_selection_run=PRIOR_ROI_RUN,
                    reconstructed_prior_footprints=[{key: roi[key] for key in ("tissue", "index_spl", "radius_mm")}
                                                    for roi in prior_rois],
                    roi_radius_mm=RADIUS_MM, compact_roi_radius_mm=COMPACT_RADIUS_MM, minimum_roi_spacing_mm=TISSUE_SPACING_MM,
                    reference_voxel_range_ms=REFERENCE_RANGE_MS, max_full_reference_sd_ms=MAX_REFERENCE_SD_MS,
                    minimum_paired_fraction=MIN_PAIRED_FRACTION, signal_clearance_mm=SIGNAL_CLEARANCE_MM,
                    max_local_rms_ratio=MAX_LOCAL_RMS_RATIO, signal_core_voxels=int(signal_core.sum()),
                    roi_status="provisional tissue-like candidates; anatomical identity and tissue purity not verified",
                    baseline_scout_planes=baseline, sagittal_index_shift=direction * SAGITTAL_SHIFT,
                    baseline_reference_mean_range_ms=[min(baseline_means), max(baseline_means)] if baseline_means else None,
                    selected_reference_mean_range_ms=[min(selected_means), max(selected_means)] if selected_means else None,
                    slice_selection="Recompute run 6d8e2673 scout logic from the same raw scan; move its sagittal plane four slices outward from grid center, keep axial and coronal.",
                    roi_selection='Prefer strict spheres; fill remaining slots with compact spheres whose voxels agree in all four contrast-rank masks and avoid extreme and opposite ranks. Compact spheres require split RMS homogeneity but omit the second signal erosion. Both tiers retain the reference T2 homogeneity and paired coverage screens, and require full N=12 ROI means within 10 ms of the tissue target. Rank within each tier and spatial stratum by target deviation, reference SD and paired coverage. Reject spheres that overlap footprints reconstructed by replaying the prior untargeted selector. N=2 T2 values do not rank candidates.',
                    coverage={name: int(np.isfinite(volume).sum()) for name, volume in volumes.items()},
                    volume_shape=list(mask.shape), foreground_voxels=int(mask.sum()),
                    phase_convention_scores=convention_scores, conjugated=sign < 0,
                    linear_drift_folds=drift, block_midpoints_elapsed_s=timing[1].tolist(),
                    block_spans_elapsed_s=timing[0].tolist(),
                    limitations='Contrast and geometry proxies are not anatomical segmentation. Class agreement and footprint clearance cannot exclude white matter, CSF or subvoxel mixing; all tissue labels are provisional. T2-targeted selection on the reference narrows its range and precludes interpreting agreement as whole-tissue performance. Reference SD measures spatial homogeneity, not test–retest stability. Reference shares data and drift calibration. Within-ROI SD is not measurement-noise SD.')
    volumes.update(fit_volume(combined, coords, folds, timing, sign, drift, varpro_only=True))
    corrected_summary = summarize_branch(volumes, coords)
    corrected_varpro_summary = summarize_branch(volumes, coords, reference_key='varpro4')
    corrected_varpro = volumes['varpro4']
    for plane in planes:
        export[f'varpro4_{plane["name"]}'] = np.take(corrected_varpro, plane['index'], axis=plane['axis'])
    corrected_varpro_voxels = int(np.isfinite(corrected_varpro).sum())
    tv_corrected, qc_corrected = fit_tv_dual(combined, coords, folds, timing, sign, drift, spacing, apply_drift=True)
    volumes.update(tv_corrected)
    corrected_tv_summary = tv_reference_summaries(volumes, coords)
    del corrected_varpro, volumes, volume, tv_corrected
    no_drift = fit_volume(combined, coords, folds, timing, sign, drift, apply_drift=False, include_varpro=True)
    tv_no_drift, qc_no_drift = fit_tv_dual(combined, coords, folds, timing, sign, drift, spacing, apply_drift=False)
    no_drift.update(tv_no_drift)
    del combined, tv_no_drift
    metadata['percent_rmse'] = dict(
        definition='100 * sqrt(mean(((estimate_ms - reference_ms) / reference_ms)**2))',
        scope='Full reconstructed 3D signal foreground, without a brain-only anatomical mask',
        reference='N=12 from the same drift branch and the same acquisition',
        reference_range_ms_inclusive=REFERENCE_RANGE,
        fit_upper_limit_ms_inclusive=FIT_LIMIT,
        exclusions='Nonfinite N=2/N=4 estimates or estimates strictly above the upper limit; values are not clipped.',
        method_specific='Each method uses all its eligible paired voxels.',
        common_support='Within each branch, all methods use the intersection of their eligible paired voxels.',
        drift_corrected=corrected_summary,
        no_drift=summarize_branch(no_drift, coords),
    )
    metadata['rmse_vs_varpro4'] = dict(
        rmse_ms_definition='sqrt(mean((estimate_ms - reference_ms)**2))',
        rmse_percent_definition=metadata['percent_rmse']['definition'],
        scope=metadata['percent_rmse']['scope'],
        reference='N=4 VARPRO from the same drift branch and the same acquisition; no N=12 eligibility gate',
        reference_range_ms_inclusive=REFERENCE_RANGE,
        fit_upper_limit_ms_inclusive=FIT_LIMIT,
        exclusions='Nonfinite phase-based estimates or estimates strictly above the upper limit; values are not clipped.',
        method_specific='Each method uses all its eligible paired voxels.',
        common_support='Within each branch, all three phase-based methods use the intersection of their eligible paired voxels.',
        drift_corrected=corrected_varpro_summary,
        no_drift=summarize_branch(no_drift, coords, reference_key='varpro4'),
    )
    metadata['tv_comparison'] = dict(
        method='Wrapped 3D TV regularization of the measured antipodal phase contrast before exact N=2 inversion',
        parameters=TV_CONFIG, spacing_mm=spacing.tolist(), precision='Default median-normalized magnitude weights',
        scope=metadata['percent_rmse']['scope'], reference_range_ms_inclusive=REFERENCE_RANGE,
        fit_upper_limit_ms_inclusive=FIT_LIMIT,
        references={'reference12': 'N=12', 'varpro4': 'N=4 VARPRO'},
        eligibility='Within branch and reference, finite reference values in range; reject nonfinite estimates and fits above the cutoff.',
        rmse_ms_definition=metadata['rmse_vs_varpro4']['rmse_ms_definition'],
        rmse_percent_definition=metadata['percent_rmse']['definition'],
        matched_tv_comparisons='Original and TV evaluate identical voxels within each theta strategy; change is TV minus original.',
        common_support='Intersection across both original and both TV fits for a given branch and reference.',
        drift_corrected=dict(optimizer=qc_corrected, comparisons=corrected_tv_summary),
        no_drift=dict(optimizer=qc_no_drift, comparisons=tv_reference_summaries(no_drift, coords)),
    )
    for plane in planes:
        for name, volume in no_drift.items():
            export[f'no_drift_{name}_{plane["name"]}'] = np.take(volume, plane['index'], axis=plane['axis'])
    metadata['no_drift_comparison'] = dict(slope_deg=0., fitted_foreground_voxels=len(coords),
                                          reference='N=12 refitted without linear drift correction',
                                          known_theta='Complementary-cycle theta refitted with slope fixed to zero')
    metadata['varpro4_comparison'] = dict(
        phase_indices=FOUR.tolist(), rf_degrees=np.rad2deg(RF[FOUR]).tolist(),
        method='Vendored complex VARPRO on the same four reconstructed cycles as N=4 Phase-based',
        scope='Full fitted foreground in each branch, with no N=12 T2 range gate on VARPRO fitting, with the original phase-profile eligibility and fit ceiling',
        phase_adjustment='No-drift fits use the unadjusted complex signals in the calibrated scanner phase convention. Drift-corrected fits use the same phase-only midpoint rotation as the phase-based fit and retain measured magnitudes; the rotation uses complementary-cycle calibration.',
        corrected_finite_voxels=corrected_varpro_voxels,
        no_drift_finite_voxels=int(np.isfinite(no_drift['varpro4']).sum()),
    )
    if include_brain_agreement:
        save_brain_agreement(out, brain, rss, planes, no_drift)
    metadata_json = json.dumps(metadata, indent=2, allow_nan=False, default=metadata_scalar) + '\n'
    np.savez_compressed(out / 'vol02-3d-planes.npz', **export)
    (out / 'vol02-3d-metadata.json').write_text(metadata_json)


if __name__ == '__main__':
    main()
