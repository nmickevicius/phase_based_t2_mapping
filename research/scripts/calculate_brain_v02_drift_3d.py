"""Reconstruct and fit Vol02 in 3D, saving only figure planes and ROI summaries."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
import torch

from calculate_brain_v02_drift_composite import t2_ms
from calculate_brain_v02_dual_diagnosis import (
    FLIP, FOUR, MAX_T2_MS, PAIR, RF, TE, TR, dual, maps, phase_drift, wrap,
)
from calculate_brain_v02_linear_drift import fit_drift, profile
from calculate_brain_v02_slice96 import gibbs, phase_design
from vol02_volume_recon import combine
from vol02_3d_roi_constraints import AXES, TISSUE_CODES, provisional_brain_labels, tissue_centers

MAPS = ('reference12', 'phase4', 'dual_zero', 'dual_known')
BATCH = 4096
RADIUS_MM = 2.0
COMPACT_RADIUS_MM = 1.5
MIN_SEPARATION_MM = 25.
MIN_PAIRED_FRACTION = .80
SIGNAL_CLEARANCE_MM = 0.5
MAX_LOCAL_RMS_RATIO = 1.20
BASELINE_BANDS = {50: (40., 60.), 70: (60., 80.), 90: (80., 100.), 110: (100., 120.)}
REFERENCE_RANGE_MS = (30., 150.)
MAX_REFERENCE_SD_MS = 5.
MAX_ROIS_PER_BAND = 2
SAGITTAL_SHIFT = 4
TISSUE_ROI_LIMIT = 4
TISSUE_SPACING_MM = 12.
TISSUE_TARGETS_MS = {"cortical_gray": 75., "white": 45.}
TARGET_TOLERANCE_MS = 10.
PRIOR_ROI_RUN = "bfde61e2-a098-4eb8-b49a-ef3b25bc77e7"


def prep(combined):
    for section in range(combined.shape[1]):
        combined[:, section] = gibbs.gibbs_removal_complex(combined[:, section], nshifts=40)
    power = np.zeros(combined.shape[1:], np.float32)
    for volume in combined:
        power += abs(volume)**2
    rms = np.sqrt(power / len(RF))
    labels, count = ndimage.label(rms > threshold_otsu(rms))
    if not count:
        raise ValueError('No foreground found in reconstructed volume')
    mask = ndimage.binary_fill_holes(labels == 1 + np.bincount(labels.ravel())[1:].argmax())
    return mask


def phases(combined, coords, indices):
    return np.angle(combined[(slice(None), *coords[indices].T)].T.copy()).astype(np.float64)


def calibrate(combined, coords, folds, timing):
    sample = np.concatenate([values[np.linspace(0, len(values) - 1, min(1536, len(values)), dtype=int)]
                             for fold in range(4) if len(values := np.flatnonzero(folds == fold))])
    angles = phases(combined, coords, sample)
    protocol = maps.Scan.from_radians(TR, TE, FLIP, RF).protocol()
    scores = []
    for sign in (1, -1):
        spectrum = torch.linalg.svdvals(phase_design(torch.from_numpy(sign * angles), protocol))
        ratio = spectrum[:, -1] / spectrum[:, -2]
        scores.append(float(ratio[torch.isfinite(ratio)].median()))
    if not np.isfinite(scores).all() or len(np.unique(folds[sample])) != 4:
        raise ValueError('Insufficient valid phase profiles for volumetric calibration')
    sign = -1 if scores[1] < scores[0] else 1
    angles *= sign
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    init, _, _, valid = phase_drift.profile_parameters(angles[:, other], RF[other], TR)
    details = {}
    fit_drift({'folds': folds[sample]}, details, angles, None, init, valid, timing)
    return sign, scores, details['linear_drift_folds']


def fit_volume(combined, coords, folds, timing, sign, drift_records, *, apply_drift=True,
               include_varpro=False, varpro_only=False):
    shape = combined.shape[1:]
    names = () if varpro_only else MAPS
    if include_varpro or varpro_only:
        names += ('varpro4',)
    volumes = {key: np.full(shape, np.nan, np.float32) for key in names}
    spans, times = timing
    rel = (times - times[PAIR].mean()) / spans[-1, 1]
    schedule = np.column_stack((-RF, rel))
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    scan4 = maps.Scan.from_radians(TR, TE, FLIP, RF[FOUR])
    for record in drift_records:
        fold = record['fold']
        slope = np.deg2rad(record['theta_change_deg']) if apply_drift else 0.
        all_indices = np.flatnonzero(folds == fold)
        for start in range(0, len(all_indices), BATCH):
            indices = all_indices[start:start+BATCH]
            angles = sign * phases(combined, coords, indices)
            initial, _, _, valid = phase_drift.profile_parameters(angles[:, other], RF[other], TR)
            if not valid.any():
                continue
            loc = tuple(coords[indices[valid]].T)
            angles = angles[valid]
            calibration, _ = profile(angles[:, other], initial[valid], schedule[other], slope)
            theta, e2 = calibration[:, 0], calibration[:, 1]
            if not varpro_only:
                reference, _ = profile(angles, e2 * np.exp(1j * theta), schedule, slope)
                volumes['reference12'][loc] = t2_ms(reference[:, 1])
            if apply_drift:
                phase = theta[:, None] - RF[FOUR]
                moving = 1 - e2[:, None] * np.exp(1j * (phase + slope * rel[FOUR]))
                static = 1 - e2[:, None] * np.exp(1j * phase)
                phase_adjustment = np.angle(moving * static.conj())
                four_angles = wrap(angles[:, FOUR] - phase_adjustment)
            else:
                four_angles = wrap(angles[:, FOUR])
            if 'varpro4' in volumes:
                profiles = combined[(slice(None), *loc)][FOUR].astype(np.complex128)
                if sign < 0:
                    profiles = profiles.conj()
                if apply_drift:
                    profiles *= np.exp(-1j * phase_adjustment.T)
                varpro = maps.fit_t2(torch.from_numpy(profiles[:, None, :].copy()), scan4,
                                     methods=('varpro',), max_t2_ms=MAX_T2_MS)['varpro']
                volumes['varpro4'][loc] = varpro.t2_ms.numpy().ravel()
            if varpro_only:
                continue
            four = maps.fit_phase(torch.from_numpy(four_angles.T[:, None, :].copy()), scan4,
                                  max_t2_ms=MAX_T2_MS)
            volumes['phase4'][loc] = four.t2_ms.numpy().ravel()
            pair = four_angles[:, [int(np.flatnonzero(FOUR == value)[0]) for value in PAIR]]
            for name, which_theta in (('dual_zero', np.zeros_like(theta)), ('dual_known', theta)):
                fitted = dual.known_theta(pair, which_theta, RF[PAIR], TR, max_t2_s=MAX_T2_MS / 1000)
                volumes[name][loc] = 1000 * fitted['t2'].numpy()
        branch = 'drift-corrected' if apply_drift else 'no-drift'
        print(f'Fitted {branch} spatial fold {fold + 1}/4 on {len(all_indices):,} foreground voxels', flush=True)
    return volumes


def raw_signal_screen(combined, mask, spacing):
    """Intersect local RMS homogeneity tests on disjoint phase-cycle subsets."""
    raw_core = mask.copy()
    cycle_order = np.argsort(np.mod(RF, 2 * np.pi), kind="stable")
    for cycles in (cycle_order[::2], cycle_order[1::2]):
        power = np.zeros(mask.shape, dtype=np.float32)
        for cycle in cycles:
            power += np.abs(combined[cycle]) ** 2
        rms = np.sqrt(power / len(cycles))
        high = ndimage.maximum_filter(rms, size=3, mode="constant", cval=np.inf)
        low = ndimage.minimum_filter(rms, size=3, mode="constant", cval=0.)
        raw_core &= np.isfinite(high) & (low > 0.) & (high <= MAX_LOCAL_RMS_RATIO * low)
    reach = 1 + np.ceil(SIGNAL_CLEARANCE_MM / spacing).astype(int)
    offsets = np.indices(tuple(2 * reach + 1)) - reach[:, None, None, None]
    gaps = np.maximum(np.abs(offsets) - 1, 0) * spacing[:, None, None, None]
    footprint = np.linalg.norm(gaps, axis=0) <= SIGNAL_CLEARANCE_MM
    return ndimage.binary_erosion(raw_core, structure=footprint, border_value=0), raw_core


def scout_planes(mask, rois, spacing):
    median = np.median(np.argwhere(mask), axis=0)
    planes = []
    for name, axis in AXES.items():
        centers = [roi["index_spl"][axis] for roi in rois]
        choices = set(centers) | {int(round(median[axis]))}
        index = min(choices, key=lambda value: (
            -sum(abs(value - center) * spacing[axis] < RADIUS_MM for center in centers),
            abs(value - median[axis]), value))
        planes.append(dict(name=name, axis=axis, index=int(index)))
    return planes


def select_rois(volumes, mask, spacing, signal_core, *, reference_range, target_bands, priority=None,
                permitted_centers=None, tissue=None, existing=(), audit=None,
                radius_mm=RADIUS_MM, tier=None, tissue_limit=TISSUE_ROI_LIMIT,
                targeted=False, excluded_rois=()):
    reference, paired = volumes['reference12'], volumes['dual_known']
    lower, upper = reference_range
    fit_mask = mask & signal_core & np.isfinite(reference) & (reference >= lower) & (reference <= upper)
    distance = ndimage.distance_transform_edt(np.pad(fit_mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    reach = np.ceil(radius_mm / spacing).astype(int)
    offsets = np.indices(tuple(2 * reach + 1)).reshape(3, -1).T - reach
    offsets = offsets[np.linalg.norm(offsets * spacing, axis=1) <= radius_mm]
    center = np.median(np.argwhere(mask), axis=0)
    center_ok = distance > radius_mm
    if permitted_centers is not None:
        center_ok &= permitted_centers
    grid = np.argwhere(center_ok)
    overlapping_prior = np.zeros(len(grid), dtype=bool)
    for prior in excluded_rois:
        delta_mm = (grid - prior["index_spl"]) * spacing
        overlapping_prior |= np.linalg.norm(delta_mm, axis=1) <= radius_mm + prior["radius_mm"]
    if audit is not None:
        signal = mask & signal_core
        signal_distance = ndimage.distance_transform_edt(np.pad(signal, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        audit.update(signal_clean_centers=int(np.count_nonzero(permitted_centers & (signal_distance > radius_mm))),
                     finite_reference_in_range_centers=len(grid), homogeneous_reference_centers=0,
                     target_band_centers=0, prior_overlap_rejections=0)
    if len(offsets) < 2:
        raise ValueError("ROI radius covers fewer than two voxel centers")
    ranked = {target: [] for target in target_bands}
    for start in range(0, len(grid), 2048):
        centers = grid[start:start+2048]
        loc = tuple((centers[:, None, :] + offsets[None, :, :]).transpose(2, 0, 1))
        ref, dual_values = reference[loc], paired[loc]
        matched = np.isfinite(dual_values)
        counts = matched.sum(axis=1)
        divisor = np.maximum(counts, 1)
        ref_mean = np.where(matched, ref, 0.).sum(axis=1) / divisor
        dual_mean = np.where(matched, dual_values, 0.).sum(axis=1) / divisor
        sd_divisor = np.maximum(counts - 1, 1)
        ref_sd = np.sqrt(np.where(matched, (ref - ref_mean[:, None])**2, 0.).sum(axis=1) / sd_divisor)
        dual_sd = np.sqrt(np.where(matched, (dual_values - dual_mean[:, None])**2, 0.).sum(axis=1) / sd_divisor)
        rmse = np.sqrt(np.where(matched, (ref - dual_values)**2, 0.).sum(axis=1) / divisor)
        full_ref_mean = ref.mean(axis=1)
        full_ref_sd = ref.std(axis=1, ddof=1)
        for target, (band_lo, band_hi) in target_bands.items():
            within_band = (full_ref_mean >= band_lo) & (full_ref_mean < band_hi)
            if targeted or band_hi == upper:
                within_band |= full_ref_mean == upper
            homogeneous = within_band & (full_ref_sd <= MAX_REFERENCE_SD_MS)
            if audit is not None:
                audit["target_band_centers"] += int(np.count_nonzero(within_band))
                audit["homogeneous_reference_centers"] += int(np.count_nonzero(homogeneous))
            eligible = homogeneous & (counts >= max(2, np.ceil(MIN_PAIRED_FRACTION * len(offsets))))
            overlap = overlapping_prior[start:start + len(centers)]
            if audit is not None:
                audit["prior_overlap_rejections"] += int(np.count_nonzero(eligible & overlap))
            for index in np.flatnonzero(eligible & ~overlap):
                point = centers[index]
                quadrant = int(point[1] >= center[1]) * 2 + int(point[2] >= center[2])
                target_cost = 2 * abs(full_ref_mean[index] - target) if tissue is None or targeted else 0.
                score = target_cost + full_ref_sd[index] + 10 * (1 - counts[index] / len(offsets))
                ranked[target].append((float(score), tuple(point.tolist()), quadrant,
                                       float(ref_mean[index]), float(dual_mean[index]), float(ref_sd[index]),
                                       float(dual_sd[index]), float(rmse[index]), int(counts[index]),
                                       float(full_ref_mean[index]), float(full_ref_sd[index])))
    chosen = []
    limit = MAX_ROIS_PER_BAND if tissue is None else tissue_limit
    separation = MIN_SEPARATION_MM if tissue is None else TISSUE_SPACING_MM
    for target in sorted(ranked, reverse=True) if priority is None else priority:
        if priority is not None and target == max(ranked):
            candidates = sorted(ranked[target], key=lambda item: (-item[-2], item))
        elif priority is not None and target == min(ranked):
            candidates = sorted(ranked[target], key=lambda item: (item[-2], item))
        else:
            candidates = sorted(ranked[target])
        groups = sorted(range(4), key=lambda group: sum(item[2] == group for item in candidates))
        count = 0
        passes = groups + [None] * limit
        used_groups = set()
        for group in passes:
            if count == limit:
                break
            for score, point, quadrant, ref_mean, dual_mean, ref_sd, dual_sd, rmse, count_paired, full_mean, full_sd in candidates:
                if group is not None and (quadrant != group or quadrant in used_groups):
                    continue
                if any(np.linalg.norm((np.array(point) - roi['index_spl']) * spacing) < separation
                       for roi in (*existing, *chosen)):
                    continue
                count += 1
                used_groups.add(quadrant)
                name = f'{target}-{count}' if tissue is None else f'{tissue}-like-{tier}-{count}'
                chosen.append(dict(tissue="unclassified" if tissue is None else f"{tissue}_like",
                                   selection_tier=tier, radius_mm=radius_mm,
                                   roi=name, target_ms=target if tissue is None or targeted else None, index_spl=list(point),
                                   quadrant=quadrant, score_ms=score, reference_mean_ms=ref_mean,
                                   n2_mean_ms=dual_mean, reference_sd_ms=ref_sd, n2_sd_ms=dual_sd,
                                   rmse_ms=rmse, voxels=len(offsets), paired_voxels=count_paired,
                                   full_reference_mean_ms=full_mean, full_reference_sd_ms=full_sd))
                break
    return sorted(chosen, key=lambda item: (item['target_ms'] or 0, item['roi'])), {target: len(items) for target, items in ranked.items()}


def select_tissue_rois(volumes, mask, spacing, signal_core, raw_core, labels, compact_masks, *,
                       targets=None, excluded_rois=()):
    names = ("cortical_gray", "white")
    strict = tissue_centers(labels, spacing, RADIUS_MM, SIGNAL_CLEARANCE_MM) if np.any(
        labels == TISSUE_CODES["csf"]) else {}
    rois, counts = [], {}
    selected = dict.fromkeys(names, 0)
    lower, upper = REFERENCE_RANGE_MS
    reach = np.ceil(COMPACT_RADIUS_MM / spacing).astype(int)
    offsets = np.indices(tuple(2 * reach + 1)) - reach[:, None, None, None]
    sphere = np.linalg.norm(offsets * spacing[:, None, None, None], axis=0) <= COMPACT_RADIUS_MM
    for tier, radius, signal in (("strict", RADIUS_MM, signal_core), ("compact", COMPACT_RADIUS_MM, raw_core)):
        for name in names:
            key = (lower + upper) / 2 if targets is None else targets[name]
            band = (lower, upper) if targets is None else (key - TARGET_TOLERANCE_MS, key + TARGET_TOLERANCE_MS)
            tissue_mask = labels == TISSUE_CODES[name] if tier == "strict" else compact_masks.get(name)
            centers = strict.get(name) if tier == "strict" else None
            if tier == "compact" and tissue_mask is not None and np.count_nonzero(sphere) >= 3:
                centers = ndimage.binary_erosion(tissue_mask, structure=sphere, border_value=0)
            audit = dict(class_voxels=int(tissue_mask.sum()) if tissue_mask is not None else 0,
                         interior_centers=int(centers.sum()) if centers is not None else 0,
                         signal_clean_centers=0, finite_reference_in_range_centers=0,
                         homogeneous_reference_centers=0, target_band_centers=0, prior_overlap_rejections=0,
                         eligible_centers=0, selected=0)
            remaining = TISSUE_ROI_LIMIT - selected[name]
            counts[f"{name}_{tier}"] = audit
            if remaining == 0 or not audit["interior_centers"]:
                audit["selection_skipped"] = 1
                continue
            group, candidates = select_rois(
                volumes, mask, spacing, signal, reference_range=REFERENCE_RANGE_MS,
                target_bands={key: band}, permitted_centers=centers, tissue=name,
                existing=rois, audit=audit, radius_mm=radius, tier=tier, tissue_limit=remaining,
                targeted=targets is not None, excluded_rois=excluded_rois)
            rois.extend(group)
            selected[name] += len(group)
            audit.update(eligible_centers=candidates[key], selected=len(group))
    return rois, counts


def metadata_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported metadata value: {type(value).__name__}')


def main():
    torch.set_num_threads(1)
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    raw = inputs["observations"]
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    combined, geometry, timing = combine(raw)
    spacing = np.array(geometry["spacing_mm"])
    mask = prep(combined)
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
    del volumes
    selected_slices = np.logical_or.reduce([coords[:, plane['axis']] == plane['index'] for plane in planes])
    display_coords, display_folds = coords[selected_slices], folds[selected_slices]
    corrected_varpro = fit_volume(combined, display_coords, display_folds, timing, sign, drift,
                                 varpro_only=True)['varpro4']
    for plane in planes:
        export[f'varpro4_{plane["name"]}'] = np.take(corrected_varpro, plane['index'], axis=plane['axis'])
    corrected_varpro_voxels = int(np.isfinite(corrected_varpro).sum())
    del corrected_varpro
    no_drift = fit_volume(combined, display_coords, display_folds, timing, sign, drift,
                          apply_drift=False, include_varpro=True)
    del combined
    for plane in planes:
        for name, volume in no_drift.items():
            export[f'no_drift_{name}_{plane["name"]}'] = np.take(volume, plane['index'], axis=plane['axis'])
    metadata['no_drift_comparison'] = dict(slope_deg=0., fitted_foreground_voxels=int(selected_slices.sum()),
                                          reference='N=12 refitted without linear drift correction',
                                          known_theta='Complementary-cycle theta refitted with slope fixed to zero')
    metadata['varpro4_comparison'] = dict(
        phase_indices=FOUR.tolist(), rf_degrees=np.rad2deg(RF[FOUR]).tolist(),
        method='Vendored complex VARPRO on the same four reconstructed cycles as N=4 Phase-based',
        scope='Display-plane foreground only, with the original phase-profile eligibility and fit ceiling',
        phase_adjustment='No-drift fits use the unadjusted complex signals in the calibrated scanner phase convention. Drift-corrected fits use the same phase-only midpoint rotation as the phase-based fit and retain measured magnitudes; the rotation uses complementary-cycle calibration.',
        corrected_finite_voxels=corrected_varpro_voxels,
        no_drift_finite_voxels=int(np.isfinite(no_drift['varpro4']).sum()),
    )
    metadata_json = json.dumps(metadata, indent=2, allow_nan=False, default=metadata_scalar) + '\n'
    np.savez_compressed(out / 'vol02-3d-planes.npz', **export)
    (out / 'vol02-3d-metadata.json').write_text(metadata_json)


if __name__ == '__main__':
    main()
