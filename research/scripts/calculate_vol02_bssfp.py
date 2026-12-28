"""Motion-averaged, raw Philips stack-of-stars phase-based abdominal T2 scout."""
from importlib import import_module
from itertools import permutations
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
research_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(research_dir))

import numpy as np
package = import_module("vendor")
if Path(package.__file__).resolve().parent != research_dir / "vendor":
    raise ImportError("Expected the Vol02 vendor package from the project snapshot")
sos = import_module(".vol02_stack_of_stars", package.__name__)
calibration = import_module(".vol02_calibration", package.__name__)
sense = import_module(".vol02_sense", package.__name__)

SCAN_IDS = ("004", "005", "006", "007")
PAIR = (1, 3)
UPPER = np.triu_indices(4, k=1)


def phase_fit(signal, rf):
    """Manuscript G-matrix inversion with two-step phase-only SVD, k=10."""
    basis = np.stack((np.cos(rf / 2), np.sin(rf / 2)), axis=-1)
    rotated = np.angle(signal) + rf / 2
    normal = np.stack((-np.sin(rotated), np.cos(rotated)), axis=-1)
    design = (normal[..., :, :, None] * basis[:, None, :]).reshape(-1, 4, 4)
    _, _, vectors = np.linalg.svd(design, full_matrices=False)
    initial = vectors[:, -1].reshape(-1, 2, 2)
    power = np.sum((initial @ basis.T)**2, axis=1)
    weights = np.sqrt(np.maximum(power, power.mean(axis=-1, keepdims=True) / 10))
    _, singular, vectors = np.linalg.svd(weights[..., None] * design, full_matrices=False)
    matrix = vectors[:, -1].reshape(-1, 2, 2)
    eta = 2 * np.linalg.det(matrix) / np.sum(matrix**2, axis=(1, 2))
    col0 = matrix[:, 0, 0] + 1j * matrix[:, 1, 0]
    col1 = (matrix[:, 0, 1] + 1j * matrix[:, 1, 1]) / 1j
    p_term, q_term = (col0 + col1) / 2, (col1 - col0) / 2
    theta = np.angle(q_term * p_term.conj())
    nonsingular = singular[:, -2] > 1e-10 * singular[:, 0]
    valid = nonsingular & (eta > 0) & (eta < 1)
    theta_valid = valid & (np.abs(q_term) > 1e-7 * np.abs(p_term))
    ratio = np.full(eta.shape, np.nan)
    ratio[valid] = 1 / np.arctanh(eta[valid])
    residual = np.full_like(eta, np.nan)
    residual[nonsingular] = singular[nonsingular, -1] / singular[nonsingular, -2]
    predicted_axis = matrix @ basis.T
    predicted = predicted_axis[:, 0] + 1j * predicted_axis[:, 1]
    alignment = (predicted * np.exp(-1j * rotated)).real / np.maximum(np.abs(predicted), 1e-15)
    orientation = np.where(np.sum(alignment, axis=1) >= 0, 1, -1)
    minimum_alignment = np.min(alignment * orientation[:, None], axis=1)
    return ratio, np.where(theta_valid, theta, np.nan), eta, residual, minimum_alignment


def dual_ratio(delta, cosine, eligible, minimum_geometry):
    """Only accept the directed physical branch of the +/-90 inversion."""
    cosine = np.broadcast_to(cosine, delta.shape)
    valid_geometry = eligible & np.isfinite(cosine) & (np.abs(cosine) >= minimum_geometry)
    sine_delta = np.sin(delta)
    stable = valid_geometry & (np.abs(sine_delta) > 1e-7)
    value = np.full(delta.shape, np.nan, dtype=np.float64)
    value[stable] = cosine[stable] * np.cos(delta[stable]) / sine_delta[stable]
    valid = stable & (value > 0) & (cosine * sine_delta > 0) & (np.cos(delta) > 0)
    result = np.full_like(value, np.nan)
    result[valid] = 1 / np.arcsinh(value[valid])
    return result


def metadata_tr(headers, params):
    from_header = [sos.explicit_tr_ms(header["scan_name"]) for header in headers]
    configured = params["tr_ms"]
    if configured is None:
        if any(value is None for value in from_header):
            return None, None
        if not np.allclose(from_header, from_header[0], rtol=1e-6, atol=1e-6):
            raise ValueError("Different TR across phase cycles; the common-TR model is not applicable")
        configured = from_header[0]
        source = "Explicit TR in all four LIST scan names"
    else:
        source = params["tr_source"]
        if not source:
            raise ValueError("Record the protocol or metadata source of the supplied TR")
        if any(value is not None and not np.isclose(value, configured, rtol=1e-6, atol=1e-6)
               for value in from_header):
            raise ValueError("Configured TR conflicts with explicit LIST metadata")
    if not np.isfinite(configured) or configured <= 0:
        raise ValueError("TR must be finite and positive")
    return float(configured), source


def quad_matrix(amplitude, cross, mask):
    gram = np.zeros((np.count_nonzero(mask), 4, 4), dtype=np.complex64)
    diagonal = np.arange(4)
    gram[:, diagonal, diagonal] = amplitude[:, mask].T**2
    gram[:, UPPER[0], UPPER[1]] = cross[:, mask].T
    gram[:, UPPER[1], UPPER[0]] = gram[:, UPPER[0], UPPER[1]].conj()
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    return eigenvectors[:, :, -1], eigenvalues[:, -1] / np.sum(eigenvalues, axis=-1)


def phase_label_audit(power, sense_images, coil_fraction, scans, rf, slice_indices, phase_config):
    """Compare six oriented relative orders; absolute RF origin is not identified."""
    signal, slice_labels = [], []
    plane_max = np.max(power[slice(None), slice_indices], axis=0)
    amplitude_floor = np.percentile(plane_max, 99) * 0.20
    for plane in slice_indices:
        amplitude = power[:, plane, ::4, ::4]
        shared_mask = np.min(amplitude, axis=0) >= amplitude_floor
        stable = shared_mask & (coil_fraction[plane, ::4, ::4] >= 0.90)
        signal.append(sense_images[:, plane, ::4, ::4][:, stable].T)
        slice_labels.extend([int(plane)] * int(stable.sum()))
    signal = np.concatenate(signal, axis=0)
    slice_labels = np.asarray(slice_labels)
    result = dict(
        meta=dict(provisional_labels=phase_config, raw_scan_order=scans,
                  mask="Every cycle above 20% of pooled peak-RSS p99, common-coil rank-one energy >=0.90, every fourth in-plane voxel, at listed axial slices",
                  score="Lower weighted SVD residual indicates a better relative cycle order; positive-eta fraction tests handedness under the assumed complex convention",
                  anchor="Rotation scores use the conditional assumption theta is near zero; no independent B0, protocol labels, or absolute inter-scan receiver phase is available",
                  reflection="Conjugating every scan reverses handedness; absolute RF signs depend on the complex acquisition convention",
                  decision="Maps retain the author's provisional labels. Compare the same evidence in each axial slice; do not infer absolute labels or rotate phases to force a fit.",
                  sample_voxels=int(len(signal))),
        candidates=[],
    )
    if not len(signal):
        result["meta"]["status"] = "no_high_signal_coherent_voxels"
        return result
    for rest in permutations(range(1, len(scans))):
        order = (0, *rest)
        fit, theta, eta, residual, alignment = phase_fit(signal[:, order], rf)
        for group in (None, *map(int, slice_indices)):
            region = np.ones(len(signal), bool) if group is None else slice_labels == group
            region_count = int(region.sum())
            physical = region & np.isfinite(fit) & (alignment > 0)
            valid = region & np.isfinite(residual)
            theta_valid = physical & np.isfinite(theta)
            for rotation in range(len(scans)):
                ordered = order[rotation:] + order[:rotation]
                rotated_theta = np.angle(np.exp(1j * (theta[theta_valid] - rotation * np.pi / 2)))
                result["candidates"].append(dict(
                    slice_index=group, scan_0=scans[ordered[0]], scan_plus90=scans[ordered[1]],
                    scan_180=scans[ordered[2]], scan_minus90=scans[ordered[3]],
                    proposed=ordered == (0, 1, 2, 3), eligible_voxels=region_count,
                    rank_ok_voxels=int(valid.sum()), theta_voxels=int(theta_valid.sum()),
                    median_phase_model_residual=float(np.median(residual[valid])) if valid.any() else None,
                    fraction_physical_eta=float(np.count_nonzero(region & np.isfinite(fit)) / region_count) if region_count else None,
                    fraction_directed_physical=float(physical.sum() / region_count) if region_count else None,
                    fraction_negative_eta=float(np.count_nonzero(region & np.isfinite(eta) & (eta < 0)) / region_count) if region_count else None,
                    conditional_near_zero_fraction=float(np.mean(np.abs(rotated_theta) < np.pi / 4)) if rotated_theta.size else None,
                ))
    return result


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    out = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    params = json.loads(Path(__file__).with_name("vol02_bssfp_parameters.json").read_text())
    assignments = params["scan_phase_degrees"]
    if set(assignments) != set(SCAN_IDS):
        raise ValueError("Expected exactly the four Vol02 scan IDs")
    scans = sorted(SCAN_IDS, key=lambda scan: assignments[scan] % 360)
    angle_degrees = np.array([assignments[scan] for scan in scans])
    if not np.array_equal(np.mod(angle_degrees, 360), [0, 90, 180, 270]):
        raise ValueError("This scout requires exactly one scan each at 0, +90, 180, and -90 degrees")
    rf = np.deg2rad(angle_degrees)
    headers = [sos.scan_index(inputs[f"list-{scan}"], inputs[f"data-{scan}"]) for scan in scans]
    first = headers[0]
    keys = (*sos.FIELDS, "channels", "spoke_order")
    if any(not np.array_equal(first[key], header[key]) for key in keys for header in headers[1:]):
        raise ValueError("Phase cycles differ in encoding dimensions, coil channels or trajectory")
    tr_ms, tr_source = metadata_tr(headers, params)
    if tr_ms is None:
        print("No verified TR; using dimensionless T2/TR only", flush=True)
    shape = tuple(int(first[key][0]) for key in ("Z-resolution", "Y-resolution", "X-resolution"))
    slice_indices = np.rint(np.asarray(params["calibration_slice_fractions"]) * (shape[0] - 1)).astype(int)
    data_paths = [inputs[f"data-{scan}"] for scan in scans]
    print("Estimating shared receiver alignment and whitening from linked NOI records", flush=True)
    advances, whitener, receiver_qc = calibration.receive_basis(data_paths, headers)
    print("Estimating shared radial gradient delays by VANE RING / scalar validation", flush=True)
    delay, scalar, gradient_qc = calibration.estimate_gradient(data_paths, headers, advances, whitener, slice_indices)
    print(f"Applied radial delay method: {gradient_qc['method']}", flush=True)
    matrix = int(params["sense_transverse_matrix"])
    operator = sense.RadialOperator(first, delay, matrix)
    shape = (shape[0], matrix, matrix)
    print(f"Loading complex hybrid data for shared {matrix}×{matrix} SENSE", flush=True)
    hybrid, retained_energy = sense.load_compressed_hybrid(
        data_paths, headers, advances, scalar, whitener, operator, PAIR, params["sense_virtual_receivers"])
    power = np.empty((4, *shape), dtype=np.float32)
    sense_images = np.empty((4, *shape), dtype=np.complex64)
    adjoint_images = np.empty_like(sense_images)
    quad_coherence = np.full(shape, np.nan, dtype=np.float32)
    pair_coherence = np.full(shape, np.nan, dtype=np.float32)
    data_fit = []
    motion = []
    for plane in range(shape[0]):
        if plane % 5 == 0:
            print(f"Solving bandlimited complex SENSE: slice {plane + 1}/{shape[0]}", flush=True)
        image, coils, initial, before, after = sense.reconstruct_slice(
            operator, hybrid[:, plane], PAIR, params["sense_cg_iterations"], params["sense_ridge"])
        if params["conjugate_reconstructed_signal"]:
            np.conjugate(image, out=image)
            np.conjugate(initial, out=initial)
        sense_images[:, plane] = image
        adjoint_images[:, plane] = initial
        amplitude = np.sqrt(np.sum(np.abs(coils)**2, axis=1))
        power[:, plane] = amplitude
        scout = np.max(amplitude, axis=0)
        mask = scout > np.percentile(scout, 99) * 0.08
        coil_cross = np.sum(coils[UPPER[0]] * coils[UPPER[1]].conj(), axis=1)
        _, quad_coherence[plane, mask] = quad_matrix(amplitude, coil_cross, mask)
        pair_power = amplitude[PAIR[0]] * amplitude[PAIR[1]]
        np.divide(np.abs(coil_cross[list(zip(*UPPER)).index(PAIR)]), pair_power,
                  out=pair_coherence[plane], where=(pair_power > 0) & mask)
        data_fit.append(dict(slice_index=plane, weighted_residual_adjoint=before.tolist(),
                             weighted_residual_sense=after.tolist()))
        if plane in slice_indices:
            motion.append(dict(slice_index=plane, scans=sense.motion_scout(image)))
    retained_adc = len(operator.readouts)
    del hybrid, operator
    print("Computing phase maps and voxelwise QC", flush=True)
    audit = phase_label_audit(power, sense_images, quad_coherence, scans, rf, slice_indices, assignments)
    (out / "phase-label-audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    rss = np.max(power, axis=0)
    p99 = np.percentile(rss, 99)
    if not np.isfinite(p99) or p99 <= 0:
        raise ValueError("No finite reconstructed foreground signal")
    foreground = rss >= p99 * params["foreground_fraction_of_p99_rss"]
    threshold = rss * params["cycle_fraction_of_peak_rss"]
    pair_rss = np.maximum(power[PAIR[0]], power[PAIR[1]])
    pair_p99 = float(np.percentile(pair_rss, 99))
    names = ("n4", "n2_on_resonance", "n2_n4_theta", "theta_rad", "cos_theta", "delta_rad",
             "n4_eta", "n4_residual", "n4_directed_min_cosine", "n4_axis_only", "n4_adjoint",
             "n4_adjoint_axis_only", "n4_adjoint_residual", "n4_coil_coherence", "n2_coil_coherence")
    maps = {name: np.full(shape, np.nan, dtype=np.float32) for name in names}
    eligible_n4 = np.zeros(shape, dtype=bool)
    eligible_n2 = np.zeros(shape, dtype=bool)
    maps["n4_coil_coherence"] = quad_coherence
    maps["n2_coil_coherence"] = pair_coherence
    for z_index in range(shape[0]):
        amplitude = power[:, z_index]
        strong = amplitude > threshold[z_index]
        pair_peak = pair_rss[z_index]
        pair_threshold = pair_peak * params["cycle_fraction_of_peak_rss"]
        pair = ((pair_peak >= pair_p99 * params["foreground_fraction_of_p99_rss"])
                & (amplitude[PAIR[0]] > pair_threshold) & (amplitude[PAIR[1]] > pair_threshold))
        eligible_n2[z_index] = pair
        pair_cross = (sense_images[PAIR[0], z_index, pair] *
                      sense_images[PAIR[1], z_index, pair].conj())
        delta = np.full(shape[1:], np.nan)
        delta[pair] = np.where(np.abs(pair_cross) > 0, np.angle(pair_cross), np.nan)
        maps["delta_rad"][z_index] = delta
        maps["n2_on_resonance"][z_index] = dual_ratio(delta, 1.0, pair, 0.0)
        quad = foreground[z_index] & np.all(strong, axis=0)
        eligible_n4[z_index] = quad
        if not quad.any():
            continue
        signal = sense_images[:, z_index, quad].T
        fit, theta, eta, residual, alignment = phase_fit(signal, rf)
        baseline, _, _, baseline_residual, baseline_alignment = phase_fit(adjoint_images[:, z_index, quad].T, rf)
        directed = (alignment > 0) & np.all(np.abs(signal) > 0, axis=1)
        baseline_directed = baseline_alignment > 0
        theta = np.where(directed, theta, np.nan)
        for name, values in (
            ("n4", np.where(directed, fit, np.nan)), ("n4_axis_only", fit),
            ("n4_adjoint", np.where(baseline_directed, baseline, np.nan)), ("n4_adjoint_axis_only", baseline),
            ("n4_adjoint_residual", baseline_residual), ("n4_directed_min_cosine", alignment),
            ("theta_rad", theta), ("cos_theta", np.cos(theta)), ("n4_eta", eta), ("n4_residual", residual),
        ):
            maps[name][z_index, quad] = values
        maps["n2_n4_theta"][z_index] = dual_ratio(delta, maps["cos_theta"][z_index], pair,
                                                           params["minimum_abs_cos_theta"])
    before = np.asarray([row["weighted_residual_adjoint"] for row in data_fit])
    after = np.asarray([row["weighted_residual_sense"] for row in data_fit])
    support = eligible_n4 & np.isfinite(maps["n4_residual"]) & np.isfinite(maps["n4_adjoint_residual"])
    comparison = dict(
        median_weighted_in_sample_kspace_residual_adjoint_by_scan=np.median(before, axis=0).tolist(),
        median_weighted_in_sample_kspace_residual_sense_by_scan=np.median(after, axis=0).tolist(),
        shared_phase_residual_voxels=int(support.sum()),
        median_phase_residual_adjoint=float(np.median(maps["n4_adjoint_residual"][support])) if support.any() else None,
        median_phase_residual_sense=float(np.median(maps["n4_residual"][support])) if support.any() else None,
        direction_rejected_voxels=int(np.count_nonzero(np.isfinite(maps["n4_axis_only"]) & ~np.isfinite(maps["n4"]))),
        n4_finite_adjoint=int(np.count_nonzero(np.isfinite(maps["n4_adjoint"]))),
        n4_finite_sense=int(np.count_nonzero(np.isfinite(maps["n4"]))),
    )
    proposed = next((row for row in audit["candidates"] if row["proposed"] and row["slice_index"] is None), None)
    print("Vol02 measured diagnostic summary: " + json.dumps(dict(
        comparison=comparison, proposed_labels=proposed, gradient_method=gradient_qc["method"],
        motion_translation_scout=motion), allow_nan=False), flush=True)
    summary = {
        "preview_not_quantitative_validation": True,
        "scan_phase_degrees": params["scan_phase_degrees"], "rf_assignment_source": params["rf_assignment_source"],
        "tr_ms": tr_ms, "tr_source": tr_source, "reconstruction_grid_zyx": shape,
        "spokes_per_cycle": len(first["spoke_order"]), "kz_partitions": first["offsets"].shape[-1],
        "coils": first["channels"].tolist(), "respiratory_binning": False,
        "reconstruction": "unbinned bandlimited complex CG-SENSE; shared validated delay, receiver whitening, virtual basis and sensitivity gauge; no motion warping, scan-wise phase offsets or water/fat separation",
        "reconstruction_comparison": comparison, "weighted_data_fit_by_slice": data_fit,
        "retained_adc_samples_per_spoke": retained_adc, "central_virtual_coil_energy_fraction": retained_energy,
        "motion_translation_scout": motion,
        "motion_scout_limit": "Magnitude-edge shifts may reflect bSSFP contrast changes or motion; not applied to complex phases.",
        "coil_coherence_note": "Computed from compressed coil adjoints, not a single reconstructed SENSE image.",
        "directed_phase_model": "A single nuisance phase gauge must agree for all four cycles; axis-only diagnostics are retained separately. No fitted scan offsets or phase-label selection imposed.",
        "calibration_scan_order": scans, "receiver_calibration": receiver_qc, "gradient_calibration": gradient_qc,
        "phase_label_audit": audit["meta"],
        "list_scan_names": {scan: header["scan_name"] for scan, header in zip(scans, headers)},
        "phase_model": "manuscript.tex: general and dual-cycle estimators; denominator positive and common background phase across cycles assumed",
        "n2_n4_theta_is_independent_two_cycle_mapping": False,
        "n2_on_resonance_assumption": "theta=0; exploratory approximation, not a measured field map",
        "parameters": params, "rss_p99": float(p99),
        "foreground_voxels": int(foreground.sum()),
        "n4_negative_eta_voxels": int(np.count_nonzero(maps["n4_eta"] < 0)),
        "n2_theta_excluded_low_abs_cos_voxels": int(np.count_nonzero(np.abs(maps["cos_theta"]) < params["minimum_abs_cos_theta"])),
    }
    if tr_ms is not None:
        for name in ("n4", "n2_on_resonance", "n2_n4_theta", "n4_adjoint", "n4_axis_only", "n4_adjoint_axis_only"):
            maps[f"{name}_ms"] = maps[name] * tr_ms
    np.savez(out / "calculated.npz", **maps, rss_by_cycle=power, foreground=foreground,
             eligible_n2=eligible_n2, eligible_n4=eligible_n4, rf_degrees=angle_degrees,
             sense_complex_by_cycle=sense_images, adjoint_complex_by_cycle=adjoint_images)
    (out / "calculation-qc.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
