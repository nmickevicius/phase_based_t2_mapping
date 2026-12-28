"""Raw-data Vol02 diagnosis: test relative labels against receive-phase offsets."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from calculate_vol02_bssfp import calibration, metadata_tr, phase_fit, sense, sos
import numpy as np
from scipy.optimize import minimize

RF = np.deg2rad([0, 90, 180, -90])
PROPOSED = ("006", "007", "004", "005")
PAIR = (1, 3)
TRAIN_FRACTIONS = (0.22, 0.46, 0.70)
VALIDATION_FRACTIONS = (0.34, 0.58, 0.82)
OFFSET_BOUND_DEG = 30.


def prediction(signal, fitted):
    """Fit oriented phases to a subset and predict all four in its signed gauge."""
    basis = np.stack((np.cos(RF / 2), np.sin(RF / 2)), axis=-1)
    rotated = np.angle(signal) + RF / 2
    unit = np.exp(1j * rotated)
    oriented = np.stack((-np.sin(rotated[:, fitted]), np.cos(rotated[:, fitted])), axis=-1)
    design = (oriented[..., :, :, None] * basis[fitted, None, :]).reshape(-1, len(fitted), 4)
    _, singular, vectors = np.linalg.svd(design, full_matrices=True)
    matrix = vectors[:, -1].reshape(-1, 2, 2)
    eta = 2 * np.linalg.det(matrix) / np.sum(matrix**2, axis=(1, 2))
    estimate = matrix @ basis.T
    predicted = estimate[:, 0] + 1j * estimate[:, 1]
    agreement = predicted * unit.conj() / np.maximum(np.abs(predicted), 1e-12)
    sign = np.where(np.sum(agreement[:, fitted].real, axis=1) >= 0, 1., -1.)
    agreement *= sign[:, None]
    training_ok = (np.all(agreement[:, fitted].real > 0, axis=1) & (eta > 0) & (eta < 1)
                   & (singular[:, 2] > singular[:, 0] * 1e-8) & np.all(np.abs(predicted) > 1e-12, axis=1))
    return np.abs(np.rad2deg(np.angle(agreement))), training_ok


def held_cycle_metrics(signal):
    """Use every voxel for the penalized score; invalid physical fits cost 180 degrees."""
    costs, errors, valid = [], [], []
    for omitted in range(4):
        fitted = np.flatnonzero(np.arange(4) != omitted)
        angles, good = prediction(signal, fitted)
        angle = angles[:, omitted]
        costs.append(np.where(good, angle, 180.))
        errors.append(angle[good])
        valid.append(good)
    total_errors = np.concatenate(errors)
    fit, _, _, _, alignment = phase_fit(signal, RF)
    physical = np.isfinite(fit) & (alignment > 0)
    return dict(voxels=int(len(signal)), omitted_cycle_predictions=4 * int(len(signal)),
                mean_penalized_error_deg=float(np.mean(costs)),
                median_error_deg_valid_predictions=float(np.median(total_errors)) if total_errors.size else None,
                physical_training_fit_fraction=float(np.mean(valid)),
                physical_directed_n4_fraction=float(np.mean(physical)))


def rotate(signal, order, offsets):
    return signal[:, order] * np.exp(-1j * np.deg2rad(np.r_[0., offsets]))


def fit_offsets(training, order):
    """Estimate bounded offsets on training slices only, with fixed zero gauge."""
    if len(training) > 2000:
        training = training[np.linspace(0, len(training) - 1, 2000, dtype=int)]
    fitted = np.arange(4)

    def objective(offsets):
        errors, physical = prediction(rotate(training, order, offsets), fitted)
        capped = np.minimum(np.mean(errors, axis=1), 75.)
        return float(np.mean(capped + 20. * (~physical)) + .002 * np.sum(np.asarray(offsets)**2))

    zero = np.zeros(3)
    fit = minimize(objective, zero, method="Powell", bounds=[(-OFFSET_BOUND_DEG, OFFSET_BOUND_DEG)] * 3,
                   options=dict(maxiter=15, xtol=.3, ftol=.001))
    return fit.x if np.isfinite(fit.fun) and fit.fun < objective(zero) else zero


def reconstruct(paths, headers, params, slices):
    advances, whitener, receiver_qc = calibration.receive_basis(paths, headers)
    delay, scalar, gradient_qc = calibration.estimate_gradient(paths, headers, advances, whitener, slices)
    operator = sense.RadialOperator(headers[0], delay, int(params["sense_transverse_matrix"]))
    hybrid, energy = sense.load_compressed_hybrid(paths, headers, advances, scalar, whitener, operator,
                                                 PAIR, params["sense_virtual_receivers"], slice_indices=slices)
    images, rss, scouts = [], [], []
    for index, plane in enumerate(slices):
        print(f"RF diagnosis: reconstructing slice {int(plane) + 1}", flush=True)
        image, coils, _, before, after = sense.reconstruct_slice(
            operator, hybrid[:, index], PAIR, params["sense_cg_iterations"], params["sense_ridge"])
        if params["conjugate_reconstructed_signal"]:
            image = image.conj()
        images.append(image)
        rss.append(np.sqrt(np.sum(np.abs(coils)**2, axis=1)))
        scouts.append(dict(slice_index=int(plane), translations=sense.motion_scout(image),
                           weighted_residual_adjoint=before.tolist(), weighted_residual_sense=after.tolist()))
    return np.asarray(images), np.asarray(rss), dict(gradient=gradient_qc, receiver=receiver_qc,
                                                   virtual_receiver_energy_fraction=energy, by_slice=scouts)


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    params = json.loads(Path(__file__).with_name("vol02_bssfp_parameters.json").read_text())
    scan_names = PROPOSED
    paths = [inputs[f"data-{scan}"] for scan in scan_names]
    headers = [sos.scan_index(inputs[f"list-{scan}"], path) for scan, path in zip(scan_names, paths)]
    for key in (*sos.FIELDS, "channels", "spoke_order"):
        if not all(np.array_equal(header[key], headers[0][key]) for header in headers):
            raise ValueError(f"Incompatible raw geometry: {key}")
    tr_ms, tr_source = metadata_tr(headers, params)
    if tr_ms is None:
        raise ValueError("TR is required for fixed 0–200 ms map display")
    z_slices = int(headers[0]["Z-resolution"][0])
    to_slices = lambda values: np.rint(np.asarray(values) * (z_slices - 1)).astype(int)
    training_slices, validation_slices = to_slices(TRAIN_FRACTIONS), to_slices(VALIDATION_FRACTIONS)
    slices = np.sort(np.r_[training_slices, validation_slices])
    if len(np.unique(slices)) != len(slices):
        raise ValueError("Training and validation slices must be disjoint")
    images, rss, calibration_qc = reconstruct(paths, headers, params, slices)
    threshold = float(.15 * np.percentile(np.max(rss, axis=1), 99))
    masks = (np.min(rss, axis=1) > threshold) & np.all(np.abs(images) > 0, axis=1)
    by_slice = {}
    for index, plane in enumerate(slices):
        sampled_mask = masks[index, ::3, ::3]
        by_slice[int(plane)] = images[index, :, ::3, ::3][:, sampled_mask].T
    training = np.concatenate([by_slice[int(plane)] for plane in training_slices], axis=0)
    validation = np.concatenate([by_slice[int(plane)] for plane in validation_slices], axis=0)
    if len(training) < 100 or len(validation) < 100:
        raise ValueError("Fewer than 100 common high-signal voxels in training or validation")
    records = []
    options = [(0, *tail) for tail in permutations(range(1, 4))]
    for order in options:
        learned = fit_offsets(training, order)
        for mode, offsets in (("labels_only", np.zeros(3)), ("bounded_receive_offsets", learned)):
            ordered_scans = [scan_names[idx] for idx in order]
            train_score = held_cycle_metrics(rotate(training, order, offsets))
            val_score = held_cycle_metrics(rotate(validation, order, offsets))
            detail = [{"slice_index": int(plane), **held_cycle_metrics(rotate(by_slice[int(plane)], order, offsets))}
                      for plane in validation_slices if len(by_slice[int(plane)])]
            records.append(dict(scan_order_0_plus90_180_minus90=ordered_scans, mode=mode,
                                order=list(order), offsets_deg=offsets.tolist(),
                                train=train_score, validation=val_score, held_out_slices=detail))
    score = lambda record: record["train"]["mean_penalized_error_deg"]
    proposed = next(row for row in records if tuple(row["order"]) == options[0] and row["mode"] == "labels_only")
    alternative = min((row for row in records if tuple(row["order"]) != options[0] and row["mode"] == "labels_only"), key=score)
    phase_only = next(row for row in records if tuple(row["order"]) == options[0] and row["mode"] == "bounded_receive_offsets")
    joint = min((row for row in records if row["mode"] == "bounded_receive_offsets"), key=score)
    comparisons = [proposed, alternative, phase_only, joint]
    use = np.flatnonzero(np.isin(slices, validation_slices))
    maps = np.full((len(comparisons), len(use), *images.shape[-2:]), np.nan, dtype=np.float32)
    for model_idx, comparison in enumerate(comparisons):
        for plane_idx, index in enumerate(use):
            eligible = masks[index]
            if not eligible.any():
                continue
            signal = rotate(images[index][:, eligible].T, comparison["order"], comparison["offsets_deg"])
            ratio, _, _, _, orientation = phase_fit(signal, RF)
            maps[model_idx, plane_idx, eligible] = np.where(orientation > 0, ratio * tr_ms, np.nan)
    summary = dict(tr_ms=tr_ms, tr_source=tr_source, raw_scan_names={scan: header["scan_name"] for scan, header in zip(scan_names, headers)},
                   meaning="Prediction uses three phases per voxel and compares the fourth. Invalid directed training fits receive a 180-degree penalty. No formal significance tests; voxels are correlated.",
                   selection="Alternatives and offsets selected on training slices only; the held-out slice scores do not choose or change the production labels.",
                   offset_limit_deg=OFFSET_BOUND_DEG, offsets_note="Bounded nuisance offsets are subtracted after reconstruction. Better prediction would not prove a hardware offset; it may compensate for signal-model mismatch.",
                   symmetry="Fixing scan 006 at 0 is a convention: a cyclic rotation is absorbed by off-resonance and does not change ideal N=4 T2. Complex conjugation reverses handedness. Absolute RF tags require protocol or independent field evidence.",
                   training_slices=training_slices.tolist(), validation_slices=validation_slices.tolist(), high_signal_rss_threshold=threshold,
                   comparisons=comparisons, candidates=records, reconstruction=calibration_qc)
    print("Vol02 RF assignment diagnostic (held-out): " + json.dumps([
        {"scan_order": row["scan_order_0_plus90_180_minus90"], "mode": row["mode"],
         "offsets_deg": row["offsets_deg"], "validation": row["validation"]} for row in comparisons], allow_nan=False), flush=True)
    (output / "rf-diagnosis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    np.savez(output / "rf-maps.npz", t2_ms=maps, rss=np.max(rss[use], axis=1), slices=slices[use])


if __name__ == "__main__":
    main()
