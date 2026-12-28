"""Separate phase-pair conditioning from an in-plane alignment sensitivity check."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import h5py
import numpy as np
from scipy import ndimage
import torch

from calculate_brain_v02_dual_diagnosis import crossfit_offset, wrap
from calculate_brain_v02_slice96 import (
    RF, TR, TE, FLIP, PAIR, SLICE, MAX_T2_MS, dual, maps, phase_drift,
    preprocess, reconstruct_verified,
)

CALIBRATION = np.arange(0, 12, 2)
PAIRS = np.array([[1, 7], [3, 9], [5, 11]])
MAX_SHIFT = 3
METHODS = ("prior_fixed", "fixed_six", "adaptive_six")


def align(images, mask):
    support = ndimage.binary_dilation(mask, iterations=4)
    support[:MAX_SHIFT] = support[-MAX_SHIFT:] = False
    support[:, :MAX_SHIFT] = support[:, -MAX_SHIFT:] = False
    gradients = []
    for image in images:
        magnitude = abs(image)
        scale = np.median(magnitude[mask])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Cannot estimate a magnitude-based translation for an empty cycle")
        edge = ndimage.gaussian_gradient_magnitude(np.log1p(magnitude / scale), sigma=1)
        edge = np.minimum(edge, np.quantile(edge[support], .95))
        gradients.append(edge / max(np.linalg.norm(edge[support]), 1e-12))
    aligned = np.empty_like(images)
    records = []
    for idx, gradient in enumerate(gradients):
        others = np.delete(gradients, idx, axis=0)
        target = np.median(others, axis=0)[support]
        target -= target.mean()
        def score(row, col):
            sample = np.roll(gradient, (row, col), axis=(0, 1))[support]
            sample -= sample.mean()
            return float(np.dot(sample, target) / max(np.linalg.norm(sample) * np.linalg.norm(target), 1e-12))
        options = [(row, col) for row in range(-MAX_SHIFT, MAX_SHIFT + 1)
                   for col in range(-MAX_SHIFT, MAX_SHIFT + 1)]
        shift = max(options, key=lambda offset: (score(*offset), -sum(abs(value) for value in offset)))
        zero = score(0, 0)
        best = score(*shift)
        aligned[idx] = np.roll(images[idx], shift, axis=(0, 1))
        records.append(dict(cycle=idx, row_shift=shift[0], column_shift=shift[1],
                            before_edge_correlation=zero, after_edge_correlation=best,
                            search_boundary=max(map(abs, shift)) == MAX_SHIFT))
    return aligned, records


def corrected_pair(angles, pair, profile, valid, folds):
    theta = np.where(valid, np.angle(profile), np.nan)
    measured = angles[:, pair].copy()
    predicted = 1 - profile[:, None] * np.exp(-1j * RF[pair])
    delta = np.angle(predicted[:, 0] * predicted[:, 1].conj())
    residual = np.where(valid, wrap(measured[:, 0] - measured[:, 1] - delta), np.nan)
    offset, calibration = crossfit_offset(residual, folds)
    measured[:, 0] -= offset
    solution = dual.known_theta(measured, theta, RF[pair], TR, max_t2_s=MAX_T2_MS / 1000)
    return dict(t2=1000 * solution["t2"].numpy(), failure=solution["failure"].numpy(),
                geometry=abs(np.sin(theta - RF[pair[0]])), residual=np.rad2deg(wrap(residual - offset)),
                calibration=calibration)


def evaluate(images, mask, folds):
    angles = np.angle(images[:, mask].T.copy())
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    reference = maps.fit_phase(torch.from_numpy(np.ascontiguousarray(images)).angle(), scan,
                               mask=torch.from_numpy(mask), max_t2_ms=MAX_T2_MS)
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    q_ten, _, _, good_ten = phase_drift.profile_parameters(angles[:, other], RF[other], TR)
    q_six, _, t2_six, good_six = phase_drift.profile_parameters(angles[:, CALIBRATION], RF[CALIBRATION], TR)
    prior = corrected_pair(angles, PAIR, q_ten, good_ten, folds)
    candidates = [corrected_pair(angles, pair, q_six, good_six, folds) for pair in PAIRS]
    geometry = np.stack([candidate["geometry"] for candidate in candidates])
    choice = np.argmax(np.where(np.isfinite(geometry), geometry, -np.inf), axis=0)
    adaptive = {key: np.take_along_axis(np.stack([entry[key] for entry in candidates]),
                                        choice[None], axis=0)[0]
                for key in ("t2", "failure", "geometry", "residual")}
    selected = {"prior_fixed": prior, "fixed_six": candidates[1], "adaptive_six": adaptive}
    arrays = dict(reference12=reference.t2_ms.numpy()[mask],
                  reference6=np.where(good_six, 1000 * t2_six, np.nan),
                  pair_choice=np.where(good_six, choice, -1))
    for method, entry in selected.items():
        arrays.update({f"{method}_{key}": entry[key] for key in ("t2", "failure", "geometry", "residual")})
    diagnostics = {"prior_fixed": prior["calibration"],
                   "three_candidates": [entry["calibration"] for entry in candidates]}
    return arrays, diagnostics


def main():
    torch.set_num_threads(1)
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    with TemporaryDirectory(prefix=".twix-recon-", dir=output) as scratch:
        directory = Path(scratch)
        reconstruct_verified(Path(inputs["observations"]), directory, axial_index=SLICE)
        with h5py.File(directory / "coil_images.h5", "r") as measured:
            coil_images = measured["coil_images"]
            if coil_images.shape[1] != 1 or coil_images.attrs["stored_axial_index_zero_based"] != SLICE:
                raise ValueError("Unexpected axial slice in the reconstructed coil images")
            coils = coil_images[:, 0]
    images, mask, _, conjugated, _ = preprocess(coils, scan.protocol())
    del coils
    aligned, shifts = align(images, mask)
    mask[:MAX_SHIFT] = mask[-MAX_SHIFT:] = False
    mask[:, :MAX_SHIFT] = mask[:, -MAX_SHIFT:] = False
    rows, columns = np.nonzero(mask)
    folds = ((rows // 24) % 2) * 2 + ((columns // 24) % 2)
    arrays = {}
    calibration = {}
    for state, stack in (("original", images), ("aligned", aligned)):
        values, calibration[state] = evaluate(stack, mask, folds)
        arrays.update({f"{state}_{key}": array for key, array in values.items()})
    np.savez_compressed(output / "vol02_dual_followup.npz", mask=mask, **arrays)
    details = dict(slice_index_zero_based=SLICE, conjugated=conjugated,
                   calibration_rf_deg=np.rad2deg(RF[CALIBRATION]).round().astype(int).tolist(),
                   candidate_pairs_rf_deg=np.rad2deg(RF[PAIRS]).round().astype(int).tolist(),
                   shift_search_pixels=MAX_SHIFT, shifts=shifts, phase_calibration=calibration)
    (output / "vol02_dual_followup_qc.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
