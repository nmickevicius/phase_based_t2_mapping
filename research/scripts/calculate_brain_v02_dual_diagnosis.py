"""Assess phase mismatch and conditioning of the Vol02 90/270-degree pair."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import h5py
import numpy as np
import torch

from calculate_brain_v02_slice96 import (
    RF, TR, TE, FLIP, FOUR, PAIR, SLICE, MAX_T2_MS, dual, maps, phase_drift,
    preprocess, reconstruct_verified,
)


def wrap(angles):
    return np.angle(np.exp(1j * angles))


def crossfit_offset(residual, fold_ids):
    offsets = np.full_like(residual, np.nan)
    records = []
    for fold in np.unique(fold_ids):
        train = (fold_ids != fold) & np.isfinite(residual)
        test = fold_ids == fold
        if train.sum() < 20:
            raise ValueError(f"Insufficient phase-valid calibration voxels for fold {fold}")
        resultant = np.exp(1j * residual[train]).mean()
        center = np.angle(resultant)
        offset = float(wrap(center + np.median(wrap(residual[train] - center))))
        offsets[test] = offset
        records.append(dict(fold=int(fold), calibration_voxels=int(train.sum()),
                            validation_voxels=int(test.sum()), offset_deg=float(np.rad2deg(offset)),
                            calibration_resultant_length=float(abs(resultant))))
    return offsets, records


def calculate(raw, output, *, extra_fit=None):
    torch.set_num_threads(1)
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    with TemporaryDirectory(prefix=".twix-recon-", dir=output) as scratch:
        directory = Path(scratch)
        reconstruct_verified(raw, directory, axial_index=SLICE)
        with h5py.File(directory / "coil_images.h5", "r") as measured:
            images = measured["coil_images"]
            if images.shape[1] != 1 or images.attrs["stored_axial_index_zero_based"] != SLICE:
                raise ValueError("Temporary coil images do not contain the requested axial slice")
            coils = images[:, 0]
            spacing = images.attrs["voxel_size_mm"][1:]
    corrected, mask, rms, conjugated, scores = preprocess(coils, scan.protocol())
    del coils
    phase_images = torch.from_numpy(np.ascontiguousarray(corrected)).angle()
    mask_tensor = torch.from_numpy(mask)
    reference = maps.fit_phase(phase_images, scan, mask=mask_tensor, max_t2_ms=MAX_T2_MS)
    scan4 = maps.Scan.from_radians(TR, TE, FLIP, RF[FOUR])
    reference4 = maps.fit_phase(phase_images[FOUR.tolist()], scan4, mask=mask_tensor,
                                max_t2_ms=MAX_T2_MS)
    angles = np.angle(corrected[:, mask].T.copy())
    q_all, _, _, valid_all = phase_drift.profile_parameters(angles, RF, TR)
    theta_all = np.where(valid_all, np.angle(q_all), np.nan)
    other = np.setdiff1d(np.arange(len(RF)), PAIR)
    q_other, _, t2_other, valid_other = phase_drift.profile_parameters(angles[:, other], RF[other], TR)
    theta_other = np.where(valid_other, np.angle(q_other), np.nan)
    pair_angles = angles[:, PAIR].copy()
    numerator = 1 - q_other[:, None] * np.exp(-1j * RF[PAIR])
    predicted = np.angle(numerator[:, 0] * numerator[:, 1].conj())
    residual = np.where(valid_other, wrap(pair_angles[:, 0] - pair_angles[:, 1] - predicted), np.nan)
    rows, columns = np.nonzero(mask)
    fold_ids = ((rows // 24) % 2) * 2 + ((columns // 24) % 2)
    offset, records = crossfit_offset(residual, fold_ids)
    adjusted_angles = pair_angles.copy()
    adjusted_angles[:, 0] -= offset
    results = {
        "zero": (pair_angles, np.zeros_like(theta_all)),
        "baseline": (pair_angles, theta_all),
        "held_pair_out": (pair_angles, theta_other),
        "phase_corrected": (adjusted_angles, theta_other),
    }
    signals = dict(reference12=reference.t2_ms.numpy()[mask],
                   reference4=reference4.t2_ms.numpy()[mask],
                   reference10=np.where(valid_other, 1000 * t2_other, np.nan),
                   geometry=np.abs(np.sin(theta_other - RF[PAIR[0]])),
                   residual_before_deg=np.rad2deg(residual),
                   residual_after_deg=np.rad2deg(wrap(residual - offset)), folds=fold_ids)
    for label, (samples, theta) in results.items():
        fitted = dual.known_theta(samples, theta, RF[PAIR], TR, max_t2_s=MAX_T2_MS / 1000)
        signals[label] = 1000 * fitted["t2"].numpy()
        signals[f"failure_{label}"] = fitted["failure"].numpy()
    details = dict(slice_index_zero_based=SLICE, pair_rf_deg=np.rad2deg(RF[PAIR]).round(6).tolist(),
                   other_cycle_indices=other.tolist(), conjugated=conjugated,
                   phase_convention_scores=scores, spatial_block_width_pixels=24,
                   correction="A shared circular median of observed minus predicted pair phase difference; held-out spatial blocks receive estimates from other blocks. The ten-cycle profile excludes the measured pair.",
                   phase_correction_folds=records, max_dual_t2_ms=MAX_T2_MS)
    if extra_fit is not None:
        extra_fit(signals, details, angles, mask, q_other, valid_other)
    return signals, mask, rms, spacing, details


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    signals, mask, _, spacing, details = calculate(Path(inputs["observations"]), output)
    np.savez_compressed(output / "vol02_dual_diagnosis.npz", **signals,
                        mask=mask, spacing_mm=spacing)
    (output / "vol02_dual_phase_calibration.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
