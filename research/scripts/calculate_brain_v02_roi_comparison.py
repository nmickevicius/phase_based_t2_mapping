"""Reconstruct and fit manually located Vol02 slice 96 tissue ROIs."""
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
    SLICE, TR, TE, FLIP, RF, FOUR, PAIR, MAX_T2_MS, dual, maps, phase_drift,
    preprocess, reconstruct_verified,
)

ROIS = (
    ("CG1", "GM", "Putative frontal cortical ribbon, image left", 27, 41, 2),
    ("CG2", "GM", "Putative frontal cortical ribbon, image right", 23, 75, 2),
    ("CG3", "GM", "Putative posterior cortical ribbon, image right", 134, 92, 2),
    ("WM1", "WM", "Frontal deep white matter, image left", 43, 47, 4),
    ("WM2", "WM", "Frontal deep white matter, image right", 43, 83, 4),
    ("WM3", "WM", "Posterior periventricular white matter, image right", 112, 87, 4),
)


def calculate_maps(raw, output):
    torch.set_num_threads(1)
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    with TemporaryDirectory(prefix=".twix-recon-", dir=output) as scratch:
        directory = Path(scratch)
        reconstruct_verified(raw, directory, axial_index=SLICE)
        with h5py.File(directory / "coil_images.h5", "r") as measured:
            images = measured["coil_images"]
            if images.shape[1] != 1 or images.attrs["stored_axial_index_zero_based"] != SLICE:
                raise ValueError("Unexpected axial slice in the reconstructed coil images")
            coils = images[:, 0]
            spacing = images.attrs["voxel_size_mm"][1:]
    corrected, mask, rms, _, _ = preprocess(coils, scan.protocol())
    phase_images = torch.from_numpy(np.ascontiguousarray(corrected)).angle()
    mask_tensor = torch.from_numpy(mask)
    reference = maps.fit_phase(phase_images, scan, mask=mask_tensor, max_t2_ms=MAX_T2_MS)
    scan4 = maps.Scan.from_radians(TR, TE, FLIP, RF[FOUR])
    reference4 = maps.fit_phase(phase_images[FOUR.tolist()], scan4, mask=mask_tensor,
                                max_t2_ms=MAX_T2_MS)
    angles = np.angle(corrected[:, mask].T.copy())
    quadrature, _, _, valid = phase_drift.profile_parameters(angles, RF, TR)
    theta = np.where(valid, np.angle(quadrature), np.nan)
    t2_maps = {"phase": reference.t2_ms.numpy(), "phase4": reference4.t2_ms.numpy()}
    for name, values in (("dual0", np.zeros(mask.sum())), ("dual12", theta)):
        fit = dual.known_theta(angles[:, PAIR], values, RF[PAIR], TR, max_t2_s=MAX_T2_MS / 1000)
        t2_maps[name] = np.full(mask.shape, np.nan)
        t2_maps[name][mask] = 1000 * fit["t2"].numpy()
    return t2_maps, rms, mask, spacing


def roi_disks(shape, rois):
    rows, columns = np.indices(shape)
    return np.stack([(rows - row)**2 + (columns - col)**2 <= radius**2
                     for _, _, _, row, col, radius in rois])


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    t2_maps, rms, mask, spacing = calculate_maps(Path(inputs["observations"]), output)
    roi_masks = roi_disks(mask.shape, ROIS)
    if np.any(roi_masks & ~mask) or np.any(roi_masks.sum(axis=0) > 1):
        raise ValueError("ROI definitions extend outside the signal mask or overlap")
    labels, tissues, descriptions, center_rows, center_cols, radii = zip(*ROIS, strict=True)
    np.savez_compressed(output / "vol02_slice96_roi_maps.npz", **t2_maps, rms=rms,
                        spacing_mm=spacing, roi_masks=roi_masks, labels=labels, tissues=tissues,
                        descriptions=descriptions, center_rows=center_rows,
                        center_cols=center_cols, radii=radii)


if __name__ == "__main__":
    main()
