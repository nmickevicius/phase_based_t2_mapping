"""Reconstruct, unring and fit Vol02 axial scout slice 96 from raw TWIX."""
from importlib import import_module
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
research_dir = Path(__file__).resolve().parents[1]

import h5py
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
import torch

from calculate_brain_v02_coils import reconstruct_verified

sys.path.insert(0, str(research_dir))
package = import_module("vendor")
if Path(package.__file__).resolve().parent != research_dir / "vendor":
    raise ImportError("Expected fitting modules from the declared project snapshot")
dual = import_module(".dual", package.__name__)
gibbs = import_module(".gibbs", package.__name__)
phase_drift = import_module(".phase_drift", package.__name__)
maps = import_module(".batchfit.maps", package.__name__)
phase_design = import_module(".batchfit.methods.phase", package.__name__).phase_design
train = import_module(".batchfit.pooled_svnn", package.__name__).train

SLICE = 96
TR, TE, FLIP = .00502, .00251, 20.0
RF = np.deg2rad(np.arange(0, 360, 30))
FOUR = np.array([0, 3, 6, 9])
PAIR = np.array([3, 9])
MAX_T2_MS = 2000


def preprocess(coils, acquisition):
    calibration = coils.sum(axis=0, dtype=np.complex128)
    norm = np.linalg.norm(calibration, axis=-1, keepdims=True)
    weights = calibration.conj() / np.maximum(norm, 1e-20)
    combined = np.einsum("nhwc,hwc->nhw", coils, weights, optimize=True)
    corrected = gibbs.gibbs_removal_complex(combined, nshifts=40)
    rms = np.sqrt(np.mean(abs(corrected)**2, axis=0))
    labels, count = ndimage.label(rms > threshold_otsu(rms))
    if not count:
        raise ValueError("Empty signal mask after Gibbs correction")
    sizes = np.bincount(labels.ravel())[1:]
    mask = ndimage.binary_fill_holes(labels == (1 + sizes.argmax())) & (norm[..., 0] > 0)
    if not mask.any():
        raise ValueError("Empty slice mask")
    profiles = torch.from_numpy(np.angle(corrected[:, mask].T.copy()))
    scores = []
    for polarity in (1, -1):
        singular = torch.linalg.svdvals(phase_design(profiles * polarity, acquisition))
        ratio = singular[:, -1] / singular[:, -2]
        finite = ratio[torch.isfinite(ratio)]
        if not len(finite):
            raise ValueError("Cannot determine a phase convention")
        scores.append(float(finite.median()))
    conjugated = scores[1] < scores[0]
    if conjugated:
        corrected = corrected.conj()
    return corrected, mask, rms, conjugated, scores


def fit(corrected, mask, scan):
    mask_tensor = torch.from_numpy(mask)
    images = torch.from_numpy(np.ascontiguousarray(corrected))
    checkpoint, training = train(scan)
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    buffer.seek(0)
    fits = maps.fit_t2(images, scan, mask=mask_tensor, b1=torch.ones(mask.shape),
                      checkpoint_path=buffer, max_t2_ms=MAX_T2_MS, configuration="native")
    four_scan = maps.Scan.from_radians(TR, TE, FLIP, RF[FOUR])
    four = maps.fit_phase(images[FOUR.tolist()].angle(), four_scan, mask=mask_tensor,
                          max_t2_ms=MAX_T2_MS)
    angles = np.angle(corrected[:, mask].T.copy())
    quadrature, _, _, valid = phase_drift.profile_parameters(angles, RF, TR)
    theta = np.where(valid, np.angle(quadrature), np.nan)
    duals = [dual.known_theta(angles[:, PAIR], values, RF[PAIR], TR,
                             max_t2_s=MAX_T2_MS / 1000)
             for values in (np.zeros(mask.sum()), theta)]
    times = {name: fitted.t2_ms.numpy() for name, fitted in fits.items()}
    failures = {name: fitted.failure.numpy() for name, fitted in fits.items()}
    times["phase4"], failures["phase4"] = four.t2_ms.numpy(), four.failure.numpy()
    for name, solution in zip(("dual0", "dual12"), duals, strict=True):
        times[name] = np.full(mask.shape, np.nan)
        failures[name] = np.full(mask.shape, -1, dtype=np.int16)
        times[name][mask] = 1000 * solution["t2"].numpy()
        failures[name][mask] = solution["failure"].numpy()
    theta_map = np.full(mask.shape, np.nan)
    theta_map[mask] = theta
    return times, failures, theta_map, training


def main():
    torch.set_num_threads(1)
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    with TemporaryDirectory(prefix=".twix-recon-", dir=output) as scratch:
        directory = Path(scratch)
        reconstruct_verified(Path(inputs["observations"]), directory)
        qc = json.loads((directory / "twix_qc.json").read_text(encoding="utf-8"))
        with h5py.File(directory / "coil_images.h5", "r") as measured:
            coils = measured["coil_images"][:, SLICE]
            spacing = measured["coil_images"].attrs["voxel_size_mm"][1:].tolist()
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    corrected, mask, rms, conjugated, scores = preprocess(coils, scan.protocol())
    print(f"Unringing completed before fitting {mask.sum()} slice voxels", flush=True)
    times, failures, theta, training = fit(corrected, mask, scan)
    np.savez_compressed(output / "vol02_slice96_maps.npz", **times,
                        **{f"failure_{name}": array for name, array in failures.items()},
                        mask=mask, rms=rms, theta12_rad=theta, spacing_mm=spacing)
    qc.update(axial_index_zero_based=SLICE, slice_selection="User-selected scout index; not an independently validated Figure 8 match",
              assumptions=dict(relative_b1=1.0, scan_motion_correction=False,
                                        between_cycle_drift_correction=False),
              unringing="Complex 2D Kellner local subvoxel shifts, 40 per direction, after phase-consistent coil combination and before any fit",
              mask="Otsu threshold of corrected cycle RMS; largest connected component with enclosed holes filled",
              conjugated=conjugated, handedness_median_ratios_original_then_conjugated=scores,
              nominal_rf_phase_degrees=list(range(0, 360, 30)),
              nominal_phase_source="Peper et al., doi:10.1002/mrm.70237, in vivo brain Methods; phase angles are not individually labeled in MDHs",
              te_s=TE, tr_s=TR, nominal_flip_degrees=FLIP,
              timing_source="Twix TE and nominal flip, TR from within-block MDH readout timestamp spacing (paper reports rounded values)",
              four_indices_zero_based=FOUR.tolist(), pair_indices_zero_based=PAIR.tolist(),
              theta_calibration="Phase-only fit to all 12 cycles, including the dual pair; not independent",
              max_t2_ms=MAX_T2_MS, mask_pixels=int(mask.sum()),
              valid_pixels={name: int(np.isfinite(values).sum()) for name, values in times.items()},
              svnn_training=training)
    (output / "vol02_slice96_qc.json").write_text(json.dumps(qc, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
