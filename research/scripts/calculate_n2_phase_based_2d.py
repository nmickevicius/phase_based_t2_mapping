"""Reproduce Figure 4 numerical inputs from measured, post-GRAPPA coil images."""
import csv
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import h5py
import numpy as np
import torch

from n2_figure4_vendor import dual, gibbs, phase, phase_drift, phantom_reference, phantom_roi, scan

TEMPERATURE_C = 21.0
FLIP_DEGREES = 20.0
MAX_T2_S = 2.0
SHIFTS_PER_DIRECTION = 40


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preprocess(source):
    """Use only coil_images and acquisition metadata; derive RSS and coil weights afresh."""
    with h5py.File(source, "r") as measured:
        coils = measured["coil_images"]
        if coils.shape != (3, 32, 128, 128, 32) or coils.dtype.kind != "c":
            raise ValueError("Expected complex [TBP, phase cycle, readout, phase encode, coil] images")
        np.testing.assert_array_equal(measured["time_bandwidth_products"][()], phantom_roi.TBPS)
        rf = np.unwrap(measured["phase_cycling_increments"][()]).astype(float)
        scan_ids = np.asarray(measured["scan_index"][()], dtype=int)
        tr = float(measured["repetition_time_s"][()])
        te = float(measured["echo_time_s"][()])
        if rf.shape != (32,) or scan_ids.shape != (32,):
            raise ValueError("Expected one phase and scan index per RF cycle")
        np.testing.assert_array_equal(np.unique(scan_ids, return_counts=True),
                                      [[1, 2, 3, 4], [8, 8, 8, 8]])
        acquisition = scan.Scan.from_radians(tr, te, FLIP_DEGREES, rf).protocol()
        calibration = np.zeros(coils.shape[2:], dtype=np.complex128)
        rss = []
        for index in range(len(phantom_roi.TBPS)):
            images = coils[index]
            calibration += images.sum(axis=0, dtype=np.complex128)
            rss.append(np.sqrt(np.mean(np.sum(abs(images)**2, axis=-1, dtype=np.float64), axis=0)))
        del images
        weights = calibration.conj() / np.maximum(np.linalg.norm(calibration, axis=-1, keepdims=True), 1e-20)
        combined = np.stack([np.einsum("nhwc,hwc->nhw", coils[index], weights, optimize=True)
                             for index in range(len(phantom_roi.TBPS))])
    rss = np.stack(rss)
    _, interior, circles = phantom_roi.vial_masks(rss.mean(0))
    corrected = np.stack([gibbs.gibbs_removal_complex(images, nshifts=SHIFTS_PER_DIRECTION)
                          for images in combined])
    profiles = torch.tensor(corrected[:, :, interior > 0].transpose(0, 2, 1).reshape(-1, 32))
    ratios = []
    for conjugate in (False, True):
        angles = (profiles.conj() if conjugate else profiles).angle()
        singular = torch.linalg.svdvals(phase.phase_design(angles, acquisition))
        ratios.append(float((singular[:, -1] / singular[:, -2]).median()))
    if not np.isfinite(ratios).all():
        raise ValueError("Invalid phase-design ratios in handedness selection")
    conjugated = ratios[1] < ratios[0]
    if conjugated:
        corrected = corrected.conj()
    analysis_labels, display_labels, centers = phantom_roi.centered_masks(rss, circles)
    np.testing.assert_array_equal(np.bincount(analysis_labels.ravel())[1:], np.full(14, 29))
    arrays = dict(images=corrected, combined_raw=combined, rss_rms=rss, coil_weights=weights,
                  analysis_labels=analysis_labels, display_labels=display_labels,
                  tr_s=tr, te_s=te, phase_radians=rf, scan_ids=scan_ids, tbps=np.asarray(phantom_roi.TBPS))
    return arrays, centers, {"conjugated": conjugated, "handedness_design_ratios": ratios}


def fit_display_methods(arrays):
    rf = arrays["phase_radians"]
    scan_ids = arrays["scan_ids"]
    tr, te = arrays["tr_s"], arrays["te_s"]
    labels, display = arrays["analysis_labels"], arrays["display_labels"]
    roi, map_roi = labels > 0, display > 0
    angles = np.angle(arrays["images"][phantom_roi.TBPS.index(4)])
    pixel_angles = angles[:, map_roi].T.astype(float)

    def as_map(values, fill=np.nan, dtype=float):
        output = np.full(labels.shape, fill, dtype=dtype)
        output[map_roi] = values
        return output

    batches = scan_ids - 1
    calibration = phase_drift.estimate(angles[:, roi].T.astype(float), rf, batches, tr, labels[roi])
    delta, rotation = phase_drift.correction(calibration, batches)
    _, _, full_t2, full_ok = phase_drift.profile_parameters(pixel_angles - rotation, rf - delta, tr)
    full32 = as_map(np.where(full_ok & (full_t2 > 0) & (full_t2 <= MAX_T2_S), full_t2, np.nan))

    four_indices = np.array([16, 24, 0, 8])
    relative_four_phases = rf[four_indices] - rf[four_indices[0]]
    np.testing.assert_allclose(np.exp(1j * relative_four_phases),
                               np.exp(1j * np.deg2rad([0, 90, 180, 270])), atol=1e-6)
    if len(np.unique(scan_ids[four_indices])) != 1:
        raise ValueError("Four-cycle estimator requires the four phases from one acquired scan")
    phase_images = np.full((len(four_indices), *labels.shape), np.nan)
    phase_images[:, map_roi] = pixel_angles[:, four_indices].T
    four_scan = scan.Scan.from_radians(tr, te, FLIP_DEGREES, rf[four_indices])
    four = scan.fit_phase(torch.tensor(phase_images), four_scan, mask=torch.tensor(map_roi),
                     max_t2_ms=MAX_T2_S * 1000)

    target_phases = np.deg2rad([90, 270])
    phase_errors = np.abs(np.angle(np.exp(1j * (rf[:, None] - target_phases))))
    pair = phase_errors.argmin(axis=0)
    if np.any(phase_errors[pair, np.arange(len(target_phases))] > 1e-6):
        raise ValueError("Missing an acquired phase at 90 or 270 degrees")
    if scan_ids[pair[0]] != scan_ids[pair[1]]:
        raise ValueError("90/270 pair is not from one acquired scan")
    batch_indices = np.flatnonzero(scan_ids == scan_ids[pair[0]])
    if len(batch_indices) != 8:
        raise ValueError("Expected an eight-cycle scan containing the 90/270 pair")
    q, _, eight_t2, eight_ok = phase_drift.profile_parameters(angles[batch_indices][:, map_roi].T, rf[batch_indices], tr)
    theta = np.where(eight_ok, np.angle(q), np.nan)
    eight = as_map(np.where(eight_ok & (eight_t2 > 0) & (eight_t2 <= MAX_T2_S), eight_t2, np.nan))
    calibrated = dual.known_theta(angles[pair][:, map_roi].T, theta, rf[pair], tr, max_t2_s=MAX_T2_S)
    assumed_pair = np.array([24, 8])
    np.testing.assert_array_equal(np.sort(pair), np.sort(assumed_pair))
    assumed = dual.known_theta(pixel_angles[:, assumed_pair], np.zeros(len(pixel_angles)),
                               rf[assumed_pair], tr, max_t2_s=MAX_T2_S)
    maps = dict(analysis_labels=labels, display_labels=display, full32=full32, eight=eight,
                four=four.t2.numpy(), theta8=as_map(calibrated["t2"].numpy()),
                on_resonance90=as_map(assumed["t2"].numpy()), theta8_radians=as_map(theta),
                four_failure=four.failure.numpy(),
                theta8_failure=as_map(calibrated["failure"].numpy(), fill=-1, dtype=np.int16),
                on_resonance90_failure=as_map(assumed["failure"].numpy(), fill=-1, dtype=np.int16),
                phase_indices=batch_indices, pair_indices=pair, four_indices=four_indices)
    qc = dict(batch_id=int(scan_ids[pair[0]]), phase_indices_zero_based=batch_indices.tolist(),
              pair_indices_zero_based=pair.tolist(), four_phase_indices_zero_based=four_indices.tolist(),
              four_phase_degrees_unwrapped=np.rad2deg(rf[four_indices]).tolist(),
              calibrated_pair_degrees_unwrapped=np.rad2deg(rf[pair]).tolist(),
              uncorrected_pair_indices_zero_based=assumed_pair.tolist(),
              delta_hz_32_cycle=(calibration["delta_radians"] / (2 * np.pi * tr)).tolist(),
              valid_map_pixels={method: int(np.isfinite(maps[method]).sum()) for method in
                                ("full32", "eight", "four", "on_resonance90", "theta8")})
    if not all(qc["valid_map_pixels"].values()):
        raise ValueError("At least one map has no valid fits; no figure will be rendered")
    return maps, qc


def reference_rows(path):
    table = phantom_reference.read_table(path)
    rows = []
    for vial, sphere in enumerate(phantom_reference.SPHERE_IDS, start=1):
        t2, sd = phantom_reference.interpolate(table, sphere, TEMPERATURE_C)
        rows.append(dict(vial=vial, sphere=sphere, reference_ms=t2, quoted_sd_ms=sd,
                         primary_reference_valid=sphere not in phantom_reference.EXCLUDED))
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    inputs = {key: Path(value) for key, value in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    out = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    out.mkdir(exist_ok=True, parents=True)
    references = reference_rows(inputs["manufacturer-workbook"])
    measured, centers, prep_qc = preprocess(inputs["observations"])
    print("Completed coil combination, complex Gibbs correction, and geometric ROI selection.", flush=True)
    maps, fit_qc = fit_display_methods(measured)
    qc = dict(data_stage="Measured coil_images after upstream GRAPPA", hdf5_dataset="coil_images",
              coil_calibration_images=96, coil_prewhitening=False, gibbs_candidates=2 * SHIFTS_PER_DIRECTION + 1,
              tr_s=measured["tr_s"], te_s=measured["te_s"], nominal_flip_degrees=FLIP_DEGREES,
              tbp=4, relative_b1_assumed=1.0, reference_temperature_c=TEMPERATURE_C,
              workbook_sheet=phantom_reference.SHEET, excluded_reference_spheres=sorted(phantom_reference.EXCLUDED),
              t2_ceiling_ms=MAX_T2_S * 1000, analysis_pixels=int((maps["analysis_labels"] > 0).sum()),
              **prep_qc, **fit_qc)
    np.savez_compressed(out / "preprocessed_coils.npz", **measured)
    np.savez_compressed(out / "figure4_calculated.npz", **maps)
    write_csv(out / "roi_centers.csv", centers)
    write_csv(out / "references_21C.csv", references)
    (out / "calculation_qc.json").write_text(json.dumps(qc, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Valid map pixels by fit: {fit_qc['valid_map_pixels']}", flush=True)


if __name__ == "__main__":
    main()
