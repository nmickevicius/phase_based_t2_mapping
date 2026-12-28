"""Region-grown phase and exploratory smooth-background subtraction for Vol02."""
import sys
sys.dont_write_bytecode = True
from calculate_vol02_phase_contrast import DISPLAY_FRACTION, PLUS_MINUS, calibration, sense, sos

import heapq
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, label

BACKGROUND_SIGMA_FRACTION = 0.125
PHASE_EDGE_SCALE = 0.7


def wrap(phase):
    return (phase + np.pi) % (2 * np.pi) - np.pi


def grow_phase(wrapped, quality, support):
    """Grow from the best voxel on the largest four-connected component."""
    regions, count = label(support)
    if count == 0:
        raise ValueError("No connected high-signal phase support")
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    mask = regions == np.argmax(sizes)
    height, width = mask.shape
    keep, phase, confidence = mask.ravel(), wrapped.ravel(), quality.ravel()
    grown = np.full(phase.shape, np.nan)
    seed = int(np.argmax(np.where(keep, confidence, -np.inf)))
    grown[seed] = phase[seed]
    queue = []

    def push(source):
        row, column = divmod(source, width)
        neighbors = (source - width if row else -1,
                     source + width if row + 1 < height else -1,
                     source - 1 if column else -1,
                     source + 1 if column + 1 < width else -1)
        for target in neighbors:
            if target < 0 or not keep[target] or np.isfinite(grown[target]):
                continue
            step = float(wrap(float(phase[target]) - float(phase[source])))
            edge = min(confidence[source], confidence[target]) / (1 + (step / PHASE_EDGE_SCALE)**2)
            heapq.heappush(queue, (-edge, source, target, step))

    push(seed)
    while queue:
        _, source, target, step = heapq.heappop(queue)
        if not np.isfinite(grown[target]):
            grown[target] = grown[source] + step
            push(target)
    unwrapped = grown.reshape(mask.shape)
    if not np.array_equal(np.isfinite(unwrapped), mask):
        raise RuntimeError("Region growing failed to cover the selected component")
    mismatch, links = 0, 0
    for axis in (0, 1):
        measured = np.moveaxis(wrapped, axis, 0)
        restored = np.moveaxis(unwrapped, axis, 0)
        connected = np.moveaxis(mask, axis, 0)
        adjacent = connected[1:] & connected[:-1]
        err = np.diff(restored, axis=0)[adjacent] - wrap(np.diff(measured, axis=0)[adjacent])
        mismatch += int(np.count_nonzero(np.abs(err) > np.pi))
        links += len(err)
    return unwrapped, mask, dict(support_pixels=int(support.sum()), grown_pixels=int(mask.sum()),
                                 connected_components=int(count), seed_row_col=list(divmod(seed, width)),
                                 inconsistent_neighbor_edges=mismatch, neighbor_edges=links)


def smooth_background(unwrapped, quality, mask, sigma):
    """Estimate a broad trend with normalized convolution and robust reweighting."""
    phase = np.where(mask, unwrapped, 0)
    base = np.where(mask, np.minimum(quality / np.percentile(quality[mask], 95), 1), 0)

    def average(weight):
        mass = gaussian_filter(weight, sigma, mode="constant")
        return gaussian_filter(weight * phase, sigma, mode="constant") / np.maximum(mass, 1e-15)

    background = average(base)
    for _ in range(2):
        residual = phase - background
        center = np.median(residual[mask])
        scale = max(1.4826 * np.median(np.abs(residual[mask] - center)), 0.1)
        huber = np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual - center), 1e-12))
        background = average(base * huber)
    return np.where(mask, background, np.nan)


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    out = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    params = json.loads(Path(__file__).with_name("vol02_bssfp_parameters.json").read_text())
    paths = [inputs[f"data-{scan}"] for scan in PLUS_MINUS]
    headers = [sos.scan_index(inputs[f"list-{scan}"], path) for scan, path in zip(PLUS_MINUS, paths)]
    for key in (*sos.FIELDS, "channels", "spoke_order"):
        if not np.array_equal(headers[0][key], headers[1][key]):
            raise ValueError(f"The two acquisitions differ in {key}; cannot use shared encoding")
    last_slice = int(headers[0]["Z-resolution"][0]) - 1
    calibration_slices = np.unique(np.rint(np.asarray(params["calibration_slice_fractions"]) * last_slice).astype(int))
    slices = np.unique(np.rint(np.array([0.35, 0.50, 0.65]) * last_slice).astype(int))
    advances, whitener, _ = calibration.receive_basis(paths, headers)
    delay, scalar, gradient_qc = calibration.estimate_gradient(paths, headers, advances, whitener, calibration_slices)
    print("Radial delay calibration: " + gradient_qc["method"], flush=True)
    matrix = int(params["sense_transverse_matrix"])
    operator = sense.RadialOperator(headers[0], delay, matrix)
    channels = int(params["sense_virtual_receivers"])
    hybrid, retained = sense.load_compressed_hybrid(
        paths, headers, advances, scalar, whitener, operator, (0, 1), channels, slice_indices=slices)
    sigma = matrix * BACKGROUND_SIGMA_FRACTION
    fields = {name: [] for name in ("wrapped", "unwrapped", "background", "corrected", "magnitude")}
    diagnostics = []
    for index, plane in enumerate(slices):
        print(f"Gridding and region growing slice {int(plane) + 1}", flush=True)
        weighted = hybrid[:, index] * operator.weight
        coils = operator.adjoint(weighted.reshape(2 * channels, operator.sample_count))
        coils = coils.reshape(2, channels, matrix, matrix)
        plus, minus = coils
        cross = np.sum(plus * minus.conj(), axis=0)
        if params["conjugate_reconstructed_signal"]:
            cross = cross.conj()
        rss = np.sqrt(np.sum(np.abs(coils)**2, axis=1))
        threshold = DISPLAY_FRACTION * np.percentile(rss, 99, axis=(-2, -1))
        magnitude = np.sqrt(rss[0] * rss[1])
        quality = np.abs(cross).astype(np.float64)
        support = np.all(rss > threshold[:, None, None], axis=0) & np.isfinite(quality) & (quality > 0)
        wrapped = np.angle(cross).astype(np.float64)
        unwrapped, mask, checks = grow_phase(wrapped, quality, support)
        unwrapped -= 2 * np.pi * np.rint(np.median(unwrapped[mask]) / (2 * np.pi))
        background = smooth_background(unwrapped, quality, mask, sigma)
        corrected = unwrapped - background
        for name, values in zip(fields, (wrapped, unwrapped, background, corrected, magnitude)):
            fields[name].append(np.where(mask, values, np.nan).astype(np.float32))
        diagnostics.append(dict(slice_number=int(plane) + 1, **checks,
                                background_p05_p95_deg=np.percentile(np.rad2deg(background[mask]), [5, 95]).tolist(),
                                corrected_p05_p95_deg=np.percentile(np.rad2deg(corrected[mask]), [5, 95]).tolist()))
    np.savez_compressed(out / "phase-views.npz", slices=slices, **{key: np.stack(value) for key, value in fields.items()})
    (out / "phase-unwrapping-qc.json").write_text(json.dumps(dict(
        phase_convention="raw_007 minus raw_005; nominal +90 and -90 labels",
        delay_method=gradient_qc["method"], background_sigma_pixels=sigma,
        virtual_receiver_energy_fraction=retained, display_mask_fraction_of_each_scan_p99=DISPLAY_FRACTION,
        edge_penalty_scale_rad=PHASE_EDGE_SCALE, by_slice=diagnostics,
        interpretation="Spatial nuisance estimate only; no temporal B0 reference. Broad true phase contrast can be removed."
    ), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
