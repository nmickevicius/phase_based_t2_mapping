"""Reconstruct Figure 3 from measured post-GRAPPA coil images."""
import hashlib
import json
import os
import sys
from dataclasses import replace
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
matplotlib_cache = TemporaryDirectory(prefix=".mpl-", dir=os.environ["STILLTEX_OUTPUT_DIR"])
os.environ["MPLCONFIGDIR"] = matplotlib_cache.name
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import torch
from scipy.optimize import least_squares

from calculate_n2_phase_based_2d import preprocess
from n2_figure4_vendor import package, phase_drift

finite_rf_bloch = import_module(".finite_rf_bloch", package.__name__)

TBPS = (8, 4, 2)
VOXEL = (47, 94)
POSITIONS = 640
EXTENT = 5.0
TAIL_TOLERANCE = 0.0025


def relative_difference(alternative, baseline):
    return float(np.linalg.norm(alternative - baseline) / np.linalg.norm(baseline))


def fit_curve(points, effective_rf, settings, phase_t2, phase_q):
    """Fit the coherent finite-RF slice integral at the actual corrected phases."""
    if points.shape != (32,) or not np.isfinite(points).all():
        raise ValueError("Expected 32 finite corrected complex points")

    def model(params, phases, grid=settings):
        """Negate RF increments to match the measured theta-minus-RF convention."""
        log_t1, log_t2_fraction, b0_in_cycles = params
        t1 = np.exp(log_t1)
        model_settings = replace(grid, t1=t1, t2=t1 * np.exp(log_t2_fraction))
        return finite_rf_bloch.phase_cycle_signals(
            model_settings, -phases, df_hz=b0_in_cycles / settings.tr)["signal"].mean(axis=1)

    def scale(signal):
        return np.vdot(signal, points) / np.vdot(signal, signal).real

    def residual(params):
        signal = model(params, effective_rf)
        error = scale(signal) * signal - points
        return np.concatenate((error.real, error.imag))

    bounds = ([np.log(.05), np.log(.002), -.5], [np.log(6), 0, .5])
    t2_start = np.clip(phase_t2, .025, .7) if np.isfinite(phase_t2) else .11
    b0_start = np.angle(phase_q) / (2 * np.pi) if np.isfinite(phase_q) else 0.
    starts = [(1., t2_start, np.clip(b0_start, -.499, .499))]
    starts.extend((t1, t2, offset) for t1, t2 in ((.4, .06), (1.6, .18))
                  for offset in (-.4, -.2, 0., .2, .4))
    guesses = [np.array([np.log(t1), np.log(t2 / t1), offset]) for t1, t2, offset in starts]
    ranked = sorted(guesses[1:], key=lambda guess: np.linalg.norm(residual(guess)))
    fits = [least_squares(residual, guess, bounds=bounds, method="trf", max_nfev=150,
                          diff_step=1e-4, ftol=1e-8, xtol=1e-8, gtol=1e-8)
            for guess in (guesses[0], *ranked[:4])]
    solutions = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
    if not solutions:
        raise RuntimeError(f"TBP {settings.tbp}: no converged finite-RF solution")
    best = min(solutions, key=lambda fit: fit.cost)
    dense_rf = np.linspace(0., 2 * np.pi, 721)
    signal = model(best.x, effective_rf)
    dense = model(best.x, dense_rf)
    wider = model(best.x, dense_rf, replace(settings, positions=960, extent=7.5)) * 1.5
    finer = model(best.x, dense_rf, replace(settings, positions=1280))
    tail_error = relative_difference(wider, dense)
    spacing_error = relative_difference(finer, dense)
    if max(tail_error, spacing_error) > TAIL_TOLERANCE:
        raise RuntimeError(f"TBP {settings.tbp}: slice quadrature did not stabilize "
                           f"(tail={tail_error:.3g}, spacing={spacing_error:.3g})")
    return dense * scale(signal), dict(tbp=int(settings.tbp), tail_relative_change=tail_error,
                                      grid_refinement_relative_change=spacing_error)


def main():
    inputs = {name: Path(path) for name, path in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    torch.set_num_threads(1)
    measured, _, preprocessing = preprocess(inputs["observations"])
    rf, batches = measured["phase_radians"], measured["scan_ids"] - 1
    tr, te = measured["tr_s"], measured["te_s"]
    labels = measured["analysis_labels"]
    display = measured["display_labels"]
    roi, map_roi = labels > 0, display > 0
    if not roi[VOXEL] or not map_roi[VOXEL]:
        raise ValueError("The original Figure 3 voxel is no longer in a vial ROI")

    arrays = dict(batches=batches, display_labels=display)
    records, grid_checks = [], []
    for tbp in TBPS:
        print(f"Rebuilding phase correction and fitting the selected TBP {tbp} voxel", flush=True)
        images = measured["images"][np.flatnonzero(measured["tbps"] == tbp).item()]
        angles = np.angle(images[:, map_roi].T)
        calibration = phase_drift.estimate(np.angle(images[:, roi].T), rf, batches, tr, labels[roi])
        delta, rotation = phase_drift.correction(calibration, batches)
        effective_rf = rf - delta
        raw = images[:, VOXEL[0], VOXEL[1]].astype(np.complex128)
        rms = float(np.sqrt(np.mean(abs(raw)**2)))
        if not np.isfinite(rms) or rms <= 0:
            raise ValueError(f"TBP {tbp}: invalid raw RMS for the selected voxel")
        raw /= rms
        corrected = raw * np.exp(-1j * rotation)
        record = dict(tbp=tbp, row=VOXEL[0], column=VOXEL[1])
        for view, points, phases, shift in (("raw", raw, rf, 0.),
                                           ("corrected", corrected, effective_rf, rotation)):
            _, _, t2, valid = phase_drift.profile_parameters(angles - shift, phases, tr)
            values = np.full(display.shape, np.nan)
            values[map_roi] = np.where(valid & (t2 > 0) & (t2 <= 2.), t2 * 1000., np.nan)
            estimate = float(values[VOXEL])
            record[f"{view}_phase_t2_ms"] = estimate if np.isfinite(estimate) else None
            arrays[f"tbp{tbp}_{view}_points"] = points
            arrays[f"tbp{tbp}_{view}_map_ms"] = values
        phase_q, _, phase_t2, phase_valid = phase_drift.profile_parameters(
            np.angle(corrected)[None, :], effective_rf, tr)
        settings = finite_rf_bloch.Settings(
            tr=tr, echo_time=te, duration=.002, tbp=tbp, flip_degrees=20., apodization=.5,
            thickness=.004, extent=EXTENT, positions=POSITIONS, rf_step=4e-6)
        curve, grid_check = fit_curve(corrected, effective_rf, settings,
                                      phase_t2[0] if phase_valid[0] else np.nan,
                                      phase_q[0] if phase_valid[0] else np.nan)
        arrays[f"tbp{tbp}_corrected_curve"] = curve
        arrays[f"tbp{tbp}_corrected_rf_radians"] = effective_rf
        records.append(record)
        grid_checks.append(grid_check)

    with inputs["observations"].open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(
        examples=records, measured_input=dict(filename=inputs["observations"].name, sha256=digest,
                                               dataset="coil_images (post-GRAPPA)"),
        tr_s=tr, te_s=te, preprocessing=preprocessing,
        correction="Original phase-only four-batch (eight cycles each) alignment",
        fit_method="Bounded deterministic multistart SciPy least_squares, equal weight on complex samples; "
                   "fit T1, T2 (constrained by T1) and a constant baseline B0 in one principal phase band; "
                   "solve one common complex gain analytically per trial; fixed nominal flip angle",
        fit_scope="One illustrative curve per corrected 32-point panel; phase-based T2 maps fitted separately",
        rf=dict(pulse="pypulseq.make_sinc_pulse", pypulseq_version=version("pypulseq"),
                duration_s=.002, apodization=.5, tbps=list(TBPS), flip_degrees=20., slice_thickness_m=.004,
                bloch_rf_step_s=4e-6),
        quadrature=dict(midpoint_positions=POSITIONS, half_span_m=EXTENT * .004,
                        wide_check_positions=960, wide_check_half_span_m=.030,
                        fine_check_positions=1280, max_relative_change=TAIL_TOLERANCE, checks=grid_checks),
    )
    np.savez_compressed(output / "figure3_panels.npz", **arrays)
    (output / "figure3_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")


if __name__ == "__main__":
    main()
