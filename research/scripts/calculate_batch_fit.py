"""Calculate all batch/TBP/method maps from the measured post-GRAPPA coils."""
import io
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

sys.dont_write_bytecode = True
from calculate_n2_phase_based_2d import FLIP_DEGREES, phase_drift, preprocess, reference_rows

import numpy as np
import torch

from slice_profile_fit import SliceProfileFit, specification

fitters = import_module("vendor.batchfit.maps")
SLICE_PROFILE = "slice_profile_fit"
TORCH_SEED = 20261226


def align_pooled(images, rf, scan_ids, labels, tr):
    batches, batch_sizes = np.unique(scan_ids, return_counts=True)
    if batches[0] != 1 or not np.all(batch_sizes == 8):
        raise ValueError("Expected complete eight-cycle batches with batch 1 as reference")
    roi = labels > 0
    batch_ids = scan_ids - 1
    calibration = phase_drift.estimate(np.angle(images[:, roi]).T, rf, batch_ids, tr, labels[roi])
    delta, rotation = phase_drift.correction(calibration, batch_ids, echo_fraction=-0.5)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite interbatch drift estimate")
    offsets = calibration["delta_radians"]
    diagnostics = dict(reference_batch=1, batches=batches.tolist(), delta_radians=offsets.tolist(),
                       delta_hz=(offsets / (2 * np.pi * tr)).tolist(),
                       accepted_phase_fit_pixels=calibration["accepted"].sum(axis=0).tolist())
    return images * np.exp(-1j * rotation)[:, None, None], rf - delta, diagnostics


@torch.no_grad()
def main(*, include_pooled=False):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(TORCH_SEED)
    inputs = {key: Path(value) for key, value in json.loads(os.environ["STILLTEX_INPUTS"]).items()}
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    matplotlib_cache = TemporaryDirectory(prefix=".mpl-", dir=output)
    os.environ["MPLCONFIGDIR"] = matplotlib_cache.name
    os.environ["MPLBACKEND"] = "Agg"
    measured, _, preprocessing_info = preprocess(inputs["observations"])
    reference = reference_rows(inputs["manufacturer-workbook"])
    print(f"Prepared measured images and references in {perf_counter() - started:.1f}s", flush=True)
    counts = (8, 4, 16, 32) if include_pooled else (8, 4)
    if include_pooled:
        train_svnn = import_module("vendor.batchfit.pooled_svnn").train
    batches = (1, 2, 3, 4)
    active_replicates = np.asarray([[count <= 8 or index == 0 for index in range(len(batches))]
                                    for count in counts])
    tbps = measured["tbps"]
    labels = measured["analysis_labels"]
    display = measured["display_labels"]
    mask = torch.tensor((display > 0) | (labels > 0))
    methods = tuple(SLICE_PROFILE if method == "celf" else method for method in fitters.METHODS)
    slice_index = methods.index(SLICE_PROFILE)
    slice_models, slice_checks = {}, []
    shape = (len(counts), len(batches), len(tbps), len(methods), *mask.shape)
    times = np.full(shape, np.nan, dtype=np.float64)
    failures = np.full(shape, -1, dtype=np.int16)
    available = np.asarray([[not (method == "planet" and count == 4) for method in methods]
                            for count in counts])
    schedules = []
    pooled_phase_alignment = []
    for count_index, count in enumerate(counts):
        applicable = tuple(method for method, use in zip(methods, available[count_index], strict=True) if use)
        existing_methods = tuple(method for method in applicable if method != SLICE_PROFILE)
        for batch_index, batch in enumerate(batches):
            if not active_replicates[count_index, batch_index]:
                continue
            if count <= 8:
                cycles = np.flatnonzero(measured["scan_ids"] == batch)
                if cycles.size != 8:
                    raise ValueError(f"Expected eight acquired cycles for batch {batch}")
                indices = cycles[::8 // count]
            else:
                indices = np.arange(0, len(measured["phase_radians"]), 32 // count)
            acquired_batches = sorted(set(measured["scan_ids"][indices].tolist()))
            rf = measured["phase_radians"][indices]
            nominal_scan = fitters.Scan.from_radians(measured["tr_s"], measured["te_s"], FLIP_DEGREES, rf)
            if not nominal_scan.uniform:
                raise ValueError(f"Expected a uniform schedule for batch {batch}, N={count}")
            schedules.append({"n": count, "batch": batch if count <= 8 else None,
                              "acquired_batches": acquired_batches, "phase_indices_zero_based": indices.tolist(),
                              "recorded_phases_degrees": list(nominal_scan.phase_degrees)})
            for tbp_index, tbp in enumerate(tbps):
                images = measured["images"][tbp_index, indices]
                scan = nominal_scan
                effective_rf = rf
                configuration = "native"
                if count > 8:
                    images, effective_rf, diagnostics = align_pooled(
                        images, rf, measured["scan_ids"][indices], labels, measured["tr_s"])
                    scan = fitters.Scan.from_radians(measured["tr_s"], measured["te_s"],
                                                     FLIP_DEGREES, effective_rf)
                    configuration = "auto"
                    print(f"Training schedule-matched SVNN: N={count}, TBP={tbp}", flush=True)
                    checkpoint, training = train_svnn(scan)
                    checkpoint_path = io.BytesIO()
                    torch.save(checkpoint, checkpoint_path)
                    checkpoint_path.seek(0)
                    pooled_phase_alignment.append(dict(
                        n=count, tbp=int(tbp), effective_phases_degrees=list(scan.phase_degrees),
                        nonuniform=not scan.uniform, svnn_training=training, **diagnostics))
                else:
                    checkpoint_path = inputs[f"model-n{count}"]
                fits = fitters.fit_t2(torch.tensor(images), scan, methods=existing_methods, mask=mask,
                                      b1=torch.ones(mask.shape), checkpoint_path=checkpoint_path,
                                      max_iter=250, max_t2_ms=2000, configuration=configuration,
                                      phase_weight_limit=10.0)
                for method, fitted in fits.items():
                    method_index = methods.index(method)
                    times[count_index, batch_index, tbp_index, method_index] = fitted.t2_ms.numpy()
                    failures[count_index, batch_index, tbp_index, method_index][mask.numpy()] = fitted.failure.numpy()[mask.numpy()]
                if tbp not in slice_models:
                    print(f"Tabulating finite-RF Bloch responses for TBP {tbp}", flush=True)
                    slice_models[tbp] = SliceProfileFit(measured["tr_s"], measured["te_s"], tbp, fitters.Failure)
                print(f"Slice Profile Fit: N={count}, batches={acquired_batches}, TBP={tbp}", flush=True)
                fit_started = perf_counter()
                slice_times, slice_failures, checks = slice_models[tbp].fit_map(
                    images, effective_rf, mask.numpy(), max_t2_ms=2000)
                times[count_index, batch_index, tbp_index, slice_index] = slice_times
                failures[count_index, batch_index, tbp_index, slice_index] = slice_failures
                slice_checks.append(dict(n=count, acquired_batches=acquired_batches, tbp=int(tbp), **checks))
                print(f"Slice Profile Fit map completed in {perf_counter() - fit_started:.1f}s; "
                      f"diagnostics={checks}", flush=True)
                print(f"Fitted N={count}, acquisition batches={acquired_batches}, TBP={tbp}: "
                      f"{', '.join(applicable)}", flush=True)
    np.savez_compressed(output / "batch_fits.npz", t2_ms=times, failure=failures, available=available,
                        methods=methods, counts=counts, batches=batches, tbps=tbps,
                        active_replicates=active_replicates,
                        analysis_labels=labels, display_labels=display)
    provenance = dict(starting_dataset="coil_images, post-GRAPPA", tr_s=measured["tr_s"],
                      te_s=measured["te_s"], flip_degrees=FLIP_DEGREES, relative_b1_assumed=1.0,
                      reference_temperature_c=21, reference=reference, schedules=schedules,
                      between_batch_drift_correction=include_pooled, torch_seed=TORCH_SEED,
                      slice_profile_fit=dict(**specification(), checks=slice_checks),
                      **preprocessing_info)
    if include_pooled:
        provenance["pooled_phase_alignment"] = pooled_phase_alignment
    (output / "batch_metadata.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    print(f"Completed all calculation stages in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
