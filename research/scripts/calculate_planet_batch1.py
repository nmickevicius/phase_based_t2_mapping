"""Reproduce the Batch 1 PLANET inputs from measured post-GRAPPA coils."""
import json
import os
from pathlib import Path

from calculate_n2_phase_based_2d import FLIP_DEGREES, preprocess, reference_rows

import numpy as np
import torch

from vendor.batchfit import maps
from vendor.batchfit.methods.planet import planet, planet_phase_selected

CEILING_MS = 2000
BATCH_SIZE = 2048


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    measured, _, preprocessing = preprocess(inputs["observations"])
    reference = reference_rows(inputs["manufacturer-workbook"])
    indices = np.flatnonzero(measured["scan_ids"] == 1)
    if indices.size != 8:
        raise ValueError("Expected all eight acquired cycles in Batch 1")
    rf = measured["phase_radians"][indices]
    scan = maps.Scan.from_radians(measured["tr_s"], measured["te_s"], FLIP_DEGREES, rf)
    if not scan.uniform:
        raise ValueError("Expected the Batch 1 uniform RF schedule")
    acquisition = scan.protocol()
    labels = measured["analysis_labels"]
    mask = torch.as_tensor((measured["display_labels"] > 0) | (labels > 0))
    roi_selector = labels[mask.numpy()] > 0
    roi_labels = labels[mask.numpy()][roi_selector]
    grid_coords = np.argwhere(labels > 0)
    payload = {"tbps": measured["tbps"], "labels": roi_labels, "coords": grid_coords,
               "references": np.asarray(json.dumps(reference)),
               "provenance": np.asarray(json.dumps(dict(
                   n=8, batch=1, phase_indices=indices.tolist(), phases_degrees=list(scan.phase_degrees),
                   tr_ms=1000 * scan.tr, te_ms=1000 * scan.te, flip_degrees=FLIP_DEGREES,
                   ceiling_ms=CEILING_MS, starting_dataset="coil_images, post-GRAPPA", **preprocessing)))}
    print("Rebuilt Batch 1 profiles and center ROIs from measured coils", flush=True)
    for index, tbp in enumerate(measured["tbps"]):
        images = torch.as_tensor(measured["images"][index, indices])
        control = maps.fit_t2(images, scan, methods=("planet", "varpro"), mask=mask,
                              max_iter=250, max_t2_ms=CEILING_MS,
                              batch_size=BATCH_SIZE, configuration="native")
        profiles, _ = maps._inputs(images, scan, mask, complex_input=True)
        profiles = profiles / profiles.abs().square().mean(-1).sqrt().clamp_min(
            torch.finfo(torch.float64).tiny)[:, None]
        locations = mask.flatten().nonzero(as_tuple=True)[0]
        variants = {key: maps._empty(mask, key) for key in ("selected", "above", "below", "fixed")}
        fields = {"chosen_below": np.zeros(len(profiles), dtype=bool),
                  "score_above": np.full(len(profiles), np.nan),
                  "score_below": np.full(len(profiles), np.nan),
                  "center_skew": np.full(len(profiles), np.nan)}
        for start in range(0, len(profiles), BATCH_SIZE):
            block = slice(start, start + BATCH_SIZE)
            signal, loc, good = maps._finite_profiles(profiles[block], locations[block], variants["selected"])
            for key in ("above", "below", "fixed"):
                variants[key].failure.view(-1)[locations[block][~good]] = int(maps.Failure.NONFINITE)
            if not len(signal):
                continue
            choice = planet_phase_selected(signal, acquisition)
            diagnostics = choice.diagnostics
            fields["chosen_below"][block][good.numpy()] = diagnostics["branch_below"].numpy()
            scores = diagnostics["branch_scores"].numpy()
            fields["score_above"][block][good.numpy()] = scores[:, 0]
            fields["score_below"][block][good.numpy()] = scores[:, 1]
            skew = diagnostics["orthogonal_center"].abs() / diagnostics["radial_center"]
            fields["center_skew"][block][good.numpy()] = skew.numpy()
            maps._store(variants["selected"], loc, choice, CEILING_MS)
            for key, guess in (("above", 1e6), ("below", 1e-6), ("fixed", 1.0)):
                maps._store(variants[key], loc, planet(signal, acquisition, t1_guess=guess), CEILING_MS)
        np.testing.assert_array_equal(variants["selected"].failure.numpy(), control["planet"].failure.numpy())
        np.testing.assert_allclose(variants["selected"].t2_ms.numpy(), control["planet"].t2_ms.numpy(),
                                   rtol=1e-10, atol=1e-8, equal_nan=True)
        for key, result in {**variants, "varpro": control["varpro"]}.items():
            payload[f"{tbp}_{key}_ms"] = result.t2_ms.numpy()[labels > 0]
            payload[f"{tbp}_{key}_fail"] = result.failure.numpy()[labels > 0]
        for key, values in fields.items():
            payload[f"{tbp}_{key}"] = values[roi_selector]
        print(f"Refit TBP {tbp} and checked figure-path PLANET parity", flush=True)
    payload["failure_names"] = np.asarray(json.dumps({status.name: status.value for status in maps.Failure}))
    np.savez_compressed(output / "planet_batch1.npz", **payload)


if __name__ == "__main__":
    main()
