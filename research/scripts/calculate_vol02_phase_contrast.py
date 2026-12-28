"""Direct motion-averaged phase difference from Vol02 complex coil images."""
from importlib import import_module
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
research_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(research_dir))

import numpy as np

package = import_module("vendor")
if Path(package.__file__).resolve().parent != research_dir / "vendor":
    raise ImportError("Expected the Vol02 vendor package from the project snapshot")
sos = import_module(".vol02_stack_of_stars", package.__name__)
calibration = import_module(".vol02_calibration", package.__name__)
sense = import_module(".vol02_sense", package.__name__)

PLUS_MINUS = ("007", "005")
DISPLAY_FRACTION = 0.08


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

    difference = []
    for index, plane in enumerate(slices):
        print(f"Gridding complex coil images for slice {int(plane) + 1}", flush=True)
        weighted = hybrid[:, index] * operator.weight
        coils = operator.adjoint(weighted.reshape(2 * channels, operator.sample_count))
        coils = coils.reshape(2, channels, matrix, matrix)
        plus, minus = coils
        cross = np.sum(plus * minus.conj(), axis=0)
        if params["conjugate_reconstructed_signal"]:
            cross = cross.conj()
        rss = np.sqrt(np.sum(np.abs(coils)**2, axis=1))
        threshold = DISPLAY_FRACTION * np.percentile(rss, 99, axis=(-2, -1))
        valid = np.all(rss > threshold[:, None, None], axis=0) & np.isfinite(cross) & (np.abs(cross) > 0)
        difference.append(np.where(valid, np.angle(cross), np.nan).astype(np.float32))
    if not np.any(np.isfinite(difference)):
        raise ValueError("No phase contrast survived the common display mask")
    np.savez_compressed(out / "phase-contrast.npz", phase_rad=np.asarray(difference), slices=slices,
                        delay_method=gradient_qc["method"], retained_receiver_energy=retained)


if __name__ == "__main__":
    main()
