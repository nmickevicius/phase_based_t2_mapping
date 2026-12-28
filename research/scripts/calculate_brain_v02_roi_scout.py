"""Reconstruct the slice 96 magnitude scout for anatomical annotation."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import h5py
import numpy as np
import torch

from calculate_brain_v02_slice96 import SLICE, TR, TE, FLIP, RF, maps, preprocess, reconstruct_verified


def main():
    torch.set_num_threads(1)
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    scan = maps.Scan.from_radians(TR, TE, FLIP, RF)
    with TemporaryDirectory(prefix=".twix-recon-", dir=output) as scratch:
        directory = Path(scratch)
        reconstruct_verified(Path(inputs["observations"]), directory, axial_index=SLICE)
        with h5py.File(directory / "coil_images.h5", "r") as measured:
            images = measured["coil_images"]
            if images.shape[1] != 1 or images.attrs["stored_axial_index_zero_based"] != SLICE:
                raise ValueError("Unexpected axial slice in the reconstructed coil images")
            coils = images[:, 0]
            spacing = images.attrs["voxel_size_mm"][1:]
    _, mask, rms, _, _ = preprocess(coils, scan.protocol())
    np.savez_compressed(output / "vol02_slice96_roi_scout.npz", rms=rms, mask=mask,
                        spacing_mm=spacing, axial_index_zero_based=SLICE)


if __name__ == "__main__":
    main()
