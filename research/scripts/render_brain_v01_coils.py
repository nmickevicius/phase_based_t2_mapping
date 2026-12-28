"""Export complex coil volumes and a numbered native-voxel axial scout."""
import json
import shutil
import sys

sys.dont_write_bytecode = True

import h5py
import numpy as np

from figure_io import FigureRun


def main(volunteer="Vol01", *, show_suptitle=True):
    run = FigureRun()
    from matplotlib import pyplot as plt

    with h5py.File(run.inputs["coil-images"], "r") as h5:
        scout = h5["scout_rss"][:]
        spacing = h5["coil_images"].attrs["voxel_size_mm"]
    qc = json.loads(run.inputs["twix-qc"].read_text(encoding="utf-8"))
    vmax = np.percentile(scout, 99.5)
    if not 0 < vmax < np.inf:
        raise ValueError("Invalid scout magnitude scale")
    indices = np.arange(0, len(scout), 3)
    fig, axes = plt.subplots(8, 8, figsize=(16, 18), layout="constrained")
    if show_suptitle:
        fig.suptitle(f"{volunteer} axial scout: first complete volume", fontsize=24)
    for slot, axis in enumerate(axes.flat):
        axis.set_axis_off()
        if slot < len(indices):
            index = indices[slot]
            axis.imshow(scout[index], cmap="gray", interpolation="nearest", vmin=0, vmax=vmax,
                        aspect=spacing[1] / spacing[2])
            axis.set_title(str(index), fontsize=14, pad=2)
    run.export(fig, f"{volunteer.lower()}_axial_scout")
    shutil.copyfile(run.inputs["coil-images"], run.output / "coil_images.h5")
    (run.output / "twix_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
