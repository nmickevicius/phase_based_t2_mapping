"""Export raw-reconstructed RSS magnitude as a NIfTI for external HD-BET."""
import json
import os
from pathlib import Path
from shutil import copyfile
import sys

sys.dont_write_bytecode = True

import nibabel as nib
import numpy as np

from vol02_mask_grid import ras_affine, to_ras


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    copyfile(inputs['rss'], output / 'vol02-rss-input.npz')
    with np.load(inputs['rss'], allow_pickle=False) as arrays:
        geometry = json.loads(arrays['geometry_json'].item())
        image = nib.Nifti1Image(to_ras(arrays['magnitude']), ras_affine(geometry))
    image.header.set_xyzt_units('mm')
    nib.save(image, output / 'vol02-rss-input.nii.gz')


if __name__ == '__main__':
    main()
