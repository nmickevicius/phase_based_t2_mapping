"""Reconstruct the native Vol02 RSS grid for the mask quality-check figure."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import nibabel as nib

from calculate_vol02_rss import reconstruct_rss
from vol02_mask_grid import ras_affine, to_ras


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    magnitude, geometry = reconstruct_rss(Path(inputs['observations']))
    image = nib.Nifti1Image(to_ras(magnitude), ras_affine(geometry))
    image.header.set_xyzt_units('mm')
    nib.save(image, output / 'vol02-rss-input.nii.gz')


if __name__ == '__main__':
    main()
