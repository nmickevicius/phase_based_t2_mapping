"""Offline HD-BET 2.0.1 inference settings for Vol02, using nnU-Net."""
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch

from vol02_mask_grid import load_mask, ras_affine, to_ras

WEIGHTS_SHA256 = '125c40e2a19acd8827a42a0e922c6140ed5518e20ff7ccfadc0ebdf32e17dfc8'


def extract_brain(rss, geometry, weights, output):
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Expected the official HD-BET 2.0 checkpoint archive (Zenodo 14445620)')
    os.environ['nnUNet_compile'] = 'F'
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    with TemporaryDirectory(prefix='hdbet-', dir=output) as temporary:
        model = Path(temporary)
        with ZipFile(weights) as archive:
            for member in ('dataset.json', 'plans.json', 'fold_all/checkpoint_final.pth'):
                target = model / member
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open('wb') as destination:
                    shutil.copyfileobj(source, destination)
        predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                                    perform_everything_on_device=False, device=torch.device('cpu'),
                                    verbose=False, verbose_preprocessing=False)
        predictor.initialize_from_trained_model_folder(str(model), use_folds=('all',))
        reader = predictor.plans_manager.image_reader_writer_class()
        image = nib.Nifti1Image(to_ras(rss), ras_affine(geometry))
        image.header.set_xyzt_units('mm')
        image_path = model / 'rss.nii.gz'
        nib.save(image, image_path)
        pixels, properties = reader.read_images((str(image_path),))
        labels = predictor.predict_single_npy_array(pixels, properties)
        if labels.ndim != 3 or not np.isin(labels, (0, 1)).all():
            raise ValueError('HD-BET did not return a 3D binary segmentation')
        mask_path = model / 'mask.nii.gz'
        reader.write_seg(labels, str(mask_path), properties)
        return load_mask(mask_path, geometry, rss.shape)

