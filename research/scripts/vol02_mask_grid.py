"""Exchange the Vol02 mask without interpolation."""
import nibabel as nib
import numpy as np


def ras_affine(geometry):
    spacing = np.asarray(geometry['spacing_mm'], dtype=float)
    if (geometry['axis_order'] != ['superior', 'posterior', 'left']
            or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0))):
        raise ValueError('Expected Vol02 SPL grid with positive finite spacings')
    return np.diag([*spacing[::-1], 1.])


def to_ras(volume):
    return volume.transpose(2, 1, 0)[::-1, ::-1, :]


def load_mask(path, geometry, shape):
    image = nib.load(path)
    if (image.shape != shape[::-1]
            or not np.allclose(image.affine, ras_affine(geometry), atol=1e-4, rtol=0)):
        raise ValueError('Mask grid mismatch: use HD-BET output directly without reorientation or resampling')
    values = np.asanyarray(image.dataobj)
    if not np.isin(values, [0, 1]).all() or not values.any() or values.all():
        raise ValueError('Expected a nontrivial binary HD-BET mask, not the stripped image')
    return values[::-1, ::-1, :].transpose(2, 1, 0).astype(bool)
