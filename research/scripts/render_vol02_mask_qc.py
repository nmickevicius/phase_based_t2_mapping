"""Display an existing HD-BET mask and its RSS input on matching slices."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import nibabel as nib
import numpy as np


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    rss_image = nib.load(inputs['rss'])
    mask_image = nib.load(inputs['brain-mask'])
    if (len(rss_image.shape) != 3 or rss_image.shape != mask_image.shape
            or not np.allclose(rss_image.affine, mask_image.affine, atol=1e-4, rtol=0)):
        raise ValueError('Expected matching three-dimensional RSS and mask grids')
    rss_image = nib.as_closest_canonical(rss_image, enforce_diag=True)
    mask_image = nib.as_closest_canonical(mask_image, enforce_diag=True)
    rss = rss_image.get_fdata(dtype=np.float32)
    labels = np.asanyarray(mask_image.dataobj)
    if not np.isin(labels, (0, 1)).all() or not labels.any() or labels.all():
        raise ValueError('Expected a nontrivial binary HD-BET mask')
    signal = rss[np.isfinite(rss) & (rss > 0)]
    if not signal.size:
        raise ValueError('RSS volume has no finite positive signal')
    mask = labels.astype(bool)
    voxel_sizes = np.asarray(rss_image.header.get_zooms()[:3])
    high = float(np.percentile(signal, 99))
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), layout='constrained')
    for column, title in enumerate(('Unmasked RSS', 'HD-BET mask', 'Masked RSS')):
        axes[0, column].set_title(title, fontweight='semibold')
    for row, (plane, dimension) in enumerate((('Axial', 2), ('Sagittal', 0), ('Coronal', 1))):
        retained = tuple(axis for axis in range(3) if axis != dimension)
        counts = mask.sum(axis=retained)
        index = int(np.searchsorted(counts.cumsum(), (int(counts.sum()) + 1) // 2))
        rss_slice = np.take(rss, index, axis=dimension).T
        mask_slice = np.take(mask, index, axis=dimension).T
        panels = (rss_slice, mask_slice, np.where(mask_slice, rss_slice, 0))
        aspect = voxel_sizes[retained[1]] / voxel_sizes[retained[0]]
        for column, panel in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(panel, cmap='gray', vmin=0, vmax=1 if column == 1 else high,
                        interpolation='nearest', origin='lower', aspect=aspect)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[row, 0].set_ylabel(f'{plane} · slice {index}')
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'vol02-hdbet-mask-rss-qc.{suffix}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
