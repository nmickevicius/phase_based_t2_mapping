"""Render the brain mask and signed difference histograms without footers."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

METHODS = (('phase4', 'N=4 Phase-based'), ('dual_zero', r'N=2 ($\theta=0$)'),
           ('dual_known', r'N=2 (Estimated $\theta$)'))
DISPLAY = {'axial': ((1, 2), False), 'sagittal': ((0, 1), True), 'coronal': ((0, 2), True)}


def save(figure, directory, stem):
    for suffix in ('png', 'pdf'):
        figure.savefig(directory / f'{stem}.{suffix}', dpi=300)
    plt.close(figure)


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    with np.load(inputs['agreement'], allow_pickle=False) as arrays:
        info = json.loads(arrays['metadata'].item())
        figure, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout='constrained')
        for axis, spec in zip(axes, info['planes'], strict=True):
            plane = spec['name']
            dims, flip = DISPLAY[plane]
            mask = arrays[f'mask_{plane}']
            spacing_y, spacing_x = (info['spacing_mm'][dim] for dim in dims)
            axis.imshow(mask[::-1] if flip else mask, cmap='gray', vmin=0, vmax=1,
                        aspect=spacing_y / spacing_x, interpolation='nearest')
            axis.set_title(f"{plane.title()} (slice {spec['index']})")
            axis.set_axis_off()
        save(figure, output, 'vol02-hdbet-mask-three-planes')
        figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True, sharey=True, layout='constrained')
        extent = max(1., max(float(np.abs(arrays[key]).max()) for key, _ in METHODS))
        edges = np.linspace(-extent, extent, 162)
        stats = []
        for axis, (key, label) in zip(axes, METHODS, strict=True):
            values = arrays[key]
            counts, _ = np.histogram(values, bins=edges)
            axis.stairs(counts, edges, fill=True, color='#3978a7')
            axis.axvline(0, color='black', linestyle='--', linewidth=0.9)
            axis.set(title=label, xlabel=r'$\Delta T_2$ vs. N=4 VARPRO (ms)')
            stats.append(dict(method=key, n=int(values.size), mean_bias_ms=float(np.mean(values)),
                              median_bias_ms=float(np.median(values)), rmse_ms=float(np.sqrt(np.mean(values**2))),
                              histogram_counts=counts.tolist()))
        axes[0].set_ylabel('Voxels per bin')
        save(figure, output, 'vol02-hdbet-difference-histograms')
        info.update(methods=stats, histogram_bin_edges_ms=edges.tolist(),
                    interpretation='Descriptive within-scan agreement with a fitted reference, not accuracy or inference.')
    (output / 'vol02-hdbet-agreement.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
