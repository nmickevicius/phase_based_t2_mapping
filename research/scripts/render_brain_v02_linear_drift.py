"""Same-scale maps and matched-voxel ROI scatter plots for Vol02 drift."""
import json
import shutil
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

METHODS = {'held_pair_out': 'No phase-difference correction',
           'phase_corrected': 'Prior circular-median correction',
           'linear_drift': 'Linear off-resonance drift correction'}
COLORS = ('#00C4E8', '#A980FF', '#27CF77', '#FF62B0', '#FF942E',
          '#426FFF', '#E5D42F', '#B0BBC9')


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    diagnostics = json.loads(run.inputs['fit'].read_text())
    rois = diagnostics['rois']
    if not 1 <= len(rois) <= len(COLORS):
        raise ValueError('Unexpected number of ROIs in the reproduced prior figure')
    with np.load(run.inputs['maps'], allow_pickle=False) as data:
        mask, spacing = data['mask'], data['spacing']
        images = {name: data[name] for name in ('reference12', *METHODS)}
    row_grid, col_grid = np.ogrid[:mask.shape[0], :mask.shape[1]]
    disks = [(row_grid - item['row'])**2 + (col_grid - item['column'])**2 <= item['radius']**2
             for item in rois]
    shared = np.logical_and.reduce([np.isfinite(image) for image in images.values()])
    rows, cols = np.nonzero(mask)
    bounds = (cols.min() - 5, cols.max() + 5, rows.max() + 5, rows.min() - 5)

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    cmap = plt.colormaps['inferno'].with_extremes(bad='black')
    for axis, (key, title) in zip(axes.flat, [('reference12', 'N=12 phase-based reference'),
                                            *METHODS.items()], strict=True):
        plot = axis.imshow(images[key], cmap=cmap, norm=LogNorm(5, 1000, clip=True),
                           aspect=spacing[0] / spacing[1], interpolation='nearest')
        axis.axis(bounds)
        axis.set_title(title, fontsize=16)
        axis.set_axis_off()
    for disk, color in zip(disks, COLORS):
        axes.flat[0].contour(disk, levels=[.5], colors=[color], linewidths=1.5)
    figure.colorbar(plot, ax=axes, shrink=.7, orientation='horizontal', label='T₂ (ms)',
                    ticks=[5, 10, 20, 50, 100, 200, 500, 1000], format='%g')
    run.export(figure, 'vol02-linear-drift-maps')

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.5), layout='constrained', sharex=True, sharey=True)
    table = []
    limit = 200.
    legend_items = {}
    for axis, (method, title) in zip(axes, METHODS.items(), strict=True):
        for item, disk, color in zip(rois, disks, COLORS):
            valid = disk & shared
            count = int(valid.sum())
            reference, tested = images['reference12'][valid], images[method][valid]
            mean_ref, mean_test = (float(reference.mean()), float(tested.mean())) if count else (None, None)
            sd_ref, sd_test = (float(reference.std(ddof=1)), float(tested.std(ddof=1))) if count >= 2 else (None, None)
            table.append((item['roi'], color, item['row'], item['column'], item['radius'], method,
                          int(disk.sum()), int((disk & np.isfinite(images[method])).sum()), count,
                          mean_ref, sd_ref, mean_test, sd_test,
                          mean_test - mean_ref if count else None,
                          float(np.sqrt(np.mean((tested - reference)**2))) if count else None))
            if count:
                handle = axis.errorbar(mean_ref, mean_test, xerr=sd_ref, yerr=sd_test, fmt='o',
                                       color=color, markeredgecolor='#333333', capsize=2)
                legend_items[item['roi']] = handle.lines[0]
                limit = max(limit, mean_ref + (sd_ref or 0), mean_test + (sd_test or 0))
        axis.set_title(title, fontsize=14)
        axis.set_xlabel('N=12 reference T₂ (ms)', fontsize=13)
        axis.set_box_aspect(1)
        axis.grid(alpha=.2)
    limit = 20 * np.ceil(limit / 20)
    for axis in axes:
        axis.set(xlim=(0, limit), ylim=(0, limit))
        axis.plot([0, limit], [0, limit], '--', color='0.55', linewidth=1, zorder=0)
    axes[0].set_ylabel('N=2 T₂ (ms)', fontsize=13)
    if legend_items:
        axes[1].legend(legend_items.values(), legend_items.keys(), loc='upper left', fontsize=9, ncol=2)
    figure.suptitle('Same voxels in all maps; error bars show within-ROI SD', fontsize=16)
    run.export(figure, 'vol02-linear-drift-roi-scatter')
    run.table('vol02-linear-drift-rois.csv', ('roi', 'color', 'row_0', 'column_0', 'radius_voxels',
              'method', 'roi_voxels', 'method_finite_voxels', 'common_voxels', 'n12_mean_ms', 'n12_sd_ms',
              'n2_mean_ms', 'n2_sd_ms', 'mean_difference_ms', 'voxel_rmse_ms'), table)
    diagnostics['coverage'] = {name: int(np.isfinite(values).sum()) for name, values in images.items()}
    diagnostics['common_finite_voxels'] = int(shared.sum())
    (run.output / 'vol02-linear-drift-fit.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
