"""Render four Vol02 drift-corrected maps with their ROI scatter."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun
from render_brain_v02_roi_composite import COLORS, crop_bounds

STEM = 'vol02-slice96-drift-n2'
PANELS = (('reference_fit12', 'Reference N=12'), ('corrected4', 'N=4'),
          ('corrected_zero', r'N=2 ($\theta=0$)'), ('linear_drift', r'N=2 (Known $\theta$)'))


def moments(values):
    if not len(values):
        return None, None
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else None


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    info = json.loads(run.inputs['fit'].read_text())
    rois = info['rois']
    if len(rois) > len(COLORS):
        raise ValueError('Not enough distinct colors for the exploratory ROIs')
    with np.load(run.inputs['maps'], allow_pickle=False) as data:
        mask, spacing = data['mask'], data['spacing']
        images = {key: data[key] for key, _ in PANELS}
    figure = plt.figure(figsize=(11.6, 6.7), facecolor='white', layout='constrained')
    layout = figure.add_gridspec(1, 2, width_ratios=(1.24, 1))
    axes = layout[0].subgridspec(2, 2, wspace=.015, hspace=.06).subplots()
    scatter = figure.add_subplot(layout[1])
    norm = LogNorm(5, 1000, clip=True)
    cmap = plt.colormaps['inferno'].with_extremes(bad='black')
    bounds = crop_bounds(mask)
    for index, (axis, (key, title)) in enumerate(zip(axes.flat, PANELS, strict=True)):
        artist = axis.imshow(images[key], cmap=cmap, norm=norm,
                             aspect=spacing[0] / spacing[1], interpolation='nearest')
        axis.set_title(title, fontsize=18)
        axis.axis(bounds)
        axis.set_axis_off()
        axis.set_anchor('E' if index % 2 == 0 else 'W')
    bar = figure.colorbar(artist, ax=axes, orientation='horizontal', shrink=.8, pad=.025,
                          ticks=[5, 10, 20, 50, 100, 200, 500, 1000], format='%g')
    bar.set_label(r'$T_2$ (ms)')
    bar.ax.tick_params(labelsize=11)

    row_grid, column_grid = np.ogrid[:mask.shape[0], :mask.shape[1]]
    reference, dual = images['reference_fit12'], images['linear_drift']
    finite = np.isfinite(reference) & np.isfinite(dual)
    rows = []
    scatter.plot([0, 125], [0, 125], '--', color='.6', linewidth=1, zorder=0)
    for item, color in zip(rois, COLORS[:len(rois)], strict=True):
        row, column, radius = item['row'], item['column'], item['radius']
        disk = (row_grid - row)**2 + (column_grid - column)**2 <= radius**2
        for outline, width in (('#151515', 3.3), ('white', 2.3), (color, 1.5)):
            axes[0, 0].contour(disk, levels=[.5], colors=[outline], linewidths=width)
        shared = disk & finite
        mean12, sd12 = moments(reference[shared])
        mean2, sd2 = moments(dual[shared])
        if mean12 is not None:
            scatter.errorbar(mean12, mean2, xerr=sd12, yerr=sd2, fmt='o', color=color,
                             markeredgecolor='#303030', capsize=2, linewidth=1.1)
        rows.append((item['roi'], item['target_ms'], color, row, column, radius, int(disk.sum()),
                     int(shared.sum()), mean12, sd12, mean2, sd2))
    ticks = np.arange(0, 126, 25)
    scatter.set(xlim=(0, 125), ylim=(0, 125), xticks=ticks, yticks=ticks,
                xlabel=r'Reference N=12 $T_2$ (ms)', ylabel=r'N=2 $T_2$ (ms)')
    scatter.set_box_aspect(1)
    scatter.grid(alpha=.18)
    scatter.set_axisbelow(True)
    run.export(figure, STEM)
    run.table(f'{STEM}-rois.csv', ('roi', 'target_ms', 'color_hex', 'row_0', 'column_0',
              'radius_voxels', 'roi_voxels', 'paired_voxels', 'n12_mean_ms', 'n12_sd_ms',
              'n2_known_theta_mean_ms', 'n2_known_theta_sd_ms'), rows)
    (run.output / f'{STEM}-fit.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
