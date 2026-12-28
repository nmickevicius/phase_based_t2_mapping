"""Combine the phase-corrected map grid, measured magnitude and ROI scatter."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

STEM = 'vol02_slice96_dual_pc_corrected_roi'
PANELS = (
    ('reference12', 'N=12 Phase-Based'), ('reference4', 'N=4 Phase-Based'),
    ('zero', r'N=2 ($\theta=0$)'), ('phase_corrected', r'N=2 (Known $\theta$, Corrected)'),
)
COLORS = ('#E69F00', '#0072B2', '#009E73', '#CC79A7', '#D55E00',
          '#55BDE7', '#6C4AB1', '#8D6645')


def crop_bounds(mask, padding=8):
    rows, columns = np.nonzero(mask)
    return (max(0, columns.min() - padding) - .5,
            min(mask.shape[1] - 1, columns.max() + padding) + .5,
            min(mask.shape[0] - 1, rows.max() + padding) + .5,
            max(0, rows.min() - padding) - .5)


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    summary = json.loads(run.inputs['summary'].read_text(encoding='utf-8'))
    regions = [item for group in ('candidates', 'retained_white_matter')
               for item in summary[group] if 'phase_corrected' in item['methods']]
    if not regions:
        raise ValueError('No ROIs with matched N=12 and phase-corrected N=2 summaries')
    if len(regions) > len(COLORS):
        raise ValueError('Reserve a distinct color for each ROI')
    figure = plt.figure(figsize=(15, 6.7), facecolor='white', layout='constrained')
    layout = figure.add_gridspec(1, 3, width_ratios=(1.52, .93, 1.05))
    map_axes = layout[0].subgridspec(2, 2, wspace=.02, hspace=.065).subplots()
    location = figure.add_subplot(layout[1])
    scatter = figure.add_subplot(layout[2])
    with np.load(run.inputs['maps'], allow_pickle=False) as data:
        rms, spacing = data['rms'], data['spacing']
        bounds = crop_bounds(data['mask'])
        aspect = spacing[0] / spacing[1]
        colormap = plt.colormaps['inferno'].with_extremes(bad='black')
        norm = LogNorm(5, 1000, clip=True)
        for axis, (key, title) in zip(map_axes.flat, PANELS, strict=True):
            image = axis.imshow(data[key], cmap=colormap, norm=norm, aspect=aspect,
                                interpolation='nearest')
            axis.axis(bounds)
            axis.set_title(title, fontsize=15, pad=7)
            axis.set_axis_off()
        ticks = [5, 10, 20, 50, 100, 200, 500, 1000]
        bar = figure.colorbar(image, ax=map_axes, orientation='horizontal', shrink=.82,
                              aspect=32, pad=.025, ticks=ticks, label=r'$T_2$ (ms)')
        bar.set_ticklabels([str(tick) for tick in ticks])
        bar.ax.tick_params(labelsize=10, length=2.5)
        bar.ax.xaxis.label.set_size(12)
        bar.outline.set_linewidth(.6)
        location.imshow(rms, cmap='gray', interpolation='nearest', vmin=0,
                        vmax=np.quantile(rms[np.isfinite(rms) & (rms > 0)], .99), aspect=aspect)
        location.axis(bounds)
        location.set_axis_off()
        location.set_title('ROI locations', fontsize=16, pad=9)
        row_grid, col_grid = np.ogrid[:rms.shape[0], :rms.shape[1]]
        scatter.plot([0, 200], [0, 200], color='#828891', linestyle=(0, (3, 4)), linewidth=1)
        rows = []
        for item, color in zip(regions, COLORS[:len(regions)], strict=True):
            row, column, radius = item['row'], item['column'], item['radius']
            disk = (row_grid - row)**2 + (col_grid - column)**2 <= radius**2
            location.contour(disk, levels=[.5], colors=['#151515'], linewidths=2.9)
            location.contour(disk, levels=[.5], colors=[color], linewidths=1.7)
            estimate = item['methods']['phase_corrected']
            mean12, sd12 = item['reference_mean'], item['reference_sd']
            mean2, sd2 = estimate['mean'], estimate['sd']
            scatter.errorbar(mean12, mean2, xerr=sd12, yerr=sd2, fmt='none', ecolor=color,
                             alpha=.66, elinewidth=1.1, capsize=2.5, zorder=2)
            scatter.scatter(mean12, mean2, color=color, edgecolors='white', linewidths=.85,
                            s=64, zorder=3)
            rows.append((color, row, column, radius, item['common_voxels'], mean12, sd12, mean2, sd2))
    scatter.set(xlim=(0, 200), ylim=(0, 200), xticks=np.arange(0, 201, 40), yticks=np.arange(0, 201, 40),
                xlabel=r'N=12 $T_2$ (ms)', ylabel=r'N=2 $T_2$ (ms)')
    scatter.set_box_aspect(1)
    scatter.set_title('ROI means with within-ROI SD', fontsize=16, pad=10)
    scatter.xaxis.label.set_size(15)
    scatter.yaxis.label.set_size(15)
    scatter.tick_params(labelsize=11, length=3, color='#606060')
    scatter.set_axisbelow(True)
    scatter.grid(color='#E4E7EB', linewidth=.65)
    scatter.spines[['top', 'right']].set_visible(False)
    scatter.spines[['bottom', 'left']].set_color('#7A7D83')
    run.export(figure, STEM)
    run.table(f'{STEM}.csv', ('color_hex', 'row_0', 'column_0', 'radius_voxels', 'paired_voxels',
                            'n12_mean_ms', 'n12_sd_ms', 'n2_corrected_mean_ms', 'n2_corrected_sd_ms'), rows)


if __name__ == '__main__':
    main()
