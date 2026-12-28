"""Combine the phase-corrected map grid and its color-matched ROI scatter."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

STEM = 'vol02_slice96_dual_pc_corrected_roi'
PANELS = (
    ('reference12', r'$\mathrm{N}=12$ Phase-Based'), ('reference4', r'$\mathrm{N}=4$ Phase-Based'),
    ('zero', r'$\mathrm{N}=2$ ($\theta=0$)'), ('phase_corrected', r'$\mathrm{N}=2$ (Known $\theta$)'),
)
COLORS = ('#00C4E8', '#A980FF', '#27CF77', '#FF62B0', '#FF942E',
          '#426FFF', '#E5D42F', '#B0BBC9')


def crop_bounds(mask, padding=8):
    rows, columns = np.nonzero(mask)
    return (max(0, columns.min() - padding) - .5,
            min(mask.shape[1] - 1, columns.max() + padding) + .5,
            min(mask.shape[0] - 1, rows.max() + padding) + .5,
            max(0, rows.min() - padding) - .5)


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt, rcParams
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import StrMethodFormatter

    rcParams.update({"text.usetex": False, "font.family": "serif",
                     "font.serif": ["cmr10"], "mathtext.fontset": "cm"})
    tick_format = StrMethodFormatter(r"${x:g}$")

    summary = json.loads(run.inputs['summary'].read_text(encoding='utf-8'))
    regions = [item for group in ('candidates', 'retained_white_matter')
               for item in summary[group] if 'phase_corrected' in item['methods']]
    if not regions:
        raise ValueError('No ROIs with matched N=12 and phase-corrected N=2 summaries')
    if len(regions) > len(COLORS):
        raise ValueError('Reserve a distinct color for each ROI')
    figure = plt.figure(figsize=(11.6, 6.7), facecolor='white', layout='constrained')
    figure.get_layout_engine().set(w_pad=.07)
    layout = figure.add_gridspec(1, 2, width_ratios=(1.22, 1))
    map_axes = layout[0].subgridspec(2, 2, wspace=.005, hspace=.065).subplots()
    location = map_axes[0, 0]
    scatter = figure.add_subplot(layout[1])
    with np.load(run.inputs['maps'], allow_pickle=False) as data:
        mask, spacing = data['mask'], data['spacing']
        bounds = crop_bounds(mask)
        aspect = spacing[0] / spacing[1]
        colormap = plt.colormaps['inferno'].with_extremes(bad='black')
        norm = LogNorm(5, 1000, clip=True)
        for index, (axis, (key, title)) in enumerate(zip(map_axes.flat, PANELS, strict=True)):
            image = axis.imshow(data[key], cmap=colormap, norm=norm, aspect=aspect,
                                interpolation='nearest')
            axis.axis(bounds)
            axis.set_anchor("E" if index % 2 == 0 else "W")
            axis.set_title(title, fontsize=18, pad=7)
            axis.set_axis_off()
        ticks = [5, 10, 20, 50, 100, 200, 500, 1000]
        bar = figure.colorbar(image, ax=map_axes, orientation='horizontal', shrink=.80,
                              aspect=32, pad=.025, ticks=ticks, label=r'$T_2\ (\mathrm{ms})$')
        bar.ax.xaxis.set_major_formatter(tick_format)
        bar.ax.tick_params(labelsize=14, length=3)
        bar.ax.xaxis.label.set_size(16)
        bar.outline.set_linewidth(.6)
        row_grid, col_grid = np.ogrid[:mask.shape[0], :mask.shape[1]]
        scatter.plot([0, 200], [0, 200], color='#828891', linestyle=(0, (3, 4)), linewidth=1)
        rows = []
        for item, color in zip(regions, COLORS[:len(regions)], strict=True):
            row, column, radius = item['row'], item['column'], item['radius']
            disk = (row_grid - row)**2 + (col_grid - column)**2 <= radius**2
            location.contour(disk, levels=[.5], colors=['#151515'], linewidths=3.7)
            location.contour(disk, levels=[.5], colors=['white'], linewidths=2.6)
            location.contour(disk, levels=[.5], colors=[color], linewidths=1.65)
            estimate = item['methods']['phase_corrected']
            mean12, sd12 = item['reference_mean'], item['reference_sd']
            mean2, sd2 = estimate['mean'], estimate['sd']
            scatter.errorbar(mean12, mean2, xerr=sd12, yerr=sd2, fmt='none', ecolor=color,
                             alpha=.87, elinewidth=1.1, capsize=2.5, zorder=2)
            scatter.scatter(mean12, mean2, color=color, edgecolors='#303030', linewidths=.65,
                            s=64, zorder=3)
            rows.append((color, row, column, radius, item['common_voxels'], mean12, sd12, mean2, sd2))
    scatter.set(xlim=(0, 200), ylim=(0, 200), xticks=np.arange(0, 201, 40), yticks=np.arange(0, 201, 40),
                xlabel=r'$\mathrm{N}=12\ T_2\ (\mathrm{ms})$', ylabel=r'$\mathrm{N}=2\ T_2\ (\mathrm{ms})$')
    scatter.set_box_aspect(1)
    scatter.set_title('ROI means with within-ROI SD', fontsize=19, pad=10)
    scatter.xaxis.label.set_size(19)
    scatter.yaxis.label.set_size(19)
    scatter.xaxis.set_major_formatter(StrMethodFormatter(r"${x:g}$"))
    scatter.yaxis.set_major_formatter(StrMethodFormatter(r"${x:g}$"))
    scatter.tick_params(labelsize=15, length=3, color='#606060')
    scatter.set_axisbelow(True)
    scatter.grid(color='#E4E7EB', linewidth=.65)
    scatter.spines[['top', 'right']].set_visible(False)
    scatter.spines[['bottom', 'left']].set_color('#7A7D83')
    run.export(figure, STEM)
    run.table(f'{STEM}.csv', ('color_hex', 'row_0', 'column_0', 'radius_voxels', 'paired_voxels',
                            'n12_mean_ms', 'n12_sd_ms', 'n2_corrected_mean_ms', 'n2_corrected_sd_ms'), rows)


if __name__ == '__main__':
    main()
