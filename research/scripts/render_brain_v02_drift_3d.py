"""Radiological orthogonal maps and paired 3D ROI comparison."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

STEM = 'vol02-3d-drift-n2'
DIFFERENCE_STEM = f'{STEM}-differences'
DIFFERENCE_FIGURE_SIZE = (22.57, 7.5)
VARPRO_FIGURE_SIZE = (17.85, 7.5)
DIFFERENCE_LIMIT_MS = 50.
COLORBAR_LABEL_SIZE = 22
COLORBAR_TICK_SIZE = 18
METHODS = (('reference12', 'Reference N=12'), ('phase4', 'N=4'),
           ('dual_zero', r'N=2 ($\theta=0$)'), ('dual_known', r'N=2 (Known $\theta$)'))
DIFFERENCE_METHODS = (METHODS[0], ('varpro4', 'N=4 VARPRO'), ('phase4', 'N=4 Phase-based'), *METHODS[2:])
DISPLAY = {'axial': ((1, 2), False),
           'sagittal': ((0, 1), True),
           'coronal': ((0, 2), True)}


FIGURE_SIZE = (16.4, 7.5)
PANEL_SIZE = (2.28, 1.95)


def panel_bounds(figure, left, bottom, width, height):
    figure_width, figure_height = figure.get_size_inches()
    return figure.add_axes([left / figure_width, bottom / figure_height,
                            width / figure_width, height / figure_height])


def viewports(arrays, specs, spacing):
    bounds = {}
    for spec in specs:
        plane = spec['name']
        dims, flip = DISPLAY[plane]
        shown = np.logical_or.reduce([np.isfinite(arrays[f'{key}_{plane}']) for key, _ in METHODS])
        if flip:
            shown = shown[::-1]
        if not shown.any():
            shown = np.ones_like(shown)
        rows, columns = np.nonzero(shown)
        units_y, units_x = spacing[dims[0]], spacing[dims[1]]
        bounds[plane] = ((columns.min() - .5) * units_x, (columns.max() + .5) * units_x,
                         (rows.min() - .5) * units_y, (rows.max() + .5) * units_y)
    aspect = PANEL_SIZE[0] / PANEL_SIZE[1]
    width = max(max(right - left, (bottom - top) * aspect)
                for left, right, top, bottom in bounds.values()) + 8
    height = width / aspect
    return {plane: ((left + right - width) / 2, (left + right + width) / 2,
                    (top + bottom + height) / 2, (top + bottom - height) / 2)
            for plane, (left, right, top, bottom) in bounds.items()}


def draw_plane(axis, data, plane, spacing, cmap, norm, limits, *, title=None, label=None, title_size=19):
    dims, flip = DISPLAY[plane]
    units_y, units_x = spacing[dims[0]], spacing[dims[1]]
    extent = (-.5 * units_x, (data.shape[1] - .5) * units_x,
              (data.shape[0] - .5) * units_y, -.5 * units_y)
    image = axis.imshow(data[::-1] if flip else data, origin='upper', cmap=cmap, norm=norm,
                        extent=extent, aspect='equal', interpolation='nearest')
    axis.set(xlim=limits[:2], ylim=limits[2:], xticks=[], yticks=[])
    axis.set_facecolor('black')
    for side in axis.spines.values():
        side.set_visible(False)
    if title:
        axis.set_title(title, fontsize=title_size, fontweight='semibold', pad=9)
    if label:
        axis.text(-.085, .5, label, rotation=90, va='center', ha='center',
                  transform=axis.transAxes, fontsize=16, fontweight='semibold')
    return image


def render_difference_figure(run, arrays, specs, spacing, limits, t2_cmap, t2_norm, *,
                             no_drift=False, t2_ticks=(5, 10, 20, 50, 100, 200, 500, 1000),
                             scale_suffix='', reference_key='reference12', tv=False):
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    varpro_reference = reference_key == 'varpro4'
    map_methods = DIFFERENCE_METHODS[1:] if varpro_reference else DIFFERENCE_METHODS
    if tv:
        tv_labels = {'dual_zero': r'N=2 TV ($\theta=0$)', 'dual_known': r'N=2 TV (Known $\theta$)'}
        map_methods = tuple((f'{key}_tv', tv_labels[key]) if key in tv_labels else (key, title)
                            for key, title in map_methods)
    reference_label = 'N=4 VARPRO' if varpro_reference else 'N=12 reference'
    figure_size = VARPRO_FIGURE_SIZE if varpro_reference else DIFFERENCE_FIGURE_SIZE
    figure = plt.figure(figsize=figure_size, facecolor='white')
    prefix = 'no_drift_' if no_drift else ''
    delta_norm = Normalize(-DIFFERENCE_LIMIT_MS, DIFFERENCE_LIMIT_MS)
    delta_cmap = plt.colormaps['RdBu_r'].with_extremes(bad='black')
    panel_width, panel_height = PANEL_SIZE
    map_count = len(map_methods)
    columns = map_methods + tuple(entry for entry in map_methods if entry[0] != reference_key)
    lefts = [.72 + col * (panel_width + .08) + (.22 if col >= map_count else 0)
             for col in range(len(columns))]
    counts = {}
    for row, spec in enumerate(specs):
        plane = spec['name']
        reference = arrays[f'{prefix}{reference_key}_{plane}']
        counts[plane] = {}
        for col, (method, title) in enumerate(columns):
            data = arrays[f'{prefix}{method}_{plane}']
            cmap, norm = t2_cmap, t2_norm
            if col >= map_count:
                paired = np.isfinite(data) & np.isfinite(reference)
                delta = np.full(reference.shape, np.nan, dtype=np.float64)
                np.subtract(data, reference, out=delta, where=paired, dtype=np.float64)
                counts[plane][method] = dict(paired=int(np.count_nonzero(paired)),
                                             below_scale=int(np.count_nonzero(delta < -DIFFERENCE_LIMIT_MS)),
                                             above_scale=int(np.count_nonzero(delta > DIFFERENCE_LIMIT_MS)))
                data, cmap, norm = delta, delta_cmap, delta_norm
                title = rf'$\Delta$ {title}'
            axis = panel_bounds(figure, lefts[col], 6.95 - panel_height - row * (panel_height + .07),
                                panel_width, panel_height)
            draw_plane(axis, data, plane, spacing, cmap, norm, limits[plane],
                       title=title if row == 0 else None, label=plane.title() if col == 0 else None, title_size=15)

    for first, last, cmap, norm, ticks, label, extend in (
        (0, map_count - 1, t2_cmap, t2_norm, t2_ticks, r'$T_2$ (ms)', 'neither'),
        (map_count, len(columns) - 1, delta_cmap, delta_norm, [-50, -25, 0, 25, 50],
         rf'$\Delta T_2$ (ms): method minus {reference_label}', 'neither'),
    ):
        span = lefts[last] + panel_width - lefts[first]
        color_axis = panel_bounds(figure, lefts[first] + .10 * span, .68, .80 * span, .15)
        bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                              orientation='horizontal', ticks=ticks, format='%g', extend=extend)
        bar.set_label(label, fontsize=COLORBAR_LABEL_SIZE, labelpad=4)
        bar.ax.tick_params(labelsize=COLORBAR_TICK_SIZE, length=3)
        bar.outline.set_linewidth(.5)
    stem = f'{DIFFERENCE_STEM}-vs-varpro4' if varpro_reference else DIFFERENCE_STEM
    if no_drift:
        stem += '-no-drift'
    if tv:
        stem += '-tv'
    run.export(figure, stem + scale_suffix)
    return dict(sign=f'method_minus_{reference_key}', display_range_ms=[-DIFFERENCE_LIMIT_MS, DIFFERENCE_LIMIT_MS],
                plane_voxel_counts=counts)


def render_brain_agreement(run, specs, spacing):
    from matplotlib import pyplot as plt

    labels = (('phase4', 'N=4 Phase-based'), ('dual_zero', r'N=2 ($\theta=0$)'),
              ('dual_known', r'N=2 (Known $\theta$)'))
    with np.load(run.inputs['brain-agreement'], allow_pickle=False) as arrays:
        info = json.loads(arrays['metadata'].item())
        if info['planes'] != specs:
            raise ValueError('HD-BET and T2 slice indices differ')
        figure, axes = plt.subplots(3, 3, figsize=(11, 9), layout='constrained')
        for row, spec in enumerate(specs):
            name = spec['name']
            rss, mask = arrays[f'rss_{name}'], arrays[f'mask_{name}']
            dims, flip = DISPLAY[name]
            aspect = spacing[dims[0]] / spacing[dims[1]]
            panels = (rss, mask, np.where(mask, rss, 0))
            for column, (panel, title) in enumerate(zip(panels, ('Unmasked RSS', 'HD-BET mask', 'Masked RSS'), strict=True)):
                axis = axes[row, column]
                axis.imshow(panel[::-1] if flip else panel, origin='upper', cmap='gray', vmin=0,
                            vmax=1 if column == 1 else info['rss_display_max'],
                            aspect=aspect, interpolation='nearest')
                axis.set(xticks=[], yticks=[])
                if row == 0:
                    axis.set_title(title, fontsize=17)
                if column == 0:
                    axis.set_ylabel(f"{name.title()} · slice {spec['index']}", fontsize=15)
        run.export(figure, 'vol02-hdbet-mask-rss-qc')

        extent = max(1., *(float(np.max(np.abs(arrays[key]))) for key, _ in labels))
        edges = np.linspace(-extent, extent, 162)
        metrics = []
        for key, _ in labels:
            values = arrays[key]
            counts, _ = np.histogram(values, bins=edges)
            metrics.append(dict(method=key, n=int(values.size), mean_bias_ms=float(np.mean(values)),
                                median_bias_ms=float(np.median(values)),
                                rmse_ms=float(np.sqrt(np.mean(values**2))),
                                histogram_counts=counts.tolist()))
    for annotated in (False, True):
        figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True, layout='constrained')
        for axis, (_, label), metric in zip(axes, labels, metrics, strict=True):
            axis.stairs(metric['histogram_counts'], edges, fill=True, color='#3978a7')
            axis.axvline(0, color='black', linestyle='--', linewidth=1)
            axis.set_title(label, fontsize=18)
            axis.set_xlabel(r'$\Delta T_2$ vs. N=4 VARPRO (ms)', fontsize=15)
            axis.set_xlim(edges[0], edges[-1])
            axis.tick_params(labelsize=13)
            if annotated:
                axis.text(.98, .97, f"Mean bias  {metric['mean_bias_ms']:+.2f} ms\n"
                          f"Median bias  {metric['median_bias_ms']:+.2f} ms\n"
                          f"RMSE  {metric['rmse_ms']:.2f} ms", transform=axis.transAxes,
                          ha='right', va='top', fontsize=12,
                          bbox=dict(facecolor='white', edgecolor='.8', alpha=.95, pad=4))
        axes[0].set_ylabel('Voxels per bin', fontsize=15)
        suffix = '-annotated' if annotated else ''
        run.export(figure, f'vol02-hdbet-difference-histograms{suffix}')
    info.update(methods=metrics, histogram_bin_edges_ms=edges.tolist(),
                interpretation='Descriptive within-scan agreement with a fitted reference, not accuracy or inference.')
    (run.output / 'vol02-hdbet-agreement.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.patches import Ellipse

    info = json.loads(run.inputs['metadata'].read_text())
    geometry = info['geometry']
    if geometry['axis_order'] != ['superior', 'posterior', 'left']:
        raise ValueError('Unexpected patient axis order')
    spacing = geometry['spacing_mm']
    rois = info['rois']
    from matplotlib.colors import to_hex
    colors = [to_hex(color) for color in plt.colormaps['tab20'].colors[:len(rois)]]
    plane_specs = info['planes']
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'],
                         'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
                         'text.usetex': False})
    figure = plt.figure(figsize=FIGURE_SIZE, facecolor='white')
    scatter = panel_bounds(figure, 11.66, 1.70, 4.30, 4.30)
    norm = LogNorm(5, 1000, clip=True)
    cmap = plt.colormaps['inferno'].with_extremes(bad='black')
    with np.load(run.inputs['planes'], allow_pickle=False) as arrays:
        limits = viewports(arrays, plane_specs, spacing)
        panel_width, panel_height = PANEL_SIZE
        for row, spec in enumerate(plane_specs):
            plane, index = spec['name'], spec['index']
            dims, flip = DISPLAY[plane]
            for col, (method, title) in enumerate(METHODS):
                axis = panel_bounds(figure, .66 + col * (panel_width + .055),
                                    6.95 - panel_height - row * (panel_height + .07),
                                    panel_width, panel_height)
                data = arrays[f'{method}_{plane}']
                artist = draw_plane(axis, data, plane, spacing, cmap, norm, limits[plane],
                                    title=title if row == 0 else None,
                                    label=plane.title() if col == 0 else None)
                if col != 0:
                    continue
                for roi, color in zip(rois, colors, strict=True):
                    point = roi['index_spl']
                    distance = abs(index - point[spec['axis']]) * spacing[spec['axis']]
                    if distance >= roi['radius_mm']:
                        continue
                    radius = np.sqrt(roi['radius_mm']**2 - distance**2)
                    yy, xx = point[dims[0]], point[dims[1]]
                    if flip:
                        yy = data.shape[0] - 1 - yy
                    for line_color, width in (('black', 2.5), (color, 1.6)):
                        axis.add_patch(Ellipse((xx * spacing[dims[1]], yy * spacing[dims[0]]), 2 * radius, 2 * radius,
                                               fill=False, linewidth=width, edgecolor=line_color))
        info['difference_maps'] = render_difference_figure(run, arrays, plane_specs, spacing, limits, cmap, norm)
        info['no_drift_difference_maps'] = render_difference_figure(
            run, arrays, plane_specs, spacing, limits, cmap, norm, no_drift=True)
        log500_norm = LogNorm(5, 500, clip=True)
        log500_ticks = (5, 10, 20, 50, 100, 200, 500)
        info['difference_maps_vs_varpro4'] = render_difference_figure(
            run, arrays, plane_specs, spacing, limits, cmap, log500_norm,
            t2_ticks=log500_ticks, reference_key='varpro4')
        info['no_drift_difference_maps_vs_varpro4'] = render_difference_figure(
            run, arrays, plane_specs, spacing, limits, cmap, log500_norm, no_drift=True,
            t2_ticks=log500_ticks, reference_key='varpro4')
        for reference_key in ('reference12', 'varpro4'):
            info[f'no_drift_tv_difference_maps_vs_{reference_key}'] = render_difference_figure(
                run, arrays, plane_specs, spacing, limits, cmap, log500_norm, no_drift=True,
                t2_ticks=log500_ticks, reference_key=reference_key, tv=True)
        for scale_suffix, t2_norm, t2_ticks in (
            ('-log500', log500_norm, log500_ticks),
            ('-linear200', Normalize(0, 200, clip=True), (0, 50, 100, 150, 200)),
        ):
            render_difference_figure(run, arrays, plane_specs, spacing, limits, cmap, t2_norm,
                                     no_drift=True, t2_ticks=t2_ticks, scale_suffix=scale_suffix)
    color_axis = panel_bounds(figure, 1.58, .68, 7.28, .15)
    bar = figure.colorbar(artist, cax=color_axis, orientation='horizontal',
                          ticks=[5, 10, 20, 50, 100, 200, 500, 1000], format='%g')
    bar.set_label(r'$T_2$ (ms)', fontsize=COLORBAR_LABEL_SIZE, labelpad=4)
    bar.ax.tick_params(labelsize=COLORBAR_TICK_SIZE, length=3)
    bar.outline.set_linewidth(.5)
    highest_mean = max((max(roi['reference_mean_ms'], roi['n2_mean_ms']) for roi in rois), default=0)
    limit = 150 if highest_mean < 150 else 25 * (int(highest_mean / 25) + 1)
    scatter.plot([0, limit], [0, limit], '--', color='.5', linewidth=1.2, zorder=0)
    for roi, color in zip(rois, colors, strict=True):
        scatter.errorbar(roi['reference_mean_ms'], roi['n2_mean_ms'], xerr=roi['reference_sd_ms'],
                         yerr=roi['n2_sd_ms'], fmt='o' if roi['tissue'] == 'cortical_gray_like' else 's',
                         color=color, markeredgecolor=color if roi['selection_tier'] == 'compact' else '.15',
                         markerfacecolor='white' if roi['selection_tier'] == 'compact' else color, linewidth=1.4, capsize=3, markersize=7)
    if not rois:
        scatter.text(.5, .52, 'No provisional tissue ROIs passed', ha='center',
                     transform=scatter.transAxes, fontsize=15)
    scatter.set(xlim=(0, limit), ylim=(0, limit), aspect='equal')
    scatter.set_xlabel(r'Reference N=12 $T_2$ (ms)', fontsize=17, labelpad=8)
    scatter.set_ylabel(r'N=2 (Known $\theta$) $T_2$ (ms)', fontsize=17, labelpad=8)
    from matplotlib.ticker import MaxNLocator
    if limit == 150:
        scatter.set(xticks=np.arange(0, 151, 25), yticks=np.arange(0, 151, 25))
    else:
        scatter.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        scatter.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    scatter.tick_params(labelsize=14, length=4, color='.3')
    scatter.spines[['top', 'right']].set_visible(False)
    scatter.set_axisbelow(True)
    scatter.grid(color='.9', linewidth=.65)
    scatter.text(0, -.22, 'Reference-targeted candidates; means $\\pm$ within-ROI SD', transform=scatter.transAxes, fontsize=13, color='.30')
    if any(roi['selection_tier'] == 'compact' for roi in rois):
        scatter.text(0, -.28, 'Open markers: compact candidates',
                     transform=scatter.transAxes, fontsize=13, color='.30')
    info['scatter_limit_ms'] = limit
    run.export(figure, STEM)
    run.table(f'{STEM}-rois.csv', ('roi', 'target_ms', 'tissue', 'color', 'superior_index', 'posterior_index',
              'left_index', 'quadrant', 'radius_mm', 'roi_voxels', 'paired_voxels', 'n12_mean_ms', 'n12_sd_ms', 'n2_mean_ms',
              'n2_sd_ms', 'voxelwise_rmse_ms', 'full_n12_mean_ms', 'full_n12_sd_ms', 'selection_tier'),
              [(roi['roi'], roi['target_ms'], roi['tissue'], color, *roi['index_spl'], roi['quadrant'], roi['radius_mm'],
                roi['voxels'], roi['paired_voxels'], roi['reference_mean_ms'], roi['reference_sd_ms'], roi['n2_mean_ms'],
                roi['n2_sd_ms'], roi['rmse_ms'], roi['full_reference_mean_ms'], roi['full_reference_sd_ms'], roi['selection_tier']) for roi, color in zip(rois, colors, strict=True)])
    screen = info["tissue_screen"]
    rows = [("contrast", f"split {fit['split']}, {fit['smoothing_mm']:g} mm",
             "accepted mixture", int(fit["accepted"])) for fit in screen.get("fits", [])]
    rows.append(("contrast", "compact", "usable rank fits", screen.get("compact_contrast_fits", 0)))
    rows.extend(("selection", name, stage, count) for name, stages in info["tissue_selection"].items()
                for stage, count in stages.items())
    run.table(f"{STEM}-tissue-screen.csv", ("section", "group", "metric", "value"), rows)
    (run.output / f'{STEM}-qc.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    (run.output / f'{STEM}-rmse-percent.json').write_text(
        json.dumps(info['percent_rmse'], indent=2, allow_nan=False) + '\n')
    (run.output / f'{STEM}-rmse-vs-varpro4.json').write_text(
        json.dumps(info['rmse_vs_varpro4'], indent=2, allow_nan=False) + '\n')
    (run.output / f'{STEM}-tv-rmse.json').write_text(
        json.dumps(info['tv_comparison'], indent=2, allow_nan=False) + '\n')

    render_brain_agreement(run, plane_specs, spacing)


if __name__ == '__main__':
    main()
