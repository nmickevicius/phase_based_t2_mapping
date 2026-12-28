"""Display matched corrected and uncorrected Vol02 ROI agreement."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np

from figure_io import FigureRun

STEM = 'vol02_slice96_roi_phase'
VARIANTS = {'baseline': 'Original (all-cycle theta)', 'held_pair_out': 'Without phase offset',
            'phase_corrected': 'With phase offset'}
COLORS = ('#E69F00', '#56B4E9', '#009E73', '#F0E442', '#CC79A7')


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    summary = json.loads(run.inputs['summary'].read_text(encoding='utf-8'))
    groups = {'candidate': summary['candidates'], 'retained_wm': summary['retained_white_matter'],
              'reference_selected': summary['neutral_rois']}
    rows = []
    for group, items in groups.items():
        for item in items:
            for variant in VARIANTS:
                estimates = item['methods'].get(variant, {})
                rows.append((group, item.get('roi'), item['row'], item['column'], item['radius'],
                             item['voxels'], item['common_voxels'], item['coverage']['reference12'],
                             item['coverage'][variant], item['reference_mean'], item['reference_sd'], variant,
                             *(estimates.get(key) for key in ('mean', 'sd', 'bias', 'voxel_rmse', 'qualifies'))))
    run.table(f'{STEM}.csv', ('group', 'roi', 'row_0', 'column_0', 'radius_voxels', 'roi_voxels',
                             'common_voxels', 'n12_valid_voxels', 'n2_valid_voxels', 'n12_mean_ms',
                             'n12_sd_ms', 'variant', 'n2_mean_ms', 'n2_sd_ms', 'mean_difference_ms',
                             'voxel_rmse_ms', 'meets_all_targets'), rows)
    (run.output / f'{STEM}_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    with np.load(run.inputs['maps'], allow_pickle=False) as data:
        rms, spacing = data['rms'], data['spacing']
    fig, (location, before, after) = plt.subplots(1, 3, figsize=(15, 5.8), layout='constrained')
    location.imshow(rms, cmap='gray', interpolation='nearest', vmin=0,
                    vmax=np.quantile(rms[np.isfinite(rms) & (rms > 0)], .99), aspect=spacing[0] / spacing[1])
    location.set(xlabel='Column', ylabel='Row', title='ROI locations')
    regions = list(zip(summary['candidates'], COLORS)) + [(item, '#BBBBBB') for item in groups['retained_wm']]
    for item, color in regions:
        column, row, radius = item['column'], item['row'], item['radius']
        location.add_patch(Circle((column, row), radius + .35, fill=False, edgecolor=color, linewidth=1.4))
        location.text(column + radius + 2, row, item['roi'], color=color, fontsize=10,
                      va='center', bbox=dict(facecolor='black', alpha=.6, edgecolor='none', pad=1))
    displayed = ('held_pair_out', 'phase_corrected')
    maximum = max([150] + [item['methods'][variant]['mean'] + item['methods'][variant]['sd']
                           for item, _ in regions for variant in displayed if item['methods']])
    maximum = 25 * np.ceil(maximum / 25)
    for axis, variant in zip((before, after), displayed, strict=True):
        axis.plot([0, maximum], [0, maximum], ':', color='.55')
        for item, color in regions:
            if not item['methods']:
                continue
            estimate = item['methods'][variant]
            mean12, mean2 = item['reference_mean'], estimate['mean']
            axis.errorbar(mean12, mean2, xerr=item['reference_sd'], yerr=estimate['sd'],
                          fmt='o' if estimate['qualifies'] else 's', color=color, capsize=2,
                          markeredgecolor='.3')
            axis.annotate(item['roi'], (mean12, mean2), xytext=(4, 3), textcoords='offset points', fontsize=9)
        axis.set(xlabel=r'N=12 $T_2$ (ms)', ylabel=r'N=2 $T_2$ (ms)', title=VARIANTS[variant],
                 xlim=(0, maximum), ylim=(0, maximum))
        axis.set_box_aspect(1)
        axis.grid(alpha=.2)
    run.export(fig, STEM)


if __name__ == '__main__':
    main()
