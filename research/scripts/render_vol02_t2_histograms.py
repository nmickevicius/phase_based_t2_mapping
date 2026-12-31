"""Plot shared-axis signed T2 difference histograms and publish exact counts."""
import json
import sys

sys.dont_write_bytecode = True

from figure_io import FigureRun

STEM = 'vol02-t2-difference-histograms-250ms'
SIZE = (10.5, 4.1)
STYLE = {
    'phase4': ('N=4', '#255d87'),
    'dual_zero': (r'N=2, $\theta=0$', '#a34e24'),
    'dual_known': (r'N=2, estimated $\theta$', '#177463'),
}


def main():
    run = FigureRun()
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    result = json.loads(run.inputs['calculated'].read_text(encoding='utf-8'))
    edges = result['bin_edges_ms']
    common = result['common_voxels']
    methods = result['methods']
    reference_limit = result['reference_limit_ms_exclusive']
    ceiling = result['method_ceiling_ms_inclusive']
    figure, axes = plt.subplots(1, len(methods), figsize=SIZE, sharex=True, sharey=True)
    figure.subplots_adjust(left=.085, right=.977, bottom=.21, top=.73, wspace=.12)
    figure.suptitle('Signed T₂ differences from the N=12 reference', y=.965, fontsize=17)
    figure.text(.5, .857, f'Unmasked fit foreground · {common:,} shared voxels · '
                f'reference < {reference_limit:g} ms · all fits ≤ {ceiling:g} ms', ha='center', fontsize=10.5)
    figure.supxlabel('Method minus N=12 reference (ms)', y=.07, fontsize=12)
    axes[0].set_ylabel('Shared voxels per bin (%)', fontsize=11)
    max_percent = 100 * max(max(method['counts']) for method in methods) / common
    for axis, method in zip(axes, methods):
        label, color = STYLE[method['key']]
        heights = 100 * np.asarray(method['counts']) / common
        axis.stairs(heights, edges, fill=True, color=color, alpha=.82, linewidth=.8)
        axis.axvline(0, color='#303030', linestyle='--', linewidth=.9)
        axis.set_title(label + f"\nMedian {method['median_error_ms']:+.1f} ms", fontsize=12, pad=7)
        axis.set(ylim=(0, 1.08 * max_percent), xlim=(edges[0], edges[-1]), xticks=[-200, -100, 0, 100, 200])
        axis.yaxis.set_major_locator(MaxNLocator(5))
        axis.tick_params(labelsize=9)
        axis.grid(axis='y', color='#e1e4e7', linewidth=.75)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    run.export(figure, STEM)

    run.table(f'{STEM}-bins.csv', ('method_key', 'bin_left_ms', 'bin_right_ms', 'voxel_count', 'fraction_of_common'),
              ((method['key'], left, right, count, count / common)
               for method in methods for left, right, count in zip(edges[:-1], edges[1:], method['counts'])))
    fields = ('key', 'method', 'paired_voxels', 'eligible_fraction', 'median_error_ms',
              'signed_error_percentile_05_ms', 'signed_error_percentile_95_ms',
              'fraction_within_10_ms', 'mape_percent', 'rmse_ms')
    run.table(f'{STEM}-summary.csv', fields, ([method[field] for field in fields] for method in methods))


if __name__ == '__main__':
    main()
