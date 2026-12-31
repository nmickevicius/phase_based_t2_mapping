"""Publish the raw-data summary and a cutoff comparison table."""
import csv
import json
import os
from pathlib import Path
import shutil


def write_cutoff_table(summary, output):
    metrics = ('paired_voxels', 'eligible_fraction', 'mape_percent', 'rmse_ms')
    fields = ['cutoff_ms', 'method_key', 'method', 'eligible_voxels']
    for scope in ('common', 'method_specific'):
        fields.extend(f'{scope}_{metric}' for metric in metrics)
    fields.extend(('common_removed_high_any_method', 'method_specific_removed_high'))
    rows = []
    for method in summary['methods']:
        for result in method['censored']:
            row = dict(cutoff_ms=result['ceiling_ms'], method_key=method['method_key'],
                       method=method['method'], eligible_voxels=summary['eligible_voxels'],
                       common_removed_high_any_method=result['common_removed_high_any_method'],
                       method_specific_removed_high=result['method_specific_removed_high'])
            for scope in ('common', 'method_specific'):
                row.update({f'{scope}_{metric}': result[scope][metric] for metric in metrics})
            rows.append(row)
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row['cutoff_ms']))


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    calculated = Path(inputs['calculated'])
    shutil.copyfile(calculated, out / 'vol02-t2-tail-sensitivity.json')
    write_cutoff_table(json.loads(calculated.read_text(encoding='utf-8')),
                       out / 'vol02-t2-cutoff-comparison.csv')


if __name__ == '__main__':
    main()
