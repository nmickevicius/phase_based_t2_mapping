"""Reconstruct true coil RSS magnitude for the offline HD-BET input stage."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np

from vol02_volume_recon import read_geometry, reconstruct, walk


def reconstruct_rss(raw):
    config, geometry = read_geometry(raw)
    partitions, lines, base = config['native']
    shape = tuple(config['native'][index] for index in config['order'])
    buffer = np.empty((config['coils'], partitions, lines, config['cols']), dtype=np.complex64)
    accumulated_power = np.zeros(shape, dtype=np.float64)
    cycles = []

    def consume(volume, kspace):
        if volume != len(cycles):
            raise ValueError('Unexpected phase-cycle order in RSS reconstruction')
        for samples in kspace:
            coil = reconstruct(samples[..., None], config['order'], config['reverse'], base)[..., 0]
            magnitude = np.abs(coil).astype(np.float64)
            accumulated_power[:] += np.square(magnitude)
        cycles.append(volume)

    walk(raw, config, buffer, consume)
    if len(cycles) != 12 or not np.isfinite(accumulated_power).all() or not accumulated_power.any():
        raise ValueError('Missing or invalid RSS input data')
    rss = np.sqrt(accumulated_power / len(cycles)).astype(np.float32)
    return rss, {**geometry, 'phase_cycles': len(cycles), 'receiver_coils': config['coils'],
                 'contrast': 'RMS across phase cycles of per-cycle coil RSS magnitudes'}


def metadata_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    output = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    magnitude, geometry = reconstruct_rss(Path(inputs['observations']))
    np.savez_compressed(output / 'vol02-rss-input.npz', magnitude=magnitude,
                        geometry_json=np.array(json.dumps(geometry, allow_nan=False, default=metadata_scalar)))


if __name__ == '__main__':
    main()
