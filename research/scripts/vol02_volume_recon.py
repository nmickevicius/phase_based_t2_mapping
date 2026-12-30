"""Disk-free two-pass Cartesian reconstruction with shared complex coil weights."""
import ctypes
import struct
import zlib

import numpy as np
import twixtools
from twixtools.mdb import Mdb
from twixtools.mdh_def import Channel_header, Scan_header

from calculate_brain_v01_coils import axial_geometry, measurement_bounds, reconstruct
from calculate_brain_v02_coils import EXPECTED_BYTES, EXPECTED_CRC32


def read_geometry(raw):
    if raw.stat().st_size != EXPECTED_BYTES:
        raise ValueError('Unexpected Scan04 file size')
    checksum = 0
    with raw.open('rb') as stream:
        while block := stream.read(8 * 1024**2):
            checksum = zlib.crc32(block, checksum)
    if checksum != EXPECTED_CRC32:
        raise ValueError('Scan04 CRC does not match archive provenance')
    protocol, = twixtools.read_twix(str(raw), include_scans=[1], parse_data=False,
                                   parse_pmu=False, parse_geometry=False, verbose=False)
    protocol = protocol['hdr']['MeasYaps']
    encoding = protocol['sKSpace']
    if (encoding['ucDimension'], encoding['ucTrajectory']) != (4, 1):
        raise ValueError('Expected 3D Cartesian encoding')
    if any(protocol['sPat'][key] != 1 for key in ('lAccelFactPE', 'lAccelFact3D')):
        raise ValueError('Expected unaccelerated Scan04 data')
    native = tuple(int(encoding[key]) for key in ('lPartitions', 'lPhaseEncodingLines', 'lBaseResolution'))
    if any(dimension < 1 for dimension in native):
        raise ValueError(f'Unexpected Scan04 encoding grid {native}')
    slab = protocol['sSliceArray']['asSlice'][0]
    with raw.open('rb') as stream:
        start, stop = measurement_bounds(stream, 1)
        stream.seek(start)
        first = Scan_header.from_buffer_copy(stream.read(ctypes.sizeof(Scan_header)))
    columns, coils = int(first.SamplesInScan), int(first.UsedChannels)
    if columns != 2 * native[2] or not coils:
        raise ValueError('Unexpected readout width or channel count')
    if (first.CenterPar, first.CenterLin, first.CenterCol) != (native[0]//2, native[1]//2, columns//2):
        raise ValueError('Cartesian centers disagree with protocol')
    quaternion = tuple(first.SliceData.Quaternion)
    order, reverse, orientation = axial_geometry(quaternion, slab)
    widths = (slab['dThickness'], slab['dPhaseFOV'], slab['dReadoutFOV'])
    spacing = [float(widths[index] / native[index]) for index in order]
    config = dict(native=native, start=start, stop=stop, first_counter=int(first.ScanCounter),
                  cols=columns, coils=coils, order=order, reverse=reverse, quaternion=quaternion)
    return config, dict(spacing_mm=spacing, acquisition_to_siemens_sct=orientation,
                        mdh_quaternion=list(quaternion), native_grid=list(native),
                        axis_order=['superior', 'posterior', 'left'])


def read_block_times(raw, config):
    partitions, lines, _ = config['native']
    readouts_per_volume = partitions * lines
    header_size = ctypes.sizeof(Scan_header)
    dma = header_size + config['coils'] * (ctypes.sizeof(Channel_header) + 8 * config['cols'])
    if config['start'] + 12 * readouts_per_volume * dma > config['stop']:
        raise ValueError('Incomplete volumetric acquisition for timestamp extraction')
    stamps = np.empty((12, 2), dtype=np.int64)
    with raw.open('rb') as stream:
        for volume in range(12):
            for endpoint, flag in enumerate((1 << 28, 1 << 29)):
                index = volume * readouts_per_volume + endpoint * (readouts_per_volume - 1)
                stream.seek(config['start'] + index * dma)
                packet = stream.read(header_size)
                mdh = Scan_header.from_buffer_copy(packet)
                if (int(mdh.EvalInfoMask) & ((1 << 28) | (1 << 29)) != flag
                        or mdh.ScanCounter != config['first_counter'] + index
                        or int(mdh.FlagsAndDMALength) & 0x1ffffff != dma):
                    raise ValueError(f'Expected acquisition boundary for volume {volume + 1}, endpoint {endpoint}')
                stamps[volume, endpoint] = struct.unpack_from('<I', packet, 12)[0]
    if np.any(np.diff(stamps.ravel()) <= 0):
        raise ValueError('Nonincreasing acquisition-boundary timestamps')
    spans = (stamps - stamps[0, 0]) * .0025
    return spans, spans.mean(axis=1)


def walk(raw, config, buffer, on_volume=None):
    partitions, lines, _ = config['native']
    columns, coils = config['cols'], config['coils']
    per_volume = partitions * lines
    header_size = ctypes.sizeof(Scan_header)
    dma = header_size + coils * (ctypes.sizeof(Channel_header) + 8 * columns)
    if config['start'] + 12 * per_volume * dma > config['stop']:
        raise ValueError('Incomplete volumetric acquisition')
    coil_ids = None
    with raw.open('rb', buffering=1024 * 1024) as stream:
        for index in range(12 * per_volume):
            volume, within = divmod(index, per_volume)
            partition, line = divmod(within, lines)
            position = config['start'] + index * dma
            stream.seek(position)
            mdh = Scan_header.from_buffer_copy(stream.read(header_size))
            flags = int(mdh.EvalInfoMask)
            if ((mdh.SamplesInScan, mdh.UsedChannels, mdh.Counter.Par, mdh.Counter.Lin)
                    != (columns, coils, partition, line)
                    or int(mdh.FlagsAndDMALength) & 0x1ffffff != dma
                    or mdh.ScanCounter != config['first_counter'] + index
                    or tuple(mdh.SliceData.Quaternion) != config['quaternion']
                    or bool(flags & (1 << 28)) != (within == 0)
                    or bool(flags & (1 << 29)) != (within == per_volume - 1)
                    or flags & ((1 << 0) | (1 << 5) | (1 << 17) | (1 << 24))):
                raise ValueError(f'Invalid readout at volume {volume}, line {within}')
            stream.seek(position)
            readout = Mdb(stream, version_is_ve=True)
            identifiers = tuple(int(channel.ChannelId) for channel in readout.channel_hdr)
            if (not readout.is_image_scan() or len(set(identifiers)) != coils
                    or (coil_ids is not None and identifiers != coil_ids)
                    or any(channel.ScanCounter != mdh.ScanCounter for channel in readout.channel_hdr)):
                raise ValueError(f'Inconsistent receiver channels at volume {volume}, line {within}')
            coil_ids = identifiers
            if on_volume is None:
                buffer[:, partition, line] += readout.data
            else:
                buffer[:, partition, line] = readout.data
                if within == per_volume - 1:
                    on_volume(volume, buffer)
    return coil_ids


def combine(raw):
    config, geometry = read_geometry(raw)
    timing = read_block_times(raw, config)
    print(f'Verified all 12 acquisition boundaries on grid {config["native"]}', flush=True)
    partitions, lines, base = config['native']
    coils = config['coils']
    shape = tuple(config['native'][index] for index in config['order'])
    buffer = np.zeros((coils, partitions, lines, config['cols']), dtype=np.complex64)
    coil_ids = walk(raw, config, buffer)
    print('Accumulated k-space for shared coils', flush=True)
    weights = np.empty((coils, *shape), dtype=np.complex64)
    norm_sq = np.zeros(shape, dtype=np.float64)

    def reconstruct_coil(samples):
        return reconstruct(samples[..., None], config['order'], config['reverse'], base)[..., 0]

    for coil in range(coils):
        image = reconstruct_coil(buffer[coil])
        norm_sq += abs(image)**2
        weights[coil] = image.conj()
    norm = np.maximum(np.sqrt(norm_sq).astype(np.float32), 1e-20)
    weights /= norm
    combined = np.zeros((12, *shape), dtype=np.complex64)

    def consume(volume, kspace):
        for coil in range(coils):
            combined[volume] += reconstruct_coil(kspace[coil]) * weights[coil]
        if not np.isfinite(combined[volume]).all():
            raise ValueError(f'Nonfinite coil-combined volume {volume}')
        print(f'Reconstructed phase cycle {volume + 1}/12 in memory', flush=True)

    if walk(raw, config, buffer, consume) != coil_ids:
        raise ValueError('Receiver identities changed between passes')
    return combined, geometry, timing
