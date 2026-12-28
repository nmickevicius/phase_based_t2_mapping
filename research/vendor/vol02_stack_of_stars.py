"""Adapt Nikolai Mickevicius's vane-torch 0.1.0 raw indexing, trajectory,
bFFE timing parser and kz transform. Transverse gridding is project-specific.
"""
import re

import numpy as np
from scipy import fft, sparse

FIELDS = ("kx_range", "ky_range", "kz_range", "X-resolution", "Y-resolution",
          "Z-resolution", "X_range", "Y_range", "Z_range", "kz_oversample_factor")


def scan_index(list_path, data_path):
    """Create an exhaustive regular [coil, spoke, kz] STD offset lookup."""
    header = {}
    index_complete = False
    noise = {}
    file_size = data_path.stat().st_size

    def records():
        nonlocal index_complete
        with list_path.open(encoding="latin-1") as stream:
            for line in stream:
                if line.startswith("# Scan name"):
                    header["scan_name"] = line.split(":", 1)[1].strip()
                if line.startswith("#"):
                    index_complete |= "END OF DATA VECTOR INDEX" in line
                    continue
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "." and len(fields) > 6 and fields[4] in FIELDS:
                    header[fields[4]] = [float(item) for item in fields[6:]]
                if fields[0] in ("PHX", "FRX", "REJ", "NAV", "DNA"):
                    raise ValueError(f"Unsupported vector kind: {fields[0]}")
                if fields[0] == "NOI":
                    channel = int(fields[6])
                    size, offset = map(int, fields[-2:])
                    if channel in noise or size <= 0 or offset < 0 or size % 8 or offset % 8 or offset + size > file_size:
                        raise ValueError("Invalid or repeated receiver noise record")
                    noise[channel] = (offset // 8, size // 8)
                if fields[0] != "STD":
                    continue
                if len(fields) != 21 or any(int(fields[col]) != 0 for col in (1, 2, 3, 4, 5, 7, 8, 12)) or int(fields[13]) != 1:
                    raise ValueError("Expected one mix/dynamic/location/echo and positive readouts")
                size, offset = map(int, fields[-2:])
                if offset < 0 or size <= 0 or offset % 8 or size % 8 or offset + size > file_size:
                    raise ValueError("Invalid complex64 data-vector byte range")
                yield int(fields[6]), int(fields[9]), int(fields[10]), size // 8, offset // 8

    record = np.fromiter(records(), dtype=np.dtype((np.int64, 5)))
    if not index_complete or not len(record) or set(FIELDS) - header.keys():
        raise ValueError(f"Incomplete vector index or header: {list_path.name}")
    channel, ky, kz, nread, offset = record.T
    ky_keys, first, inverse = np.unique(ky, return_index=True, return_inverse=True)
    order = np.argsort(first)
    channels = np.unique(channel)
    radial = np.arange(int(header["ky_range"][0]), int(header["ky_range"][1]) + 1)
    zmin, zmax = map(int, header["kz_range"])
    read_min, read_max = map(int, header["kx_range"])
    zencoded = zmax - zmin + 1
    if (not np.array_equal(radial, ky_keys) or radial[0] != 0
            or not np.array_equal(np.arange(zmin, zmax + 1), np.unique(kz))
            or zmin != -zencoded // 2 or zencoded % 2
            or not np.all(nread == read_max - read_min + 1)):
        raise ValueError("Expected full radial and centered kz support and fixed readout size")
    shape = (len(channels), len(ky_keys), zencoded)
    linear = np.ravel_multi_index((np.searchsorted(channels, channel), np.argsort(order)[inverse], kz - zmin), shape)
    if len(record) != np.prod(shape) or np.unique(linear).size != len(record):
        raise ValueError("Repeated or missing coil/spoke/kz samples")
    offsets = np.empty_like(linear)
    offsets[linear] = offset
    header.update(spoke_order=ky_keys[order], channels=channels, offsets=offsets.reshape(shape), noise=noise)
    return header


def radial_geometry(header):
    """Use VANE acquisition-order convention, in cycles per voxel."""
    spoke_ids = header["spoke_order"]
    if np.array_equal(spoke_ids[:2], [0, 1]):
        angles = np.deg2rad(111.246 * np.arange(len(spoke_ids)))
    else:
        angles = 2 * np.pi * spoke_ids / len(spoke_ids)
    lo, hi = map(int, header["kx_range"])
    return angles, np.arange(lo, hi + 1) / (2 * max(-lo, hi + 1))


def make_grid(header, delay_samples=(0., 0., 0.)):
    """Return density-weighted, periodic 2x sparse gridding and deapodization."""
    nx = int(header["X-resolution"][0])
    if nx != int(header["Y-resolution"][0]) or nx % 2:
        raise ValueError("Expected even square transverse matrix")
    angles, freq = radial_geometry(header)
    grid_size, width = 2 * nx, 4
    beta = np.pi * np.sqrt((width / 2 * 1.5) ** 2 - 0.8)
    xx, yy, xy = delay_samples
    horizontal, vertical = np.cos(angles)[:, None], np.sin(angles)[:, None]
    adc_step = freq[1] - freq[0]
    trajectory_x = horizontal * freq + adc_step * (xx * horizontal + xy * vertical)
    trajectory_y = vertical * freq + adc_step * (xy * horizontal + yy * vertical)
    coord_y = (trajectory_y * grid_size).ravel()
    coord_x = (trajectory_x * grid_size).ravel()
    density = np.maximum(np.abs(trajectory_x * horizontal + trajectory_y * vertical), adc_step / 4).ravel()
    base_y, base_x = (np.floor(coord).astype(np.int32) - 1 for coord in (coord_y, coord_x))
    sample = np.arange(len(coord_x), dtype=np.int32)
    norm = np.i0(beta)

    def window(distance):
        inside = np.abs(distance) < width / 2
        arg = np.maximum(1 - (2 * distance / width) ** 2, 0)
        return np.where(inside, np.i0(beta * np.sqrt(arg)) / norm, 0)

    rows, values = [], []
    for dy in range(width):
        grid_y = base_y + dy
        wy = window(grid_y - coord_y) * density
        for dx in range(width):
            grid_x = base_x + dx
            rows.append((grid_y % grid_size) * grid_size + grid_x % grid_size)
            values.append((wy * window(grid_x - coord_x)).astype(np.complex64))
    mapping = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.tile(sample, width**2))),
                                shape=(grid_size**2, len(sample))).tocsr()
    mapping.eliminate_zeros()
    index = np.arange(-nx // 2, nx // 2, dtype=float) / grid_size
    arg = np.sqrt(beta**2 - (np.pi * width * index)**2)
    apod = np.sinh(arg) / arg
    apod /= apod[nx // 2]
    return mapping, np.outer(apod, apod).astype(np.float32), grid_size, len(freq)


def fractional_advance(values, advance):
    """Phase-preserving ADC shift, matching VANE's Fourier convention."""
    if not advance:
        return values
    frequency = fft.fftfreq(values.shape[-1]).astype(np.float32)
    phase = np.exp(-2j * np.pi * np.float32(advance) * frequency).astype(np.complex64)
    return fft.fft(fft.ifft(values, axis=-1) * phase, axis=-1)


def hybrid_coil(data_path, header, coil, nread, slices_to_keep, receiver_advance=0.):
    """Decode complex ADC, align the receiver, and crop centered hybrid-z slices."""
    binary = np.memmap(data_path, mode="r", dtype="<c8")
    offsets = header["offsets"][coil]
    n_slices = int(header["Z-resolution"][0])
    zcrop = (offsets.shape[1] - n_slices) // 2
    if zcrop < 0 or (offsets.shape[1] - n_slices) % 2:
        raise ValueError("Unexpected kz slice crop")
    indices = zcrop + np.asarray(slices_to_keep, dtype=np.int64)
    slices = np.empty((offsets.shape[0], indices.size, nread), dtype=np.complex64)
    sample_index = np.arange(nread)
    for first_spoke in range(0, offsets.shape[0], 32):
        block = slice(first_spoke, first_spoke + 32)
        samples = binary[offsets[block, :, None] + sample_index]
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite complex raw samples")
        samples = fractional_advance(samples, receiver_advance)
        samples[:, ::2, :] *= -1
        shifted = fft.ifftshift(samples, axes=1)
        spatial = fft.fftshift(fft.ifft(shifted, axis=1, norm="ortho", overwrite_x=True), axes=1)
        slices[block] = spatial[:, indices]
    return slices


def reconstruct_coil(data_path, header, coil, grid, receiver_advance=0., scalar_advance=0.):
    """All-spoke complex adjoint with the same geometry for every cycle."""
    mapping, apodization, grid_size, nread = grid
    n_slices = int(header["Z-resolution"][0])
    nx = apodization.shape[0]
    start = (grid_size - nx) // 2
    slices = hybrid_coil(data_path, header, coil, nread, np.arange(n_slices),
                         receiver_advance + scalar_advance)
    image = np.empty((n_slices, nx, nx), dtype=np.complex64)
    for first in range(0, n_slices, 4):
        last = min(first + 4, n_slices)
        readings = np.ascontiguousarray(slices[:, first:last, :].transpose(0, 2, 1)).reshape(-1, last-first)
        cartesian = (mapping @ readings).T.reshape(-1, grid_size, grid_size)
        spatial = fft.fftshift(fft.ifft2(cartesian, axes=(-2, -1)), axes=(-2, -1))
        image[first:last] = spatial[:, start:start+nx, start:start+nx] / apodization
    return image


def explicit_tr_ms(name):
    """Only use explicit timing, not the navigator fallback TR."""
    match = re.search(r"\bTR[ _:=\-]*(\d+(?:\.\d+)?)\s*(ms|us|s)?", name, flags=re.IGNORECASE)
    if match is None:
        return None
    value = float(match[1])
    units = (match[2] or "").casefold()
    if units == "us" or (not units and value >= 100):
        return value / 1000
    return value * 1000 if units == "s" else value
