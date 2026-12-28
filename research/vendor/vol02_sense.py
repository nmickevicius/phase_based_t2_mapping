"""Phase-preserving shared-coil radial SENSE with a matched gridding adjoint."""
import numpy as np
from scipy import fft, ndimage, sparse
from skimage.registration import phase_cross_correlation

from . import vol02_stack_of_stars as sos


class RadialOperator:
    def __init__(self, header, delay, matrix):
        angles, adc = sos.radial_geometry(header)
        native_matrix = int(header["X-resolution"][0])
        if matrix > native_matrix or matrix % 2:
            raise ValueError("Expected an even matrix no larger than the acquired in-plane matrix")
        self.matrix = matrix
        self.grid_size = matrix * 2
        self.start = (self.grid_size - matrix) // 2
        self.nread = len(adc)
        self.readouts = np.flatnonzero(np.abs(adc) < .5 * matrix / native_matrix)
        self.spokes = len(angles)
        self.sample_count = self.spokes * len(self.readouts)
        xx, yy, xy = delay
        step = adc[1] - adc[0]
        ray_x = np.cos(angles)[:, None]
        ray_y = np.sin(angles)[:, None]
        freq = adc[self.readouts]
        factor = native_matrix / matrix
        freq_x = factor * (ray_x * freq + step * (xx * ray_x + xy * ray_y))
        freq_y = factor * (ray_y * freq + step * (xy * ray_x + yy * ray_y))
        coord_x, coord_y = ((freq_x * self.grid_size).ravel(), (freq_y * self.grid_size).ravel())
        density = np.maximum(np.abs(freq_x * ray_x + freq_y * ray_y), factor * step / 4).ravel()
        self.weight = (density / density.mean()).astype(np.float32)
        beta = np.pi * np.sqrt(9. - 0.8)
        beta_norm = np.i0(beta)
        base_y = np.floor(coord_y).astype(np.int32) - 1
        base_x = np.floor(coord_x).astype(np.int32) - 1
        columns = np.empty((self.sample_count, 16), dtype=np.int32)
        values = np.empty(columns.shape, dtype=np.complex64)

        def window(distance):
            argument = np.maximum(1 - (distance / 2)**2, 0)
            return np.where(np.abs(distance) < 2, np.i0(beta * np.sqrt(argument)) / beta_norm, 0)

        for idx in range(16):
            dy, dx = divmod(idx, 4)
            grid_y, grid_x = base_y + dy, base_x + dx
            columns[:, idx] = (grid_y % self.grid_size) * self.grid_size + grid_x % self.grid_size
            values[:, idx] = window(grid_y - coord_y) * window(grid_x - coord_x)
        self.interp = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(
            0, 16 * (self.sample_count + 1), 16, dtype=np.int32)),
            shape=(self.sample_count, self.grid_size**2))
        self.interp.eliminate_zeros()
        self.scatter = self.interp.transpose().tocsr()
        spatial = np.arange(-matrix // 2, matrix // 2) / self.grid_size
        argument = np.sqrt(beta**2 - (4 * np.pi * spatial)**2)
        kernel = np.sinh(argument) / argument
        kernel /= kernel[matrix // 2]
        self.deapod = (1 / np.outer(kernel, kernel)).astype(np.float32)

    def forward(self, image):
        batch = len(image)
        padded = np.zeros((batch, self.grid_size, self.grid_size), dtype=np.complex64)
        stop = self.start + self.matrix
        padded[:, self.start:stop, self.start:stop] = image * self.deapod
        transformed = fft.fft2(fft.ifftshift(padded, axes=(-2, -1)), axes=(-2, -1), norm="ortho", workers=2)
        return (self.interp @ np.ascontiguousarray(transformed.reshape(batch, -1).T)).T

    def adjoint(self, samples):
        batch = len(samples)
        grid = (self.scatter @ np.ascontiguousarray(samples.T)).T.reshape(batch, self.grid_size, self.grid_size)
        spatial = fft.fftshift(fft.ifft2(grid, axes=(-2, -1), norm="ortho", workers=2), axes=(-2, -1))
        stop = self.start + self.matrix
        return spatial[:, self.start:stop, self.start:stop] * self.deapod


def load_compressed_hybrid(paths, headers, receiver_advance, scalar, whitener, operator, pair, channels, *, slice_indices=None):
    """Learn one receiver subspace from the +/-90 pair and use it on every scan."""
    volume_slices = int(headers[0]["Z-resolution"][0])
    if slice_indices is None:
        slice_indices = np.arange(volume_slices)
    n_slices = len(slice_indices)
    receiver_count = len(receiver_advance)
    if not 1 <= channels <= receiver_count:
        raise ValueError("Invalid virtual receiver count")
    locations = np.unique(np.rint(np.arange(0.3, 0.71, 0.1) * (volume_slices - 1)).astype(int))
    mid = operator.readouts[np.argmin(np.abs(operator.readouts - operator.nread // 2))]
    calibration_data = []
    for scan in pair:
        center = np.stack([sos.hybrid_coil(paths[scan], headers[scan], coil, operator.nread, locations,
                                         advance + scalar)[:, :, mid-4:mid+5]
                           for coil, advance in enumerate(receiver_advance)])
        calibration_data.append(whitener @ center.reshape(receiver_count, -1))
    calibration_data = np.concatenate(calibration_data, axis=1)
    eigenvalues, vectors = np.linalg.eigh(calibration_data @ calibration_data.conj().T)
    compression = (vectors[:, -channels:].conj().T @ whitener).astype(np.complex64)
    captures = float(eigenvalues[-channels:].sum() / max(float(eigenvalues.sum()), 1e-20))
    result = np.zeros((len(paths), n_slices, channels, operator.sample_count), dtype=np.complex64)
    for scan, (path, header) in enumerate(zip(paths, headers)):
        for coil, advance in enumerate(receiver_advance):
            hybrid = sos.hybrid_coil(path, header, coil, operator.nread, slice_indices, advance + scalar)
            for first in range(0, n_slices, 5):
                stop = min(first + 5, n_slices)
                slab = hybrid[:, first:stop, :][:, :, operator.readouts].transpose(1, 0, 2)
                result[scan, first:stop] += slab.reshape(stop-first, 1, -1) * compression[:, coil][None, :, None]
    return result, captures


def shared_sensitivities(pair_adjoint):
    """One smooth receiver direction per pixel; phase gauge is identical in all scans."""
    smooth = ndimage.gaussian_filter(pair_adjoint, sigma=(0, 0, 3, 3))
    power = np.sum(np.abs(smooth)**2, axis=1)
    stronger = np.argmax(power, axis=0)
    maps = np.where(stronger == 0, smooth[0], smooth[1])
    for _ in range(4):
        projections = np.sum(smooth.conj() * maps[None], axis=1)
        maps = np.sum(smooth * projections[:, None], axis=0)
        maps /= np.maximum(np.sqrt(np.sum(np.abs(maps)**2, axis=0)), np.finfo(np.float32).tiny)
    return maps.astype(np.complex64, copy=False)


def reconstruct_slice(operator, data, pair, iterations, ridge):
    """Use shared SENSE, measured-data CG, and an equally bandlimited adjoint comparator."""
    scans, coils, samples = data.shape
    shape = (scans, coils, operator.matrix, operator.matrix)
    weighted = operator.weight[None, None, :]
    individual = operator.adjoint((data * weighted).reshape(scans * coils, samples)).reshape(shape)
    sensitivity = shared_sensitivities(individual[list(pair)])
    coil_conj = sensitivity.conj()

    def encode(image):
        return operator.forward((image[:, None] * sensitivity).reshape(-1, *shape[-2:])).reshape(data.shape)

    def decode(readings):
        decoded = operator.adjoint((readings * weighted).reshape(-1, samples)).reshape(shape)
        return np.sum(coil_conj * decoded, axis=1)

    def norm_sq(values):
        return np.sum(values.real**2 + values.imag**2, axis=tuple(range(1, values.ndim)), dtype=np.float64)

    rhs = np.sum(coil_conj * individual, axis=1)
    predicted = encode(rhs)
    energies = norm_sq(data * np.sqrt(weighted))
    numerator = norm_sq(rhs)
    denominator = norm_sq(predicted * np.sqrt(weighted)) + ridge * numerator
    gain = (numerator / np.maximum(denominator, 1e-40)).astype(np.float32)
    initial = rhs * gain[:, None, None]
    image = initial.copy()
    readout_residual = data - predicted * gain[:, None, None]
    initial_data_error = np.sqrt(norm_sq(readout_residual * np.sqrt(weighted)) / np.maximum(energies, 1e-40))
    residual = decode(readout_residual) - ridge * image
    direction = residual.copy()
    residual_sq = norm_sq(residual)
    for _ in range(iterations):
        direction_k = encode(direction)
        normal = decode(direction_k) + ridge * direction
        denom = norm_sq(direction_k * np.sqrt(weighted)) + ridge * norm_sq(direction)
        step = np.where(denom > 1e-35, residual_sq / np.maximum(denom, 1e-40), 0).astype(np.float32)
        image += step[:, None, None] * direction
        readout_residual -= step[:, None, None] * direction_k
        residual -= step[:, None, None] * normal
        next_sq = norm_sq(residual)
        momentum = np.where(residual_sq > 1e-35, next_sq / np.maximum(residual_sq, 1e-40), 0).astype(np.float32)
        direction = residual + momentum[:, None, None] * direction
        residual_sq = next_sq
    error = np.sqrt(norm_sq(readout_residual * np.sqrt(weighted)) / np.maximum(energies, 1e-40))
    if not np.isfinite(image).all() or not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite SENSE reconstruction")
    if np.any(error > initial_data_error * 1.005 + 1.e-6):
        raise FloatingPointError("SENSE solve worsened measured weighted residual")
    return image, individual, initial, initial_data_error, error


def motion_scout(images):
    """Magnitude-only shift evidence, not used to warp complex image phases."""
    envelope = np.outer(np.hanning(images.shape[-2]), np.hanning(images.shape[-1]))
    features = [envelope * ndimage.gaussian_gradient_magnitude(np.abs(image), sigma=2) for image in images]
    reference = features[0]
    norm = np.linalg.norm(reference)
    output = []
    for idx, moving in enumerate(features):
        if min(norm, np.linalg.norm(moving)) <= 0:
            shift = None
            corr = None
        else:
            shift = phase_cross_correlation(reference, moving, upsample_factor=5, normalization=None)[0]
            corr = float(np.sum(reference * moving) / (norm * np.linalg.norm(moving)))
            shift = shift.tolist()
        output.append(dict(scan_index=idx, shift_yx_pixels=shift, unregistered_edge_similarity=corr))
    return output
