"""Complex 2D Kellner local-subvoxel-shift Gibbs ringing removal.

Kellner et al., MRM 76:1574-1581 (2016), doi:10.1002/mrm.26054.
Implements independent axis corrections and the normalized Fourier weights of
Eqs. 5-6. Complex-modulus TV selects one shift for both quadratures, preserving
equivariance to a common receive-phase rotation. No magnitude projection is used.
"""

import numpy as np
from scipy import fft


def local_tv(image, axis, min_window=1, max_window=3):
    """Smaller one-sided TV, excluding the center sample, with periodic FFT edges."""
    right = np.zeros(image.shape, dtype=np.float64)
    left = np.zeros_like(right)
    for distance in range(min_window, max_window + 1):
        right += abs(
            np.roll(image, -distance, axis) - np.roll(image, -distance - 1, axis)
        )
        left += abs(np.roll(image, distance, axis) - np.roll(image, distance + 1, axis))
    return np.minimum(right, left)


def unring_axis(image, axis, nshifts=20, min_window=1, max_window=3):
    """Choose a local Fourier shift in [-0.5,0.5], then linearly return to grid."""
    image = np.asarray(image, dtype=np.complex128)
    if not isinstance(nshifts, int) or nshifts < 1:
        raise ValueError("nshifts must be a positive integer")
    if not 1 <= min_window <= max_window < image.shape[axis] // 2:
        raise ValueError("Invalid TV window for this image dimension")
    if not np.isfinite(image).all():
        raise ValueError("Gibbs correction requires finite source images")
    spectrum = fft.fft(image, axis=axis, workers=1)
    n = image.shape[axis]
    ramp_shape = [1] * image.ndim
    ramp_shape[axis] = n
    frequency = fft.fftfreq(n).reshape(ramp_shape)
    best_tv = local_tv(image, axis, min_window, max_window)
    # Numerically equal TVs must not choose different shifts after an arbitrary
    # common complex phase rotation (notably in flat regions of real phantoms).
    tie_tolerance = (
        64
        * np.finfo(float).eps
        * np.max(abs(image), axis=(-2, -1), keepdims=True)
        * (max_window - min_window + 1)
    )
    corrected = image.copy()
    shifts = np.zeros(image.shape, dtype=np.float64)
    for sign in (1, -1):
        for j in range(1, nshifts + 1):
            shift = sign * j / (2 * nshifts)
            shifted_spectrum = spectrum * np.exp(2j * np.pi * frequency * shift)
            # The even-length Nyquist sample has no unique signed frequency for
            # fractional interpolation. Omit it in shifted candidates, retaining
            # the original, unshifted candidate and its full spectrum.
            if n % 2 == 0:
                nyquist = [slice(None)] * image.ndim
                nyquist[axis] = n // 2
                shifted_spectrum[tuple(nyquist)] = 0
            candidate = fft.ifft(shifted_spectrum, axis=axis, workers=1)
            tv = local_tv(candidate, axis, min_window, max_window)
            choose = tv < best_tv - tie_tolerance
            back = (1 - abs(shift)) * candidate + abs(shift) * np.roll(
                candidate, sign, axis
            )
            corrected[choose] = back[choose]
            shifts[choose] = shift
            best_tv[choose] = tv[choose]
    return corrected, shifts


def gibbs_removal_complex(images, nshifts=20, min_window=1, max_window=3):
    """Correct the last two axes; leading axes are independent coils/cycles.

    This is an in-plane 2D correction, not the later 3D or partial-Fourier RPG
    extensions. Output is complex128 and stays on the original pixel grid.
    """
    images = np.asarray(images)
    if images.ndim < 2 or min(images.shape[-2:]) <= 2 * max_window:
        raise ValueError("Need two image axes larger than twice the TV window")
    x, _ = unring_axis(images, -1, nshifts, min_window, max_window)
    y, _ = unring_axis(images, -2, nshifts, min_window, max_window)
    ky = (1 + np.cos(2 * np.pi * fft.fftfreq(images.shape[-2])))[:, None]
    kx = (1 + np.cos(2 * np.pi * fft.fftfreq(images.shape[-1])))[None, :]
    denominator = kx + ky
    gx = np.divide(
        ky, denominator, out=np.full_like(denominator, 0.5), where=denominator != 0
    )
    gy = 1 - gx
    return fft.ifft2(
        fft.fft2(x, axes=(-2, -1), workers=1) * gx
        + fft.fft2(y, axes=(-2, -1), workers=1) * gy,
        axes=(-2, -1),
        workers=1,
    )
