"""Conservative out-of-FOV tone detection and bounded-memory removal.

Imaging data need no full readout FFT: detect on a small representative sample,
then subtract a narrow complex sinusoidal subspace from each acquired readout.
Noise calibration instead discards contaminated Fourier coefficients entirely.
"""

import logging
import math

import torch

PILOT_TONE_FILTER_REVISION = 1


def _probe(readouts):
    count = readouts.shape[1]
    if count <= 128:
        indices = torch.arange(count, device=readouts.device)
    else:
        # Short blocks preserve receiver diversity; a regular stride can
        # accidentally select only one receiver channel.
        starts = torch.linspace(0, count - 16, 8, device=readouts.device).long()
        indices = (starts[:, None] + torch.arange(16, device=readouts.device)).flatten()
    # Gather contiguous readout rows. CPU index_select along dim=1 can first
    # materialize the ENTIRE transposed acquisition, defeating a small probe.
    return readouts.T.index_select(0, indices).T.to(
        device="cpu", dtype=torch.complex128
    )


@torch.no_grad()
def detect_pilot_tone(readouts, *, noise=False):
    """Return signed IFFT peak locations in bins, or an empty list.

    Input is (ADC samples, readouts), before bipolar echo reversal. For a 2x
    readout, anatomy occupies the central half of the projection. Search only
    the outer portion, with guards at the FOV and Nyquist edges. Require a
    narrow peak recurring in multiple readouts, not simply a bright projection.
    """
    n, count = readouts.shape
    if n < 64 or count < 1:
        return []
    sample = _probe(readouts)
    if not torch.isfinite(sample).all():
        return []
    power = torch.fft.ifft(sample, dim=0, norm="ortho").abs().square()
    bins = torch.fft.fftfreq(n) * n
    search = (bins.abs() > n * 0.25 + 3) & (bins.abs() < n * 0.48)
    if noise:
        # NOI contains no anatomy, and can use a different receiver bandwidth.
        # Its carrier need not have the imaging readout's normalized frequency.
        search = bins.abs() < n * 0.49
    if search.sum() < 12:
        return []
    # Per-readout normalization keeps one high-gain coil from dominating all
    # evidence. Upper-tail evidence also admits uneven PT coil coupling.
    floor = power[search].median(0).values.clamp_min(torch.finfo(torch.float64).tiny)
    relative = power / floor
    score = relative.quantile(0.95, dim=1)
    locations = []
    for _ in range(3):
        candidate = score.masked_fill(~search, 0).argmax().item()
        if score[candidate] < 64:
            break
        distance = (bins - bins[candidate]).abs()
        neighbors = (distance >= 4) & (distance <= 10)
        local = power[neighbors].median(0).values.clamp_min(floor)
        active = power[candidate] / local > 16
        support = active.float().mean()
        groups = min(8, max(1, sample.shape[1] // 16))
        recurring = sum(bool(part.any()) for part in torch.tensor_split(active, groups))
        if support >= 0.05 and recurring >= min(3, groups):
            # Refine the off-grid carrier by maximizing projection energy.
            # Derivatives use dimensionless centered ADC time, avoiding large
            # phase arguments and ill-conditioned frequency units.
            frequency = float(bins[candidate])
            t = (torch.arange(n, dtype=torch.float64) - (n - 1) / 2) / n
            fine = frequency + torch.linspace(-0.5, 0.5, 9, dtype=t.dtype)
            energy = (
                (torch.exp(2j * math.pi * fine[:, None] * t) @ sample)
                .abs()
                .square()
                .sum(1)
            )
            frequency = float(fine[energy.argmax()])
            for _ in range(5):
                carrier = torch.exp(2j * math.pi * frequency * t)
                z = carrier @ sample
                dz = (carrier * (2j * math.pi * t)) @ sample
                ddz = (carrier * (-(2 * math.pi * t).square())) @ sample
                slope = 2 * (z.conj() * dz).real.sum()
                curvature = 2 * ((z.conj() * ddz).real + dz.abs().square()).sum()
                if curvature >= 0:
                    break
                step = float((slope / curvature).clamp(-0.25, 0.25))
                frequency -= step
                if abs(step) < 1e-7:
                    break
            locations.append(frequency)
        search &= distance > 8
    return locations


@torch.no_grad()
def filter_pilot_tone(readouts, *, label="STD", noise=False):
    """Return (clean readouts, metadata); leave clean imaging input bit-exact.

    Five carrier-modulated polynomials accommodate fractional-bin offsets,
    small frequency drift and slow amplitude modulation without hard FFT
    notches or repeated full-data FFTs. Each readout has its own complex fit.
    For NOI, retain only unaffected unitary Fourier coefficients, preserving
    receiver covariance and its absolute noise scale without trusting tone fits.
    """
    frequencies = detect_pilot_tone(readouts, noise=noise)
    if not frequencies:
        return readouts, None
    n = readouts.shape[0]
    logging.info(
        "Pilot tone detected in %s: IFFT offsets %s bins; removing before reconstruction/noise calibration",
        label,
        ", ".join(f"{f:.3f}" for f in frequencies),
    )
    metadata = dict(
        detected=True,
        offsets_bins=frequencies,
        respiratory_processing="not_implemented",
    )
    # Future PT respiratory processing belongs here, before removing the carrier.
    t = (torch.arange(n, dtype=torch.float64) - (n - 1) / 2) / n
    columns = [
        torch.exp(-2j * math.pi * frequency * t) * t.pow(order)
        for frequency in frequencies
        for order in range(5)
    ]
    basis = torch.linalg.qr(torch.stack(columns, dim=1), mode="reduced").Q
    if not noise and len(frequencies) == 1:
        # Fit model order on the small probe. Stable carriers need only one
        # coefficient per readout, rather than five on the entire acquisition.
        sample = _probe(readouts)
        coefficients = basis.mH @ sample
        residual = sample - basis @ coefficients
        power = torch.fft.ifft(residual, dim=0, norm="ortho").abs().square().mean(1)
        bins = torch.fft.fftfreq(n) * n
        background = (
            (bins.abs() > 0.28 * n)
            & (bins.abs() < 0.47 * n)
            & ((bins - frequencies[0]).abs() > 8)
        )
        if background.any():
            floor = power[background].median()
            for rank in (1, 3):
                tail = coefficients[rank:].abs().square().sum(0).mean()
                if tail <= 2 * (5 - rank) * floor:
                    basis = basis[:, :rank]
                    break
    metadata["subspace_rank"] = basis.shape[1]
    basis = basis.to(device=readouts.device, dtype=readouts.dtype)
    # The loader owns these buffers. Work in readout-major blocks, with bounded
    # scratch rather than making another complete acquisition-sized tensor.
    block_size = max(1, (16 * 1024**2) // (n * readouts.element_size()))
    fitting_basis = basis.conj().resolve_conj()
    real_basis = None
    if readouts.device.type == "cpu" and readouts.T.is_contiguous():
        # The loader stores complex readouts contiguously. Use an equivalent
        # real GEMM without copying the acquisition; CPU BLAS handles this
        # thin real matrix much faster than its complex counterpart.
        rank = basis.shape[1]
        real_basis = torch.empty(n, 2, rank, 2, dtype=basis.real.dtype)
        real_basis[:, 0, :, 0] = basis.real
        real_basis[:, 0, :, 1] = -basis.imag
        real_basis[:, 1, :, 0] = basis.imag
        real_basis[:, 1, :, 1] = basis.real
        real_basis = real_basis.reshape(2 * n, 2 * rank)
    for start in range(0, readouts.shape[1], block_size):
        block = readouts[:, start : start + block_size].T
        if real_basis is not None:
            flat = torch.view_as_real(block).view(len(block), -1)
            amplitudes = flat @ real_basis
            flat.addmm_(amplitudes, real_basis.T, alpha=-1)
        else:
            amplitudes = block @ fitting_basis
            block.addmm_(amplitudes, basis.T, alpha=-1)
    if noise:
        bins = torch.fft.fftfreq(n, device=readouts.device) * n
        keep = torch.ones(n, dtype=torch.bool, device=readouts.device)
        for frequency in frequencies:
            keep &= (bins - frequency).abs() > 8
        spectrum = torch.fft.ifft(readouts, dim=0, norm="ortho")
        near = torch.zeros_like(keep)
        for frequency in frequencies:
            near |= (bins - frequency).abs() <= 24
        power = spectrum.abs().square().mean(1)
        if (keep & near).any() and (keep & ~near).any():
            baseline = (
                power[keep & ~near].median().clamp_min(torch.finfo(power.dtype).tiny)
            )
            if power[keep & near].mean() > 4 * baseline:
                raise ValueError(
                    "NOI pilot-tone residual is still contaminated; refusing unreliable whitening"
                )
        # Correct the expected white-noise variance removed by the projection.
        leverage = torch.fft.ifft(basis, dim=0, norm="ortho").abs().square().sum(1)
        spectrum = spectrum[keep] / (1 - leverage[keep]).clamp_min(0.01).sqrt()[:, None]
        return spectrum, metadata
    return readouts, metadata
