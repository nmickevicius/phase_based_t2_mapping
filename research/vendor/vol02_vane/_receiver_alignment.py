"""Detect relative receiver sample delays from broadband NOI correlations.

Gradient calibration assumes synchronized receivers. Mixing channels with
different sample delays violates that assumption, so alignment precedes noise
whitening. The largest synchronized receiver group defines the common origin;
the remaining shared gradient/readout offset belongs to radial calibration.
"""

from dataclasses import dataclass
import math

import torch

RECEIVER_ALIGNMENT_REVISION = 1


@dataclass(frozen=True)
class ReceiverAlignment:
    shifts: torch.Tensor
    proposed_shifts: torch.Tensor
    accepted: bool
    reason: str
    pair_count: int = 0
    cycle_error: float | None = None
    split_error: float | None = None

    def diagnostics(self):
        return dict(
            revision=RECEIVER_ALIGNMENT_REVISION,
            units="ADC samples",
            shifts=self.shifts.tolist(),
            proposed_shifts=self.proposed_shifts.tolist(),
            accepted=self.accepted,
            reason=self.reason,
            pair_count=self.pair_count,
            cycle_error=self.cycle_error,
            split_error=self.split_error,
        )


def _delay_graph(x):
    """Connected, overdetermined differences of continuous correlation peaks."""
    coils, count = x.shape
    spectra = torch.fft.fft(x)
    frequencies = torch.fft.fftfreq(count, dtype=x.real.dtype)
    energy = x.abs().square().sum(-1)
    lags = torch.arange(-8, 9)
    edges = []
    for i in range(coils):
        for j in range(i):
            cross = spectra[i] * spectra[j].conj()
            correlation = torch.fft.ifft(cross)
            score = correlation[lags % count].abs() / (
                energy[i] * energy[j]
            ).sqrt().clamp_min(1e-30)
            best = int(score.argmax())
            # A remaining narrowband carrier has a broad, ambiguous lag peak.
            if (
                best in (0, len(lags) - 1)
                or score[best] < 0.1
                or score[best] < 1.5 * score.median()
            ):
                continue
            lag = float(lags[best])
            for _ in range(4):
                value = cross * torch.exp(2j * math.pi * frequencies * lag)
                a = value.sum()
                b = (value * (2j * math.pi * frequencies)).sum()
                d = (value * (-(2 * math.pi * frequencies).square())).sum()
                slope = 2 * (a.conj() * b).real
                curvature = 2 * ((a.conj() * d).real + b.abs().square())
                if curvature >= 0:
                    break
                lag -= float((slope / curvature).clamp(-0.5, 0.5))
            if abs(lag) < 8:
                edges.append((i, j, lag, float(score[best])))
    # Require cycles, not just a spanning tree: inconsistent pair delays must
    # be detectable. Weak/unconnected channels make this a conservative no-op.
    connected = {0}
    for _ in range(coils):
        for i, j, *_ in edges:
            if i in connected or j in connected:
                connected.update((i, j))
    if len(connected) != coils or len(edges) < coils:
        return None
    design = x.real.new_zeros(len(edges), coils)
    target = x.real.new_tensor([edge[2] for edge in edges])
    weights = x.real.new_tensor([edge[3] for edge in edges])
    for row, (i, j, *_) in enumerate(edges):
        design[row, i], design[row, j] = 1, -1
    delays = torch.linalg.lstsq(design * weights[:, None], target * weights).solution
    cycle_error = float((design @ delays - target).abs().max())
    clusters = (delays[:, None] - delays[None]).abs() < 0.15
    group = clusters[int(clusters.sum(1).argmax())]
    delays -= delays[group].mean()
    return delays, cycle_error, len(edges)


@torch.no_grad()
def estimate_receiver_alignment(noise):
    """Validate large relative delays in time-domain (sample,coil) NOI data.

    Broadband correlations must agree around receiver-pair cycles and between
    independent halves of the noise record. Sub-quarter-sample differences are
    left untouched. No MRI data or anatomy enters the estimate. This identifies
    relative receiver timing, not the shared gradient delay or absolute dwell.
    """
    if noise.ndim != 2 or not noise.is_complex() or not all(noise.shape):
        raise ValueError("NOI must be nonempty complex (samples,coils)")
    if not torch.isfinite(noise).all():
        raise ValueError("NOI must be finite")
    count, coils = noise.shape
    zero = torch.zeros(coils, dtype=torch.float64)

    def skipped(reason, proposal=None, **kwargs):
        return ReceiverAlignment(
            zero, zero if proposal is None else proposal, False, reason, **kwargs
        )

    if coils < 3 or count < 2048:
        return skipped("insufficient_noise")
    # Bound calibration cost on very long preparation records.
    x = noise[:65536].detach().to(device="cpu", dtype=torch.complex128).T
    x = x - x.mean(-1, keepdim=True)
    if not bool((x.abs().square().sum(-1) > 0).all()):
        return skipped("empty_receiver")
    from ._pilot_tone_filter import detect_pilot_tone

    tones = detect_pilot_tone(x.T, noise=True)
    if tones:
        n = x.shape[-1]
        t = (torch.arange(n, dtype=torch.float64) - (n - 1) / 2) / n
        basis = torch.linalg.qr(
            torch.stack(
                [
                    torch.exp(-2j * math.pi * f * t) * t.pow(order)
                    for f in tones
                    for order in range(5)
                ],
                1,
            )
        ).Q
        x = x - (x @ basis.conj()) @ basis.T
    full = _delay_graph(x)
    if full is None:
        return skipped("insufficient_broadband_connectivity")
    shifts, cycle_error, pairs = full
    if shifts.abs().max() < 0.25:
        return skipped(
            "already_aligned", shifts, pair_count=pairs, cycle_error=cycle_error
        )
    if cycle_error > 0.15 or shifts.abs().max() >= 8:
        return skipped(
            "inconsistent_pairs", shifts, pair_count=pairs, cycle_error=cycle_error
        )
    half = x.shape[-1] // 2
    first, second = _delay_graph(x[:, :half]), _delay_graph(x[:, half:])
    if first is None or second is None:
        return skipped(
            "insufficient_split_connectivity",
            shifts,
            pair_count=pairs,
            cycle_error=cycle_error,
        )
    split_error = max(
        float((first[0] - second[0]).abs().max()),
        float((first[0] - shifts).abs().max()),
        float((second[0] - shifts).abs().max()),
    )
    if split_error > 0.1 or max(first[1], second[1]) > 0.15:
        return skipped(
            "split_disagreement",
            shifts,
            pair_count=pairs,
            cycle_error=cycle_error,
            split_error=split_error,
        )
    return ReceiverAlignment(
        shifts, shifts, True, "accepted", pairs, cycle_error, split_error
    )


@torch.no_grad()
def align_readouts(readouts, channels, shifts, *, work_bytes=32 * 1024**2):
    """Advance raw (ADC,readout) buffers in place, with bounded FFT scratch.

    channels gives the actual receiver of each vector, before sorting or echo
    reversal. Each receiver delay is shared by every spoke, kz, echo and bin.
    Zero shifts return the original buffer without an FFT or copy.
    """
    if readouts.ndim != 2 or not readouts.is_complex():
        raise ValueError("readouts must be complex (ADC,readout)")
    channels = torch.as_tensor(channels, dtype=torch.long, device=readouts.device)
    shifts = torch.as_tensor(shifts, dtype=readouts.real.dtype, device=readouts.device)
    if (
        channels.shape != (readouts.shape[1],)
        or shifts.ndim != 1
        or not torch.isfinite(shifts).all()
    ):
        raise ValueError("receiver delays/channels do not match readouts")
    if channels.numel() and (channels.min() < 0 or channels.max() >= len(shifts)):
        raise ValueError("invalid receiver channel index")
    if not bool(shifts.any()):
        return readouts
    frequency = torch.fft.fftfreq(
        readouts.shape[0], dtype=readouts.real.dtype, device=readouts.device
    )
    phase = torch.exp(-2j * math.pi * shifts[:, None] * frequency)
    rows = readouts.T
    block_size = max(1, work_bytes // (readouts.shape[0] * readouts.element_size() * 4))
    for start in range(0, len(rows), block_size):
        block = rows[start : start + block_size]
        projection = torch.fft.ifft(block, dim=-1)
        projection *= phase.index_select(0, channels[start : start + block_size])
        block.copy_(torch.fft.fft(projection, dim=-1))
    return readouts
