"""Small, explicit acquisition metadata for padded respiratory spoke batches."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SpokeLayout:
    counts: tuple[int, ...]
    valid: torch.Tensor  # (phase, padded_spoke)
    scale: torch.Tensor  # mean acquired count / acquired count
    phase: torch.Tensor  # packed valid ray -> phase
    spoke: torch.Tensor  # packed valid ray -> padded spoke

    @property
    def size(self):
        return sum(self.counts)


def spoke_layout(counts, frames, padded, reference):
    """Validate once at setup; None retains the original uniform fast path."""
    if counts is None:
        return None
    counts = torch.as_tensor(counts)
    if (counts.ndim != 1 or len(counts) != frames or counts.dtype == torch.bool
            or counts.is_floating_point() or counts.is_complex()):
        raise ValueError("spoke_counts must contain one integer count per phase")
    values = tuple(counts.detach().cpu().tolist())
    if any(n < 0 or n > padded for n in values) or not any(values):
        raise ValueError("spoke_counts must be within the padded spoke dimension and include data")
    if all(n == padded for n in values):
        return None
    device = reference.device
    counts = counts.to(device=device, dtype=torch.long)
    valid = torch.arange(padded, device=device)[None] < counts[:, None]
    phase = torch.repeat_interleave(torch.arange(frames, device=device), counts, output_size=sum(values))
    starts = counts.cumsum(0) - counts
    spoke = torch.arange(sum(values), device=device) - starts[phase]
    dtype = reference.real.dtype
    mean = sum(values) / sum(n > 0 for n in values)
    scale = torch.where(counts > 0, mean / counts.clamp_min(1).to(dtype), 0)
    return SpokeLayout(values, valid, scale, phase, spoke)
