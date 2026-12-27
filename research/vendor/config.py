"""Internal acquisition parameters, in seconds and radians.

The public Scan class in maps.py uses degrees for readability. This small
protocol object is shared by every signal equation and optimizer.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Acquisition:
    tr: float = 0.007
    te: float = 0.0035
    flip: float = math.radians(20)
    cycles: int = 4

    def phases(self, like):
        return torch.arange(self.cycles, dtype=like.real.dtype, device=like.device) * (
            2 * math.pi / self.cycles
        )

    def __post_init__(self):
        if self.tr <= 0 or not 0 <= self.te <= self.tr or self.cycles != 4:
            raise ValueError(
                "This primary comparison requires TR > 0, 0 <= TE <= TR, and exactly four cycles"
            )


@dataclass(frozen=True)
class PhaseAcquisition(Acquisition):
    """Multi-cycle acquisition with optional actual retrospective RF phases.

    Kept separate from the fixed four-cycle simulation acquisition.
    """

    phase_radians: tuple[float, ...] | None = None

    def phases(self, like):
        if self.phase_radians is None:
            return super().phases(like)
        return torch.tensor(
            self.phase_radians, dtype=like.real.dtype, device=like.device
        )

    def __post_init__(self):
        if self.tr <= 0 or not 0 <= self.te <= self.tr or self.cycles < 4:
            raise ValueError("Need TR > 0, 0 <= TE <= TR and at least four cycles")
        if self.phase_radians is not None:
            if (
                len(self.phase_radians) != self.cycles
                or len(set(self.phase_radians)) != self.cycles
            ):
                raise ValueError(
                    "One distinct RF phase per measured sample is required"
                )
