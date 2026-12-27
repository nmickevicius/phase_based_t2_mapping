"""Acquisition-adapted FastRelax-DL SVNN_complex, Birk et al. (2025).

Published six-feature, two-hidden-layer MLP; retrained synthetic labels only.
Our extension uses log(TR-normalized relaxation) targets, a broad noise prior,
and actual RF-angle projections for the nonuniform retrospective subsets.
"""

from pathlib import Path

import torch
from torch import nn

from .._numerics import Failure, failures, finish

REVISION = "svnn_complex_logtr_actualrf_v1"
MODEL_ROOT = Path(__file__).resolve().parents[1] / "checkpoints"
LOW = (1.6, 0.4)
HIGH = (1200.0, 600.0)
B1_RANGE = (0.3, 2.2)


class SVNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # Feature/checkpoint precision is fixed even if a caller changes
            # PyTorch's global default dtype for their physics calculations.
            nn.Linear(6, 256, dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(256, 256, dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(256, 3, dtype=torch.float32),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers(x)


def features(y, b1, phases):
    # Repository observations use the conjugate of the publication's convention.
    z = y.conj()
    z = z * torch.exp(-1j * torch.angle(z.sum(-1)))[..., None]
    orders = torch.tensor([-1, 0, 1], dtype=phases.dtype, device=phases.device)
    projection = torch.exp(1j * phases[:, None] * orders)
    modes = (z @ projection) / y.shape[-1]
    modes = modes / modes.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    return torch.cat(
        (modes.real, -modes[..., :1].imag, modes[..., 2:].imag, b1[..., None]), -1
    ).float()


def encode(t1_tr, t2_tr, theta):
    return torch.stack(
        (
            (torch.log(t1_tr) - torch.log(t1_tr.new_tensor(LOW[0])))
            / torch.log(t1_tr.new_tensor(HIGH[0] / LOW[0])),
            (torch.log(t2_tr) - torch.log(t2_tr.new_tensor(LOW[1])))
            / torch.log(t2_tr.new_tensor(HIGH[1] / LOW[1])),
            (theta / torch.pi + 1) / 2,
        ),
        -1,
    )


def decode(output):
    low = output.new_tensor(LOW)
    high = output.new_tensor(HIGH)
    times = low * torch.exp(output[..., :2] * torch.log(high / low))
    return times, (2 * output[..., 2] - 1) * torch.pi


def synthetic(count, phases, flip, seed):
    """Independent synthetic voxels. No measured images or NLLS labels enter."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(count, 7, generator=g)
    t1 = LOW[0] * (HIGH[0] / LOW[0]) ** u[:, 0]
    upper = torch.minimum(t1, torch.tensor(HIGH[1]))
    t2 = LOW[1] * (upper / LOW[1]) ** u[:, 1]
    theta = (2 * u[:, 2] - 1) * torch.pi
    b1 = B1_RANGE[0] + (B1_RANGE[1] - B1_RANGE[0]) * u[:, 3]
    e1, e2 = torch.exp(-1 / t1), torch.exp(-1 / t2)
    ca = torch.cos(flip * b1)
    denominator = 1 - e1 * ca - (e1 - ca) * e2.square()
    q = e2 * (1 - e1) * (1 + ca) / denominator
    x = theta[:, None] - phases
    clean = (1 - e2[:, None] * torch.exp(1j * x)) / (1 - q[:, None] * torch.cos(x))
    # SNR defined by per-voxel profile RMS / complex quadrature SD.
    snr = 30 * (1000 / 30) ** u[:, 4]
    sigma = clean.abs().square().mean(-1).sqrt() / snr
    sigma = torch.where(u[:, 5] < 0.25, 0, sigma)
    noise = torch.randn(count, len(phases), 2, generator=g)
    noisy = clean + torch.complex(noise[..., 0], noise[..., 1]) * sigma[:, None]
    noisy = noisy * torch.exp(2j * torch.pi * u[:, 6])[:, None]
    return (
        features(noisy, b1, phases),
        encode(t1, t2, theta),
        torch.stack((t1, t2, theta, b1, snr), -1),
    )


def svnn(y, b1, acq, checkpoint):
    """Inference at one voxel at a time, with measured relative B1 as input."""
    if checkpoint["revision"] != REVISION:
        raise ValueError("Incompatible SVNN checkpoint")
    torch.testing.assert_close(
        acq.phases(y).cpu(), checkpoint["phases"].to(y.real.dtype), atol=1e-6, rtol=1e-6
    )
    if abs(acq.flip - checkpoint["flip_radians"]) > 1e-7:
        raise ValueError("SVNN nominal flip angle differs from training")
    good = torch.isfinite(y).all(-1) & torch.isfinite(b1)
    flag = failures(
        b1,
        (~good | (y.abs().square().sum(-1) == 0), Failure.NONFINITE),
        ((b1 < B1_RANGE[0]) | (b1 > B1_RANGE[1]), Failure.SEARCH_BOUNDARY),
    )
    model = SVNN().eval()
    model.load_state_dict(checkpoint["state_dict"])
    with torch.no_grad():
        x = features(torch.nan_to_num(y), torch.nan_to_num(b1), acq.phases(y))
        output = model((x - checkpoint["mean"]) / checkpoint["std"])
        times, theta = decode(output)
    # Report approaching training bounds, rather than silently accepting saturation.
    boundary = ((output[..., :2] < 1e-3) | (output[..., :2] > 1 - 1e-3)).any(-1)
    flag |= boundary.to(torch.int32) * int(Failure.SEARCH_BOUNDARY)
    return finish(
        times[..., 1].double() * acq.tr,
        flag,
        t1=times[..., 0].double() * acq.tr,
        theta=theta,
        b1=b1,
        output=output,
    )
