"""Adapted from scripts/train_fastrelax.py in pc_bssfp_2d_phantom.

Simulated bSSFP profiles are used for model training only. No measured
images or phantom reference values enter training.
"""
from copy import deepcopy

import torch

from .methods.svnn import REVISION, SVNN, synthetic


@torch.enable_grad()
def train(scan):
    """Train a checkpoint for the exact drift-adjusted RF schedule."""
    samples, epochs, threads = 400_000, 150, 4
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.random.fork_rng(devices=[]):
            return _train(scan, samples, epochs, threads)
    finally:
        torch.set_num_threads(previous_threads)


def _train(scan, samples, epochs, threads):
    acquisition = scan.protocol()
    phases = acquisition.phases(torch.ones(1, dtype=torch.float32))
    seed = 20261213 + len(phases)
    torch.manual_seed(seed)
    features, targets, _ = synthetic(samples, phases, acquisition.flip, seed)
    train_end, validation_end = int(0.6 * samples), int(0.8 * samples)
    mean = features[:train_end].mean(0)
    std = features[:train_end].std(0).clamp_min(1e-6)
    features = (features - mean) / std
    model = SVNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-5)
    weights = torch.tensor([1.0, 1.0, 0.1])
    best_loss, stale, best_epoch = float("inf"), 0, 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(train_end).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(features[indices]) - targets[indices]).square() * weights).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predictions = torch.cat([model(batch) for batch in features[train_end:validation_end].split(8192)])
            loss = ((predictions - targets[train_end:validation_end]).square() * weights).mean().item()
        scheduler.step(loss)
        if loss < best_loss * (1 - 1e-4):
            best_loss, stale, best_epoch = loss, 0, epoch
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch % 10 == 0:
            print(f"SVNN N={len(phases)}, epoch {epoch}: validation loss={loss:.6g}", flush=True)
        if stale >= 18 and epoch >= 40:
            break
    if best_state is None:
        raise RuntimeError("SVNN training produced no finite validation checkpoint")
    checkpoint = dict(revision=REVISION, state_dict=best_state, mean=mean, std=std,
                      phases=phases, flip_radians=float(acquisition.flip), seed=seed)
    record = dict(revision=REVISION, training_data="simulated bSSFP training profiles only",
                  seed=seed, profiles_generated=samples, train_profiles=train_end,
                  validation_profiles=validation_end - train_end, cpu_threads=threads,
                  max_epochs=epochs, epochs_completed=epoch, best_epoch=best_epoch,
                  best_validation_loss=best_loss)
    return checkpoint, record
