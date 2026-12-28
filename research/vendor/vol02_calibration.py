"""Joint Vol02 calibration using vendored VANE RING and receiver alignment."""
import numpy as np
import torch

from . import vol02_stack_of_stars as sos
from .vol02_vane._receiver_alignment import estimate_receiver_alignment
from .vol02_vane.ring import calibrate_ring


def load_noise(path, header):
    binary = np.memmap(path, mode="r", dtype="<c8")
    if set(header["noise"]) != set(header["channels"]):
        raise ValueError("NOI records must cover the same receivers as STD")
    records = [header["noise"][channel] for channel in header["channels"]]
    if len({count for _, count in records}) != 1:
        raise ValueError("Different receiver noise record lengths")
    return np.stack([binary[offset:offset + count] for offset, count in records], axis=1)


def receive_basis(paths, headers):
    noise = [load_noise(path, header) for path, header in zip(paths, headers)]
    estimate = [estimate_receiver_alignment(torch.from_numpy(samples)) for samples in noise]
    points = min(16384, *(len(samples) for samples in noise))
    pooled = np.concatenate([samples[:points] for samples in noise], axis=0)
    joint = estimate_receiver_alignment(torch.from_numpy(pooled))
    agreeing = sum(fit.accepted and bool((fit.shifts - joint.shifts).abs().max() <= 0.15) for fit in estimate)
    contrary = any(fit.accepted and bool((fit.shifts - joint.shifts).abs().max() > 0.15) for fit in estimate)
    applied = joint.shifts.numpy() if joint.accepted and agreeing >= 2 and not contrary else np.zeros(noise[0].shape[1])
    covariance = []
    for samples in noise:
        aligned = np.stack([sos.fractional_advance(column, shift) for column, shift in zip(samples.T, applied)], axis=1)
        aligned = aligned.astype(np.complex128)
        aligned -= aligned.mean(axis=0)
        covariance.append((aligned.T @ aligned.conj()) / len(aligned))
    pooled_covariance = np.mean(covariance, axis=0)
    scale = pooled_covariance.trace().real / len(applied)
    if not np.isfinite(pooled_covariance).all() or scale <= 0:
        raise ValueError("Cannot determine common receiver noise covariance")
    factor = np.linalg.cholesky(pooled_covariance + np.eye(len(applied)) * scale * 1e-6)
    whitener = np.linalg.solve(factor, np.eye(len(applied))).astype(np.complex64)
    def summary(fit):
        return dict(accepted=bool(fit.accepted), reason=fit.reason,
                    proposed_samples=fit.proposed_shifts.tolist())
    return applied, whitener, dict(
        pooled_alignment=summary(joint), per_scan_alignment=[summary(fit) for fit in estimate],
        applied_receiver_advances_adc_samples=applied.tolist(), agreeing_scans=agreeing,
        contrary_validated_scan=contrary, shared_complex_whitening=True,
        per_scan_whitened_covariance_rms_from_identity=[
            float(np.sqrt(np.mean(np.abs(whitener @ value @ whitener.conj().T - np.eye(len(applied)))**2)))
            for value in covariance
        ],
        note="NOI calibrates receiver timing/covariance, not an inter-file global phase. Imaging pilot-tone removal not applied.",
    )


def estimate_gradient(paths, headers, receiver_advances, whitener, slice_indices):
    """Treat scans as separate VANE calibration groups; never intersect across them."""
    torch.set_num_threads(2)
    angles, freq = sos.radial_geometry(headers[0])
    basis = np.stack((np.cos(angles), np.sin(angles)))
    nominal = (basis[:, None, :] * freq[None, :, None]).astype(np.float32)
    receiver_count = len(receiver_advances)
    data = np.empty((len(slice_indices), len(paths), receiver_count, len(freq), len(angles)), dtype=np.complex64)
    for scan, (path, header) in enumerate(zip(paths, headers)):
        for coil, advance in enumerate(receiver_advances):
            hybrid = sos.hybrid_coil(path, header, coil, len(freq), slice_indices, advance)
            data[:, scan, coil] = hybrid.transpose(1, 2, 0)
        for slice_number in range(len(slice_indices)):
            view = data[slice_number, scan].reshape(receiver_count, -1)
            view[:] = whitener @ view
    tensor = torch.from_numpy(data)
    traj = torch.from_numpy(np.repeat(nominal[None], len(paths), axis=0))
    joint = calibrate_ring(tensor, traj, per_slice=False, scalar_fallback=True)
    per_scan = [calibrate_ring(tensor[:, scan:scan+1].contiguous(), traj[scan:scan+1],
                               per_slice=False, scalar_fallback=False)
                for scan in range(len(paths))]
    accepted = bool(joint.accepted.item())
    delay = joint.parameters.reshape(3).tolist()
    scalar = 0. if joint.scalar is None else float(joint.scalar.shift.item())
    return delay, scalar, dict(
        method="RING" if accepted else ("validated_scalar_fallback" if scalar else "uncorrected_no_validated_nonzero_delay"),
        applied_gradient_matrix_xx_yy_xy_adc_samples=delay,
        applied_common_scalar_advance_adc_samples=scalar,
        calibration_slice_indices_zero_based=list(map(int, slice_indices)),
        pooled=joint.diagnostics(), per_scan=[fit.diagnostics() for fit in per_scan],
        note="One accepted trajectory / scalar correction is applied to all four complex acquisitions. Rejected fits are not applied.",
    )
