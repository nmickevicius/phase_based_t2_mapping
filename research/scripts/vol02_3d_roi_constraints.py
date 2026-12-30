"""Input checks for the fixed-view, tissue-restricted Vol02 3D comparison."""
import json

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


AXES = {'axial': 0, 'sagittal': 2, 'coronal': 1}
TISSUE_CODES = {'cortical_gray': 1, 'white': 2, 'csf': 3}


def read_tissues(path, volume_shape, geometry):
    """Load labels already registered to the reconstructed patient grid."""
    with np.load(path, allow_pickle=False) as archive:
        recorded = json.loads(archive["geometry_json"].item())
        labels = archive["labels"]
    if labels.shape != tuple(volume_shape):
        raise ValueError(f"{path.name}: tissue label dimensions do not match the Cartesian grid")
    for key in ("axis_order", "native_grid"):
        if recorded[key] != geometry[key]:
            raise ValueError(f"{path.name}: {key} does not match the Cartesian grid")
    for key in ("spacing_mm", "mdh_quaternion", "acquisition_to_siemens_sct"):
        given = np.asarray(recorded[key], dtype=float)
        expected = np.asarray(geometry[key], dtype=float)
        if given.shape != expected.shape or not np.allclose(given, expected, rtol=0, atol=1e-6):
            raise ValueError(f"{path.name}: {key} does not match the Cartesian grid")
    return labels


def shifted_planes(baseline_qc, volume_shape, geometry):
    """Move the recorded planes on the same positive superior/posterior/left grid."""
    record = json.loads(baseline_qc.read_text(encoding="utf-8"))
    if tuple(record["volume_shape"]) != tuple(volume_shape):
        raise ValueError("Baseline QC volume dimensions do not match the raw Cartesian grid")
    check_geometry(record["geometry"], geometry, baseline_qc.name)
    planes = {plane["name"]: plane for plane in record["planes"]}
    if len(record["planes"]) != len(AXES) or planes.keys() != AXES.keys():
        raise ValueError("Expected one recorded plane per direction")
    baseline = {}
    for name, axis in AXES.items():
        index = planes[name]["index"]
        if planes[name]["axis"] != axis or type(index) is not int or not 0 <= index < volume_shape[axis]:
            raise ValueError(f"Invalid baseline {name} position")
        baseline[name] = index
    midline = (volume_shape[AXES["sagittal"]] - 1) / 2
    if baseline["sagittal"] == midline:
        raise ValueError("Baseline sagittal slice is at the grid center; specify patient left or right")
    shifts = dict(axial=-15, sagittal=4 if baseline["sagittal"] > midline else -4, coronal=0)
    fixed = {name: baseline[name] + shifts[name] for name in AXES}
    for name, axis in AXES.items():
        if not 0 <= fixed[name] < volume_shape[axis]:
            raise ValueError(f"Requested {name} shift leaves the acquired grid; no clipping applied")
    return [dict(name=name, axis=axis, index=fixed[name]) for name, axis in AXES.items()], baseline, shifts


def tissue_centers(labels, spacing_mm, radius_mm, clearance_mm):
    """Require every sampled voxel box to clear non-tissue voxel boxes."""
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected registered 3D integer tissue labels')
    if not np.all(np.isin(labels, (0, *TISSUE_CODES.values()))):
        raise ValueError('Unexpected tissue codes; use 0=excluded, 1=cortical gray, 2=white, 3=CSF')
    if not np.any(labels == TISSUE_CODES['csf']):
        raise ValueError('A CSF label is required for the tissue exclusion check')
    spacing_mm = np.asarray(spacing_mm, dtype=float)
    if (spacing_mm.shape != (3,) or not np.isfinite(spacing_mm).all()
            or np.any(spacing_mm <= 0) or not np.isfinite([radius_mm, clearance_mm]).all()
            or radius_mm <= 0 or clearance_mm < 0):
        raise ValueError('Expected valid voxel spacing, ROI radius and boundary clearance')
    boundary_reach = 1 + np.ceil(clearance_mm / spacing_mm).astype(int)
    offsets = np.indices(tuple(2 * boundary_reach + 1)) - boundary_reach[:, None, None, None]
    separations = np.maximum(np.abs(offsets) - 1, 0) * spacing_mm[:, None, None, None]
    boundary = np.linalg.norm(separations, axis=0) <= clearance_mm
    sphere_reach = np.ceil(radius_mm / spacing_mm).astype(int)
    offsets = np.indices(tuple(2 * sphere_reach + 1)) - sphere_reach[:, None, None, None]
    sphere = np.linalg.norm(offsets * spacing_mm[:, None, None, None], axis=0) <= radius_mm
    allowed = {}
    for name in ('cortical_gray', 'white'):
        tissue = labels == TISSUE_CODES[name]
        interior = binary_erosion(tissue, structure=boundary, border_value=0)
        allowed[name] = binary_erosion(interior, structure=sphere, border_value=0)
    return allowed


def _intensity_classes(values):
    """Fit an ordered log-brightness mixture; abstain if poorly separated."""
    from scipy.special import logsumexp

    sample = np.sort(values)[::max(1, len(values) // 80000)]
    lo, hi = np.quantile(sample, (.02, .98))
    sample = sample[(sample >= lo) & (sample <= hi)]
    if len(sample) < 1000 or hi - lo < .08:
        return None, {"accepted": False, "reason": "insufficient contrast or support"}
    means = np.quantile(sample, (.2, .5, .8))
    sigma = np.full(3, (hi - lo) / 5)
    weights = np.full(3, 1 / 3)

    def log_prob(data):
        return (np.log(weights / sigma) - .5 * ((data[:, None] - means) / sigma) ** 2)

    for _ in range(80):
        scores = log_prob(sample)
        resp = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        mass = resp.sum(axis=0)
        previous = means.copy()
        means = (resp.T @ sample) / mass
        sigma = np.sqrt(np.maximum(.02 ** 2, (resp * (sample[:, None] - means) ** 2).sum(axis=0) / mass))
        weights = mass / len(sample)
        if np.max(np.abs(means - previous)) < 1e-5:
            break
    order = np.argsort(means)
    means, sigma, weights = means[order], sigma[order], weights[order]
    gaps = np.diff(means) / np.sqrt(.5 * (sigma[1:] ** 2 + sigma[:-1] ** 2))
    accepted = bool(np.all(weights >= .04) and np.all(gaps >= 1.3))
    qc = dict(accepted=accepted, means=means.tolist(), sigma=sigma.tolist(), weights=weights.tolist(),
              standardized_gaps=gaps.tolist())
    if not accepted:
        return None, qc
    scores = log_prob(values)
    posterior = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
    labels = (posterior.argmax(axis=1) + 1).astype(np.uint8)
    labels[(posterior.max(axis=1) < .95) | (values < lo) | (values > hi)] = 0
    return labels, qc


def provisional_brain_labels(combined, foreground, spacing, phase_cycles):
    """Agreement of bSSFP contrast proxies, not anatomical segmentation."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    labels = np.zeros(foreground.shape, dtype=np.uint8)
    mask = np.ascontiguousarray(foreground)
    coords = np.argwhere(mask)
    if len(coords) < 1000:
        return labels, {}, {"status": "insufficient foreground"}
    ascending = np.argsort(np.mod(phase_cycles, 2 * np.pi), kind="stable")
    votes = []
    qc = []
    depth = distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1][mask]
    z_floor = np.quantile(coords[:, 0], .40)
    lateral = np.abs(coords[:, 2] - np.median(coords[:, 2])) * spacing[2]
    supratentorial_proxy = (coords[:, 0] >= z_floor) & (lateral >= 15.)
    support = supratentorial_proxy & (depth >= 2.)
    white_votes = np.zeros(len(coords), dtype=np.uint8)
    gray_votes = np.zeros(len(coords), dtype=np.uint8)
    extreme = np.zeros(len(coords), dtype=bool)
    rank_fits = 0
    for split, subset in enumerate((ascending[::2], ascending[1::2]), start=1):
        power = np.zeros(mask.shape, dtype=np.float32)
        for cycle in subset:
            power += np.abs(combined[cycle]) ** 2
        log_rms = np.zeros_like(power)
        log_rms[mask] = .5 * np.log(np.maximum(power[mask] / len(subset), np.finfo(np.float32).tiny))
        for width_mm in (22., 35.):
            sigma = width_mm / spacing
            norm = gaussian_filter(mask.astype(np.float32), sigma)
            bias = gaussian_filter(log_rms, sigma) / np.maximum(norm, 1e-6)
            values = (log_rms - bias)[mask]
            vote, detail = _intensity_classes(values)
            if np.count_nonzero(support) >= 1000 and np.isfinite(values).all():
                cuts = np.quantile(values[support], (.08, .45, .52, .81, .90))
                detail["contrast_rank_cutoffs"] = cuts.tolist()
                if np.all(np.diff(cuts) > 0):
                    rank_fits += 1
                    white_votes += (values >= cuts[0]) & (values <= cuts[1])
                    gray_votes += (values >= cuts[2]) & (values <= cuts[3])
                    extreme |= (values < cuts[0]) | (values >= cuts[4])
            qc.append(dict(split=split, smoothing_mm=width_mm, **detail))
            if vote is not None:
                qc[-1]["high_membership_voxels"] = np.bincount(vote, minlength=4).tolist()
                votes.append(vote)
    details = {"fits": qc, "compact_contrast_fits": rank_fits}
    compact = {}
    if rank_fits == 4:
        white_seed = (white_votes == 4) & support & (depth >= 7.)
        white_seed_mask = np.zeros_like(mask)
        white_seed_mask[mask] = white_seed
        gray_seed = np.zeros_like(white_seed)
        if np.any(white_seed):
            distance_to_white = distance_transform_edt(~white_seed_mask, sampling=spacing)[mask]
            gray_seed = (gray_votes == 4) & support & (depth <= 12.) & (distance_to_white <= 9.)
        for name, seed, opposite in (("white", white_seed, gray_votes >= 3),
                                      ("cortical_gray", gray_seed, white_votes >= 3)):
            hazards = ~mask
            hazards[mask] = extreme | opposite
            clean = ~binary_dilation(hazards, structure=np.ones((3, 3, 3), dtype=bool), border_value=1)
            candidate = np.zeros_like(mask)
            candidate[mask] = seed
            compact[name] = candidate & clean
    if len(votes) != 4:
        return labels, compact, dict(status="strict tier abstained: contrast classes not separable", **details)
    unanimous = votes[0].copy()
    for vote in votes[1:]:
        unanimous[vote != unanimous] = 0
    white = (unanimous == 1) & supratentorial_proxy & (depth >= 7.)
    if np.any(white):
        white_mask = np.zeros_like(mask)
        white_mask[mask] = white
        white_distance = distance_transform_edt(~white_mask, sampling=spacing)[mask]
        gray = (unanimous == 2) & supratentorial_proxy & (depth <= 12.) & (white_distance <= 12.)
    else:
        gray = np.zeros_like(white)
    flat = np.zeros(len(coords), dtype=np.uint8)
    flat[white] = TISSUE_CODES["white"]
    flat[gray] = TISSUE_CODES["cortical_gray"]
    flat[unanimous == 3] = TISSUE_CODES["csf"]
    labels[mask] = flat
    status = "provisional contrast and geometry proxies" if np.any(unanimous == 3) else "abstained: no fluid-like class consensus"
    if not np.any(unanimous == 3):
        labels.fill(0)
    return labels, compact, dict(status=status, **details,
                        unanimous_brightness_classes=np.bincount(unanimous, minlength=4).tolist(),
                        class_voxels={name: int(np.count_nonzero(labels == code)) for name, code in TISSUE_CODES.items()})
