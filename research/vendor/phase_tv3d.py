import numpy as np
from scipy.optimize import minimize


def phase_tv3d(x1, x2, mask, spacing, lam, eps=0.01, maxiter=150, precision=None):
    """Return wrapped phase of x2 relative to x1 (radians) and SciPy result.

    Inputs: registered complex 3D volumes combined with shared coil maps;
    independent noise with equal variance between acquisitions and uniform
    combined noise across space, moderate/high SNR within the boolean mask.
    spacing: positive voxel sizes in mm, in NumPy axis order.
    lam: nonnegative TV strength for median-normalized weights.
    eps: smooth TV near zero (inverse mm for unit phasors).
    If supplied, precision overrides the estimated weights; provide an
    inverse phase variance map in image space. Zero excludes a voxel.
    Nonconvex fit. Check res.success and verify edge contrast and width.
    No unwrapping or background correction. Outside support returns NaN.
    Requires numpy, scipy; dense arrays, so crop large volumes first.
    """
    x1, x2 = np.asarray(x1), np.asarray(x2)
    mask = np.asarray(mask, dtype=bool)
    spacing = np.asarray(spacing, dtype=float)
    if x1.ndim != 3 or x1.shape != x2.shape or x1.shape != mask.shape:
        raise ValueError("Expected two matching 3D volumes and a matching mask")
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Pass three positive finite voxel sizes")
    if not (np.isfinite(lam) and lam >= 0 and np.isfinite(eps) and eps > 0):
        raise ValueError("Require lam >= 0 and eps > 0, both finite")
    mask = mask & np.isfinite(x1) & np.isfinite(x2)
    x1, x2 = np.where(mask, x1, 0j), np.where(mask, x2, 0j)
    p0 = np.angle(x2 * np.conj(x1)).astype(float)
    a, b = np.abs(x1).astype(float)**2, np.abs(x2).astype(float)**2
    valid = mask & (a > 0) & (b > 0)
    w = np.zeros_like(p0)
    w[valid] = a[valid]*b[valid]/(a[valid]+b[valid])
    if precision is not None:
        w = np.asarray(precision, dtype=float).copy()
        if w.shape != p0.shape:
            raise ValueError("Precision must match the volume shape")
    valid &= np.isfinite(w) & (w > 0)
    if not valid.any():
        raise ValueError("No valid signal within mask")
    w[~valid] = 0
    w /= np.median(w[valid])

    # Forward differences: no coupling across mask or array boundaries.
    edges = []
    for k, h in enumerate(spacing):
        lo, hi = [slice(None)]*3, [slice(None)]*3
        lo[k], hi[k] = slice(None, -1), slice(1, None)
        i, j = tuple(lo), tuple(hi)
        edges.append((i, j, (valid[i] & valid[j]) / h**2))

    def fg(v):
        p = v.reshape(p0.shape)
        d = p - p0
        f = np.sum(w * (1 - np.cos(d)))
        g = w * np.sin(d)
        # Squared chord length for phase step d is 4 sin^2(d/2).
        t = np.full_like(p, eps**2)
        for i, j, c in edges:
            t[i] += 4*c*np.sin((p[j]-p[i])/2)**2
        t = np.sqrt(t)
        f += lam * np.sum(t - eps)
        for i, j, c in edges:
            z = lam*c*np.sin(p[j]-p[i])/t[i]
            g[i] -= z
            g[j] += z
        return f, g.ravel()

    res = minimize(fg, p0.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 5})
    out = np.angle(np.exp(1j*res.x.reshape(p0.shape)))
    out[~valid] = np.nan
    return out, res
