"""Hough geometry and 29-pixel centered analysis masks from measured RSS."""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks

from .phantom_reference import SPHERE_IDS

TBPS = (8, 4, 2)


def vial_masks(rms):
    """Locate circular interfaces near the fourteen visible vial positions.

    The spatial template excludes the printed label and three small fixture
    holes. It uses image geometry only, with no T2-dependent ROI selection.
    Hough estimates provide the actual center/radius within each search area.
    """
    seeds = np.array(
        [
            (48, 34),
            (80, 34),
            (35, 48),
            (57, 51),
            (71, 51),
            (93, 49),
            (50, 63),
            (78, 64),
            (37, 79),
            (56, 75),
            (71, 75),
            (93, 79),
            (48, 91),
            (80, 91),
        ]
    )
    image = rms / np.percentile(rms, 99)
    edges = canny(image, sigma=1, low_threshold=0.04, high_threshold=0.12)
    radii = np.arange(5, 8)
    score, x, y, r = hough_circle_peaks(
        hough_circle(edges, radii),
        radii,
        total_num_peaks=100,
        min_xdistance=2,
        min_ydistance=2,
    )
    candidates = np.column_stack((x, y))
    yy, xx = np.indices(rms.shape)
    labels = np.zeros(rms.shape, dtype=np.int16)
    eroded = np.zeros_like(labels)
    circles = []
    for vial, seed in enumerate(seeds, 1):
        distances = np.linalg.norm(candidates - seed, axis=1)
        eligible = np.flatnonzero(distances <= 3)
        if not len(eligible):
            raise ValueError(f"No circular interface detected near vial {vial}")
        best = eligible[np.argmax(score[eligible] - 0.08 * distances[eligible])]
        cx, cy, radius = int(x[best]), int(y[best]), int(r[best])
        roi = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        if np.any(labels[roi]):
            raise ValueError("Overlapping vial masks; inspect circle detection")
        labels[roi] = vial
        eroded[binary_erosion(roi, iterations=2)] = vial
        circles.append(
            {
                "vial": vial,
                "x": cx,
                "y": cy,
                "radius": radius,
                "hough_score": float(score[best]),
            }
        )
    return labels, eroded, circles


GRID_ROW, GRID_COLUMN = np.mgrid[-3:4, -3:4]
TEMPLATE = GRID_ROW**2 + GRID_COLUMN**2 <= 9
OFFSETS = np.column_stack((GRID_ROW[TEMPLATE], GRID_COLUMN[TEMPLATE]))


def refine_center(images, circle):
    """Joint robust circle fit to radial dark-wall minima in all three TBPs.

    Only RSS geometry enters. A subpixel center is fitted jointly, with a
    separate wall radius per TBP; the disk is then placed at the nearest
    integer pixel to keep its exact 29-pixel shape without interpolation.
    """
    angles = np.arange(360) * np.pi / 180
    radii = np.arange(circle["radius"] - 1.75, circle["radius"] + 0.51, 0.025)
    smooth = [gaussian_filter(im.astype(float), 0.6) for im in images]
    initial = np.array([circle["x"], circle["y"]], dtype=float)
    center = initial.copy()
    for _ in range(3):
        points = []
        groups = []
        for tbp, image in enumerate(smooth):
            profiles = map_coordinates(
                image,
                [
                    center[1] + np.sin(angles)[:, None] * radii,
                    center[0] + np.cos(angles)[:, None] * radii,
                ],
                order=1,
            )
            indices = np.argmin(profiles, axis=1)
            # Drop rays whose minimum is at a search limit, since their wall
            # trough is unresolved or affected by a neighboring structure.
            good = (indices > 0) & (indices < len(radii) - 1)
            r = radii[indices[good]]
            points.append(
                np.column_stack(
                    (
                        center[0] + r * np.cos(angles[good]),
                        center[1] + r * np.sin(angles[good]),
                    )
                )
            )
            groups.append(np.full(good.sum(), tbp, dtype=int))
        points = np.concatenate(points)
        groups = np.concatenate(groups)
        if len(points) < 360:
            raise ValueError("Insufficient resolved wall geometry")

        def residual(p, points=points, groups=groups):
            return np.linalg.norm(points - p[:2], axis=1) - p[2:][groups]

        fit = least_squares(
            residual,
            np.r_[center, np.full(3, circle["radius"] - 0.6)],
            bounds=(
                np.r_[initial - 1.75, np.full(3, radii.min())],
                np.r_[initial + 1.75, np.full(3, radii.max())],
            ),
            loss="soft_l1",
            f_scale=0.25,
        )
        center = fit.x[:2]
    return center, fit.x[2:], float(np.sqrt(np.mean(residual(fit.x) ** 2)))


def centered_masks(rss_rms, circles):
    """Build identical disks and whole-vial masks from RSS geometry only."""
    labels = np.zeros(rss_rms.shape[-2:], dtype=np.int16)
    display_labels = np.zeros_like(labels)
    yy, xx = np.indices(labels.shape)
    centers = []
    for circle, sphere in zip(circles, SPHERE_IDS, strict=True):
        center, radii, rmse = refine_center(rss_rms, circle)
        cx, cy = np.floor(center + 0.5).astype(int)
        coordinates = OFFSETS + np.array([cy, cx])
        display = (xx - cx) ** 2 + (yy - cy) ** 2 <= np.ceil(radii.max()) ** 2
        if np.any(display_labels[display]):
            raise ValueError("Overlapping centered vial masks")
        display_labels[display] = circle["vial"]
        labels[coordinates[:, 0], coordinates[:, 1]] = circle["vial"]
        centers.append(
            {
                "roi_id": circle["vial"],
                "sphere": sphere,
                "fitted_center_column": float(center[0]),
                "fitted_center_row": float(center[1]),
                "roi_center_column": int(cx),
                "roi_center_row": int(cy),
                "centering_displacement_pixels": float(
                    np.linalg.norm(center - [cx, cy])
                ),
                "wall_circle_residual_rms_pixels": rmse,
                **{
                    f"wall_radius_tbp{t}_pixels": float(radii[i])
                    for i, t in enumerate(TBPS)
                },
            }
        )
    return labels, display_labels, centers
