"""3D-to-2D perspective projection and keypoint visibility checks."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import trimesh


# ── projection ───────────────────────────────────────────────────────────────

def perspective_projection(
    points_3d: np.ndarray,
    camera_translation: np.ndarray,
    camera_intrinsics: np.ndarray,
) -> np.ndarray:
    """Project world-space points to 2D pixel coordinates.

    Parameters
    ----------
    points_3d : (N, 3)
    camera_translation : (3,)
    camera_intrinsics : (3, 3)

    Returns
    -------
    (N, 2) pixel coordinates
    """
    pts = points_3d + camera_translation.reshape(1, 3)
    # Avoid division by zero
    z = pts[:, 2:3].copy()
    z[z == 0] = 1e-8
    pts_norm = pts / z
    projected = (camera_intrinsics @ pts_norm.T).T
    return projected[:, :2]


# ── visibility ───────────────────────────────────────────────────────────────

def check_visibility(
    marker_3d: Optional[np.ndarray],
    vertices: np.ndarray,
    faces: np.ndarray,
    camera_translation: np.ndarray,
    camera_intrinsics: np.ndarray,
    image_width: int,
    image_height: int,
) -> int:
    """Determine COCO-style visibility flag for a single marker.

    Returns
    -------
    0 : unlabeled (ray miss or out of image bounds)
    1 : occluded  (self-occlusion)
    2 : visible
    """
    if marker_3d is None:
        return 0

    # Project to 2D
    pt2d = perspective_projection(
        marker_3d.reshape(1, 3), camera_translation, camera_intrinsics
    )[0]

    # Out of image bounds
    if not (0 <= pt2d[0] < image_width and 0 <= pt2d[1] < image_height):
        return 0

    # Self-occlusion: cast ray from camera to marker and check intersections
    cam_pos = -camera_translation  # camera position in world frame
    direction = marker_3d - cam_pos
    dist_to_marker = np.linalg.norm(direction)
    if dist_to_marker < 1e-8:
        return 2
    direction_unit = direction / dist_to_marker

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    locations, _, _ = mesh.ray.intersects_location(
        cam_pos.reshape(1, 3),
        direction_unit.reshape(1, 3),
        multiple_hits=True,
    )

    if len(locations) == 0:
        return 2  # No intersection at all — visible by default

    # Check if the first intersection is significantly closer than the marker
    dists = np.linalg.norm(locations - cam_pos, axis=1)
    closest = dists.min()
    if closest < dist_to_marker - 0.005:  # 5 mm tolerance
        return 1  # Something is in front → occluded

    return 2


# ── batch helpers ────────────────────────────────────────────────────────────

def project_markers_to_2d(
    markers_3d: Dict[str, Optional[np.ndarray]],
    vertices: np.ndarray,
    faces: np.ndarray,
    camera_translation: np.ndarray,
    camera_intrinsics: np.ndarray,
    image_width: int,
    image_height: int,
) -> Dict[str, Tuple[float, float, int]]:
    """Project all markers and return (x, y, visibility) per keypoint."""
    results: Dict[str, Tuple[float, float, int]] = {}
    for name, pt3d in markers_3d.items():
        vis = check_visibility(
            pt3d, vertices, faces,
            camera_translation, camera_intrinsics,
            image_width, image_height,
        )
        if vis == 0 or pt3d is None:
            results[name] = (0.0, 0.0, 0)
        else:
            pt2d = perspective_projection(
                pt3d.reshape(1, 3), camera_translation, camera_intrinsics
            )[0]
            results[name] = (float(pt2d[0]), float(pt2d[1]), vis)
    return results
