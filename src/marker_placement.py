"""Compute 3D marker positions on an SMPL mesh via ray-casting."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh


def add_custom_marker_az(
    mesh_trimesh: trimesh.Trimesh,
    joints: np.ndarray,
    joint_id_a: int,
    joint_id_b: int,
    length_percentage: float,
    azimuth_deg: float,
) -> Optional[np.ndarray]:
    """Place a marker on *mesh_trimesh* using a joint-relative ray-cast.

    Parameters
    ----------
    mesh_trimesh : trimesh.Trimesh
        The body mesh.
    joints : (N, 3) ndarray
        Joint locations in world coordinates.
    joint_id_a : int
        Origin joint index.
    joint_id_b : int
        Direction joint index.
    length_percentage : float
        Fraction (0-1) along the A->B segment where the ray originates.
    azimuth_deg : float
        Azimuth in the local X-Z plane perpendicular to A->B.

    Returns
    -------
    np.ndarray or None
        (3,) hit-point in world coords, or *None* if the ray misses.
    """
    pA = joints[joint_id_a]
    pB = joints[joint_id_b]
    vAB = pB - pA
    norm_AB = np.linalg.norm(vAB)
    if norm_AB < 1e-8:
        return None

    # Local orthonormal frame with +Y along AB
    y_axis = vAB / norm_AB
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(world_up, y_axis)) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(world_up, y_axis)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(y_axis, x_axis)

    origin = pA + length_percentage * vAB
    alpha = math.radians(azimuth_deg)
    direction = math.cos(alpha) * x_axis + math.sin(alpha) * z_axis
    direction /= np.linalg.norm(direction)

    locations, *_ = mesh_trimesh.ray.intersects_location(
        origin.reshape(1, 3), direction.reshape(1, 3), multiple_hits=False
    )
    if len(locations) == 0:
        return None
    return locations[0]


def compute_markers_from_config(
    vertices: np.ndarray,
    joints: np.ndarray,
    faces: np.ndarray,
    keypoint_config: Dict[str, Any],
) -> Dict[str, Optional[np.ndarray]]:
    """Compute all 3D marker positions defined in *keypoint_config*.

    Parameters
    ----------
    vertices : (V, 3)
    joints   : (J, 3)
    faces    : (F, 3) int
    keypoint_config : dict loaded from YAML

    Returns
    -------
    dict mapping keypoint name -> (3,) ndarray or None
    """
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    markers: Dict[str, Optional[np.ndarray]] = {}
    for kp in keypoint_config["keypoints"]:
        hit = add_custom_marker_az(
            mesh,
            joints,
            kp["joint_a_id"],
            kp["joint_b_id"],
            kp["length_percentage"],
            kp["azimuth_deg"],
        )
        markers[kp["name"]] = hit
    return markers
