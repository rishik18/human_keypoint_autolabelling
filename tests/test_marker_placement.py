"""Tests for marker_placement module."""

import os
import sys

import numpy as np
import pytest
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.marker_placement import add_custom_marker_az, compute_markers_from_config


@pytest.fixture
def sphere_mesh():
    """A unit sphere centred at origin."""
    return trimesh.creation.icosphere(subdivisions=3, radius=1.0)


@pytest.fixture
def simple_joints():
    """Two joints along the Y axis."""
    joints = np.zeros((24, 3))
    joints[0] = [0.0, 0.0, 0.0]  # pelvis
    joints[1] = [0.0, 1.0, 0.0]  # left_hip (dummy position)
    return joints


def test_ray_hits_sphere(sphere_mesh, simple_joints):
    hit = add_custom_marker_az(sphere_mesh, simple_joints, 0, 1, 0.0, 0.0)
    assert hit is not None
    # Hit should be on the sphere surface (radius ≈ 1)
    assert abs(np.linalg.norm(hit) - 1.0) < 0.1


def test_ray_miss_returns_none():
    # Tiny mesh far away from ray
    mesh = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
    mesh.apply_translation([100, 100, 100])
    joints = np.zeros((24, 3))
    joints[0] = [0, 0, 0]
    joints[1] = [0, 1, 0]
    hit = add_custom_marker_az(mesh, joints, 0, 1, 0.5, 90.0)
    assert hit is None


def test_compute_markers_from_config(sphere_mesh, simple_joints):
    config = {
        "keypoints": [
            {
                "name": "test_kp",
                "joint_a_id": 0,
                "joint_b_id": 1,
                "length_percentage": 0.0,
                "azimuth_deg": 0.0,
            }
        ]
    }
    markers = compute_markers_from_config(
        sphere_mesh.vertices, simple_joints, sphere_mesh.faces, config,
    )
    assert "test_kp" in markers
    assert markers["test_kp"] is not None
