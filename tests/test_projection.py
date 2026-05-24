"""Tests for projection module."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.projection import perspective_projection, check_visibility


def test_perspective_projection_identity():
    """Point at (0, 0, 10) should project near the principal point."""
    points = np.array([[0.0, 0.0, 10.0]])
    cam_t = np.array([0.0, 0.0, 0.0])
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
    px = perspective_projection(points, cam_t, K)
    assert abs(px[0, 0] - 320) < 1.0
    assert abs(px[0, 1] - 240) < 1.0


def test_perspective_projection_offset():
    """Point offset in X should project right of centre."""
    points = np.array([[1.0, 0.0, 10.0]])
    cam_t = np.zeros(3)
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
    px = perspective_projection(points, cam_t, K)
    assert px[0, 0] > 320  # right of principal point


def test_visibility_out_of_bounds():
    """Point that projects outside image should return 0."""
    import trimesh

    mesh = trimesh.creation.box(extents=(2, 2, 2))
    marker = np.array([100.0, 100.0, 5.0])  # far off to the side
    cam_t = np.zeros(3)
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
    vis = check_visibility(marker, mesh.vertices, mesh.faces, cam_t, K, 640, 480)
    assert vis == 0


def test_visibility_none_marker():
    """None marker should return 0."""
    import trimesh

    mesh = trimesh.creation.box()
    K = np.eye(3)
    vis = check_visibility(None, mesh.vertices, mesh.faces, np.zeros(3), K, 640, 480)
    assert vis == 0
