"""Tests for keypoint_schema module."""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.keypoint_schema import (
    joint_name_to_id,
    joint_id_to_name,
    make_keypoint_entry,
    new_config,
    validate_config,
    save_config,
    load_config,
)


def test_joint_name_to_id():
    assert joint_name_to_id("pelvis") == 0
    assert joint_name_to_id("right_wrist") == 21
    with pytest.raises(ValueError):
        joint_name_to_id("nonexistent_joint")


def test_joint_id_to_name():
    assert joint_id_to_name(0) == "pelvis"
    assert joint_id_to_name(15) == "head"


def test_make_keypoint_entry():
    entry = make_keypoint_entry("test", "right_wrist", "right_elbow", 0.5, 90.0)
    assert entry["name"] == "test"
    assert entry["joint_a_id"] == 21
    assert entry["joint_b_id"] == 19
    assert entry["length_percentage"] == 0.5
    assert entry["azimuth_deg"] == 90.0


def test_validate_config_valid():
    cfg = new_config()
    cfg["keypoints"].append(
        make_keypoint_entry("kp1", 0, 1, 0.5, 0.0)
    )
    errors = validate_config(cfg)
    assert errors == []


def test_validate_config_duplicate_names():
    cfg = new_config()
    cfg["keypoints"].append(make_keypoint_entry("kp1", 0, 1, 0.5, 0.0))
    cfg["keypoints"].append(make_keypoint_entry("kp1", 0, 2, 0.3, 90.0))
    errors = validate_config(cfg)
    assert any("duplicate" in e for e in errors)


def test_save_load_roundtrip():
    cfg = new_config("test_set", "test desc")
    cfg["keypoints"].append(make_keypoint_entry("a", 0, 1, 0.2, 45.0))
    cfg["keypoints"].append(make_keypoint_entry("b", 5, 8, 0.8, 180.0))

    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        path = f.name
    try:
        save_config(cfg, path)
        loaded = load_config(path)
        assert loaded["keypoint_set_name"] == "test_set"
        assert len(loaded["keypoints"]) == 2
        assert loaded["keypoints"][0]["name"] == "a"
    finally:
        os.unlink(path)
