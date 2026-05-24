"""Tests for coco_exporter module."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.coco_exporter import COCOAnnotator


def test_add_image_and_annotation():
    ann = COCOAnnotator(["kp1", "kp2"])
    ann.add_image(1, "test.jpg", 640, 480)
    ann.add_annotation(
        image_id=1,
        person_id=0,
        keypoints_2d={"kp1": (100, 200, 2), "kp2": (300, 400, 1)},
        bbox=(50, 50, 200, 300),
    )
    d = ann.to_dict()
    assert len(d["images"]) == 1
    assert len(d["annotations"]) == 1
    assert d["annotations"][0]["num_keypoints"] == 2
    flat = d["annotations"][0]["keypoints"]
    assert flat == [100, 200, 2, 300, 400, 1]


def test_save_and_load_roundtrip():
    ann = COCOAnnotator(["a", "b", "c"])
    ann.add_image(1, "img1.jpg", 1920, 1080)
    ann.add_annotation(1, 0, {"a": (10, 20, 2)}, (0, 0, 100, 100))
    ann.add_annotation(1, 1, {"b": (30, 40, 1)}, (50, 50, 80, 80))

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    try:
        ann.save(path)
        loaded = COCOAnnotator.load(path)
        assert loaded.num_images == 1
        assert loaded.num_annotations == 2
    finally:
        os.unlink(path)


def test_missing_keypoints_filled_with_zero():
    ann = COCOAnnotator(["kp1", "kp2", "kp3"])
    ann.add_image(1, "t.jpg", 100, 100)
    # Only provide kp2
    ann.add_annotation(1, 0, {"kp2": (50, 60, 2)}, (0, 0, 100, 100))
    flat = ann.to_dict()["annotations"][0]["keypoints"]
    assert flat == [0, 0, 0, 50, 60, 2, 0, 0, 0]
    assert ann.to_dict()["annotations"][0]["num_keypoints"] == 1
