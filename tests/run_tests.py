"""Simple test runner that does not require pytest."""
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

passed = 0
failed = 0

def check(name, condition):
    global passed, failed
    if condition:
        print(f"  PASS: {name}")
        passed += 1
    else:
        print(f"  FAIL: {name}")
        failed += 1

# ── keypoint_schema ──────────────────────────────────────────────────────────
print("keypoint_schema tests:")
from src.keypoint_schema import (
    joint_name_to_id, joint_id_to_name, make_keypoint_entry,
    new_config, validate_config, save_config, load_config,
)

check("joint_name_to_id pelvis", joint_name_to_id("pelvis") == 0)
check("joint_name_to_id right_wrist", joint_name_to_id("right_wrist") == 21)
check("joint_id_to_name 15", joint_id_to_name(15) == "head")

entry = make_keypoint_entry("test", "right_wrist", "right_elbow", 0.5, 90.0)
check("make_keypoint_entry a_id", entry["joint_a_id"] == 21)
check("make_keypoint_entry b_id", entry["joint_b_id"] == 19)

cfg = new_config()
cfg["keypoints"].append(make_keypoint_entry("kp1", 0, 1, 0.5, 0.0))
check("validate_config valid", validate_config(cfg) == [])

cfg2 = new_config()
cfg2["keypoints"].append(make_keypoint_entry("kp1", 0, 1, 0.5, 0.0))
cfg2["keypoints"].append(make_keypoint_entry("kp1", 0, 2, 0.3, 90.0))
check("validate_config duplicate", any("duplicate" in e for e in validate_config(cfg2)))

f = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
path = f.name
f.close()
save_config(cfg, path)
loaded = load_config(path)
check("save/load roundtrip", len(loaded["keypoints"]) == 1)
os.unlink(path)

# ── coco_exporter ────────────────────────────────────────────────────────────
print("\ncoco_exporter tests:")
from src.coco_exporter import COCOAnnotator

ann = COCOAnnotator(["kp1", "kp2"])
ann.add_image(1, "test.jpg", 640, 480)
ann.add_annotation(1, 0, {"kp1": (100, 200, 2), "kp2": (300, 400, 1)}, (50, 50, 200, 300))
d = ann.to_dict()
check("annotation count", len(d["annotations"]) == 1)
check("keypoints flat", d["annotations"][0]["keypoints"] == [100, 200, 2, 300, 400, 1])
check("num_keypoints", d["annotations"][0]["num_keypoints"] == 2)

f2 = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
p2 = f2.name
f2.close()
ann.save(p2)
loaded2 = COCOAnnotator.load(p2)
check("coco save/load images", loaded2.num_images == 1)
check("coco save/load anns", loaded2.num_annotations == 1)
os.unlink(p2)

ann3 = COCOAnnotator(["kp1", "kp2", "kp3"])
ann3.add_image(1, "t.jpg", 100, 100)
ann3.add_annotation(1, 0, {"kp2": (50, 60, 2)}, (0, 0, 100, 100))
flat3 = ann3.to_dict()["annotations"][0]["keypoints"]
check("missing kps zero-filled", flat3 == [0, 0, 0, 50, 60, 2, 0, 0, 0])

# ── projection ───────────────────────────────────────────────────────────────
print("\nprojection tests:")
import numpy as np
from src.projection import perspective_projection, check_visibility

points = np.array([[0.0, 0.0, 10.0]])
cam_t = np.array([0.0, 0.0, 0.0])
K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
px = perspective_projection(points, cam_t, K)
check("proj identity x", abs(px[0, 0] - 320) < 1.0)
check("proj identity y", abs(px[0, 1] - 240) < 1.0)

points2 = np.array([[1.0, 0.0, 10.0]])
px2 = perspective_projection(points2, cam_t, K)
check("proj offset x", px2[0, 0] > 320)

check("visibility None marker", check_visibility(None, np.zeros((4,3)), np.array([[0,1,2]]), cam_t, K, 640, 480) == 0)

# ── marker_placement ────────────────────────────────────────────────────────
print("\nmarker_placement tests:")
import trimesh
from src.marker_placement import add_custom_marker_az, compute_markers_from_config

sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
joints = np.zeros((24, 3))
joints[0] = [0.0, 0.0, 0.0]
joints[1] = [0.0, 1.0, 0.0]

hit = add_custom_marker_az(sphere, joints, 0, 1, 0.0, 0.0)
check("ray hits sphere", hit is not None)
if hit is not None:
    check("hit on surface", abs(np.linalg.norm(hit) - 1.0) < 0.15)

tiny = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
tiny.apply_translation([100, 100, 100])
miss = add_custom_marker_az(tiny, joints, 0, 1, 0.5, 90.0)
check("ray miss returns None", miss is None)

config = {"keypoints": [{"name": "t", "joint_a_id": 0, "joint_b_id": 1, "length_percentage": 0.0, "azimuth_deg": 0.0}]}
markers = compute_markers_from_config(sphere.vertices, joints, sphere.faces, config)
check("compute_markers has key", "t" in markers)
check("compute_markers not None", markers["t"] is not None)

# ── summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*40}")
print(f"Results: {passed} passed, {failed} failed")
if failed:
    sys.exit(1)
print("ALL TESTS PASSED")
