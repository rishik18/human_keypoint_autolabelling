"""YAML keypoint configuration schema, validation and I/O."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# 24 SMPL joint names (index == joint id)
SMPL_JOINT_NAMES: List[str] = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
]

# Undirected skeleton edges for SMPL 24 joints
SMPL_EDGES = [
    (0, 1), (1, 4), (4, 7), (7, 10),             # left leg
    (0, 2), (2, 5), (5, 8), (8, 11),             # right leg
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),   # spine & head
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),  # left arm
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),  # right arm
]

# Build adjacency list
ADJACENT: Dict[int, List[int]] = {i: [] for i in range(24)}
for _a, _b in SMPL_EDGES:
    ADJACENT[_a].append(_b)
    ADJACENT[_b].append(_a)

_NAME_TO_ID = {n: i for i, n in enumerate(SMPL_JOINT_NAMES)}


def joint_name_to_id(name: str) -> int:
    """Convert a joint name to its integer index.  Raises ValueError on miss."""
    name_lower = name.lower().strip()
    if name_lower not in _NAME_TO_ID:
        raise ValueError(
            f"Unknown joint name '{name}'. "
            f"Valid names: {', '.join(SMPL_JOINT_NAMES)}"
        )
    return _NAME_TO_ID[name_lower]


def joint_id_to_name(jid: int) -> str:
    if not 0 <= jid < len(SMPL_JOINT_NAMES):
        raise ValueError(f"Joint id {jid} out of range [0, {len(SMPL_JOINT_NAMES)})")
    return SMPL_JOINT_NAMES[jid]


# ── single keypoint dataclass-like dict helpers ──────────────────────────────

def make_keypoint_entry(
    name: str,
    joint_a: str | int,
    joint_b: str | int,
    length_percentage: float,
    azimuth_deg: float,
) -> Dict[str, Any]:
    """Create a validated keypoint definition dict."""
    a_id = joint_a if isinstance(joint_a, int) else joint_name_to_id(joint_a)
    b_id = joint_b if isinstance(joint_b, int) else joint_name_to_id(joint_b)
    a_name = joint_id_to_name(a_id)
    b_name = joint_id_to_name(b_id)

    if not 0.0 <= length_percentage <= 1.0:
        raise ValueError(f"length_percentage must be in [0, 1], got {length_percentage}")
    if not 0.0 <= azimuth_deg <= 360.0:
        raise ValueError(f"azimuth_deg must be in [0, 360], got {azimuth_deg}")

    return {
        "name": name.strip(),
        "joint_a": a_name,
        "joint_a_id": int(a_id),
        "joint_b": b_name,
        "joint_b_id": int(b_id),
        "length_percentage": float(length_percentage),
        "azimuth_deg": float(azimuth_deg),
    }


# ── full config helpers ──────────────────────────────────────────────────────

def new_config(
    keypoint_set_name: str = "custom_markers",
    description: str = "",
    model_type: str = "smpl",
) -> Dict[str, Any]:
    """Return an empty config dict."""
    return {
        "keypoint_set_name": keypoint_set_name,
        "description": description,
        "model_type": model_type,
        "created_date": datetime.date.today().isoformat(),
        "keypoints": [],
    }


def validate_config(cfg: Dict[str, Any]) -> List[str]:
    """Return a list of error strings.  Empty list means valid."""
    errors: List[str] = []
    if "keypoints" not in cfg or not isinstance(cfg["keypoints"], list):
        errors.append("Missing or invalid 'keypoints' list.")
        return errors

    names_seen: set[str] = set()
    for i, kp in enumerate(cfg["keypoints"]):
        prefix = f"keypoints[{i}]"
        for field in ("name", "joint_a_id", "joint_b_id", "length_percentage", "azimuth_deg"):
            if field not in kp:
                errors.append(f"{prefix}: missing field '{field}'")
        name = kp.get("name", "")
        if name in names_seen:
            errors.append(f"{prefix}: duplicate keypoint name '{name}'")
        names_seen.add(name)
    return errors


def save_config(cfg: Dict[str, Any], filepath: str | Path) -> None:
    """Write config to a YAML file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def load_config(filepath: str | Path) -> Dict[str, Any]:
    """Load and validate a YAML keypoint config."""
    with open(filepath) as f:
        cfg = yaml.safe_load(f)
    errors = validate_config(cfg)
    if errors:
        raise ValueError("Invalid keypoint config:\n" + "\n".join(errors))
    return cfg
