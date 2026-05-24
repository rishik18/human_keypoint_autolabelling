"""Resolve repo-local runtime assets and optional overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime if deps are missing
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[1]
PATH_CONFIG_FILE = REPO_ROOT / "config" / "paths.yaml"


_PATH_SPECS = {
    "camerahmr_checkpoint": {
        "env": "HKA_CAMERAHMR_CHECKPOINT",
        "default": Path("data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt"),
    },
    "cam_model_checkpoint": {
        "env": "HKA_CAM_MODEL_CHECKPOINT",
        "default": Path("data/pretrained-models/cam_model_cleaned.ckpt"),
    },
    "densekp_checkpoint": {
        "env": "HKA_DENSEKP_CHECKPOINT",
        "default": Path("data/pretrained-models/densekp.ckpt"),
    },
    "smpl_mean_params": {
        "env": "HKA_SMPL_MEAN_PARAMS",
        "default": Path("data/smpl_mean_params.npz"),
    },
    "smpl_model_path": {
        "env": "HKA_SMPL_MODEL_PATH",
        "default": Path("data/models/SMPL/SMPL_NEUTRAL.pkl"),
    },
    "smpl_model_folder": {
        "env": "HKA_SMPL_MODEL_FOLDER",
        "default": Path("data/models"),
    },
    "detectron_checkpoint": {
        "env": "HKA_DETECTRON_CHECKPOINT",
        "default": Path("data/pretrained-models/model_final_f05665.pkl"),
    },
    "detectron_config": {
        "env": "HKA_DETECTRON_CONFIG",
        "default": Path("vendor/camerahmr/core/utils/cascade_mask_rcnn_vitdet_h_75ep.py"),
    },
    "smpl_to_j19": {
        "env": "HKA_SMPL_TO_J19",
        "default": Path("data/train-eval-utils/SMPL_to_J19.pkl"),
    },
    "joint_regressor_train_extra": {
        "env": "HKA_JOINT_REGRESSOR_TRAIN_EXTRA",
        "default": Path("data/train-eval-utils/J_regressor_extra.npy"),
    },
    "smplx2smpl": {
        "env": "HKA_SMPLX2SMPL",
        "default": Path("data/train-eval-utils/smplx2smpl.pkl"),
    },
    "downsample_mat": {
        "env": "HKA_DOWNSAMPLE_MAT",
        "default": Path("data/train-eval-utils/downsample_mat.pkl"),
    },
    "regressor_h36m": {
        "env": "HKA_REGRESSOR_H36M",
        "default": Path("data/train-eval-utils/J_regressor_h36m.npy"),
    },
    "smplx_model_dir": {
        "env": "HKA_SMPLX_MODEL_DIR",
        "default": Path("data/models/SMPLX"),
    },
    "smpl_model_dir": {
        "env": "HKA_SMPL_MODEL_DIR",
        "default": Path("data/models/SMPL"),
    },
    "vitpose_backbone": {
        "env": "HKA_VITPOSE_BACKBONE",
        "default": Path("data/train-eval-utils/vitpose_backbone.pth"),
    },
}


PATH_OVERRIDE_ENV_VARS: Dict[str, str] = {
    key: spec["env"] for key, spec in _PATH_SPECS.items()
}


def _resolve_path(value: str | Path | None, default: Path) -> Path:
    raw = Path(value) if value not in (None, "") else default
    return raw if raw.is_absolute() else (REPO_ROOT / raw).resolve()


def _load_path_config() -> Dict[str, str]:
    if yaml is None or not PATH_CONFIG_FILE.exists():
        return {}

    with open(PATH_CONFIG_FILE, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {PATH_CONFIG_FILE}")
    return data


def get_runtime_paths(
    overrides: Dict[str, str | Path | None] | None = None,
) -> Dict[str, Path]:
    """Resolve repo-local runtime asset paths.

    Resolution order:
    1. Explicit overrides passed to this function
    2. Environment variables
    3. `config/paths.yaml`
    4. Repo-local defaults
    """
    cfg = _load_path_config()
    overrides = overrides or {}

    resolved: Dict[str, Path] = {}
    for key, spec in _PATH_SPECS.items():
        explicit = overrides.get(key)
        if explicit is not None:
            resolved[key] = _resolve_path(explicit, spec["default"])
            continue

        env_value = os.environ.get(spec["env"])
        cfg_value = cfg.get(key)
        resolved[key] = _resolve_path(env_value or cfg_value, spec["default"])

    return resolved


def missing_runtime_paths(
    paths: Dict[str, Path],
    required_keys: list[str],
) -> list[Path]:
    """Return missing files/directories for the requested runtime keys."""
    missing: list[Path] = []
    for key in required_keys:
        path = paths[key]
        if not path.exists():
            missing.append(path)
    return missing
