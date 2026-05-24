"""Build and save COCO-format annotation files."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class COCOAnnotator:
    """Accumulates images and annotations and writes a single COCO JSON."""

    def __init__(self, keypoint_names: List[str], keypoint_config_path: str = ""):
        self._images: List[Dict[str, Any]] = []
        self._annotations: List[Dict[str, Any]] = []
        self._next_ann_id = 1

        self._keypoint_names = list(keypoint_names)
        self._category = {
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "keypoints": self._keypoint_names,
            "skeleton": [],
        }
        self._info = {
            "description": "Auto-labeled custom keypoints",
            "version": "1.0",
            "year": datetime.date.today().year,
            "date_created": datetime.datetime.now().isoformat(),
            "keypoint_config": keypoint_config_path,
        }

    # ── images ───────────────────────────────────────────────────────────────

    def add_image(
        self, image_id: int, file_name: str, width: int, height: int
    ) -> None:
        self._images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
            }
        )

    # ── annotations ──────────────────────────────────────────────────────────

    def add_annotation(
        self,
        image_id: int,
        person_id: int,
        keypoints_2d: Dict[str, Tuple[float, float, int]],
        bbox: Tuple[float, float, float, float],
        smpl_params: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Add one person annotation.

        Parameters
        ----------
        keypoints_2d : {name: (x, y, visibility)}
        bbox : (x, y, w, h)
        smpl_params : optional dict stored alongside annotation

        Returns
        -------
        The annotation id.
        """
        # Flatten keypoints in the order of self._keypoint_names
        flat: List[float] = []
        num_visible = 0
        for kp_name in self._keypoint_names:
            if kp_name in keypoints_2d:
                x, y, v = keypoints_2d[kp_name]
                flat.extend([x, y, v])
                if v > 0:
                    num_visible += 1
            else:
                flat.extend([0.0, 0.0, 0])

        x, y, w, h = bbox
        ann: Dict[str, Any] = {
            "id": self._next_ann_id,
            "image_id": image_id,
            "category_id": 1,
            "person_id": person_id,
            "keypoints": flat,
            "num_keypoints": num_visible,
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(w * h),
            "iscrowd": 0,
        }
        if smpl_params is not None:
            ann["smpl_params"] = _serialise_smpl(smpl_params)

        self._annotations.append(ann)
        aid = self._next_ann_id
        self._next_ann_id += 1
        return aid

    # ── serialisation ────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "info": self._info,
            "images": self._images,
            "annotations": self._annotations,
            "categories": [self._category],
        }

    def save(self, filepath: str | Path) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> "COCOAnnotator":
        with open(filepath) as f:
            data = json.load(f)
        cat = data["categories"][0]
        obj = cls(cat["keypoints"], data.get("info", {}).get("keypoint_config", ""))
        obj._info = data.get("info", obj._info)
        obj._images = data.get("images", [])
        obj._annotations = data.get("annotations", [])
        if obj._annotations:
            obj._next_ann_id = max(a["id"] for a in obj._annotations) + 1
        return obj

    @property
    def num_images(self) -> int:
        return len(self._images)

    @property
    def num_annotations(self) -> int:
        return len(self._annotations)


def _serialise_smpl(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numpy/torch arrays to lists for JSON serialisation."""
    import numpy as np

    out: Dict[str, Any] = {}
    for k, v in params.items():
        if hasattr(v, "cpu"):  # torch tensor
            out[k] = v.detach().cpu().numpy().tolist()
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out
