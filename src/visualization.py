"""2D visualisation utilities for drawing keypoints on images."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Colour palette for visibility states
_VIS_COLORS = {
    2: (0, 255, 0),    # visible  → green
    1: (0, 255, 255),  # occluded → yellow
    0: (0, 0, 255),    # unlabeled → red
}


def draw_keypoints_on_image(
    image: np.ndarray,
    keypoints: Dict[str, Tuple[float, float, int]],
    *,
    person_id: Optional[int] = None,
    show_labels: bool = True,
    radius: int = 4,
    font_scale: float = 0.4,
) -> np.ndarray:
    """Draw circles (and optional labels) at keypoint locations.

    Parameters
    ----------
    image : BGR ndarray (H, W, 3)
    keypoints : {name: (x, y, visibility)}
    """
    img = image.copy()
    for name, (x, y, v) in keypoints.items():
        colour = _VIS_COLORS.get(v, (128, 128, 128))
        cx, cy = int(round(x)), int(round(y))
        if v > 0:
            cv2.circle(img, (cx, cy), radius, colour, -1)
            cv2.circle(img, (cx, cy), radius, (0, 0, 0), 1)
            if show_labels:
                cv2.putText(
                    img, name, (cx + radius + 2, cy + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, colour, 1,
                    cv2.LINE_AA,
                )

    if person_id is not None:
        cv2.putText(
            img, f"P{person_id}", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return img


def draw_bbox(
    image: np.ndarray,
    bbox: Tuple[float, float, float, float],
    person_id: Optional[int] = None,
    colour: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw a bounding box on the image.  bbox = (x, y, w, h)."""
    img = image.copy()
    x, y, w, h = [int(round(v)) for v in bbox]
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, 2)
    if person_id is not None:
        cv2.putText(
            img, f"P{person_id}", (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA,
        )
    return img


def create_annotation_overlay(
    image: np.ndarray,
    annotations: List[Dict[str, Any]],
    keypoint_names: List[str],
    show_labels: bool = True,
) -> np.ndarray:
    """Draw all person annotations on a single image.

    Parameters
    ----------
    annotations : list of COCO annotation dicts for one image
    keypoint_names : ordered list of keypoint names (from category)
    """
    img = image.copy()
    for ann in annotations:
        pid = ann.get("person_id", 0)
        bbox = ann.get("bbox", [0, 0, 0, 0])
        img = draw_bbox(img, tuple(bbox), person_id=pid)

        flat = ann.get("keypoints", [])
        kp_dict: Dict[str, Tuple[float, float, int]] = {}
        for i, name in enumerate(keypoint_names):
            idx = i * 3
            if idx + 2 < len(flat):
                kp_dict[name] = (flat[idx], flat[idx + 1], int(flat[idx + 2]))

        img = draw_keypoints_on_image(
            img, kp_dict, person_id=pid, show_labels=show_labels,
        )
    return img


def save_visualization(
    image: np.ndarray,
    output_path: str,
) -> None:
    cv2.imwrite(output_path, image)
