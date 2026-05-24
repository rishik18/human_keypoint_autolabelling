"""Batch processing pipeline: folder of images → COCO annotations."""

from __future__ import annotations

import os
import time
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from .keypoint_schema import load_config
from .marker_placement import compute_markers_from_config
from .projection import project_markers_to_2d
from .coco_exporter import COCOAnnotator
from .visualization import create_annotation_overlay, save_visualization
from .smpl_fitting import SMPLFitter


_IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")


class BatchProcessor:
    """Process an entire image folder and produce COCO annotations."""

    def __init__(
        self,
        keypoint_config_path: str,
        output_dir: str,
        smpl_fitter: SMPLFitter,
        logger: Any,
        save_viz: bool = False,
    ):
        self.config = load_config(keypoint_config_path)
        self.config_path = keypoint_config_path
        self.output_dir = Path(output_dir)
        self.fitter = smpl_fitter
        self.log = logger
        self.save_viz = save_viz

        kp_names = [kp["name"] for kp in self.config["keypoints"]]
        self.annotator = COCOAnnotator(kp_names, keypoint_config_path)

        if save_viz:
            (self.output_dir / "visualizations").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "annotations").mkdir(parents=True, exist_ok=True)

    # ── public API ───────────────────────────────────────────────────────────

    def process_folder(self, image_folder: str) -> str:
        """Process all images in *image_folder*.  Returns path to output JSON."""
        images = self._discover_images(image_folder)
        self.log.info(f"Discovered {len(images)} images in {image_folder}")

        stats = {"total": len(images), "success": 0, "no_people": 0, "errors": 0,
                 "total_people": 0, "total_keypoints": 0}
        t0 = time.time()

        for image_id, img_path in enumerate(tqdm(images, desc="Processing"), start=1):
            try:
                self._process_single(img_path, image_id, stats)
            except Exception as exc:
                stats["errors"] += 1
                self.log.error(f"Failed on {img_path}: {exc}")

        elapsed = time.time() - t0
        out_path = str(self.output_dir / "annotations" / "dataset.json")
        self.annotator.save(out_path)

        self.log.info(
            f"Done in {elapsed:.1f}s — "
            f"{stats['success']}/{stats['total']} images, "
            f"{stats['total_people']} people, "
            f"{stats['total_keypoints']} keypoints, "
            f"{stats['errors']} errors, "
            f"{stats['no_people']} images with no detections"
        )
        return out_path

    # ── internals ────────────────────────────────────────────────────────────

    def _process_single(
        self, img_path: str, image_id: int, stats: Dict[str, int],
    ) -> None:
        image = cv2.imread(img_path)
        if image is None:
            self.log.error(f"Could not read image: {img_path}")
            stats["errors"] += 1
            return

        h, w = image.shape[:2]
        rel_path = os.path.basename(img_path)
        self.annotator.add_image(image_id, rel_path, w, h)

        fits = self.fitter.fit_image(image)
        if len(fits) == 0:
            stats["no_people"] += 1
            self.log.info(f"No people detected: {img_path}")
            return

        stats["success"] += 1
        ann_list: List[Dict] = []

        for person_id, fit in enumerate(fits):
            markers_3d = compute_markers_from_config(
                fit.vertices, fit.joints, fit.faces, self.config,
            )
            markers_2d = project_markers_to_2d(
                markers_3d,
                fit.vertices,
                fit.faces,
                fit.camera_translation,
                fit.camera_intrinsics,
                w, h,
            )

            ann_id = self.annotator.add_annotation(
                image_id=image_id,
                person_id=person_id,
                keypoints_2d=markers_2d,
                bbox=fit.bbox,
                smpl_params=fit.smpl_params,
            )
            stats["total_people"] += 1
            stats["total_keypoints"] += sum(1 for _, _, v in markers_2d.values() if v > 0)

            # Keep annotation dict for viz
            if self.save_viz:
                flat = []
                for kp_name in [kp["name"] for kp in self.config["keypoints"]]:
                    x, y, v = markers_2d.get(kp_name, (0, 0, 0))
                    flat.extend([x, y, v])
                ann_list.append({
                    "person_id": person_id,
                    "bbox": list(fit.bbox),
                    "keypoints": flat,
                })

        if self.save_viz:
            kp_names = [kp["name"] for kp in self.config["keypoints"]]
            overlay = create_annotation_overlay(image, ann_list, kp_names)
            stem = Path(img_path).stem
            viz_path = str(self.output_dir / "visualizations" / f"{stem}_viz.jpg")
            save_visualization(overlay, viz_path)

    # ── image discovery ──────────────────────────────────────────────────────

    @staticmethod
    def _discover_images(folder: str) -> List[str]:
        paths: List[str] = []
        for ext in _IMAGE_EXTENSIONS:
            paths.extend(glob(os.path.join(folder, ext)))
        paths.sort()
        return paths
