"""Phase-2 GUI: Browse images and visually inspect auto-generated annotations.

Requirements: open3d>=0.18, opencv-python, numpy
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from src.coco_exporter import COCOAnnotator
from src.visualization import create_annotation_overlay


class VerificationGUI:
    """Browse annotated images and inspect keypoint quality."""

    def __init__(self, coco_json_path: str, image_folder: str):
        # ── Load data ────────────────────────────────────────────────────────
        with open(coco_json_path) as f:
            self._coco = json.load(f)

        self._image_folder = image_folder
        self._images: List[Dict] = self._coco.get("images", [])
        self._annotations: List[Dict] = self._coco.get("annotations", [])
        self._categories = self._coco.get("categories", [{}])
        self._kp_names: List[str] = self._categories[0].get("keypoints", [])

        # Build lookup: image_id → [annotations]
        self._anns_by_image: Dict[int, List[Dict]] = {}
        for ann in self._annotations:
            iid = ann["image_id"]
            self._anns_by_image.setdefault(iid, []).append(ann)

        self._current_idx = 0
        self._show_labels = True

        if not self._images:
            raise ValueError("No images found in COCO JSON")

        # ── Statistics ───────────────────────────────────────────────────────
        self._stats = self._compute_stats()

        # ── Build GUI ────────────────────────────────────────────────────────
        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            "Annotation Verification", 1400, 850,
        )

        # Image widget
        self._image_widget = gui.ImageWidget()
        self._panel = gui.Vert(4, gui.Margins(10, 10, 10, 10))

        # Navigation
        self._panel.add_child(gui.Label("── Navigation ──"))
        nav = gui.Horiz(4)
        btn_prev = gui.Button("< Prev")
        btn_prev.set_on_clicked(self._on_prev)
        btn_next = gui.Button("Next >")
        btn_next.set_on_clicked(self._on_next)
        nav.add_child(btn_prev)
        nav.add_child(btn_next)
        self._panel.add_child(nav)

        # Jump to image
        self._panel.add_child(gui.Label("Jump to image index:"))
        jump_row = gui.Horiz(4)
        self._jump_edit = gui.TextEdit()
        self._jump_edit.text_value = "0"
        jump_row.add_child(self._jump_edit)
        btn_jump = gui.Button("Go")
        btn_jump.set_on_clicked(self._on_jump)
        jump_row.add_child(btn_jump)
        self._panel.add_child(jump_row)

        # Toggle labels
        self._label_cb = gui.Checkbox("Show labels")
        self._label_cb.checked = True
        self._label_cb.set_on_checked(self._on_toggle_labels)
        self._panel.add_child(self._label_cb)

        # Export current view
        btn_export = gui.Button("Save current view")
        btn_export.set_on_clicked(self._on_save_view)
        self._panel.add_child(btn_export)

        # ── Info panel ───────────────────────────────────────────────────────
        self._panel.add_child(gui.Label("── Current Image ──"))
        self._info_label = gui.Label("")
        self._panel.add_child(self._info_label)

        # ── Stats panel ──────────────────────────────────────────────────────
        self._panel.add_child(gui.Label("── Dataset Stats ──"))
        self._stats_label = gui.Label(self._format_stats())
        self._panel.add_child(self._stats_label)

        # ── Keypoint stats for current image ─────────────────────────────────
        self._panel.add_child(gui.Label("── Keypoint Visibility ──"))
        self._vis_label = gui.Label("")
        self._panel.add_child(self._vis_label)

        # Layout
        self.window.add_child(self._image_widget)
        self.window.add_child(self._panel)
        self.window.set_on_layout(self._on_layout)

        # Show first image
        self._show_current()

        gui.Application.instance.run()

    # ── Layout ───────────────────────────────────────────────────────────────

    def _on_layout(self, ctx):
        r = self.window.content_rect
        panel_w = 320
        self._panel.frame = gui.Rect(r.x, r.y, panel_w, r.height)
        self._image_widget.frame = gui.Rect(
            r.x + panel_w, r.y, r.width - panel_w, r.height,
        )

    # ── Navigation ───────────────────────────────────────────────────────────

    def _on_prev(self):
        if self._current_idx > 0:
            self._current_idx -= 1
            self._show_current()

    def _on_next(self):
        if self._current_idx < len(self._images) - 1:
            self._current_idx += 1
            self._show_current()

    def _on_jump(self):
        try:
            idx = int(self._jump_edit.text_value)
            if 0 <= idx < len(self._images):
                self._current_idx = idx
                self._show_current()
        except ValueError:
            pass

    def _on_toggle_labels(self, checked):
        self._show_labels = checked
        self._show_current()

    # ── Display ──────────────────────────────────────────────────────────────

    def _show_current(self):
        img_info = self._images[self._current_idx]
        img_id = img_info["id"]
        fname = img_info["file_name"]
        img_path = os.path.join(self._image_folder, fname)

        image = cv2.imread(img_path)
        if image is None:
            self._info_label.text = f"Could not load: {img_path}"
            return

        anns = self._anns_by_image.get(img_id, [])
        overlay = create_annotation_overlay(
            image, anns, self._kp_names, show_labels=self._show_labels,
        )

        # Convert BGR → RGB for Open3D
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        o3d_img = o3d.geometry.Image(rgb)
        self._image_widget.update_image(o3d_img)

        # Update info
        self._info_label.text = (
            f"Image {self._current_idx + 1}/{len(self._images)}\n"
            f"File: {fname}\n"
            f"Size: {img_info.get('width', '?')}x{img_info.get('height', '?')}\n"
            f"People: {len(anns)}"
        )

        # Update visibility stats for this image
        self._vis_label.text = self._vis_stats_for_image(anns)

    # ── Save view ────────────────────────────────────────────────────────────

    def _on_save_view(self):
        dlg = gui.FileDialog(gui.FileDialog.SAVE, "Save View", self.window.theme)
        dlg.add_filter(".jpg .png", "Image files")
        dlg.set_on_cancel(lambda: self.window.close_dialog())
        dlg.set_on_done(self._save_view_done)
        self.window.show_dialog(dlg)

    def _save_view_done(self, path):
        self.window.close_dialog()
        img_info = self._images[self._current_idx]
        img_path = os.path.join(self._image_folder, img_info["file_name"])
        image = cv2.imread(img_path)
        if image is None:
            return
        anns = self._anns_by_image.get(img_info["id"], [])
        overlay = create_annotation_overlay(
            image, anns, self._kp_names, show_labels=self._show_labels,
        )
        cv2.imwrite(path, overlay)

    # ── Statistics ───────────────────────────────────────────────────────────

    def _compute_stats(self) -> Dict[str, Any]:
        total_people = len(self._annotations)
        total_vis = 0
        total_occ = 0
        total_unlabeled = 0
        for ann in self._annotations:
            flat = ann.get("keypoints", [])
            for i in range(len(flat) // 3):
                v = flat[i * 3 + 2]
                if v == 2:
                    total_vis += 1
                elif v == 1:
                    total_occ += 1
                else:
                    total_unlabeled += 1
        return {
            "images": len(self._images),
            "people": total_people,
            "kp_visible": total_vis,
            "kp_occluded": total_occ,
            "kp_unlabeled": total_unlabeled,
        }

    def _format_stats(self) -> str:
        s = self._stats
        total_kp = s["kp_visible"] + s["kp_occluded"] + s["kp_unlabeled"]
        return (
            f"Images: {s['images']}\n"
            f"People: {s['people']}\n"
            f"Total KPs: {total_kp}\n"
            f"  Visible: {s['kp_visible']}\n"
            f"  Occluded: {s['kp_occluded']}\n"
            f"  Unlabeled: {s['kp_unlabeled']}"
        )

    def _vis_stats_for_image(self, anns: List[Dict]) -> str:
        vis = occ = unl = 0
        for ann in anns:
            flat = ann.get("keypoints", [])
            for i in range(len(flat) // 3):
                v = flat[i * 3 + 2]
                if v == 2:
                    vis += 1
                elif v == 1:
                    occ += 1
                else:
                    unl += 1
        return f"Vis: {vis}  Occ: {occ}  Unl: {unl}"
