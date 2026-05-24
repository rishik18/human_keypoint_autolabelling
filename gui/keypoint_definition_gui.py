"""Phase-1 GUI: Interactively define custom keypoints on SMPL mesh.

Requirements: open3d>=0.18, smplx, torch, trimesh, numpy, pyyaml
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import torch
import trimesh
import smplx

from src.keypoint_schema import (
    ADJACENT,
    SMPL_JOINT_NAMES,
    make_keypoint_entry,
    new_config,
    save_config,
    load_config,
)
from src.marker_placement import add_custom_marker_az


# ── colour helpers ───────────────────────────────────────────────────────────

def _colour_for_index(idx: int) -> Tuple[float, float, float, float]:
    """Generate a distinct colour per marker index (HSV cycle)."""
    hue = (idx * 0.618033988749895) % 1.0
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (r, g, b, 1.0)


class KeypointDefinitionGUI:
    """Open3D-based GUI application for placing keypoints on SMPL."""

    def __init__(
        self,
        model_folder: str,
        model_type: str = "smpl",
        gender: str = "neutral",
    ):
        # ── Load SMPL model ──────────────────────────────────────────────────
        model = smplx.create(
            model_folder, model_type=model_type, gender=gender,
            num_betas=10, ext="npz",
        )
        output = model(
            betas=torch.zeros(1, model.num_betas),
            return_verts=True,
        )
        verts = output.vertices.detach().cpu().numpy().squeeze()
        self.joints = output.joints.detach().cpu().numpy().squeeze()
        self.faces = model.faces
        self.tri_mesh = trimesh.Trimesh(verts, self.faces, process=False)

        # Open3D mesh
        self.o3d_body = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(verts),
            o3d.utility.Vector3iVector(self.faces),
        )
        self.o3d_body.compute_vertex_normals()

        # ── State ────────────────────────────────────────────────────────────
        self.keypoints: List[Dict] = []
        self._marker_spheres: Dict[str, str] = {}  # name -> geometry id
        self._config = new_config(model_type=model_type)

        # ── Materials ────────────────────────────────────────────────────────
        self._body_mat = rendering.MaterialRecord()
        self._body_mat.shader = "defaultLit"
        self._body_mat.base_color = (0.75, 0.75, 0.75, 1.0)
        self._body_mat.base_roughness = 0.85

        # ── Build GUI ────────────────────────────────────────────────────────
        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window(
            "Keypoint Definition GUI", 1400, 800,
        )

        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(self.window.renderer)
        self._scene.scene.add_geometry("body", self.o3d_body, self._body_mat)

        # Camera
        bounds = self.o3d_body.get_axis_aligned_bounding_box()
        centre = bounds.get_center()
        self._scene.scene.camera.look_at(
            centre, centre + np.array([0, 0.6, 1.5]), [0, 1, 0],
        )
        self._scene.scene.camera.set_projection(
            45.0, 1.0, 0.01, 10.0, rendering.Camera.FovType.Vertical,
        )
        self._scene.scene.set_lighting(
            rendering.Open3DScene.LightingProfile.MED_SHADOWS,
            (0.577, -0.577, -0.577),
        )

        # ── Control panel ────────────────────────────────────────────────────
        self._panel = gui.ScrollableVert(4, gui.Margins(10, 10, 10, 10))

        # Marker name
        self._panel.add_child(gui.Label("Keypoint Name"))
        self._name_edit = gui.TextEdit()
        self._name_edit.text_value = "marker_0"
        self._panel.add_child(self._name_edit)

        # Joint A
        self._panel.add_child(gui.Label("Joint A (origin)"))
        self._combo_a = gui.Combobox()
        for name in SMPL_JOINT_NAMES:
            self._combo_a.add_item(name)
        self._combo_a.selected_index = 0
        self._combo_a.set_on_selection_changed(self._on_joint_a_changed)
        self._panel.add_child(self._combo_a)

        # Joint B
        self._panel.add_child(gui.Label("Joint B (direction)"))
        self._combo_b = gui.Combobox()
        self._panel.add_child(self._combo_b)
        self._on_joint_a_changed(SMPL_JOINT_NAMES[0], 0)

        # Sliders
        self._panel.add_child(gui.Label("Length % along A->B"))
        self._slider_len = gui.Slider(gui.Slider.DOUBLE)
        self._slider_len.set_limits(0.0, 1.0)
        self._slider_len.double_value = 0.3
        self._panel.add_child(self._slider_len)

        self._panel.add_child(gui.Label("Azimuth (deg)"))
        self._slider_az = gui.Slider(gui.Slider.DOUBLE)
        self._slider_az.set_limits(0.0, 360.0)
        self._slider_az.double_value = 90.0
        self._panel.add_child(self._slider_az)

        # Preview button
        btn_preview = gui.Button("Preview Marker")
        btn_preview.set_on_clicked(self._on_preview)
        self._panel.add_child(btn_preview)

        # Add button
        btn_add = gui.Button("Add Keypoint")
        btn_add.set_on_clicked(self._on_add_keypoint)
        self._panel.add_child(btn_add)

        # ── Defined Keypoints section ──
        kp_section = gui.CollapsableVert("Defined Keypoints", 4,
                                         gui.Margins(0, 4, 0, 4))

        self._list_view = gui.ListView()
        self._list_view.set_items(["(none)"])
        self._list_view.set_max_visible_items(8)
        kp_section.add_child(self._list_view)

        btn_del = gui.Button("Delete Selected Keypoint")
        btn_del.set_on_clicked(self._on_delete_last)
        kp_section.add_child(btn_del)

        self._panel.add_child(kp_section)

        # ── File I/O section ──
        io_section = gui.CollapsableVert("File I/O", 4,
                                         gui.Margins(0, 4, 0, 4))

        btn_export = gui.Button("Export YAML")
        btn_export.set_on_clicked(self._on_export)
        io_section.add_child(btn_export)

        btn_import = gui.Button("Import YAML")
        btn_import.set_on_clicked(self._on_import)
        io_section.add_child(btn_import)

        self._panel.add_child(io_section)

        # Status
        self._status_label = gui.Label("Ready")
        self._panel.add_child(self._status_label)

        # ── Layout ───────────────────────────────────────────────────────────
        self.window.add_child(self._scene)
        self.window.add_child(self._panel)
        self.window.set_on_layout(self._on_layout)

        gui.Application.instance.run()

    # ── Layout ───────────────────────────────────────────────────────────────

    def _on_layout(self, ctx):
        r = self.window.content_rect
        panel_w = 350
        self._panel.frame = gui.Rect(r.x, r.y, panel_w, r.height)
        self._scene.frame = gui.Rect(r.x + panel_w, r.y, r.width - panel_w, r.height)

    # ── Joint A changed → update Joint B neighbours ─────────────────────────

    def _on_joint_a_changed(self, _text, new_index):
        self._combo_b.clear_items()
        for j_idx in ADJACENT.get(new_index, []):
            self._combo_b.add_item(SMPL_JOINT_NAMES[j_idx])
        if self._combo_b.number_of_items > 0:
            self._combo_b.selected_index = 0

    # ── Preview (temporary sphere) ───────────────────────────────────────────

    def _on_preview(self):
        self._place_sphere("__preview", (0.9, 0.3, 0.1, 1.0))

    # ── Add keypoint ─────────────────────────────────────────────────────────

    def _on_add_keypoint(self):
        name = self._name_edit.text_value.strip()
        if not name:
            self._status_label.text = "ERROR: name cannot be empty"
            return
        if any(kp["name"] == name for kp in self.keypoints):
            self._status_label.text = f"ERROR: duplicate name '{name}'"
            return

        a_id = self._combo_a.selected_index
        b_name = self._combo_b.selected_text
        b_id = SMPL_JOINT_NAMES.index(b_name)
        length = self._slider_len.double_value
        azimuth = self._slider_az.double_value

        hit = add_custom_marker_az(
            self.tri_mesh, self.joints, a_id, b_id, length, azimuth,
        )
        if hit is None:
            self._status_label.text = "Ray missed mesh – adjust parameters"
            return

        entry = make_keypoint_entry(name, a_id, b_id, length, azimuth)
        self.keypoints.append(entry)

        # Place permanent sphere
        colour = _colour_for_index(len(self.keypoints) - 1)
        self._add_sphere(name, hit, colour, radius=0.012)

        # Remove preview
        if self._scene.scene.has_geometry("__preview"):
            self._scene.scene.remove_geometry("__preview")

        # Update list
        self._refresh_list()
        # Auto-increment name
        self._name_edit.text_value = f"marker_{len(self.keypoints)}"
        self._status_label.text = f"Added '{name}'"

    # ── Delete last ──────────────────────────────────────────────────────────

    def _on_delete_last(self):
        if not self.keypoints:
            return
        # Delete selected item if valid, otherwise delete last
        sel = self._list_view.selected_index
        if 0 <= sel < len(self.keypoints):
            removed = self.keypoints.pop(sel)
        else:
            removed = self.keypoints.pop()
        geom_name = f"kp_{removed['name']}"
        if self._scene.scene.has_geometry(geom_name):
            self._scene.scene.remove_geometry(geom_name)
        self._refresh_list()
        self._status_label.text = f"Removed '{removed['name']}'"

    # ── Export / Import ──────────────────────────────────────────────────────

    def _on_export(self):
        dlg = gui.FileDialog(gui.FileDialog.SAVE, "Export YAML", self.window.theme)
        dlg.add_filter(".yaml .yml", "YAML files")
        dlg.set_on_cancel(lambda: self.window.close_dialog())
        dlg.set_on_done(self._export_done)
        self.window.show_dialog(dlg)

    def _export_done(self, path):
        self.window.close_dialog()
        self._config["keypoints"] = list(self.keypoints)
        save_config(self._config, path)
        self._status_label.text = f"Exported {len(self.keypoints)} keypoints"

    def _on_import(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN, "Import YAML", self.window.theme)
        dlg.add_filter(".yaml .yml", "YAML files")
        dlg.set_on_cancel(lambda: self.window.close_dialog())
        dlg.set_on_done(self._import_done)
        self.window.show_dialog(dlg)

    def _import_done(self, path):
        self.window.close_dialog()
        try:
            cfg = load_config(path)
        except Exception as exc:
            self._status_label.text = f"Import error: {exc}"
            return

        # Clear existing
        for kp in self.keypoints:
            gn = f"kp_{kp['name']}"
            if self._scene.scene.has_geometry(gn):
                self._scene.scene.remove_geometry(gn)
        self.keypoints.clear()

        # Re-add
        for i, kp in enumerate(cfg["keypoints"]):
            hit = add_custom_marker_az(
                self.tri_mesh, self.joints,
                kp["joint_a_id"], kp["joint_b_id"],
                kp["length_percentage"], kp["azimuth_deg"],
            )
            if hit is not None:
                colour = _colour_for_index(i)
                self._add_sphere(kp["name"], hit, colour, radius=0.012)
            self.keypoints.append(kp)

        self._config = cfg
        self._refresh_list()
        self._status_label.text = f"Imported {len(self.keypoints)} keypoints"

    # ── helpers ──────────────────────────────────────────────────────────────

    def _place_sphere(self, geom_name: str, colour):
        a_id = self._combo_a.selected_index
        b_name = self._combo_b.selected_text
        b_id = SMPL_JOINT_NAMES.index(b_name)
        length = self._slider_len.double_value
        azimuth = self._slider_az.double_value

        hit = add_custom_marker_az(
            self.tri_mesh, self.joints, a_id, b_id, length, azimuth,
        )
        if hit is None:
            self._status_label.text = "Ray missed mesh"
            return

        if self._scene.scene.has_geometry(geom_name):
            self._scene.scene.remove_geometry(geom_name)

        self._add_sphere(geom_name, hit, colour, radius=0.015)

    def _add_sphere(self, geom_name: str, center: np.ndarray,
                    colour, radius: float = 0.012):
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sph.translate(center, relative=False)
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.base_color = colour
        real_name = geom_name if geom_name.startswith("__") else f"kp_{geom_name}"
        self._scene.scene.add_geometry(real_name, sph, mat)

    def _refresh_list(self):
        if not self.keypoints:
            self._list_view.set_items(["(none)"])
        else:
            items = [f"{i}: {kp['name']}" for i, kp in enumerate(self.keypoints)]
            self._list_view.set_items(items)
