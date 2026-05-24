"""CameraHMR integration for SMPL fitting.

Wraps the vendored CameraHMR inference stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# Patch numpy aliases before importing chumpy-dependent code
_aliases = {
    "bool": bool, "int": int, "float": float, "complex": complex,
    "object": object, "str": str, "unicode": str,
}
for _name, _target in _aliases.items():
    if not hasattr(np, _name):
        setattr(np, _name, _target)

# Ensure vendored CameraHMR packages are on sys.path
import src  # triggers path setup in src/__init__.py

from src.runtime_paths import PATH_OVERRIDE_ENV_VARS, get_runtime_paths, missing_runtime_paths

from torchvision.transforms import Normalize
from detectron2.config import LazyConfig

from core.camerahmr_model import CameraHMR
from core.constants import (
    IMAGE_SIZE,
    IMAGE_MEAN,
    IMAGE_STD,
    NUM_BETAS,
)
from core.datasets.dataset import Dataset
from core.utils import recursive_to
from core.utils.utils_detectron2 import DefaultPredictor_Lazy
from core.cam_model.fl_net import FLNet

import smplx


# ── helpers ──────────────────────────────────────────────────────────────────

def _resize_image(img: np.ndarray, target_size: int) -> Tuple[float, np.ndarray]:
    h, w = img.shape[:2]
    aspect = w / h
    if aspect > 1:
        nw, nh = target_size, int(target_size / aspect)
    else:
        nw, nh = int(target_size * aspect), target_size
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    sx = (target_size - nw) // 2
    sy = (target_size - nh) // 2
    canvas[sy:sy + nh, sx:sx + nw] = resized
    return aspect, canvas


@dataclass
class SMPLFitResult:
    """Result of SMPL fitting for a single person."""
    vertices: np.ndarray          # (V, 3)
    joints: np.ndarray            # (J, 3)
    faces: np.ndarray             # (F, 3)
    camera_translation: np.ndarray  # (3,)
    camera_intrinsics: np.ndarray   # (3, 3)
    focal_length: float
    bbox: Tuple[float, float, float, float]  # (x, y, w, h)
    smpl_params: Dict[str, Any] = field(default_factory=dict)


class SMPLFitter:
    """Detects people and fits SMPL using the CameraHMR pipeline."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        cam_model_ckpt: Optional[str] = None,
        smpl_model_path: Optional[str] = None,
        detectron_cfg: Optional[str] = None,
        detectron_ckpt: Optional[str] = None,
        detection_threshold: float = 0.25,
        device: Optional[str] = None,
    ):
        runtime_paths = get_runtime_paths({
            "camerahmr_checkpoint": checkpoint,
            "cam_model_checkpoint": cam_model_ckpt,
            "smpl_model_path": smpl_model_path,
            "detectron_config": detectron_cfg,
            "detectron_checkpoint": detectron_ckpt,
        })
        missing = missing_runtime_paths(
            runtime_paths,
            [
                "camerahmr_checkpoint",
                "cam_model_checkpoint",
                "smpl_mean_params",
                "smpl_model_path",
                "detectron_config",
                "detectron_checkpoint",
            ],
        )
        if missing:
            missing_text = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "Missing required runtime assets for SMPL fitting.\n"
                "Place the files under the repo-local data/ tree, update "
                "config/paths.yaml, or override them with these environment "
                f"variables: {', '.join(PATH_OVERRIDE_ENV_VARS.values())}\n"
                f"{missing_text}"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._normalize = Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)

        # CameraHMR model
        self._model = CameraHMR.load_from_checkpoint(
            str(runtime_paths["camerahmr_checkpoint"]),
            strict=False,
            weights_only=False,
        ).to(self.device).eval()

        # FLNet camera model
        fl_ckpt = torch.load(
            str(runtime_paths["cam_model_checkpoint"]),
            weights_only=False,
        )["state_dict"]
        self._cam_model = FLNet()
        self._cam_model.load_state_dict(fl_ckpt)
        self._cam_model.eval()

        # Detectron2 person detector
        det_cfg = LazyConfig.load(str(runtime_paths["detectron_config"]))
        det_cfg.train.init_checkpoint = str(runtime_paths["detectron_checkpoint"])
        for i in range(3):
            det_cfg.model.roi_heads.box_predictors[i].test_score_thresh = detection_threshold
        self._detector = DefaultPredictor_Lazy(det_cfg)

        # SMPL
        self._smpl = smplx.SMPLLayer(
            model_path=str(runtime_paths["smpl_model_path"]),
            num_betas=NUM_BETAS,
        ).to(self.device)

    # ── detection ────────────────────────────────────────────────────────────

    def detect_humans(
        self, image: np.ndarray, score_threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (bbox_centers (N,2), bbox_scales (N,2)) for detected people."""
        det = self._detector(image)["instances"]
        valid = (det.pred_classes == 0) & (det.scores > score_threshold)
        boxes = det.pred_boxes.tensor[valid].cpu().numpy()
        if len(boxes) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2))
        centers = (boxes[:, :2] + boxes[:, 2:4]) / 2.0
        scales = (boxes[:, 2:4] - boxes[:, :2]) / 200.0
        return centers, scales

    # ── camera intrinsics ────────────────────────────────────────────────────

    def estimate_camera_intrinsics(self, image: np.ndarray) -> np.ndarray:
        """Estimate 3x3 camera intrinsic matrix using FLNet."""
        h, w = image.shape[:2]
        _, img_resized = _resize_image(image, IMAGE_SIZE)
        img_t = np.transpose(img_resized.astype("float32"), (2, 0, 1)) / 255.0
        img_t = self._normalize(torch.from_numpy(img_t).float())
        fov, _ = self._cam_model(img_t.unsqueeze(0))
        vfov = fov[0, 1]
        fl = (h / (2 * torch.tan(vfov / 2))).item()
        return np.array(
            [[fl, 0, w / 2], [0, fl, h / 2], [0, 0, 1]], dtype=np.float32
        )

    # ── conversion helpers ───────────────────────────────────────────────────

    @staticmethod
    def _cam_crop_to_full(
        pred_cam: torch.Tensor,
        bbox_height: torch.Tensor,
        bbox_center: torch.Tensor,
        img_w: float,
        img_h: float,
        focal_length: torch.Tensor,
    ) -> torch.Tensor:
        s, tx, ty = pred_cam[:, 0], pred_cam[:, 1], pred_cam[:, 2]
        tz = 2.0 * focal_length / (bbox_height * s)
        cx = 2.0 * (bbox_center[:, 0] - img_w / 2.0) / (s * bbox_height)
        cy = 2.0 * (bbox_center[:, 1] - img_h / 2.0) / (s * bbox_height)
        return torch.stack([tx + cx, ty + cy, tz], dim=-1)

    # ── main fitting ─────────────────────────────────────────────────────────

    def fit_image(self, image: np.ndarray) -> List[SMPLFitResult]:
        """Detect all people and fit SMPL to each.

        Returns a list of SMPLFitResult, one per detected person.
        """
        centers, scales = self.detect_humans(image)
        if len(centers) == 0:
            return []

        cam_int = self.estimate_camera_intrinsics(image)
        dataset = Dataset(image, centers, scales, cam_int, False, "")
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=32, shuffle=False, num_workers=0,
        )

        results: List[SMPLFitResult] = []

        for batch in loader:
            batch = recursive_to(batch, self.device)
            img_h, img_w = batch["img_size"][0]

            with torch.no_grad():
                pred_params, pred_cam, focal = self._model(batch)

            smpl_out = self._smpl(**{k: v.float() for k, v in pred_params.items()})
            verts = smpl_out.vertices
            joints = smpl_out.joints

            cam_t = self._cam_crop_to_full(
                pred_cam,
                batch["box_size"],
                batch["box_center"],
                img_w, img_h,
                batch["cam_int"][:, 0, 0],
            )

            bs = verts.shape[0]
            for i in range(bs):
                v_np = verts[i].cpu().numpy()
                j_np = joints[i].cpu().numpy()
                ct_np = cam_t[i].cpu().numpy()
                fl_val = focal[i].item() if focal.dim() > 0 else focal.item()

                # Reconstruct bbox as (x, y, w, h)
                cx_i = batch["box_center"][i].cpu().numpy()
                s_i = batch["box_size"][i].item()
                bbox = (
                    float(cx_i[0] - s_i / 2),
                    float(cx_i[1] - s_i / 2),
                    float(s_i),
                    float(s_i),
                )

                params = {
                    k: v[i].cpu().numpy() for k, v in pred_params.items()
                }
                params["camera_translation"] = ct_np
                params["focal_length"] = fl_val

                results.append(
                    SMPLFitResult(
                        vertices=v_np,
                        joints=j_np,
                        faces=self._smpl.faces,
                        camera_translation=ct_np,
                        camera_intrinsics=cam_int,
                        focal_length=fl_val,
                        bbox=bbox,
                        smpl_params=params,
                    )
                )
        return results
