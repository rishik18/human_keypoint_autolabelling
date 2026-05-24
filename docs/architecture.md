# Architecture

## System Overview

The project is split into three operator-facing phases:

1. `gui_define.py`
   Launches `gui.keypoint_definition_gui.KeypointDefinitionGUI` to create or
   edit a YAML keypoint definition.
2. `process.py`
   Instantiates `src.smpl_fitting.SMPLFitter` and `src.batch_processor.BatchProcessor`
   to batch-process a flat folder of images into COCO-style annotations.
3. `gui_verify.py`
   Launches `gui.verification_gui.VerificationGUI` to review the generated
   overlays and dataset-level visibility stats.

## Main Modules

### Keypoint definition path

- `gui/keypoint_definition_gui.py`
  Open3D GUI for interactive marker definition.
- `src/keypoint_schema.py`
  YAML schema helpers, joint-name lookup, config save/load, and the SMPL 24-joint
  adjacency list used by the GUI.
- `src/marker_placement.py`
  Ray-casts a marker from a joint-relative local frame onto the mesh surface.

### Batch processing path

- `src/smpl_fitting.py`
  Wraps vendored CameraHMR, Detectron2, FLNet, and `smplx.SMPLLayer`.
- `src/batch_processor.py`
  Discovers images, runs fitting, computes markers, projects to 2D, writes COCO,
  and optionally saves visualizations.
- `src/projection.py`
  Perspective projection and visibility classification.
- `src/coco_exporter.py`
  COCO JSON accumulation and serialization.
- `src/visualization.py`
  Overlay rendering for saved visualizations and the verification GUI.
- `src/logger.py`
  `loguru` logger setup for `process.py`.

### Verification path

- `gui/verification_gui.py`
  Loads the COCO JSON directly with `json.load`, groups annotations by image,
  renders overlays with `src.visualization.create_annotation_overlay`, and
  exposes simple navigation and export controls.

## Runtime Data Flow

For each image processed by `process.py`:

1. Detectron2 finds person boxes.
2. FLNet estimates focal length / camera intrinsics.
3. CameraHMR predicts SMPL parameters per detection.
4. `smplx.SMPLLayer` produces vertices and joints.
5. `src.marker_placement.compute_markers_from_config()` computes 3D mesh-surface
   marker positions.
6. `src.projection.project_markers_to_2d()` projects those markers to pixels and
   assigns COCO visibility flags.
7. `src.coco_exporter.COCOAnnotator` writes the result into a single dataset JSON.

## Dependencies and Bootstrap

### Vendored source

CameraHMR source is vendored under `vendor/camerahmr/`.
`src/__init__.py` prepends that directory to `sys.path` so CameraHMR's original
top-level imports such as `core.*` and `common.*` continue to work.

### External Python dependencies

The repo still installs these externally:

- `smplx`
- PyTorch / torchvision
- Detectron2
- Open3D
- trimesh
- OpenCV and other Python runtime packages from `requirements.txt`

## Runtime Asset Resolution

`src.runtime_paths` resolves checkpoints and model files in this order:

1. explicit function overrides
2. `HKA_*` environment variables
3. `config/paths.yaml`
4. repo-local defaults under `data/`

The current inference path requires:

- CameraHMR checkpoint
- FLNet checkpoint
- Detectron2 checkpoint
- Detectron2 config
- SMPL mean parameters
- SMPL model file

The same resolver also defines optional paths for vendored training and
evaluation utilities.

## Output Layout

`process.py` writes:

- `output/annotations/dataset.json`
- `output/visualizations/*_viz.jpg` when `--save-viz` is enabled
- `output/logs/error_<timestamp>.log`
- `output/logs/info_<timestamp>.log` when `--verbose` is enabled

## Visibility Rules

`src.projection.check_visibility()` classifies each keypoint as:

- `0`
  marker was `None` or projected outside the image bounds
- `1`
  self-occluded by another mesh surface along the camera ray
- `2`
  visible

The self-occlusion check uses a 5 mm tolerance when comparing the closest mesh
intersection to the marker distance.

## Current Limitations

- The keypoint schema is SMPL-24 based. `model_type` is stored in configs, but
  the shared joint-name list and adjacency graph are still the SMPL 24-joint set.
- `gui_define.py` exposes `smpl`, `smplh`, and `smplx`, but the downstream YAML
  schema and batch-processing path are still centered on SMPL joint ids.
- The lightweight tests do not cover the full inference runtime.
