# API Reference

This document covers the main scripts and the public modules used by them.

## Entry-Point Scripts

### `gui_define.py`

Launches the Open3D keypoint-definition GUI.

Main CLI options:

- `--model-folder`
- `--model-type {smpl,smplh,smplx}`
- `--gender {neutral,male,female}`

### `process.py`

Runs the batch-processing pipeline.

Main CLI options:

- `--image-folder`
- `--keypoint-config`
- `--output-dir`
- `--save-viz`
- `--verbose`
- `--device {cuda,cpu}`
- `--detection-threshold`

### `gui_verify.py`

Launches the Open3D verification GUI.

Main CLI options:

- `--coco-json`
- `--image-folder`

## `src.keypoint_schema`

Helpers for YAML keypoint configs.

### Constants

- `SMPL_JOINT_NAMES`
  The shared 24-joint SMPL name list.
- `SMPL_EDGES`
  Undirected edges for that joint graph.
- `ADJACENT`
  Joint adjacency derived from `SMPL_EDGES`.

### Functions

- `joint_name_to_id(name: str) -> int`
  Convert an SMPL joint name to its numeric id.
- `joint_id_to_name(jid: int) -> str`
  Convert a numeric joint id back to its SMPL joint name.
- `make_keypoint_entry(name, joint_a, joint_b, length_percentage, azimuth_deg) -> dict`
  Create one keypoint-definition entry with numeric ids and human-readable names.
- `new_config(keypoint_set_name="custom_markers", description="", model_type="smpl") -> dict`
  Return an empty config dictionary.
- `validate_config(cfg: dict) -> List[str]`
  Performs lightweight validation on required fields and duplicate names.
- `save_config(cfg, filepath) -> None`
  Save a config to YAML.
- `load_config(filepath) -> dict`
  Load YAML and run `validate_config()`.

## `src.marker_placement`

Ray-cast marker placement on a fitted mesh.

- `add_custom_marker_az(mesh_trimesh, joints, joint_id_a, joint_id_b, length_percentage, azimuth_deg) -> np.ndarray | None`
  Build a local frame from joint A toward joint B and cast a ray to the mesh.
- `compute_markers_from_config(vertices, joints, faces, keypoint_config) -> Dict[str, Optional[np.ndarray]]`
  Compute one marker position per keypoint definition.

## `src.smpl_fitting`

CameraHMR-based SMPL fitting.

### `SMPLFitResult`

Dataclass returned per detected person with:

- `vertices`
- `joints`
- `faces`
- `camera_translation`
- `camera_intrinsics`
- `focal_length`
- `bbox`
- `smpl_params`

### `SMPLFitter`

```python
SMPLFitter(
    checkpoint=None,
    cam_model_ckpt=None,
    smpl_model_path=None,
    detectron_cfg=None,
    detectron_ckpt=None,
    detection_threshold=0.25,
    device=None,
)
```

Path arguments are resolved through `src.runtime_paths`.

Methods:

- `detect_humans(image, score_threshold=0.5) -> Tuple[np.ndarray, np.ndarray]`
  Return bounding-box centers and scales for person detections.
- `estimate_camera_intrinsics(image) -> np.ndarray`
  Estimate a `3x3` intrinsics matrix with FLNet.
- `fit_image(image) -> List[SMPLFitResult]`
  Detect people and fit SMPL for each one.

## `src.projection`

3D to 2D projection and visibility classification.

- `perspective_projection(points_3d, camera_translation, camera_intrinsics) -> np.ndarray`
- `check_visibility(marker_3d, vertices, faces, camera_translation, camera_intrinsics, image_width, image_height) -> int`
- `project_markers_to_2d(markers_3d, vertices, faces, camera_translation, camera_intrinsics, image_width, image_height) -> Dict[str, Tuple[float, float, int]]`

Visibility codes:

- `0` unlabeled
- `1` occluded
- `2` visible

## `src.coco_exporter`

COCO-style dataset writer.

### `COCOAnnotator`

```python
COCOAnnotator(keypoint_names: List[str], keypoint_config_path: str = "")
```

Methods:

- `add_image(image_id, file_name, width, height) -> None`
- `add_annotation(image_id, person_id, keypoints_2d, bbox, smpl_params=None) -> int`
- `to_dict() -> dict`
- `save(filepath) -> None`
- `load(filepath) -> COCOAnnotator`

Properties:

- `num_images`
- `num_annotations`

Notes:

- keypoints are flattened in category order
- `num_keypoints` counts entries with `v > 0`
- `smpl_params` is optional extra metadata, not standard COCO

## `src.batch_processor`

Folder-to-dataset pipeline.

### `BatchProcessor`

```python
BatchProcessor(
    keypoint_config_path: str,
    output_dir: str,
    smpl_fitter: SMPLFitter,
    logger: Any,
    save_viz: bool = False,
)
```

Main method:

- `process_folder(image_folder: str) -> str`
  Process all supported images in the given folder and return the output JSON path.

Behavior notes:

- discovery is not recursive
- supported formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`
- images with no detections are still registered in the COCO `images` list

## `src.visualization`

Overlay drawing utilities.

- `draw_keypoints_on_image(image, keypoints, *, person_id=None, show_labels=True, radius=4, font_scale=0.4) -> np.ndarray`
- `draw_bbox(image, bbox, person_id=None, colour=(0, 255, 0)) -> np.ndarray`
- `create_annotation_overlay(image, annotations, keypoint_names, show_labels=True) -> np.ndarray`
- `save_visualization(image, output_path) -> None`

## `src.logger`

Log setup helper.

- `setup_logger(output_dir, verbose=False, log_name=None)`

Creates `<output_dir>/logs/` and configures `loguru` sinks:

- `error_<timestamp>.log` always
- `info_<timestamp>.log` when `verbose=True`

## `src.runtime_paths`

Repo-local runtime asset resolver.

- `get_runtime_paths(overrides=None) -> Dict[str, Path]`
  Resolve paths from explicit overrides, environment, `config/paths.yaml`, and repo defaults.
- `missing_runtime_paths(paths, required_keys) -> List[Path]`
  Return the subset of resolved paths that do not exist.

Important path keys include:

- `camerahmr_checkpoint`
- `cam_model_checkpoint`
- `detectron_checkpoint`
- `detectron_config`
- `smpl_mean_params`
- `smpl_model_path`
- `smpl_model_folder`

## GUI Classes

### `gui.keypoint_definition_gui.KeypointDefinitionGUI`

Interactive Open3D application for creating YAML keypoint configs. It loads a
body model with `smplx.create()`, computes marker previews with
`src.marker_placement.add_custom_marker_az()`, and imports or exports YAML with
`src.keypoint_schema`.

### `gui.verification_gui.VerificationGUI`

Interactive Open3D application for browsing the COCO JSON output. It groups
annotations by image, renders overlays with `src.visualization`, and can save
the current view to disk.
