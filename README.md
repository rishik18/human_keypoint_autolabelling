# Human Keypoint Autolabelling

This repo generates custom 2D human keypoint annotations from images by:

1. Defining mesh-surface markers on an SMPL body.
2. Fitting people in images with the vendored CameraHMR inference stack.
3. Projecting those markers into each image.
4. Exporting the result as COCO-style keypoint annotations.

The source tree is standalone. You do not need a separate CameraHMR checkout.
Runtime assets and a few Python dependencies are still external.

## Entry Points

- `python gui_define.py`
  Create or edit a YAML keypoint-definition file with an Open3D GUI.
- `python process.py --image-folder ... --keypoint-config ... --output-dir ...`
  Run batch fitting and export `output/annotations/dataset.json`.
- `python gui_verify.py --coco-json ... --image-folder ...`
  Review generated annotations with an Open3D image browser.

## What "Standalone" Means Here

- CameraHMR source is vendored under `vendor/camerahmr/`.
- Asset paths are resolved inside the repo by `src/runtime_paths.py`.
- The `smplx` Python package is still installed from pip.
- Official SMPL / SMPL-H / SMPL-X body-model files and pretrained checkpoints
  are still supplied locally under `data/` or redirected through
  `config/paths.yaml` / `HKA_*` environment variables.

## Quick Setup

See [docs/getting_started.md](D:/human_keypoint_autolabelling/docs/getting_started.md) for full details. The short version is:

1. Create a Python environment.
2. Install PyTorch and `requirements.txt`.
3. Put the required checkpoints and body-model files under `data/`.
4. Run `python tests/run_tests.py` for lightweight smoke tests.
5. Launch `gui_define.py`, `process.py`, and `gui_verify.py`.

## Docs

- [Getting Started](D:/human_keypoint_autolabelling/docs/getting_started.md)
- [Architecture](D:/human_keypoint_autolabelling/docs/architecture.md)
- [API Reference](D:/human_keypoint_autolabelling/docs/api_reference.md)
- [YAML Format](D:/human_keypoint_autolabelling/docs/yaml_format.md)
- [COCO Output Format](D:/human_keypoint_autolabelling/docs/coco_output_format.md)

## Current Limitations

- The keypoint schema is currently built around the SMPL 24-joint skeleton.
- `gui_define.py` exposes `smpl`, `smplh`, and `smplx`, but non-SMPL modes are
  only partially documented by the code. The stored keypoint definitions still
  use the SMPL 24-joint names and ids.
- The lightweight test runner covers pure modules only. It does not execute the
  full Detectron2 + CameraHMR + Open3D runtime path.
