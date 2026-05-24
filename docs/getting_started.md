# Getting Started

## Prerequisites

- Windows 10/11
- Python 3.10 recommended
- NVIDIA GPU with CUDA support recommended for usable inference speed
- Local copies of the required checkpoints and body-model files

This repo is standalone for source code. The CameraHMR runtime code is vendored
under `vendor/camerahmr/`, so a separate CameraHMR checkout is no longer
required.

Two things are still external:

- The `smplx` Python package is installed from pip.
- Runtime assets such as checkpoints and official SMPL-family model files must
  be supplied locally.

## Installation

### 1. Create an environment

```bash
conda create -n autolabel python=3.10
conda activate autolabel
```

### 2. Install PyTorch

Match PyTorch, CUDA, and Detectron2 to your machine. The repo was prepared with
the following example install in mind:

```bash
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install project dependencies

```bash
cd D:\human_keypoint_autolabelling
pip install -r requirements.txt
```

`requirements.txt` includes:

- repo-local runtime dependencies such as `trimesh`, `open3d`, `opencv-python`,
  and `pyyaml`
- the pip-installed `smplx` package
- Detectron2 from GitHub

## Runtime Assets

### Required for the current inference pipeline

By default, `process.py` and `src.smpl_fitting.SMPLFitter` expect:

```text
data/
  pretrained-models/
    cam_model_cleaned.ckpt
    camerahmr_checkpoint_cleaned.ckpt
    model_final_f05665.pkl
  smpl_mean_params.npz
  models/
    SMPL/
      SMPL_NEUTRAL.pkl
```

### Required for the definition GUI

`gui_define.py` expects an official SMPL-family model folder under:

```text
data/models/
```

That folder can contain SMPL, SMPL-H, and SMPL-X model files, depending on what
you want to load in the GUI.

### Optional for vendored training and eval utilities

`config/paths.yaml` and `src/runtime_paths.py` also define optional paths under
`data/train-eval-utils/`. Those are not required by the main batch-inference
path described in this repo, but some vendored CameraHMR training and evaluation
modules still reference them.

## Overriding Asset Paths

Asset resolution order is:

1. explicit function overrides
2. `HKA_*` environment variables
3. `config/paths.yaml`
4. repo-local defaults under `data/`

Common overrides include:

- `HKA_CAMERAHMR_CHECKPOINT`
- `HKA_CAM_MODEL_CHECKPOINT`
- `HKA_DETECTRON_CHECKPOINT`
- `HKA_DETECTRON_CONFIG`
- `HKA_SMPL_MEAN_PARAMS`
- `HKA_SMPL_MODEL_PATH`
- `HKA_SMPL_MODEL_FOLDER`

Values in `config/paths.yaml` can be absolute paths or paths relative to the
repo root.

## Verify the Environment

Run the lightweight test suite:

```bash
python tests/run_tests.py
```

If the environment is set up correctly, you should see `ALL TESTS PASSED`.

These tests cover the pure utility modules. They do not exercise the full
Detectron2 + CameraHMR + Open3D runtime path.

## Workflow

### Phase 1: Define custom keypoints

```bash
python gui_define.py
```

This launches an Open3D GUI where you can:

1. choose Joint A and Joint B
2. adjust `Length %` and `Azimuth`
3. preview the marker
4. add it to the current config
5. export the config to YAML

Notes:

- the GUI exposes `--model-type smpl|smplh|smplx`
- the stored keypoint schema still uses the SMPL 24-joint names and ids
- in practice, the YAML format and downstream batch pipeline are still centered
  on the SMPL joint layout

### Phase 2: Batch-process images

```bash
python process.py \
    --image-folder data/my_images \
    --keypoint-config config/my_markers.yaml \
    --output-dir output
```

Optional flags:

| Flag | Effect |
|------|--------|
| `--save-viz` | Save overlay images to `output/visualizations/` |
| `--verbose` | Save INFO logs and echo INFO to stderr |
| `--device cpu` | Force CPU inference |
| `--detection-threshold 0.5` | Raise Detectron2 person score threshold |

Outputs:

- `output/annotations/dataset.json`
- `output/visualizations/*_viz.jpg` when `--save-viz` is enabled
- `output/logs/`

Notes:

- image discovery is not recursive; the processor scans only the specified
  folder
- supported image formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`,
  and `.webp`

### Phase 3: Verify annotations

```bash
python gui_verify.py \
    --coco-json output/annotations/dataset.json \
    --image-folder data/my_images
```

The verification GUI lets you:

- move between images
- jump to an image index
- toggle text labels
- save the current overlay view
- inspect dataset-level visibility counts

Visibility colours:

| Colour | Meaning | COCO `v` |
|--------|---------|----------|
| Green | Visible | 2 |
| Yellow | Occluded | 1 |
| Red | Unlabeled | 0 |
