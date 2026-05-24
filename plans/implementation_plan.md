# Human Keypoint Autolabelling - Implementation Plan

## Overview
A system for defining custom anatomical keypoints on SMPL meshes via an interactive GUI, then batch-projecting them onto 2D images using CameraHMR SMPL fitting. Output is COCO format annotations.

## Project Structure

```
D:\human_keypoint_autolabelling\
├── src/
│   ├── __init__.py
│   ├── keypoint_schema.py       # YAML I/O and validation
│   ├── marker_placement.py      # 3D marker computation (ray-cast)
│   ├── smpl_fitting.py          # CameraHMR integration
│   ├── projection.py            # 3D→2D projection + visibility
│   ├── coco_exporter.py         # COCO format export
│   ├── logger.py                # Logging utilities
│   ├── batch_processor.py       # Batch processing pipeline
│   └── visualization.py         # Drawing utilities
│
├── gui/
│   ├── __init__.py
│   ├── keypoint_definition_gui.py  # Phase 1: Define keypoints on SMPL
│   └── verification_gui.py         # Phase 2: Verify annotations on images
│
├── config/
│   ├── default_config.yaml      # Default processing config
│   └── paths.yaml               # Model/data paths
│
├── examples/
│   ├── sample_config.yaml       # Example keypoint config
│   └── sample_workflow.py       # End-to-end example
│
├── data/
│   └── sample_images/           # Test images
│
├── output/
│   ├── annotations/             # Generated COCO JSONs
│   ├── visualizations/          # Optional viz images
│   └── logs/                    # Log files
│
├── tests/
│   └── test_*.py                # Unit tests
│
├── gui_define.py               # Launch definition GUI
├── process.py                   # CLI for batch processing
├── gui_verify.py               # Launch verification GUI
├── requirements.txt
└── README.md
```

## Workflow

### Phase 1: Keypoint Definition (One-time per keypoint set)
```
$ python gui_define.py [--model-folder PATH] [--model-type smpl|smplx]
```
1. Load SMPL mesh in Open3D 3D viewer
2. Interactively place markers:
   - Select Joint A (origin) and Joint B (direction)
   - Adjust length % and azimuth angle
   - Name the keypoint
3. Export → YAML config file

### Phase 2: Batch Autolabeling
```
$ python process.py \
    --image-folder PATH \
    --keypoint-config config.yaml \
    --output-dir PATH \
    [--save-viz] [--verbose]
```
For each image:
1. Detect all people (Detectron2 from CameraHMR)
2. For each person:
   a. Fit SMPL via CameraHMR
   b. Refine with CamSMPLify (accurate camera)
   c. Compute 3D markers from YAML config
   d. Project to 2D with visibility checks
3. Save single COCO JSON for entire folder

### Phase 3: Verification
```
$ python gui_verify.py \
    --coco-json output/annotations/dataset.json \
    --image-folder PATH
```
Browse annotated images, inspect keypoints, view statistics.

## YAML Keypoint Config Format

```yaml
keypoint_set_name: "custom_markers"
description: "Custom anatomical markers"
model_type: "smpl"
created_date: "2025-03-17"

keypoints:
  - name: "right_wrist_dorsal"
    joint_a: "right_wrist"
    joint_a_id: 21
    joint_b: "right_elbow"
    joint_b_id: 19
    length_percentage: 0.05
    azimuth_deg: 0.0

  - name: "right_wrist_radial"
    joint_a: "right_wrist"
    joint_a_id: 21
    joint_b: "right_hand"
    joint_b_id: 23
    length_percentage: 0.1
    azimuth_deg: 90.0
```

## COCO Output Format

```json
{
  "info": {
    "description": "Auto-labeled custom keypoints",
    "version": "1.0",
    "keypoint_config": "config.yaml"
  },
  "images": [
    {"id": 1, "file_name": "img1.jpg", "width": 1920, "height": 1080}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "person_id": 0,
      "keypoints": [x1,y1,v1, x2,y2,v2, ...],
      "num_keypoints": 15,
      "bbox": [x, y, w, h],
      "area": 180000,
      "iscrowd": 0,
      "smpl_params": {"pose": [...], "betas": [...], "camera_translation": [...], "focal_length": 917.3}
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "person",
      "keypoints": ["right_wrist_dorsal", "right_wrist_radial", ...],
      "skeleton": []
    }
  ]
}
```

## Visibility Determination (COCO standard)
- v=2: Visible (ray hits mesh, projects inside image, not self-occluded)
- v=1: Occluded (ray hits mesh, projects inside image, but self-occluded)
- v=0: Unlabeled (ray miss OR out of image bounds)

Algorithm:
1. Ray-cast miss → v=0
2. Project to 2D, out of image bounds → v=0
3. Self-occlusion ray test (camera → marker, check intersections) → v=1 if occluded
4. Otherwise → v=2

## External Repo Integration

### CameraHMR (D:\Repos\CLIP_to_CameraHMR_migration)
- mesh_estimator.HumanMeshEstimator (main fitting)
- core.camerahmr_model.CameraHMR (model)
- core.cam_model.fl_net.FLNet (focal length)
- core.utils.utils_detectron2 (person detection)
- CamSMPLify.cam_smplify.SMPLify (SMPL refinement)

### SMPLx (D:\smplx-main)
- smplx.create() (model loading)
- Ray-casting approach from demo_gui.py
- Joint name mappings

## Logging
- Error logs: Always saved to output/logs/error_{timestamp}.log
- Info logs: Optional (--verbose flag), saved to output/logs/info_{timestamp}.log
- Progress: tqdm progress bars during processing

## Implementation Tasks (ordered)

1. Project structure and environment setup
2. YAML schema and I/O module
3. Keypoint definition GUI (Phase 1)
4. 3D marker placement module
5. CameraHMR integration module
6. 2D projection module
7. COCO format export module
8. Logging system
9. Batch processing pipeline
10. Verification GUI (Phase 2)
11. Visualization utilities
12. CLI interfaces
13. Configuration and documentation
14. Example workflow and test data
15. Integration testing and debugging
