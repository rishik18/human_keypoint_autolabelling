# COCO Output Format

`process.py` writes a single COCO-style JSON file at:

```text
output/annotations/dataset.json
```

The structure follows the standard COCO keypoint layout with one project-specific
extension: optional `smpl_params` metadata on each annotation.

## Top-Level Structure

```json
{
  "info": {},
  "images": [],
  "annotations": [],
  "categories": []
}
```

## `info`

Example:

```json
{
  "description": "Auto-labeled custom keypoints",
  "version": "1.0",
  "year": 2026,
  "date_created": "2026-03-23T10:15:00.000000",
  "keypoint_config": "config/my_markers.yaml"
}
```

Notes:

- `year` and `date_created` are generated at save time
- `keypoint_config` stores the path that was passed to `COCOAnnotator`

## `images`

One entry is written for every discovered input image, even if that image
contains no detected people.

Example:

```json
{
  "id": 1,
  "file_name": "frame_001.jpg",
  "width": 1920,
  "height": 1080
}
```

Notes:

- `file_name` is stored as the image basename, not the full source path
- `image_id` values start at `1` in processing order

## `annotations`

One entry is written per detected person.

Example:

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 1,
  "person_id": 0,
  "keypoints": [x1, y1, v1, x2, y2, v2],
  "num_keypoints": 2,
  "bbox": [x, y, w, h],
  "area": 180000.0,
  "iscrowd": 0,
  "smpl_params": {
    "global_orient": [...],
    "body_pose": [...],
    "betas": [...],
    "camera_translation": [...],
    "focal_length": 917.3
  }
}
```

Notes:

- `person_id` is zero-based within each image
- `bbox` is stored as `[x, y, w, h]`
- `area` is computed as `w * h`
- `num_keypoints` counts keypoints with `v > 0`

## Keypoint Encoding

`keypoints` is a flat array:

```text
[x1, y1, v1, x2, y2, v2, ...]
```

The ordering comes from `categories[0].keypoints`.

If a keypoint is missing from the internal marker dictionary, the exporter writes:

```text
0, 0, 0
```

## Visibility Flags

| Value | Meaning | Source condition |
|------|---------|------------------|
| `0` | unlabeled | ray missed the mesh or the projected point fell outside the image |
| `1` | occluded | another mesh surface lies in front of the marker along the camera ray |
| `2` | visible | marker was projected and passed the occlusion test |

## `smpl_params`

`smpl_params` is optional and is not part of standard COCO. It is included when
`BatchProcessor` receives SMPL results from `SMPLFitter`.

Arrays and tensors are converted to JSON lists during export.

## `categories`

The exporter writes a single category:

```json
{
  "id": 1,
  "name": "person",
  "supercategory": "person",
  "keypoints": ["kp_a", "kp_b"],
  "skeleton": []
}
```

Notes:

- the category name is always `person`
- `skeleton` is currently an empty list

## Loading the Output

### With `pycocotools`

```python
from pycocotools.coco import COCO

coco = COCO("output/annotations/dataset.json")
img_ids = coco.getImgIds()
ann_ids = coco.getAnnIds(imgIds=img_ids[0])
anns = coco.loadAnns(ann_ids)
```

### With the built-in helper

```python
from src.coco_exporter import COCOAnnotator

dataset = COCOAnnotator.load("output/annotations/dataset.json")
print(dataset.num_images, dataset.num_annotations)
```
