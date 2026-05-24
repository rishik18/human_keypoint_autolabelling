# Keypoint YAML Format

Custom keypoints are stored in a YAML file created by `gui_define.py` and
consumed by `process.py`.

## Example

```yaml
keypoint_set_name: "my_markers"
description: "Markers for an example study"
model_type: "smpl"
created_date: "2026-03-23"

keypoints:
  - name: "right_wrist_dorsal"
    joint_a: "right_wrist"
    joint_a_id: 21
    joint_b: "right_elbow"
    joint_b_id: 19
    length_percentage: 0.05
    azimuth_deg: 0.0
```

## Top-Level Fields

| Field | Type | Required | Notes |
|------|------|----------|-------|
| `keypoint_set_name` | string | no | Short label for the config |
| `description` | string | no | Free-form description |
| `model_type` | string | no | Metadata describing the body model |
| `created_date` | string | no | ISO date string |
| `keypoints` | list | yes | List of keypoint definitions |

## Keypoint Entry Fields

| Field | Type | Required by loader | Notes |
|------|------|--------------------|-------|
| `name` | string | yes | Must be unique within the config |
| `joint_a` | string | no | Human-readable joint name |
| `joint_a_id` | int | yes | Numeric joint id |
| `joint_b` | string | no | Human-readable joint name |
| `joint_b_id` | int | yes | Numeric joint id |
| `length_percentage` | float | yes | Intended range is `0.0` to `1.0` |
| `azimuth_deg` | float | yes | Intended range is `0.0` to `360.0` |

## Current Joint Schema

The shared joint-name list in `src.keypoint_schema` is currently the SMPL
24-joint layout:

| ID | Name | ID | Name |
|----|------|----|------|
| 0 | pelvis | 12 | neck |
| 1 | left_hip | 13 | left_collar |
| 2 | right_hip | 14 | right_collar |
| 3 | spine1 | 15 | head |
| 4 | left_knee | 16 | left_shoulder |
| 5 | right_knee | 17 | right_shoulder |
| 6 | spine2 | 18 | left_elbow |
| 7 | left_ankle | 19 | right_elbow |
| 8 | right_ankle | 20 | left_wrist |
| 9 | spine3 | 21 | right_wrist |
| 10 | left_foot | 22 | left_hand |
| 11 | right_foot | 23 | right_hand |

`model_type` can record `smpl`, `smplh`, or `smplx`, but the stored keypoint
definitions still use this SMPL-24 joint name and id scheme.

## What the GUI Enforces

`gui_define.py` and `gui/keypoint_definition_gui.py` help keep configs sane:

- Joint names come from the SMPL 24-joint list.
- Joint B is limited to the adjacency list derived from the SMPL skeleton.
- `length_percentage` is limited to `0.0` to `1.0`.
- `azimuth_deg` is limited to `0.0` to `360.0`.

## What the YAML Loader Actually Validates

`src.keypoint_schema.validate_config()` performs lightweight checks only:

- `keypoints` must exist and be a list
- each keypoint must contain `name`, `joint_a_id`, `joint_b_id`,
  `length_percentage`, and `azimuth_deg`
- keypoint names must be unique

It does not currently re-check:

- whether joint ids are in range
- whether `joint_a` and `joint_b` names match the ids
- whether Joint B is adjacent to Joint A
- whether `length_percentage` and `azimuth_deg` are within their intended ranges

Those stronger checks happen when using `make_keypoint_entry()` or the GUI, not
when loading arbitrary YAML from disk.

## Marker Placement Semantics

For each keypoint entry:

1. A local frame is built at Joint A with the A-to-B vector as the local Y axis.
2. The ray origin is placed at:
   `A + length_percentage * (B - A)`
3. The azimuth is applied in the perpendicular local X-Z plane.
4. A ray is cast against the mesh with trimesh.
5. The first hit becomes the marker position.

If the ray misses the mesh, the marker is stored as `None`. Downstream, that
becomes a COCO visibility value of `0`.
