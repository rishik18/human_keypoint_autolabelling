# Runtime Assets

This repo is standalone with respect to source code, but it still needs model
assets and checkpoints at runtime.

Batch processing requires these files by default:

- `data/pretrained-models/camerahmr_checkpoint_cleaned.ckpt`
- `data/pretrained-models/cam_model_cleaned.ckpt`
- `data/pretrained-models/model_final_f05665.pkl`
- `data/smpl_mean_params.npz`
- `data/models/SMPL/SMPL_NEUTRAL.pkl`

The keypoint-definition GUI also expects the official SMPL / SMPL-H / SMPL-X
model folder layout under:

- `data/models/`

You can relocate any of these paths in `config/paths.yaml` or with the
`HKA_*` environment variables defined in `src/runtime_paths.py`.
