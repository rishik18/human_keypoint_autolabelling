#!/usr/bin/env python
"""Launch the keypoint definition GUI (Phase 1).

Usage
-----
    python gui_define.py [--model-folder PATH] [--model-type smpl|smplx] [--gender neutral|male|female]
"""

import argparse

from src.runtime_paths import get_runtime_paths
from gui.keypoint_definition_gui import KeypointDefinitionGUI


def main():
    runtime_paths = get_runtime_paths()
    parser = argparse.ArgumentParser(description="Define custom SMPL keypoints")
    parser.add_argument(
        "--model-folder",
        default=str(runtime_paths["smpl_model_folder"]),
        help="Path to directory containing SMPL/SMPL-X model files",
    )
    parser.add_argument(
        "--model-type",
        default="smpl",
        choices=["smpl", "smplh", "smplx"],
    )
    parser.add_argument(
        "--gender",
        default="neutral",
        choices=["neutral", "male", "female"],
    )
    args = parser.parse_args()

    KeypointDefinitionGUI(
        model_folder=args.model_folder,
        model_type=args.model_type,
        gender=args.gender,
    )


if __name__ == "__main__":
    main()
