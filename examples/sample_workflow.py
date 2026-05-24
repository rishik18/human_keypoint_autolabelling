#!/usr/bin/env python
"""End-to-end example: define markers → process images → verify.

This script demonstrates the programmatic API.  For normal usage the three
CLI tools (gui_define.py, process.py, gui_verify.py) are simpler.

Usage
-----
    python examples/sample_workflow.py --image-folder data/sample_images
"""

import argparse
import os
import sys

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.keypoint_schema import load_config
from src.logger import setup_logger
from src.smpl_fitting import SMPLFitter
from src.batch_processor import BatchProcessor


def main():
    parser = argparse.ArgumentParser(description="Sample end-to-end workflow")
    parser.add_argument("--image-folder", required=True)
    parser.add_argument(
        "--keypoint-config",
        default=os.path.join(
            os.path.dirname(__file__), "sample_config.yaml",
        ),
    )
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--save-viz", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    log = setup_logger(args.output_dir, verbose=args.verbose)

    # 1. Validate config
    cfg = load_config(args.keypoint_config)
    log.info(
        f"Loaded keypoint config '{cfg['keypoint_set_name']}' "
        f"with {len(cfg['keypoints'])} keypoints"
    )

    # 2. Initialise fitter
    log.info("Loading CameraHMR models ...")
    fitter = SMPLFitter()

    # 3. Batch-process
    processor = BatchProcessor(
        keypoint_config_path=args.keypoint_config,
        output_dir=args.output_dir,
        smpl_fitter=fitter,
        logger=log,
        save_viz=args.save_viz,
    )
    out_path = processor.process_folder(args.image_folder)
    print(f"\nAnnotations saved to: {out_path}")

    # 4. (Optional) Launch verification GUI
    launch_gui = input("Launch verification GUI? [y/N] ").strip().lower()
    if launch_gui == "y":
        from gui.verification_gui import VerificationGUI

        VerificationGUI(
            coco_json_path=out_path,
            image_folder=args.image_folder,
        )


if __name__ == "__main__":
    main()
