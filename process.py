#!/usr/bin/env python
"""Batch-process a folder of images and generate COCO keypoint annotations.

Usage
-----
    python process.py \\
        --image-folder data/images \\
        --keypoint-config config/my_markers.yaml \\
        --output-dir output \\
        [--save-viz] \\
        [--verbose]
"""

import argparse
import sys

from src.logger import setup_logger
from src.smpl_fitting import SMPLFitter
from src.batch_processor import BatchProcessor


def main():
    parser = argparse.ArgumentParser(
        description="Auto-label custom keypoints on images using CameraHMR",
    )
    parser.add_argument(
        "--image-folder", required=True,
        help="Directory containing input images",
    )
    parser.add_argument(
        "--keypoint-config", required=True,
        help="Path to YAML keypoint definition file",
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Directory for annotations, visualisations, logs",
    )
    parser.add_argument(
        "--save-viz", action="store_true",
        help="Save visualisation images with overlaid keypoints",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable info-level logging to file and stderr",
    )
    parser.add_argument(
        "--device", default=None, choices=["cuda", "cpu"],
        help="Compute device (default: auto-detect)",
    )
    parser.add_argument(
        "--detection-threshold", type=float, default=0.25,
        help="Detectron2 person-detection score threshold",
    )
    args = parser.parse_args()

    log = setup_logger(args.output_dir, verbose=args.verbose)

    log.info("Initialising SMPL fitter (this may take a moment) ...")
    fitter = SMPLFitter(
        device=args.device,
        detection_threshold=args.detection_threshold,
    )

    processor = BatchProcessor(
        keypoint_config_path=args.keypoint_config,
        output_dir=args.output_dir,
        smpl_fitter=fitter,
        logger=log,
        save_viz=args.save_viz,
    )

    out_json = processor.process_folder(args.image_folder)
    print(f"\nAnnotations saved to: {out_json}")


if __name__ == "__main__":
    main()
