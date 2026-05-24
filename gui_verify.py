#!/usr/bin/env python
"""Launch the annotation verification GUI (Phase 2).

Usage
-----
    python gui_verify.py \\
        --coco-json output/annotations/dataset.json \\
        --image-folder data/images
"""

import argparse

from gui.verification_gui import VerificationGUI


def main():
    parser = argparse.ArgumentParser(
        description="Visually inspect auto-generated keypoint annotations",
    )
    parser.add_argument(
        "--coco-json", required=True,
        help="Path to COCO-format annotation JSON",
    )
    parser.add_argument(
        "--image-folder", required=True,
        help="Directory containing the annotated images",
    )
    args = parser.parse_args()

    VerificationGUI(
        coco_json_path=args.coco_json,
        image_folder=args.image_folder,
    )


if __name__ == "__main__":
    main()
