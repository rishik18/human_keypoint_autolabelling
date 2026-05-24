"""Project bootstrap helpers."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
VENDORED_CAMERAHMR_ROOT = REPO_ROOT / "vendor" / "camerahmr"


# Keep CameraHMR's original top-level package names (`core`, `common`) working
# without requiring a sibling checkout.
if VENDORED_CAMERAHMR_ROOT.is_dir():
    vendor_path = str(VENDORED_CAMERAHMR_ROOT)
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
