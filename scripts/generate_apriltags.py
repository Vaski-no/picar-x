#!/usr/bin/env python3
"""Generate printable AprilTag 36h11 baseboard markers for your Dreame rooms.

Run on the Raspberry Pi (requires ``python3-opencv``) to produce individual PNG
markers sized ~5-6 cm when printed at 300 DPI, one for Goomba's dock (ID 0) and
one per active patrol room from ``camera.goomba_map``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picarx_patrol.dreame_map import load_apartment_map_from_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate printable AprilTag 36h11 markers for PiCar-X rooms")
    parser.add_argument(
        "--map-json",
        type=Path,
        default=ROOT / "config" / "goomba_map_sample.json",
        help="Path to Dreame map attributes JSON (default: config/goomba_map_sample.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "apriltags",
        help="Output directory for printable PNG tags",
    )
    parser.add_argument("--size-px", type=int, default=600, help="Tag image size in pixels (600 px ~= 5 cm @ 300 DPI)")
    args = parser.parse_args()

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        print("Error: OpenCV with aruco support is required. Install with: sudo apt install python3-opencv")
        sys.exit(1)

    apartment = load_apartment_map_from_file(args.map_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    for tag_id, anchor in sorted(apartment.tag_anchors.items()):
        tag_img = cv2.aruco.generateImageMarker(aruco_dict, tag_id, args.size_px)
        border = 90
        canvas = np.full((args.size_px + border * 2 + 50, args.size_px + border * 2), 255, dtype=np.uint8)
        canvas[border : border + args.size_px, border : border + args.size_px] = tag_img
        label = f"Tag #{tag_id} - {anchor.room_name}"
        cv2.putText(
            canvas,
            label,
            (border, args.size_px + border + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            0,
            2,
        )
        safe_name = anchor.room_name.lower().replace(" ", "_")
        out_file = args.out_dir / f"apriltag_{tag_id:02d}_{safe_name}.png"
        cv2.imwrite(str(out_file), canvas)
        print(f"Wrote {out_file} ({anchor.description})")


if __name__ == "__main__":
    main()
