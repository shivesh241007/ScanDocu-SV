"""Entry point for the CLI and/or web server.

Wires input sources -> scanner.scan_document -> output. Holds no image-processing logic.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from scanner import FILTERS, detect_page, scan_document
from sources import from_file, from_webcam

WINDOW_NAME = "ScanDocu"
SPACE_KEY = 32
ESC_KEY = 27
GUIDE_MARGIN_RATIO = 0.08
GUIDE_COLOR = (0, 255, 0)
GUIDE_THICKNESS = 1
GUIDE_TEXT = "Fit the page inside the box"
GUIDE_TEXT_SCALE = 0.6
NO_PAGE_TEXT = "No page detected - move back and fit the page in the box"
WARNING_COLOR = (0, 0, 255)
WARNING_HOLD_MS = 700


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan a document photo from a file or a webcam."
    )
    parser.add_argument(
        "--source",
        choices=("file", "webcam"),
        default="file",
        help="Where the image comes from (default: file).",
    )
    parser.add_argument("--input", help="Path to the input image (file source).")
    parser.add_argument("--output", required=True, help="Path to write the scanned image.")
    parser.add_argument(
        "--filter",
        default="bw",
        dest="mode",
        choices=sorted(FILTERS),
        help="Filter mode (default: bw).",
    )
    return parser.parse_args(argv)


def save_image(image: np.ndarray, path: Path) -> None:
    """Write *image* to *path*, creating parent folders as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise SystemExit(f"Could not write image: {path}")
    print(f"Saved {path}")


def draw_guide(frame: np.ndarray) -> np.ndarray:
    """Draw the capture guide and instruction on a preview frame."""
    height, width = frame.shape[:2]
    margin_x = int(width * GUIDE_MARGIN_RATIO)
    margin_y = int(height * GUIDE_MARGIN_RATIO)
    top_left = (margin_x, margin_y)
    bottom_right = (width - margin_x, height - margin_y)
    cv2.rectangle(frame, top_left, bottom_right, GUIDE_COLOR, GUIDE_THICKNESS)
    text_origin = (margin_x, max(margin_y - 10, 20))
    cv2.putText(
        frame,
        GUIDE_TEXT,
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        GUIDE_TEXT_SCALE,
        GUIDE_COLOR,
        1,
        cv2.LINE_AA,
    )
    return frame


def raw_output_path(output: Path) -> Path:
    """Return the sibling path used to keep the unprocessed webcam frame."""
    return output.with_name(f"{output.stem}_raw{output.suffix}")


def run_webcam(output: Path, mode: str) -> int:
    """Preview the webcam; SPACE scans and saves the current frame, ESC quits."""
    try:
        with closing(from_webcam()) as frames:
            for frame in frames:
                cv2.imshow(WINDOW_NAME, draw_guide(frame))
                key = cv2.waitKey(1) & 0xFF
                if key == ESC_KEY:
                    return 0
                if key != SPACE_KEY:
                    continue
                if detect_page(frame) is None:
                    cv2.putText(
                        frame,
                        NO_PAGE_TEXT,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        GUIDE_TEXT_SCALE,
                        WARNING_COLOR,
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(WINDOW_NAME, frame)
                    cv2.waitKey(WARNING_HOLD_MS)
                    continue
                save_image(frame, raw_output_path(output))
                save_image(scan_document(frame, mode), output)
                return 0
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one capture through the scanner and write the result."""
    args = parse_args(argv)
    output = Path(args.output)

    if args.source == "webcam":
        return run_webcam(output, args.mode)

    if not args.input:
        raise SystemExit("--input is required when --source is file")
    try:
        image = from_file(args.input)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    save_image(scan_document(image, args.mode), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
