"""Entry point for the CLI and/or web server.

Wires input sources -> scanner.scan_document -> output. Holds no image-processing logic.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from scanner import FILTERS, scan_document
from sources import from_file, from_webcam

WINDOW_NAME = "ScanDocu"
SPACE_KEY = 32
ESC_KEY = 27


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


def raw_output_path(output: Path) -> Path:
    """Return the sibling path used to keep the unprocessed webcam frame."""
    return output.with_name(f"{output.stem}_raw{output.suffix}")


def run_webcam(output: Path, mode: str) -> int:
    """Preview the webcam; SPACE scans and saves the current frame, ESC quits."""
    try:
        with closing(from_webcam()) as frames:
            for frame in frames:
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ESC_KEY:
                    return 0
                if key == SPACE_KEY:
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
