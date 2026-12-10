"""Entry point for the CLI and/or web server.

Wires input sources -> scanner.scan_document -> output. Holds no image-processing logic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from scanner import FILTERS, scan_document


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan a document photo into a cleaned image."
    )
    parser.add_argument("--input", required=True, help="Path to the input image.")
    parser.add_argument("--output", required=True, help="Path to write the scanned image.")
    parser.add_argument(
        "--filter",
        default="bw",
        dest="mode",
        choices=sorted(FILTERS),
        help="Filter mode (default: bw).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one file through the scanner and write the result."""
    args = parse_args(argv)

    image = cv2.imread(args.input)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    scanned = scan_document(image, args.mode)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), scanned):
        raise SystemExit(f"Could not write image: {output}")

    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
