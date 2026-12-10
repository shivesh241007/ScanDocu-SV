"""Entry point for the CLI and/or web server.

Wires input sources -> scanner.scan_document -> output. Holds no image-processing logic.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, request

from batch import DEFAULT_PDF_NAME, collect_image_paths, save_pages, save_pdf
from scanner import FILTERS, detect_page, scan_document
from sources import from_file, from_upload, from_webcam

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
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
MAX_UPLOAD_BYTES = 16 * 1024 * 1024


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan a document photo from a file or a webcam."
    )
    parser.add_argument(
        "--source",
        choices=("file", "webcam", "batch"),
        default="file",
        help="Where the image comes from (default: file).",
    )
    parser.add_argument("--input", help="Path to the input image (file source).")
    parser.add_argument("--output", help="Path to write the scanned image.")
    parser.add_argument(
        "--pdf",
        help="PDF output path for batch mode (default: <output>/document.pdf).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the mobile upload web server instead of scanning one image.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Web server host (default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Web server port (default: {DEFAULT_PORT}).",
    )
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


def run_batch(
    input_path: Path,
    output_dir: Path,
    mode: str,
    pdf_path: Path | None = None,
) -> int:
    """Scan every image in a file or folder and write pages plus one PDF."""
    try:
        paths = collect_image_paths(input_path)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    if not paths:
        raise SystemExit(f"No images found in {input_path}")

    pages = []
    for path in paths:
        try:
            image = from_file(path)
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from error
        pages.append(scan_document(image, mode))

    saved = save_pages(pages, output_dir)
    target = pdf_path or output_dir / DEFAULT_PDF_NAME
    save_pdf(pages, target)
    print(f"Saved {len(saved)} pages and {target}")
    return 0


UPLOAD_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ScanDocu</title>
<style>
:root { color-scheme: light; }
body { margin: 0; font-family: system-ui, -apple-system, sans-serif; color: #1f2328; background: #ffffff; }
main { max-width: 560px; margin: 0 auto; padding: 32px 20px 48px; }
h1 { margin: 0 0 4px; font-size: 20px; font-weight: 600; }
p { margin: 0 0 24px; color: #59636e; font-size: 14px; }
label { display: block; margin: 16px 0 6px; font-size: 14px; font-weight: 500; }
input[type="file"], select { width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #d0d7de; border-radius: 8px; background: #ffffff; font: inherit; }
button { width: 100%; margin-top: 20px; padding: 11px 16px; border: 1px solid #1f2328; border-radius: 8px; background: #1f2328; color: #ffffff; font: inherit; font-weight: 500; }
button:hover { background: #32383f; }
img { width: 100%; margin-top: 24px; border: 1px solid #d0d7de; border-radius: 8px; }
a { display: inline-block; margin-top: 12px; color: #1f2328; font-size: 14px; }
.error { margin-top: 16px; color: #b42318; font-size: 14px; }
</style>
</head>
<body>
<main>
<h1>ScanDocu</h1>
<p>Photograph a page, choose a filter, and get a cleaned scan.</p>
<form method="post" action="/scan" enctype="multipart/form-data">
<label for="image">Photo</label>
<input id="image" type="file" name="image" accept="image/*" capture="environment" required>
<label for="filter">Filter</label>
<select id="filter" name="filter">
{% for name in filters %}
<option value="{{ name }}"{% if name == selected %} selected{% endif %}>{{ name }}</option>
{% endfor %}
</select>
<button type="submit">Scan</button>
</form>
{% if error %}<p class="error">{{ error }}</p>{% endif %}
{% if result %}
<img src="{{ result }}" alt="Scanned page">
<a href="{{ result }}" download="scan.png">Download scan</a>
{% endif %}
</main>
</body>
</html>
"""


def create_web_app(default_mode: str = "bw") -> Flask:
    """Build the Flask app that serves the mobile upload page."""
    web_app = Flask(__name__)
    web_app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    def render_page(
        result: str | None = None,
        error: str | None = None,
        selected: str = default_mode,
        status: int = 200,
    ) -> tuple[str, int]:
        page = render_template_string(
            UPLOAD_TEMPLATE,
            filters=sorted(FILTERS),
            selected=selected,
            result=result,
            error=error,
        )
        return page, status

    @web_app.get("/")
    def index() -> tuple[str, int]:
        return render_page()

    @web_app.post("/scan")
    def scan() -> tuple[str, int]:
        selected = request.form.get("filter", default_mode)
        if selected not in FILTERS:
            return render_page(error="Unknown filter.", status=400)

        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return render_page(error="Choose an image first.", selected=selected, status=400)

        try:
            image = from_upload(upload.read())
        except ValueError:
            return render_page(
                error="That file is not a readable image.",
                selected=selected,
                status=400,
            )

        scanned = scan_document(image, selected)
        ok, encoded = cv2.imencode(".png", scanned)
        if not ok:
            return render_page(
                error="Could not encode the scan.",
                selected=selected,
                status=500,
            )

        data_uri = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode(
            "ascii"
        )
        return render_page(result=data_uri, selected=selected)

    return web_app


def main(argv: list[str] | None = None) -> int:
    """Run one capture through the scanner or start the mobile web server."""
    args = parse_args(argv)

    if args.serve:
        create_web_app(args.mode).run(host=args.host, port=args.port)
        return 0

    if not args.output:
        raise SystemExit("--output is required when not serving the web app")
    output = Path(args.output)

    if args.source == "batch":
        if not args.input:
            raise SystemExit("--input is required when --source is batch")
        pdf_path = Path(args.pdf) if args.pdf else None
        return run_batch(Path(args.input), output, args.mode, pdf_path)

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
