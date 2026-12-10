"""Batch processing and multipage PDF export.

Always delegates scanning to scanner.scan_document; never reimplements the pipeline.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PAGE_NAME_FORMAT = "page_{number:03d}.png"
DEFAULT_PDF_NAME = "document.pdf"


def collect_image_paths(path: Path) -> list[Path]:
    """Return image files for a folder (sorted) or a single file."""
    if path.is_dir():
        return sorted(
            candidate
            for candidate in path.iterdir()
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
        )
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"No such file or folder: {path}")


def save_pages(pages: Iterable[np.ndarray], output_dir: Path) -> list[Path]:
    """Write each page as a numbered PNG and return the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for number, page in enumerate(pages, start=1):
        path = output_dir / PAGE_NAME_FORMAT.format(number=number)
        if not cv2.imwrite(str(path), page):
            raise OSError(f"Could not write image: {path}")
        saved.append(path)
    return saved


def _to_rgb(page: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale page to RGB for PDF export."""
    if page.ndim == 2:
        return cv2.cvtColor(page, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(page, cv2.COLOR_BGR2RGB)


def save_pdf(pages: Iterable[np.ndarray], path: Path) -> None:
    """Write every page into one multipage PDF."""
    images = [Image.fromarray(_to_rgb(page)) for page in pages]
    if not images:
        raise ValueError("Cannot write an empty PDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, "PDF", save_all=True, append_images=images[1:])
