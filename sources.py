"""Input adapters: webcam, file, and phone upload -> numpy array.

Adapters acquire images only; they must not contain scanning logic (PROJECT.md section 2).
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

WEBCAM_WIDTH = 1280
WEBCAM_HEIGHT = 720
UPLOAD_MAX_EDGE = 2400


def from_file(path: str | Path) -> np.ndarray:
    """Load one image from disk as a BGR array, raising if it cannot be read."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def _bound_long_edge(image: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscale *image* so its longest side is at most *max_edge*."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return image
    factor = max_edge / longest
    size = (max(int(width * factor), 1), max(int(height * factor), 1))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def from_upload(data: bytes) -> np.ndarray:
    """Decode an uploaded image, bounding its long edge for processing."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode uploaded image")
    return _bound_long_edge(image, UPLOAD_MAX_EDGE)


def from_webcam(index: int = 0) -> Iterator[np.ndarray]:
    """Yield live BGR frames from a webcam until the stream ends.

    The capture device and preview windows are released when the iterator is closed.
    """
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open webcam {index}")
    try:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()
        cv2.destroyAllWindows()
