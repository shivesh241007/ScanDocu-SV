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


def from_file(path: str | Path) -> np.ndarray:
    """Load one image from disk as a BGR array, raising if it cannot be read."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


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
