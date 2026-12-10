"""Core document-scanning pipeline.

Pure image transforms only: no file I/O, camera access, or UI.
Pipeline contract: ARCH.md section 3; rules: PROJECT.md section 2.
"""
from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

# Tuned for typical photographed pages. Named so they are explainable, not magic.
BLUR_KERNEL = (5, 5)
CANNY_LOW = 75
CANNY_HIGH = 200
CONTOUR_APPROX_EPSILON = 0.02  # fraction of the contour perimeter
MIN_PAGE_AREA_RATIO = 0.10  # a page must cover at least 10% of the frame
ADAPTIVE_BLOCK_SIZE = 11
ADAPTIVE_C = 2


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a grayscale view of *image* (BGR or already gray)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Return a blurred grayscale copy of *image* for edge detection."""
    return cv2.GaussianBlur(_to_gray(image), BLUR_KERNEL, 0)


def detect_edges(blurred: np.ndarray) -> np.ndarray:
    """Run Canny edge detection on a preprocessed grayscale image."""
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)


def find_page_contour(edges: np.ndarray) -> np.ndarray | None:
    """Return the largest 4-point contour in *edges*, or None if there is none."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = edges.shape[0] * edges.shape[1]
    # Largest first: once one is too small, every remaining one is too.
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < MIN_PAGE_AREA_RATIO * frame_area:
            break
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, CONTOUR_APPROX_EPSILON * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    # TL has the smallest x+y, BR the largest; TR has the smallest y-x, BL the largest.
    coordinate_sum = pts.sum(axis=1)
    coordinate_diff = np.diff(pts, axis=1).ravel()  # y - x
    ordered[0] = pts[np.argmin(coordinate_sum)]
    ordered[2] = pts[np.argmax(coordinate_sum)]
    ordered[1] = pts[np.argmin(coordinate_diff)]
    ordered[3] = pts[np.argmax(coordinate_diff)]
    return ordered


def warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Perspective-transform the page *corners* into a flat rectangle."""
    top_left, top_right, bottom_right, bottom_left = order_corners(corners)

    width = int(
        max(
            np.linalg.norm(bottom_right - bottom_left),
            np.linalg.norm(top_right - top_left),
        )
    )
    height = int(
        max(
            np.linalg.norm(top_right - bottom_right),
            np.linalg.norm(top_left - bottom_left),
        )
    )
    width, height = max(width, 1), max(height, 1)

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    source = np.array(
        [top_left, top_right, bottom_right, bottom_left], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def bw_scan(image: np.ndarray) -> np.ndarray:
    """Adaptive-threshold *image* into a crisp black-and-white document."""
    return cv2.adaptiveThreshold(
        _to_gray(image),
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=ADAPTIVE_BLOCK_SIZE,
        C=ADAPTIVE_C,
    )


FILTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "bw": bw_scan,
}


def apply_filter(image: np.ndarray, mode: str) -> np.ndarray:
    """Dispatch *image* to the filter registered under *mode*."""
    if mode not in FILTERS:
        raise ValueError(f"Unknown filter mode {mode!r}. Available: {sorted(FILTERS)}")
    return FILTERS[mode](image)


def scan_document(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Perspective-correct *image* and apply the filter selected by *mode*.

    Args:
        image: BGR uint8 array (H x W x 3), as returned by cv2.imread or cap.read().
        mode: One of the keys in FILTERS ("bw" for now; more added in milestone M3).

    Returns:
        The corrected page: BGR for "original"/"color", grayscale for "lightened"/"bw".

    Raises:
        TypeError: If *image* is not a numpy array.
        ValueError: If *image* is empty or *mode* is unknown.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("image must be a non-empty 2D or 3D numpy array")

    edges = detect_edges(preprocess(image))
    corners = find_page_contour(edges)
    # Documented fallback: no page found -> filter the whole frame unchanged.
    page = warp(image, corners) if corners is not None else image
    return apply_filter(page, mode)
