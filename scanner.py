"""Core document-scanning pipeline.

Pure image transforms only: no file I/O, camera access, or UI.
Pipeline contract: ARCH.md section 3; rules: PROJECT.md section 2.
"""
from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

BLUR_KERNEL = (5, 5)
CANNY_LOW = 75
CANNY_HIGH = 200
CONTOUR_APPROX_EPSILON = 0.02
MIN_PAGE_AREA_RATIO = 0.10
MIN_ASPECT_RATIO = 0.2
MAX_ASPECT_RATIO = 5.0
EDGE_CLOSE_KERNEL = (5, 5)
DETECTION_MAX_EDGE = 1600
ADAPTIVE_BLOCK_DIVISOR = 100
MIN_ADAPTIVE_BLOCK_SIZE = 11
ADAPTIVE_C = 2
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
COLOR_DILATE_KERNEL = (7, 7)
COLOR_MEDIAN_KERNEL = 21
COLOR_DETAIL_SIGMA_S = 10
COLOR_DETAIL_SIGMA_R = 0.15


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a grayscale view of *image* (BGR or already gray)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _downscale_for_detection(
    image: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Return an image bounded to DETECTION_MAX_EDGE plus the scale back to the original."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= DETECTION_MAX_EDGE:
        return image, (1.0, 1.0)
    factor = DETECTION_MAX_EDGE / longest
    resized = cv2.resize(
        image,
        (max(int(width * factor), 1), max(int(height * factor), 1)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, (width / resized.shape[1], height / resized.shape[0])


def preprocess(image: np.ndarray) -> np.ndarray:
    """Return a blurred grayscale copy of *image* for edge detection."""
    return cv2.GaussianBlur(_to_gray(image), BLUR_KERNEL, 0)


def detect_edges(blurred: np.ndarray) -> np.ndarray:
    """Run Canny edge detection on a preprocessed grayscale image."""
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)


def close_edges(edges: np.ndarray) -> np.ndarray:
    """Bridge small gaps in an edge map so the page outline stays connected."""
    kernel = np.ones(EDGE_CLOSE_KERNEL, dtype=np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def _is_page_candidate(contour: np.ndarray, frame_area: int) -> bool:
    """Return True if *contour* is large enough and page-shaped."""
    if cv2.contourArea(contour) < MIN_PAGE_AREA_RATIO * frame_area:
        return False
    _, _, width, height = cv2.boundingRect(contour)
    if width == 0 or height == 0:
        return False
    aspect = width / height
    return MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO


def find_page_contour(edges: np.ndarray) -> np.ndarray | None:
    """Return the largest page-like 4-point contour in *edges*, or None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = edges.shape[0] * edges.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if not _is_page_candidate(contour, frame_area):
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, CONTOUR_APPROX_EPSILON * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2)
    return None


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyclic = pts[np.argsort(angles)]
    start = int(np.argmin(cyclic.sum(axis=1)))
    return np.roll(cyclic, -start, axis=0)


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


def _adaptive_block_size(image: np.ndarray) -> int:
    """Pick an odd threshold window that scales with image resolution."""
    longest = max(image.shape[:2])
    size = max(MIN_ADAPTIVE_BLOCK_SIZE, longest // ADAPTIVE_BLOCK_DIVISOR)
    return size if size % 2 == 1 else size + 1


def bw_scan(image: np.ndarray) -> np.ndarray:
    """Adaptive-threshold *image* into a crisp black-and-white document."""
    return cv2.adaptiveThreshold(
        _to_gray(image),
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=_adaptive_block_size(image),
        C=ADAPTIVE_C,
    )


def original_cropped(image: np.ndarray) -> np.ndarray:
    """Return the warped page unchanged, preserving the original colors."""
    return image


def lightened(image: np.ndarray) -> np.ndarray:
    """Return a grayscale page with locally equalized contrast."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(_to_gray(image))


def color_scan(image: np.ndarray) -> np.ndarray:
    """Whiten the page background while preserving colored ink and stamps."""
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    kernel = np.ones(COLOR_DILATE_KERNEL, dtype=np.uint8)
    background = cv2.dilate(bgr, kernel)
    background = cv2.medianBlur(background, COLOR_MEDIAN_KERNEL)
    background = np.maximum(background, 1)
    flattened = cv2.divide(bgr, background, scale=255)
    return cv2.detailEnhance(
        flattened, sigma_s=COLOR_DETAIL_SIGMA_S, sigma_r=COLOR_DETAIL_SIGMA_R
    )


FILTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "original": original_cropped,
    "lightened": lightened,
    "bw": bw_scan,
    "color": color_scan,
}


def apply_filter(image: np.ndarray, mode: str) -> np.ndarray:
    """Dispatch *image* to the filter registered under *mode*."""
    if mode not in FILTERS:
        raise ValueError(f"Unknown filter mode {mode!r}. Available: {sorted(FILTERS)}")
    return FILTERS[mode](image)


def detect_page(image: np.ndarray) -> np.ndarray | None:
    """Return the page corners in *image* (TL, TR, BR, BL), or None if not found."""
    detection_image, scale = _downscale_for_detection(image)
    edges = detect_edges(preprocess(detection_image))
    corners = find_page_contour(edges)
    if corners is None:
        corners = find_page_contour(close_edges(edges))
    if corners is None:
        return None
    corners = corners * np.array(scale, dtype=np.float32)
    height, width = image.shape[:2]
    corners[:, 0] = np.clip(corners[:, 0], 0, width - 1)
    corners[:, 1] = np.clip(corners[:, 1], 0, height - 1)
    return corners


def scan_document(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Perspective-correct *image* and apply the filter selected by *mode*.

    Args:
        image: BGR uint8 array (H x W x 3), as returned by cv2.imread or cap.read().
        mode: One of the keys in FILTERS: "original", "lightened", "bw", or "color".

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

    corners = detect_page(image)
    page = warp(image, corners) if corners is not None else image
    return apply_filter(page, mode)
