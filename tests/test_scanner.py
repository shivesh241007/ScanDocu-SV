"""Unit tests for the core scanning pipeline (milestones M1 and M2)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanner import (
    DETECTION_MAX_EDGE,
    FILTERS,
    _downscale_for_detection,
    bw_scan,
    close_edges,
    color_scan,
    detect_page,
    find_page_contour,
    lightened,
    order_corners,
    scan_document,
)

SAMPLES = Path(__file__).parent / "samples"


def make_page_image() -> np.ndarray:
    """Return a dark frame containing a bright, slightly skewed page."""
    image = np.full((480, 640, 3), 30, dtype=np.uint8)
    page = np.array([[100, 80], [540, 60], [560, 420], [80, 400]], dtype=np.int32)
    cv2.fillConvexPoly(image, page, (245, 245, 245))
    cv2.putText(image, "SCANDOCU", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    return image


def test_order_corners_returns_tl_tr_br_bl() -> None:
    square = np.array([[10, 10], [100, 10], [100, 100], [10, 100]], dtype=np.float32)
    ordered = order_corners(square[[2, 0, 3, 1]])
    assert ordered.tolist() == [[10, 10], [100, 10], [100, 100], [10, 100]]


def test_order_corners_handles_rotated_quad() -> None:
    diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype=np.float32)
    top_left, top_right, bottom_right, bottom_left = order_corners(diamond)
    assert top_left[0] < top_right[0]
    assert bottom_left[0] < bottom_right[0]
    assert top_left[1] < bottom_left[1]
    assert top_right[1] < bottom_right[1]


def test_bw_scan_is_binary() -> None:
    gray = np.full((50, 50), 128, dtype=np.uint8)
    result = bw_scan(gray)
    assert result.dtype == np.uint8
    assert {int(value) for value in np.unique(result)} <= {0, 255}


def test_all_documented_filters_are_registered() -> None:
    assert set(FILTERS) == {"original", "lightened", "bw", "color"}


def test_original_filter_returns_warped_page() -> None:
    result = scan_document(make_page_image(), "original")
    assert result.ndim == 3
    assert result.shape[0] < 480
    assert result.shape[1] < 640


def test_lightened_keeps_grayscale_detail() -> None:
    gradient = np.tile(np.arange(256, dtype=np.uint8), (20, 1))
    result = lightened(gradient)
    assert result.ndim == 2
    assert result.dtype == np.uint8
    assert len(np.unique(result)) > 2


def test_color_scan_whitens_background_and_keeps_ink() -> None:
    image = np.full((120, 120, 3), 200, dtype=np.uint8)
    cv2.line(image, (20, 60), (100, 60), (30, 30, 180), 5)
    result = color_scan(image)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert 180 < result[5, 5].mean() <= 240
    assert int(result[60, 60, 2]) > int(result[60, 60, 0])


@pytest.mark.parametrize("mode", ["original", "lightened", "bw", "color"])
def test_scan_document_supports_every_mode(mode: str) -> None:
    result = scan_document(make_page_image(), mode)
    assert result.dtype == np.uint8
    assert result.size > 0


def test_scan_document_crops_and_binarizes_page() -> None:
    result = scan_document(make_page_image(), "bw")
    assert result.dtype == np.uint8
    assert result.ndim == 2
    assert {int(value) for value in np.unique(result)} <= {0, 255}
    assert result.shape[0] < 480
    assert result.shape[1] < 640


def test_scan_document_handles_rotated_page() -> None:
    image = make_page_image()
    matrix = cv2.getRotationMatrix2D((320, 240), 12, 1.0)
    rotated = cv2.warpAffine(image, matrix, (640, 480), borderValue=(30, 30, 30))
    result = scan_document(rotated, "bw")
    assert result.ndim == 2
    assert result.size > 0


def test_scan_document_handles_low_contrast_page() -> None:
    image = np.full((240, 320, 3), 120, dtype=np.uint8)
    page = np.array([[40, 30], [280, 20], [290, 210], [30, 205]], dtype=np.int32)
    cv2.fillConvexPoly(image, page, (165, 165, 165))
    result = scan_document(image, "bw")
    assert result.ndim == 2
    assert result.size > 0


def test_scan_document_without_page_falls_back_to_full_frame() -> None:
    blank = np.full((100, 120, 3), 200, dtype=np.uint8)
    result = scan_document(blank, "bw")
    assert result.shape == (100, 120)


def test_detect_page_returns_none_on_blank() -> None:
    blank = np.full((100, 120, 3), 200, dtype=np.uint8)
    assert detect_page(blank) is None


def test_detect_page_finds_synthetic_page() -> None:
    corners = detect_page(make_page_image())
    assert corners is not None
    assert corners.shape == (4, 2)


def test_downscale_for_detection_bounds_long_edge() -> None:
    image = np.zeros((3000, 4000, 3), dtype=np.uint8)
    resized, (scale_x, scale_y) = _downscale_for_detection(image)
    assert max(resized.shape[:2]) <= DETECTION_MAX_EDGE
    assert scale_x == pytest.approx(4000 / resized.shape[1])
    assert scale_y == pytest.approx(3000 / resized.shape[0])


def test_downscale_for_detection_keeps_small_images() -> None:
    image = np.zeros((400, 300, 3), dtype=np.uint8)
    resized, scale = _downscale_for_detection(image)
    assert resized is image
    assert scale == (1.0, 1.0)


def test_scan_document_handles_high_resolution_page() -> None:
    image = np.full((2000, 3000, 3), 30, dtype=np.uint8)
    page = np.array([[300, 250], [2700, 200], [2750, 1750], [250, 1700]], dtype=np.int32)
    cv2.fillConvexPoly(image, page, (245, 245, 245))
    result = scan_document(image, "bw")
    assert result.ndim == 2
    assert result.shape[0] > 1000
    assert result.shape[1] > 1000


def test_find_page_contour_rejects_thin_shapes() -> None:
    edges = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(edges, (5, 125), (295, 175), 255, -1)
    assert find_page_contour(edges) is None


def test_close_edges_bridges_small_gaps() -> None:
    edges = np.zeros((100, 100), dtype=np.uint8)
    edges[40:60, 40] = 255
    edges[40:60, 44] = 255
    closed = close_edges(edges)
    assert closed[50, 42] == 255


@pytest.mark.parametrize("name", ["page_skewed.png", "page_low_contrast.png"])
def test_scan_document_on_sample_files(name: str) -> None:
    image = cv2.imread(str(SAMPLES / name))
    assert image is not None
    result = scan_document(image, "bw")
    assert result.ndim == 2
    assert result.size > 0


def test_unknown_filter_raises() -> None:
    with pytest.raises(ValueError, match="Unknown filter mode"):
        scan_document(make_page_image(), "no-such-filter")


def test_empty_image_raises() -> None:
    with pytest.raises(ValueError):
        scan_document(np.empty((0, 0, 3), dtype=np.uint8))


def test_non_array_raises() -> None:
    with pytest.raises(TypeError):
        scan_document("not an image")
