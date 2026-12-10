"""Unit tests for the core scanning pipeline (milestone M1)."""
import cv2
import numpy as np
import pytest

from scanner import bw_scan, order_corners, scan_document


def make_page_image() -> np.ndarray:
    """Return a dark frame containing a bright, slightly skewed page."""
    image = np.full((480, 640, 3), 30, dtype=np.uint8)
    page = np.array([[100, 80], [540, 60], [560, 420], [80, 400]], dtype=np.int32)
    cv2.fillConvexPoly(image, page, (245, 245, 245))
    # A few dark marks so the page is not a blank rectangle.
    cv2.putText(image, "SCANDOCU", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    return image


def test_order_corners_returns_tl_tr_br_bl() -> None:
    square = np.array([[10, 10], [100, 10], [100, 100], [10, 100]], dtype=np.float32)
    ordered = order_corners(square[[2, 0, 3, 1]])  # shuffled input
    assert ordered.tolist() == [[10, 10], [100, 10], [100, 100], [10, 100]]


def test_bw_scan_is_binary() -> None:
    gray = np.full((50, 50), 128, dtype=np.uint8)
    result = bw_scan(gray)
    assert result.dtype == np.uint8
    assert {int(value) for value in np.unique(result)} <= {0, 255}


def test_scan_document_crops_and_binarizes_page() -> None:
    result = scan_document(make_page_image(), "bw")
    assert result.dtype == np.uint8
    assert result.ndim == 2
    assert {int(value) for value in np.unique(result)} <= {0, 255}
    # The page was cropped: output is smaller than the original frame.
    assert result.shape[0] < 480
    assert result.shape[1] < 640


def test_scan_document_without_page_falls_back_to_full_frame() -> None:
    blank = np.full((100, 120, 3), 200, dtype=np.uint8)
    result = scan_document(blank, "bw")
    assert result.shape == (100, 120)


def test_unknown_filter_raises() -> None:
    with pytest.raises(ValueError, match="Unknown filter mode"):
        scan_document(make_page_image(), "no-such-filter")


def test_empty_image_raises() -> None:
    with pytest.raises(ValueError):
        scan_document(np.empty((0, 0, 3), dtype=np.uint8))


def test_non_array_raises() -> None:
    with pytest.raises(TypeError):
        scan_document("not an image")  # type: ignore[arg-type]
