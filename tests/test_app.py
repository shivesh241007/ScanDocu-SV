"""Unit tests for the CLI and web helpers."""
import io
from pathlib import Path

import cv2
import numpy as np

from app import create_web_app, draw_guide, raw_output_path

SAMPLES = Path(__file__).parent / "samples"


def test_draw_guide_keeps_shape_and_draws() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    result = draw_guide(frame)
    assert result.shape == (100, 200, 3)
    assert result.sum() > 0


def test_raw_output_path_adds_suffix() -> None:
    assert raw_output_path(Path("out") / "scan.png") == Path("out") / "scan_raw.png"


def test_index_page_renders() -> None:
    client = create_web_app("bw").test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"ScanDocu" in response.data


def test_scan_upload_returns_preview() -> None:
    image = cv2.imread(str(SAMPLES / "page_skewed.png"))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    client = create_web_app("bw").test_client()
    response = client.post(
        "/scan",
        data={"filter": "color", "image": (io.BytesIO(encoded.tobytes()), "page.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"data:image/png;base64," in response.data


def test_scan_rejects_unreadable_upload() -> None:
    client = create_web_app("bw").test_client()
    response = client.post(
        "/scan",
        data={"filter": "bw", "image": (io.BytesIO(b"not an image"), "page.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_scan_rejects_missing_upload() -> None:
    client = create_web_app("bw").test_client()
    response = client.post("/scan", data={"filter": "bw"})
    assert response.status_code == 400


def test_scan_rejects_unknown_filter() -> None:
    client = create_web_app("bw").test_client()
    response = client.post("/scan", data={"filter": "nope"})
    assert response.status_code == 400


def test_run_batch_writes_pages_and_pdf(tmp_path: Path) -> None:
    from app import run_batch

    assert run_batch(SAMPLES, tmp_path, "bw") == 0
    assert (tmp_path / "page_001.png").exists()
    assert (tmp_path / "page_002.png").exists()
    assert (tmp_path / "document.pdf").exists()
