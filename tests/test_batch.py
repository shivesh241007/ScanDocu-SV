"""Unit tests for batch processing and PDF export."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from batch import collect_image_paths, save_pages, save_pdf


def make_page() -> np.ndarray:
    return np.full((40, 30, 3), 200, dtype=np.uint8)


def test_collect_image_paths_from_folder(tmp_path: Path) -> None:
    (tmp_path / "b.png").write_bytes(b"")
    (tmp_path / "a.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignored")
    assert [path.name for path in collect_image_paths(tmp_path)] == ["a.jpg", "b.png"]


def test_collect_image_paths_single_file(tmp_path: Path) -> None:
    image = tmp_path / "page.png"
    image.write_bytes(b"")
    assert collect_image_paths(image) == [image]


def test_collect_image_paths_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        collect_image_paths(tmp_path / "missing")


def test_save_pages_writes_numbered_files(tmp_path: Path) -> None:
    saved = save_pages([make_page(), make_page()], tmp_path / "out")
    assert [path.name for path in saved] == ["page_001.png", "page_002.png"]
    assert all(path.exists() for path in saved)


def test_save_pdf_writes_multipage_pdf(tmp_path: Path) -> None:
    target = tmp_path / "document.pdf"
    gray = cv2.cvtColor(make_page(), cv2.COLOR_BGR2GRAY)
    save_pdf([make_page(), gray], target)
    data = target.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 100


def test_save_pdf_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_pdf([], tmp_path / "empty.pdf")
