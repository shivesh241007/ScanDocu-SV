"""Unit tests for the input source adapters."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from sources import WEBCAM_HEIGHT, WEBCAM_WIDTH, from_file, from_webcam

SAMPLES = Path(__file__).parent / "samples"


def test_from_file_loads_image() -> None:
    image = from_file(SAMPLES / "page_skewed.png")
    assert image.ndim == 3
    assert image.dtype == np.uint8


def test_from_file_raises_on_missing_path() -> None:
    with pytest.raises(FileNotFoundError):
        from_file(SAMPLES / "missing.png")


class FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.released = False
        self.properties: dict[int, float] = {}

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, value: float) -> bool:
        self.properties[prop] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self) -> None:
        self.released = True


def test_from_webcam_yields_frames_and_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCapture([np.zeros((10, 10, 3), dtype=np.uint8)])
    monkeypatch.setattr(cv2, "VideoCapture", lambda index: fake)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    frames = from_webcam()
    frame = next(frames)
    assert frame.shape == (10, 10, 3)
    assert fake.properties[cv2.CAP_PROP_FRAME_WIDTH] == WEBCAM_WIDTH
    assert fake.properties[cv2.CAP_PROP_FRAME_HEIGHT] == WEBCAM_HEIGHT
    frames.close()
    assert fake.released


def test_from_webcam_raises_when_camera_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeCapture([])
    monkeypatch.setattr(fake, "isOpened", lambda: False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda index: fake)

    with pytest.raises(RuntimeError):
        next(from_webcam())
    assert fake.released
