"""Unit tests for the CLI helpers."""
from pathlib import Path

import numpy as np

from app import draw_guide, raw_output_path


def test_draw_guide_keeps_shape_and_draws() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    result = draw_guide(frame)
    assert result.shape == (100, 200, 3)
    assert result.sum() > 0


def test_raw_output_path_adds_suffix() -> None:
    assert raw_output_path(Path("out") / "scan.png") == Path("out") / "scan_raw.png"
