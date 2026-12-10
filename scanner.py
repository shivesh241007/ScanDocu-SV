"""Core document-scanning pipeline.

Pure image transforms only: no file I/O, camera access, or UI.
Pipeline contract: ARCH.md section 3; rules: PROJECT.md section 2.
"""
from __future__ import annotations

import numpy as np


def scan_document(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Perspective-correct *image* and apply the filter selected by *mode*.

    Args:
        image: BGR uint8 array (H x W x 3), as returned by cv2.imread or cap.read().
        mode: One of "original", "lightened", "bw", "color".

    Returns:
        The corrected page: BGR for "original"/"color", grayscale for "lightened"/"bw".

    Raises:
        ValueError: If *mode* is unknown.
    """
    raise NotImplementedError("Core pipeline not implemented yet (build order step 1).")
