# AGENTS.md — Rules for building ScanDocu

Project: a simple document scanner in Python + OpenCV, small enough to explain in an interview.
Every agent (human or AI) working in this repo must follow these rules.

---

## 1. Goal and scope

Build a document scanner with these features, nothing more:

- Batch processing for multipage documents (multiple images → one PDF).
- Cross-device compatibility (mobile phone browser + laptop).
- Webcam capture on laptop via `cv2.VideoCapture(0)`.
- Load images from storage via `cv2.imread()`.
- Mobile phone camera integration (photo upload → server).
- Filter choices: `original` (cropped), `lightened`, `bw` (black & white scan), `color` (color scan).

Keep it **simple and explainable**. If a feature needs a deep-learning model, a database,
or more than ~3 dependencies, stop and ask before adding it.

---

## 2. Architecture rules (non-negotiable)

- **One pure core.** All inputs must go through a single stateless function:
  ```python
  def scan_document(image: np.ndarray, mode: str = "bw") -> np.ndarray: ...
  ```
  It takes a BGR `numpy` array and returns a BGR/gray `numpy` array. No file I/O, no globals, no UI inside it.
- **Separate input sources from processing.** Webcam, file, and mobile upload only produce a `numpy` array.
  They must not contain scanning logic.
- **Detection and warping are shared.** Compute the perspective warp once, then apply the selected filter.
  Never duplicate the detection pipeline per filter.
- **Filters are the last stage only.** `original`, `lightened`, `bw`, `color` change post-processing,
  never edge detection, contour finding, or warping.
- **`original` is also the debug mode.** If `original` is misaligned, the bug is in detection, not filtering.

Pipeline contract:

```
Input source ─► Grayscale/Blur ─► Canny ─► Largest 4-point contour ─► Order corners
             ─► warpPerspective ─► [Filter] ─► Output (image / PDF)
```

---

## 3. File layout

```
scandocu/
├── scanner.py        # core pipeline: detect, warp, filters
├── sources.py        # webcam, file, mobile upload adapters
├── batch.py          # multipage processing + PDF export
├── app.py            # CLI and/or web entry point
├── requirements.txt
└── tests/            # sample images + tests
```

- Do not add new top-level modules without a reason. Prefer extending the existing ones.
- Keep `scanner.py` importable without side effects (no camera access, no server start at import time).

---

## 4. Coding rules

- Python 3.10+. Type hints on public functions.
- Dependencies: `opencv-python`, `numpy`, and at most one web framework (`flask` or `fastapi`) and `pillow` for PDF export.
  Do not add more without asking.
- Every image-loading call must handle failure: `cv2.imread()` returns `None`, `cap.read()` returns `(False, None)`.
  Raise a clear error or print a helpful message; never let it crash silently.
- Downscale very large phone photos before processing; document the reason in a comment.
- No magic numbers without a name or comment (e.g., Canny thresholds, kernel sizes).
- Keep functions short. If a filter is more than ~15 lines, split it.

---

## 5. Filter rules

Each mode must be a separate small function and registered in one mapping:

```python
FILTERS = {
    "original": original_cropped,
    "lightened": lightened,
    "bw": bw_scan,
    "color": color_scan,
}
```

- Unknown mode → raise `ValueError`, don't silently fall back.
- `bw` uses adaptive thresholding (lighting varies across a page), not a global threshold.
- `color` must whiten the paper background without destroying ink/stamps.
- `lightened` must keep grayscale detail (no hard binarization).

---

## 6. Testing rules

- Every filter and the corner-ordering function gets at least one test.
- Keep a few sample images in `tests/`.
- Test the fallback: when no 4-point contour is found, return a reasonable result instead of crashing.
- A change is not done until `pytest` passes (or the documented manual check passes, if no tests exist yet).

---

## 7. Build order (follow it, don't skip ahead)

1. Core pipeline: `imread` → detect → warp → `bw` → `imwrite`.
2. Robustness: fallbacks, area checks, corner ordering.
3. Webcam loop with live preview and keypress capture.
4. Batch mode + PDF export.
5. Web server for mobile uploads, reusing the core.
6. Filter modes exposed in CLI/UI.

---

## 8. Do / Don't

**Do**
- Reuse `scan_document` everywhere.
- Prefer OpenCV built-ins over hand-rolled loops over pixels.
- Keep it interview-explainable: if you can't justify a line in two sentences, simplify it.

**Don't**
- Don't put scanning logic in the UI, webcam, or upload code.
- Don't add ML models, databases, auth, or cloud storage.
- Don't rewrite the detection pipeline to add a filter.
- Don't commit large test images or generated PDFs; use small samples and `.gitignore`.

---

## 9. Definition of done

A task is done when:
- `scan_document(image, mode)` works for all four modes on a sample photo.
- Webcam, file, batch, and mobile upload all call the same core.
- Errors are handled (bad path, dead camera, unknown filter).
- Tests pass, and the change stays small enough to explain in an interview.
