# ARCH.md

Architecture and dependency reference for **ScanDocu**.
This file records *how the system is laid out and what it depends on*. Rules and constraints live
in `PROJECT.md`; rationale for choices belongs in `DECISIONS.md`.

---

## 1. System overview

ScanDocu is a single-pipeline document scanner. Inputs from different devices are normalized to a
`numpy` image, processed by one pure core function, and written to an image or PDF.

```
   Input sources                Core (pure)                                  Output
┌──────────────────┐   ┌──────────────────────────────────────────┐   ┌─────────────────┐
│ webcam  (laptop) │   │  scan_document(image, mode)              │   │ PNG / JPG image │
│ file    (imread) │──►│  detect ─► order corners ─► warp ─► filter│──►│ multipage PDF   │
│ phone   (upload) │   │                                          │   │ browser preview │
└──────────────────┘   └──────────────────────────────────────────┘   └─────────────────┘
     adapters                        scanner.py                         batch.py / app.py
```

Key property: adapters only produce arrays, and only `scanner.py` contains scanning logic.

---

## 2. Module layout and responsibilities

```
scandocu/
├── scanner.py     # core pipeline: preprocess, detect, order corners, warp, filters
├── sources.py     # input adapters: webcam, file, phone upload -> np.ndarray
├── batch.py       # multipage processing and PDF export
├── app.py         # entry point: CLI and/or web server
├── requirements.txt
└── tests/         # unit tests + small sample images
```

| Module | Responsibility | Must not |
| --- | --- | --- |
| `scanner.py` | Pure image transforms and the `FILTERS` registry | Do file I/O, open a camera, start a server |
| `sources.py` | Acquire images from webcam/file/upload | Contain edge detection, warping, or filtering |
| `batch.py` | Loop pages, name outputs, assemble PDF | Reimplement scanning; always call `scan_document` |
| `app.py` | Wire sources → core → output; CLI args / HTTP routes | Hold image-processing logic |

Dependency direction is one-way:

```
app.py ──► sources.py ──┐
   │                    ├──► scanner.py ──► (opencv, numpy)
   └──────► batch.py ────┘
```

`scanner.py` imports nothing from the project. `batch.py` imports `scanner.py`. `app.py` imports all
three. No cycles.

---

## 3. Core pipeline contract

```python
def scan_document(image: np.ndarray, mode: str = "bw") -> np.ndarray: ...
```

- Input: BGR `uint8` array (`H×W×3`) as returned by `cv2.imread` or `cap.read()`.
- Output: same page, perspective-corrected; BGR for `original`/`color`, grayscale for `lightened`/`bw`.
- Stateless and side-effect free. No file reads/writes inside.
- Unknown `mode` raises `ValueError`.

Internal stages (each a small function):

1. `preprocess(image)` → grayscale + Gaussian blur.
2. `find_page_contour(edges)` → largest 4-point contour (or `None`).
3. `order_corners(pts)` → TL, TR, BR, BL.
4. `warp(image, corners)` → flattened page.
5. `apply_filter(warped, mode)` → dispatch through `FILTERS`.

Fallback: if no valid 4-point contour is found, skip the warp and run the filter on the input image.

---

## 4. Filter stage

```python
FILTERS = {
    "original": original_cropped,   # warped page unchanged
    "lightened": lightened,         # grayscale + CLAHE / background division
    "bw": bw_scan,                  # adaptive threshold
    "color": color_scan,            # background whitening + detail enhance
}
```

All four receive the same warped array; only post-processing differs. Compute the warp once and
reuse it when rendering multiple previews.

---

## 5. Input source adapters

```python
from_webcam() -> Iterator[np.ndarray]   # cv2.VideoCapture(0), yields frames, releases on exit
from_file(path) -> np.ndarray          # cv2.imread, raises on None
from_upload(bytes) -> np.ndarray       # decode HTTP upload to BGR array
```

- `from_webcam` must call `cap.release()` and `cv2.destroyAllWindows()` on exit.
- `from_file` must fail loudly on a bad path (`cv2.imread` returns `None`).
- `from_upload` decodes with `cv2.imdecode` and handles corrupt payloads.
- Large phone photos are downscaled before processing (keep the long edge bounded).

---

## 6. Batch and output

- `batch.py` accepts a list of images or a folder, maps each through `scan_document`, and writes
  `page_001.png`, `page_002.png`, …
- PDF assembly uses Pillow: convert each page to RGB and save with `save_all=True`,
  `append_images=[...]`.
- Output naming and the chosen filter mode are configurable from `app.py`.

---

## 7. Web / mobile path

- One small server (`app.py`) serves an upload page and a `/scan` endpoint.
- Phone browser sends a photo (`<input type="file" accept="image/*" capture="environment">`).
- Server decodes → `scan_document` → returns the filtered image (or stores a PDF for batch).
- The web layer is a thin adapter; it must not contain image processing.

---

## 8. Dependencies

### Runtime

| Package | Purpose | Version (verified locally) | Status |
| --- | --- | --- | --- |
| `opencv-python` | image I/O, detection, warping, filtering | **5.1.0** | installed |
| `numpy` | array type shared by all stages | **2.5.5** | installed |
| `pillow` | multipage PDF export | not installed | add at batch step |
| `flask` **or** `fastapi` | mobile upload server (pick one) | not installed | add at web step |

If `fastapi` is chosen, file uploads also need `python-multipart`.

### Development

| Package | Purpose | Version (verified locally) | Status |
| --- | --- | --- | --- |
| `pytest` | unit tests | not installed | add with the first tests |

### Environment

- OS: Windows (`win32`), working directory `D:\Projects\ScanDocu`.
- Python: **3.12.10**.
- Pin exact versions in `requirements.txt` when each dependency is first added.

---

## 9. Constraints and extension points

- Keep the dependency count low (`PROJECT.md` §1). Ask before adding anything beyond the table above.
- New filters: add one function and one entry in `FILTERS`; never touch detection.
- New input sources: add an adapter in `sources.py` returning `np.ndarray`; never touch `scanner.py`.
- A future ML-based page detector could slot in behind `find_page_contour`, but it is out of scope.
