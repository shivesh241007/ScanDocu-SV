# ScanDocu-SV

A simple document scanner in Python + OpenCV: perspective-correct a photographed page, apply a
filter (`original`, `lightened`, `bw`, `color`), and output an image or a multipage PDF. Inputs are
a laptop webcam, image files, or a phone photo upload.

This is the **SV** variant of the app (built with SubQ Savant 1.4). The Qwen variant lives in the
sibling `ScanDocu-Q` repository. The shared documentation is identical in both.

## Documentation

- `AGENTS.md` — entry point for coding agents.
- `PROJECT.md` — rules, scope, and architecture constraints.
- `ARCH.md` — module layout, contracts, and dependencies.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
```

## Usage

```powershell
python app.py --source file --input tests\samples\page_skewed.png --output out\scan.png --filter bw
python app.py --source webcam --output out\webcam_scan.png --filter bw
python app.py --source batch --input tests\samples --output out\batch --filter color
python app.py --serve --host 0.0.0.0 --port 8000
```

Batch mode writes `page_001.png`, `page_002.png`, … and a multipage `document.pdf` into `--output`
(override the PDF path with `--pdf`).

With the webcam source, press **SPACE** to scan the current frame or **ESC** to quit. A guide box
shows the capture area: the page must fit inside it or the scan is refused. The raw frame is saved
next to the scan (for example `out\webcam_scan_raw.png`) so detection problems can be diagnosed.

With `--serve`, open `http://<laptop-ip>:8000` on a phone connected to the same Wi-Fi network and
upload a photo from the phone camera.

## Verify

```powershell
python -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"
pytest -q
```

## Status

All feature milestones M1–M6 are complete: file, webcam, batch/PDF, and phone-upload inputs, all
four filters, high-resolution handling, page-shape validation, an edge-closing retry, and the
documented fallback. Remaining: M7 polish.
