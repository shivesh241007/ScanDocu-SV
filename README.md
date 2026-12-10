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

## Verify

```powershell
python -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"
pytest -q
```

## Status

Milestone M3: core pipeline (`scanner.py`) with all four filters (`original`, `lightened`, `bw`,
`color`), high-resolution detection downscaling, page-shape validation, an edge-closing retry, and
the documented fallback, plus a file CLI (`app.py`). Webcam, batch/PDF, and web upload are not
implemented yet.
