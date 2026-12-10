# AGENTS.md

Entry point for any agent working on **ScanDocu**, a simple document scanner in Python + OpenCV.
Read this first, then follow the reading order below before making changes.

---

## What this project is

A small document scanner: perspective-correct a photographed page, apply a filter, and output an
image or a multipage PDF. Inputs are webcam, files, or a phone upload. It must stay simple enough
to explain in an interview.

## Read before you work

1. `PROJECT.md` — architecture, pipeline contract, file layout, dependencies, rules. **Required.**
2. `DECISIONS.md` — why things were built this way (if present).
3. `TASK.md` — the current objective, progress, and next steps (if present).

If `DECISIONS.md` or `TASK.md` does not exist yet, continue with `PROJECT.md` alone and do not create
them unless asked.

## Non-negotiable rules (summary)

- **One pure core:** every input goes through `scan_document(image, mode) -> np.ndarray`.
  No file I/O, globals, or UI inside it.
- **Sources stay dumb:** webcam, file, and mobile upload only produce a `numpy` array.
  No scanning logic outside the core.
- **Shared detection:** warp once, then apply the filter. Never duplicate the pipeline per filter.
- **Filters are last:** `original`, `lightened`, `bw`, `color` never touch detection or warping.
- **Keep it small:** no ML models, databases, auth, or cloud storage. Ask before adding dependencies
  beyond `opencv-python`, `numpy`, one web framework, and `pillow`.
- **Handle failure:** `cv2.imread()` can return `None`; `cap.read()` can return `(False, None)`.

Full details live in `PROJECT.md`; this file only points you there.

## Frontend design requirements (permanent)

For all user-facing interfaces:
- Read and follow the `no-slop-ui` skill.
- Prioritize usability and visual clarity.
- Avoid generic AI-generated design patterns.
- Do not introduce unnecessary UI components.
- Test responsive layouts and interaction states.

## Code style

- Do not use single-line comments in code. Milestone briefs are the only exception.

## Workflow

1. Read `PROJECT.md` (and `TASK.md` if it exists) and confirm the current objective.
2. Follow the build order in `PROJECT.md` §7; do not skip ahead.
3. Make the smallest change that satisfies the task.
4. Run the tests (`pytest`) or the documented manual check.
5. Update `TASK.md` with what changed, what was tested, and what is next (only if it exists or the
   user asks you to track progress).

## Definition of done

`scan_document` works for all four filter modes, all input sources call the same core, errors are
handled, tests pass, and the change is still explainable in an interview.
