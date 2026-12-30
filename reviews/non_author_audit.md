# Non-Author Independent Read-Only Audit Report (`DPTools` v2)

> Conducted by an independent read-only auditor session (`research` subagent) with zero authoring history, auditing `baseline-upstream..pr-3-splitter-seed-e2e` against `AGENTS.md` and `specs/plan.md`.

## Summary of Real Findings Caught Before Merge

### P0 Blockers (All Fixed in PR #4)
1. **P0-1 (`coco_io.py`) — Path Traversal & Silent Stem-Collision Overwrite in `import_coco()`:** Flattening `Path(file_name).stem` silently overwrote `train/0001.jpg` with `val/0001.jpg` and lacked `..` / absolute-path / drive-letter confinement.
2. **P0-2 (`dataset_audit.py`, `annotation_diagnostics.py`) — Unhandled `OverflowError` on `inf`/`Infinity`:** `int(float("inf"))` and `int(round(float("inf")))` crashed audit/loading instead of emitting `CORRUPT_LABEL` / `NON_FINITE_COORD`.
3. **P0-3 (`annotation_diagnostics.py`, `coco_io.py`, `dataset_audit.py`) — Read-Only Operations Mutated `data.yaml`:** `load_with_diagnostics()` called `sync_to_yaml()` unconditionally, causing COCO export or audit to overwrite `data.yaml` on disk.
4. **P0-4 (`dataset_audit.py`, `cli.py`) — Nonexistent / Empty Directory Scored `100.0/100` and Exited `0`:** CI `--fail-on-error` silently passed on typo paths.
5. **P0-5 (`tools/dataset_splitter.html`) — DOM XSS via `innerHTML` with Read/Write FS Handles:** Untrusted filenames/folder names were interpolated into `entry.innerHTML` and `resultDetails.innerHTML`.

### P1 Must-Fix Issues (All Fixed in PR #4)
1. **P1-1 (`dataset_audit.py`) — False-Positive `DUPLICATE_BOX`:** Used AABB IoU on polygons (two disjoint triangles filling a square scored IoU=1.0) and compared post-`clamp()` boxes (disjoint OOB boxes collided at border).
2. **P1-2 (`dataset_audit.py`) — `CLASS_IMBALANCE` Blind to 0-Instance Declared Classes:** Declared YAML classes with `0` annotations were omitted from imbalance checks.
3. **P1-3 (`dataset_audit.py`, `annotation_diagnostics.py`) — Float/Negative YOLO Class IDs Bypassed Validation:** `int(float("0.9"))` silently became class `0`.
4. **P1-4 (`dataset_audit.py`, `annotation_diagnostics.py`) — Inverted VOC XML (`xmin > xmax`) Silently Accepted.**
5. **P1-5 (`dataset_audit.py`) — 6-Decimal YOLO Rounding False-Positive `OUT_OF_BOUNDS` on Valid Edge Boxes.**
6. **P1-6 (`dataset_audit.py`) — Unescaped Markdown/HTML Injection in `AuditReport.to_markdown()`.**
7. **P1-7 (`coco_io.py`) — Float Polygon Area, Corrupt Image Handling, Multi-Part Polygons, Rounding Mismatch in `_is_axis_aligned_rect()`, and Zero-Size YOLO Guard.**
8. **P1-8 (`dataset.py`) — Multi-Split Stem Collision (`images/train/0001.jpg` vs `images/val/0001.jpg`) in `find_label_for_image()`.**
9. **P1-9 (`tools/dataset_splitter.html`) — Locale-Dependent `naturalCompare` & Negative `testCount` (`5/5/0` odd total).**
10. **P1-10 (`annotation_diagnostics.py`) — Missing `"shapes"` key accepted & `NaN` misclassified as `DEGENERATE_SHAPE`.**
11. **P1-11 (`tests/`) — Expanded test coverage for all P0/P1 regressions + Qt dialog smoke + real splitter DOM/multi-class/seed-0 E2E.**

## Verdict After PR #4 Remediation
- All 5 P0 blockers and 11 P1 findings remediated with dedicated regression tests, verified by `scripts/check_harness.py --check-test-tamper`, headless `pytest`, full `DL` PyQt6 `pytest`, and Playwright E2E.
