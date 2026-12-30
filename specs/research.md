# RPI Phase 1 — Ground-Truth Reconnaissance (`KongDehang/DPTools` @ `6b316ab`)

## 1. Baseline Repository Snapshot
- **Codebase size:** 10,488 lines Python (`labeltool/`) + 1,565 lines frontend (`tools/dataset_splitter.html`) = **12,053 LOC**.
- **Tracked build garbage:** 19 `__pycache__/*.cpython-312.pyc` binary files committed in git history.
- **Automated tests:** `0` test files (`tests/` does not exist).
- **Encoding defect:** `labeltool/ui/main_window.py` starts with UTF-8 BOM (`U+FEFF`), breaking standard `ast.parse` without `utf-8-sig`.

## 2. Structural & Architectural Findings
1. **God Class Bottleneck (`labeltool/ui/main_window.py`):**
   - 5,722 lines (54.6% of Python codebase), `AnnotationMainWindow` holds **220 methods**, mixing Qt UI construction with batch conversion, letterbox resize, stratified extraction (`extract_dataset_mini`, 227L), and dataset merging (`_merge_datasets_to_output`, 198L).
   - Contains 48 broad `except Exception` blocks and 18 silent `pass/continue` swallows.
2. **Headless Import Poisoning (`labeltool/services/__init__.py`):**
   - Unconditionally imports `AutosaveController` (`PyQt6.QtCore`) and `shortcut_manager` (`PyQt6.QtGui`).
   - Result: Even pure headless services (`AnnotationIO`, `DatasetService`, `ClassManager`, `Box`) **crash with `ModuleNotFoundError: No module named 'PyQt6'`** on headless Linux training servers or CI runners!
3. **Silent Data-Corruption Swallowing (`labeltool/services/annotation_io.py`):**
   - `load_annotation()` catches `except Exception: boxes = []` (L114).
   - `_load_txt()` catches `except Exception: continue` (L240) — silently dropping malformed / NaN / Inf YOLO rows.
   - `count_annotation()` catches `except Exception: return {}, 0` (L84).
   - Risk: Naive audit implementations calling `load_annotation()` will misclassify corrupt JSON/XML/TXT files as "unlabeled / 0 boxes" instead of raising data-quality errors!
4. **COCO JSON Gap:**
   - Currently supports `json` (LabelMe), `xml` (Pascal VOC), `txt` (YOLO), `mask_png`, with zero COCO JSON (`images` / `annotations` / `categories`) bidirectional export/import.
5. **Frontend Splitter Non-Determinism (`tools/dataset_splitter.html`):**
   - `shuffleArray()` relies directly on `Math.random()`, making train/val/test splits irreproducible across runs or team members.

## 3. Recommended Decoupling & Ratchet Strategy
- **Fence First (PR #1):** Remove tracked `.pyc` + UTF-8 BOM, install `scripts/check_harness.py` with brownfield ratchets freezing `main_window.py <= 5760L` and legacy silent `except` counts, and enforce zero `PyQt*` imports in headless core modules.
- **Headless Core First (PR #2):** Convert `labeltool/services/__init__.py` to PEP 562 lazy `__getattr__`, add non-breaking `load_annotation_with_diagnostics()` to `AnnotationIO`, implement pure-Python `coco_io.py` + `dataset_audit.py` + `cli.py`, and wire a thin standalone `labeltool/ui/audit_dialog.py` into `main_window.py` (< 35 lines added to `main_window.py`).
- **Reproducible Splitter (PR #3):** Add Mulberry32 seeded PRNG + manifest export to `tools/dataset_splitter.html` and lock determinism with Playwright E2E tests.
