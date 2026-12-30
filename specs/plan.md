# RPI Phase 2 — EARS Specification & Implementation Plan (`DPTools` v2)

## Scope & Architecture Boundaries
- **Headless Core (`labeltool/services/`, `labeltool/cli.py`):** Zero `PyQt6` imports; runs in both headless CI/training containers (`base` env) and full GUI (`DL` env).
- **God-Class Ratchet:** `labeltool/ui/main_window.py` MUST stay `<= 5,760` lines. New UI lives in `labeltool/ui/audit_dialog.py` (`<= 260` lines).
- **Out of Scope:** Rewriting existing canvas drawing / undo stack / multi-dataset merge worker in `main_window.py`; introducing new third-party dependencies beyond stdlib + existing `numpy`/`Pillow`/`PyYAML`/`PyQt6`.

## EARS Requirements (Mapped 1:1 to `tests/`)
- **EARS-01 (Headless Imports):** `WHEN` importing `AnnotationIO`, `DatasetService`, `ClassManager`, `DocumentHistory`, `CocoIO`, or `DatasetAuditService` without `PyQt6` installed, `THE SYSTEM SHALL` succeed with zero `ModuleNotFoundError`.
- **EARS-02 (Diagnostic Loading):** `WHEN` `AnnotationIO.load_annotation_with_diagnostics()` parses malformed JSON/XML or YOLO rows with non-numeric/NaN/Inf/missing columns, `THE SYSTEM SHALL` return `LoadResult(boxes, diagnostics)` containing explicit issue codes (`CORRUPT_JSON`, `CORRUPT_XML`, `CORRUPT_TXT_LINE`, `NON_FINITE_COORD`, `DEGENERATE_SHAPE`) and never silently treat corrupt files as valid empty labels.
- **EARS-03 (COCO Export):** `WHEN` `CocoIO.export_dataset()` exports rectangles and polygons, `THE SYSTEM SHALL` emit standard COCO JSON with `bbox=[x, y, w, h]`, `area > 0`, `iscrowd=0`, `segmentation=[[x1,y1,...]]`, and preserved numeric `category_id`s.
- **EARS-04 (COCO Import Round-Trip):** `WHEN` `CocoIO.load_coco()` / `CocoIO.import_coco()` reads a COCO JSON, `THE SYSTEM SHALL` reconstruct rectangles and polygons without `[x,y,w,h]` vs `[x1,y1,x2,y2]` confusion or class-ID drift.
- **EARS-05 (Audit: Corrupt Labels):** `WHEN` `DatasetAuditService.audit()` encounters corrupt JSON/XML/TXT labels, `THE SYSTEM SHALL` report `CORRUPT_LABEL` (error) and NOT miscount them as unlabeled images.
- **EARS-06 (Audit: Orphans & Unlabeled):** `WHEN` a label has no matching image, `THE SYSTEM SHALL` report `ORPHAN_LABEL`; `WHEN` an image has no label, `THE SYSTEM SHALL` count it as `unlabeled_images` and emit `UNLABELED_IMAGE`.
- **EARS-07 (Audit: Raw Geometry Defects):** `WHEN` raw annotation coordinates fall outside `[0, W] x [0, H]`, have zero/negative area, or form a polygon with `< 3` points / zero area, `THE SYSTEM SHALL` detect `OUT_OF_BOUNDS`, `ZERO_AREA_BOX`, and `DEGENERATE_POLYGON` *before* clamping hides them.
- **EARS-08 (Audit: Duplicate Boxes):** `WHEN` two boxes of the same class in the same image have `IoU >= duplicate_iou_threshold` (default `0.90`), `THE SYSTEM SHALL` report `DUPLICATE_BOX` with exact IoU.
- **EARS-09 (Audit: Undefined Class ID & Imbalance):** `WHEN` YOLO labels contain class IDs absent from dataset YAML, `THE SYSTEM SHALL` report `UNDEFINED_CLASS_ID`; `WHEN` `max_count / min_count >= imbalance_ratio` (default `10.0`), `THE SYSTEM SHALL` report `CLASS_IMBALANCE`.
- **EARS-10 (Audit Report Formats):** `THE SYSTEM SHALL` export `AuditReport` as JSON (`to_dict()`/`to_json()`) and Markdown (`to_markdown()`) with a deterministic `quality_score` in `[0, 100]`.
- **EARS-11 (Headless CLI):** `WHEN` invoking `python -m labeltool.cli audit|export-coco|import-coco`, `THE SYSTEM SHALL` run without `PyQt6`, produce requested artifacts, and return exit code `2` when `audit --fail-on-error` detects error-level issues.
- **EARS-12 (Thin Qt Dialog & Deterministic Splitter):** `THE SYSTEM SHALL` expose audit + COCO export in `labeltool/ui/audit_dialog.py` wired cleanly into `AnnotationMainWindow`, and add deterministic seeded splitting to `tools/dataset_splitter.html` verified by Playwright E2E.
