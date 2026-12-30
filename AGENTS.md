# AGENTS.md — DPTools / LabelBox Repository Harness (< 55 Lines)

> Keep concise and non-discoverable only. Promote recurring landmines into
> `scripts/check_harness.py` + `harness.config.json` ratchets.

## 1. Fast Verification Commands (Run After Every Edit)
- Deterministic Guard: `python scripts/check_harness.py --check-test-tamper`
- Headless Core Tests (zero PyQt6): `python -m pytest -q tests/ -k "not qt and not e2e"`
- Full Suite (DL env w/ PyQt6 + cv2): `D:\Tools\Developing\Anaconda3\envs\DL\python.exe -m pytest -q tests/ -k "not e2e"`
- Splitter Browser E2E: `python -m pytest -q tests/test_splitter_e2e.py`

## 2. Architecture Invariants (Enforced by `scripts/check_harness.py`)
- **Headless Core Boundary `[ARCH-002]`:** `models.py`, `services/{annotation_io,class_manager,dataset,history,coco_io,dataset_audit}.py`, and `cli.py` MUST NEVER import `PyQt5`/`PyQt6`/`PySide6`.
- **Lazy Package Init:** `labeltool/services/__init__.py` MUST use PEP 562 `__getattr__` for PyQt6 services (`AutosaveController`, `shortcut_manager`) so headless CLI/CI imports work without Qt.
- **God-Class Ratchet `[SIZE-001]`:** `labeltool/ui/main_window.py` MUST NOT exceed 5,760 lines. New business logic belongs in `labeltool/services/`; new UI belongs in standalone `labeltool/ui/*_dialog.py`.
- **Zero New Silent Swallows `[ARCH-001]`:** Legacy silent catches are frozen by ratchet. Never silently return `[]` on corrupt label files in audit/CLI paths — emit structured `LoadDiagnostic` errors.
- **Hygiene `[HYGIENE-001/002]`:** Zero UTF-8 BOM in `.py` files; zero tracked `.pyc` files.

## 3. Workflow & Audit Rules
- Non-trivial features: `specs/research.md` -> EARS `specs/plan.md` -> locked Red tests -> minimal Green impl -> Non-Author read-only diff audit (`reviews/non_author_audit.md`).
- Never delete or weaken assertions in `tests/` (`--check-test-tamper`).
- Keep PR slices focused and atomic (`pr/1..4` with clear commit history).

## 4. Repo Gotchas
- `DPTools` desktop GUI runs in Conda env `DL` (`PyQt6 + cv2`), while CI/training containers may lack `PyQt6` and `cv2`. Always test both.
- COCO `bbox` is `[x_min, y_min, width, height]` (not `[x1, y1, x2, y2]`); preserve `category_id` and polygon `segmentation`.
