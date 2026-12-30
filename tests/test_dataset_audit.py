"""EARS-05 through EARS-10: Dataset Quality Audit engine catches all 6 CV defect classes."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from labeltool.services.dataset_audit import DatasetAuditService


def _build_dirty_dataset(root: Path) -> Path:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Known classes: 0=fire, 1=smoke
    (root / "data.yaml").write_text("nc: 2\nnames:\n  0: fire\n  1: smoke\n", encoding="utf-8")

    # 1. Corrupt JSON label
    Image.new("RGB", (200, 200)).save(img_dir / "img_corrupt.jpg")
    (lbl_dir / "img_corrupt.json").write_text('{"shapes": [broken', encoding="utf-8")

    # 2. Unlabeled image (no label file at all)
    Image.new("RGB", (200, 200)).save(img_dir / "img_unlabeled.jpg")

    # 3. Orphan label (no matching image)
    (lbl_dir / "ghost_orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 4. Out-of-bounds + zero-area + degenerate polygon in LabelMe JSON
    Image.new("RGB", (100, 100)).save(img_dir / "img_geom.jpg")
    geom_json = {
        "imageWidth": 100,
        "imageHeight": 100,
        "shapes": [
            {"label": "fire", "shape_type": "rectangle", "points": [[-15, 10], [50, 120]]},
            {"label": "fire", "shape_type": "rectangle", "points": [[20, 20], [20, 50]]},
            {"label": "smoke", "shape_type": "polygon", "points": [[10, 10], [20, 20], [30, 30]]},
        ],
    }
    (lbl_dir / "img_geom.json").write_text(json.dumps(geom_json), encoding="utf-8")

    # 5. High-IoU duplicate boxes (IoU > 0.90) + undefined class ID 99 in YOLO TXT
    Image.new("RGB", (200, 200)).save(img_dir / "img_dup_and_undef.jpg")
    (lbl_dir / "img_dup_and_undef.txt").write_text(
        "0 0.50 0.50 0.40 0.40\n"
        "0 0.505 0.50 0.40 0.40\n"
        "99 0.20 0.20 0.10 0.10\n",
        encoding="utf-8",
    )

    # 6. Class imbalance: add 12 fire boxes vs 1 smoke box -> ratio >= 10
    Image.new("RGB", (400, 400)).save(img_dir / "img_imbalance.jpg")
    lines = [f"0 {0.05 + i * 0.07:.3f} 0.50 0.04 0.04" for i in range(12)]
    lines.append("1 0.50 0.90 0.05 0.05")
    (lbl_dir / "img_imbalance.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return root


def test_audit_catches_all_six_dirty_data_categories(tmp_path: Path) -> None:
    ds = _build_dirty_dataset(tmp_path / "dirty_ds")
    svc = DatasetAuditService(duplicate_iou_threshold=0.90, imbalance_ratio_threshold=10.0)
    report = svc.audit(ds)

    codes = {issue.code for issue in report.issues}
    assert "CORRUPT_LABEL" in codes
    assert "ORPHAN_LABEL" in codes
    assert "UNLABELED_IMAGE" in codes
    assert "OUT_OF_BOUNDS" in codes
    assert "ZERO_AREA_BOX" in codes
    assert "DEGENERATE_POLYGON" in codes
    assert "DUPLICATE_BOX" in codes
    assert "UNDEFINED_CLASS_ID" in codes
    assert "CLASS_IMBALANCE" in codes

    # Corrupt label image MUST NOT be misclassified as unlabeled
    unlabeled_files = {i.file for i in report.issues if i.code == "UNLABELED_IMAGE"}
    assert any("img_unlabeled.jpg" in f for f in unlabeled_files)
    assert not any("img_corrupt.jpg" in f for f in unlabeled_files)

    # Quality score bounded in [0, 100] and penalized below 90 on dirty dataset
    assert 0.0 <= report.quality_score < 90.0

    # JSON & Markdown serializers work cleanly
    as_dict = json.loads(report.to_json())
    assert as_dict["summary"]["total_images"] == 5
    md = report.to_markdown()
    assert "CORRUPT_LABEL" in md
    assert "DUPLICATE_BOX" in md


def test_audit_clean_dataset_scores_100(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    (tmp_path / "data.yaml").write_text("nc: 2\nnames:\n  0: fire\n  1: smoke\n", encoding="utf-8")

    Image.new("RGB", (200, 200)).save(img_dir / "clean_1.jpg")
    (lbl_dir / "clean_1.txt").write_text("0 0.25 0.25 0.20 0.20\n1 0.75 0.75 0.20 0.20\n", encoding="utf-8")

    report = DatasetAuditService().audit(tmp_path)
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.quality_score == 100.0
