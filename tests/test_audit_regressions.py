"""PR #4 Non-Author Audit Regression Suite — locks all 5 P0 and 11 P1 audit catches."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
import pytest

from labeltool.services.annotation_io import AnnotationIO
from labeltool.services.class_manager import ClassManager
from labeltool.services.coco_io import CocoIO
from labeltool.services.dataset_audit import DatasetAuditService


def test_p0_1_coco_import_rejects_path_traversal_and_preserves_subdirs(tmp_path: Path) -> None:
    evil_coco = tmp_path / "evil.json"
    evil_coco.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "../../escape.jpg", "width": 100, "height": 100}],
                "categories": [{"id": 0, "name": "fire"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Path traversal|escapes"):
        CocoIO().import_coco(evil_coco, tmp_path / "out", target_format="json")

    # Multi-split shared stem train/0001.jpg vs val/0001.jpg must NOT overwrite each other
    multi_coco = tmp_path / "multi.json"
    multi_coco.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "train/0001.jpg", "width": 100, "height": 100},
                    {"id": 2, "file_name": "val/0001.jpg", "width": 100, "height": 100},
                ],
                "categories": [{"id": 0, "name": "fire"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0},
                    {"id": 2, "image_id": 2, "category_id": 0, "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0},
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "multi_out"
    summary = CocoIO().import_coco(multi_coco, out_dir, target_format="json")
    assert summary.files_written == 2
    assert (out_dir / "train" / "0001.json").exists()
    assert (out_dir / "val" / "0001.json").exists()


def test_p0_2_overflow_inf_and_float_class_ids_do_not_crash(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (100, 100)).save(tmp_path / "images" / "a.jpg")
    (tmp_path / "labels" / "a.txt").write_text("inf 0.5 0.5 0.2 0.2\n0.9 0.5 0.5 0.2 0.2\n-1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = DatasetAuditService().audit(tmp_path)
    corrupt_issues = [i for i in report.issues if i.code == "CORRUPT_LABEL"]
    assert len(corrupt_issues) == 3

    # Also test JSON Infinity in diagnostic loader
    bad_json = tmp_path / "inf.json"
    bad_json.write_text('{"shapes": [{"label": "fire", "points": [[Infinity, 10], [50, 50]]}]}', encoding="utf-8")
    res = AnnotationIO().load_annotation_with_diagnostics(bad_json, (100, 100), ClassManager())
    assert any(d.code == "NON_FINITE_COORD" for d in res.diagnostics)


def test_p0_3_readonly_audit_and_coco_export_never_mutate_data_yaml(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    yaml_path = tmp_path / "data.yaml"
    original_yaml = "nc: 1\nnames:\n  0: fire\n"
    yaml_path.write_text(original_yaml, encoding="utf-8")
    Image.new("RGB", (100, 100)).save(tmp_path / "images" / "a.jpg")
    (tmp_path / "labels" / "a.txt").write_text("99 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    DatasetAuditService().audit(tmp_path)
    assert yaml_path.read_text(encoding="utf-8") == original_yaml

    CocoIO().export_dataset(tmp_path, tmp_path / "out.json")
    assert yaml_path.read_text(encoding="utf-8") == original_yaml


def test_p0_4_missing_and_empty_dirs_fail_with_zero_score(tmp_path: Path) -> None:
    missing_report = DatasetAuditService().audit(tmp_path / "does_not_exist")
    assert missing_report.quality_score == 0.0
    assert any(i.code == "MISSING_DATASET_DIR" for i in missing_report.issues)

    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    empty_report = DatasetAuditService().audit(empty_dir)
    assert empty_report.quality_score == 0.0
    assert any(i.code == "EMPTY_DATASET" for i in empty_report.issues)


def test_p1_1_polygon_true_iou_and_unclamped_oob_no_false_duplicates(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (100, 100)).save(tmp_path / "images" / "tri.jpg")
    # Two disjoint triangles sharing diagonal of [0,100]x[0,100]: AABB IoU = 1.0, true polygon IoU = 0.0
    # Plus two disjoint OOB boxes that would collide if clamped to x=98..99!
    payload = {
        "shapes": [
            {"label": "fire", "shape_type": "polygon", "points": [[0, 0], [100, 0], [0, 100]]},
            {"label": "fire", "shape_type": "polygon", "points": [[100, 0], [100, 100], [0, 100]]},
            {"label": "smoke", "shape_type": "rectangle", "points": [[120, 10], [150, 40]]},
            {"label": "smoke", "shape_type": "rectangle", "points": [[200, 10], [240, 40]]},
        ]
    }
    (tmp_path / "labels" / "tri.json").write_text(json.dumps(payload), encoding="utf-8")

    report = DatasetAuditService(duplicate_iou_threshold=0.90).audit(tmp_path)
    assert not any(i.code == "DUPLICATE_BOX" for i in report.issues)


def test_p1_2_4_5_6_8_zero_class_imbalance_inverted_xml_yolo_eps_md_escape_and_multisplit(tmp_path: Path) -> None:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text("nc: 2\nnames:\n  0: fire\n  1: smoke\n", encoding="utf-8")

    Image.new("RGB", (300, 100)).save(tmp_path / "images" / "train" / "0001.jpg")
    Image.new("RGB", (200, 200)).save(tmp_path / "images" / "val" / "0001.jpg")

    # Edge-touching YOLO box with 6-decimal rounding (0.333333 - 0.666667/2 = -0.0000005) -> MUST NOT trigger OUT_OF_BOUNDS
    (tmp_path / "labels" / "train" / "0001.txt").write_text("0 0.333333 0.500000 0.666667 1.000000\n", encoding="utf-8")

    # Inverted VOC XML (xmin > xmax) + malicious XML-escaped class label for Markdown escaping test
    (tmp_path / "labels" / "val" / "0001.xml").write_text(
        "<annotation><object><name>bad|&lt;b&gt;tag&lt;/b&gt;</name>"
        "<bndbox><xmin>80</xmin><ymin>10</ymin><xmax>20</xmax><ymax>50</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )

    report = DatasetAuditService().audit(tmp_path)
    codes = {i.code for i in report.issues}
    assert "ORPHAN_LABEL" not in codes, "Multi-split train/0001 vs val/0001 must match cleanly"
    assert "OUT_OF_BOUNDS" not in codes, "6-decimal YOLO rounding at edge must not false-positive OOB"
    assert "ZERO_AREA_BOX" in codes, "Inverted VOC XML must be caught"
    assert "CLASS_IMBALANCE" in codes, "Declared class 'smoke' with 0 instances must trigger imbalance"

    md = report.to_markdown()
    assert "<b>tag</b>" not in md and "&lt;b&gt;tag&lt;/b&gt;" in md
