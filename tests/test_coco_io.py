"""EARS-03 & EARS-04: Standard COCO JSON bidirectional export and import fidelity."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from labeltool.models import Box
from labeltool.services.annotation_io import AnnotationIO
from labeltool.services.class_manager import ClassManager
from labeltool.services.coco_io import CocoIO


def _create_sample_dataset(root: Path) -> Path:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    (root / "data.yaml").write_text("nc: 2\nnames:\n  0: fire\n  1: smoke\n", encoding="utf-8")

    Image.new("RGB", (200, 100), color=(20, 30, 40)).save(img_dir / "frame_01.jpg")
    Image.new("RGB", (320, 240), color=(40, 50, 60)).save(img_dir / "frame_02.png")

    cm = ClassManager()
    cm.load_from_root(root)
    io = AnnotationIO()

    # Frame 1: rectangle + polygon in LabelMe JSON
    rect = Box(10, 20, 60, 70, "fire")
    poly = Box.from_polygon([(100, 10), (150, 10), (150, 60), (120, 80)], "smoke")
    io.save_annotation(lbl_dir / "frame_01.json", [rect, poly], (200, 100), cm, image_name="frame_01.jpg")

    # Frame 2: rectangle in YOLO TXT
    rect2 = Box(32, 24, 160, 120, "fire")
    io.save_annotation(lbl_dir / "frame_02.txt", [rect2], (320, 240), cm, image_name="frame_02.png")
    return root


def test_coco_export_schema_bbox_xywh_and_polygon_segmentation(tmp_path: Path) -> None:
    ds = _create_sample_dataset(tmp_path / "ds")
    coco_out = tmp_path / "annotations_coco.json"

    coco_io = CocoIO()
    summary = coco_io.export_dataset(ds, coco_out)

    assert coco_out.exists()
    assert summary.image_count == 2
    assert summary.annotation_count == 3

    payload = json.loads(coco_out.read_text(encoding="utf-8"))
    assert len(payload["images"]) == 2
    assert len(payload["annotations"]) == 3
    cat_by_name = {c["name"]: c["id"] for c in payload["categories"]}
    assert cat_by_name == {"fire": 0, "smoke": 1}

    # Check COCO bbox convention [x_min, y_min, width, height] for frame_01 rect (10,20)-(60,70)
    anns = payload["annotations"]
    rect_ann = next(a for a in anns if a["category_id"] == 0 and a["bbox"] == [10.0, 20.0, 50.0, 50.0])
    assert rect_ann["area"] == 2500.0
    assert rect_ann["iscrowd"] == 0

    # Check polygon segmentation preserved with 8 flattened coordinates (4 vertices)
    poly_ann = next(a for a in anns if a["category_id"] == 1)
    assert len(poly_ann["segmentation"]) == 1
    assert len(poly_ann["segmentation"][0]) == 8
    assert poly_ann["bbox"] == [100.0, 10.0, 50.0, 70.0]
    assert poly_ann["area"] > 0


def test_coco_import_round_trip_preserves_boxes_polygons_and_classes(tmp_path: Path) -> None:
    ds = _create_sample_dataset(tmp_path / "ds")
    coco_out = tmp_path / "coco.json"
    import_dir = tmp_path / "imported_labels"

    coco_io = CocoIO()
    coco_io.export_dataset(ds, coco_out)
    import_summary = coco_io.import_coco(coco_out, import_dir, target_format="json")

    assert import_summary.files_written == 2
    assert import_summary.annotation_count == 3
    assert (import_dir / "data.yaml").exists()

    cm = ClassManager()
    cm.load_from_root(import_dir)
    io = AnnotationIO()
    boxes = io.load_annotation(import_dir / "frame_01.json", (200, 100), cm)
    assert len(boxes) == 2

    rect_box = next(b for b in boxes if not b.is_polygon)
    assert (rect_box.x1, rect_box.y1, rect_box.x2, rect_box.y2) == (10, 20, 60, 70)
    assert rect_box.class_name == "fire"

    poly_box = next(b for b in boxes if b.is_polygon)
    assert poly_box.class_name == "smoke"
    assert poly_box.polygon_points() == [(100, 10), (150, 10), (150, 60), (120, 80)]
