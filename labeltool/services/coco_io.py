"""Pure headless COCO JSON bidirectional export and import service."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from PIL import Image

from ..models import Box
from .annotation_io import AnnotationIO
from .class_manager import ClassManager
from .dataset import DatasetService


@dataclass(slots=True)
class CocoExportSummary:
    output_path: Path
    image_count: int
    annotation_count: int
    category_count: int
    skipped_corrupt_files: int = 0


@dataclass(slots=True)
class CocoImportSummary:
    output_dir: Path
    files_written: int
    annotation_count: int
    category_count: int


def read_image_size(image_path: Path) -> tuple[int, int]:
    """Read image (width, height) using Pillow without requiring PyQt6 or OpenCV."""
    with Image.open(image_path) as img:
        return int(img.width), int(img.height)


class CocoIO:
    """Bidirectional COCO JSON converter compatible with headless servers and LabelBox."""

    def __init__(self, annotation_io: AnnotationIO | None = None) -> None:
        self.annotation_io = annotation_io or AnnotationIO()

    def export_dataset(
        self,
        root_dir: str | Path,
        output_json: str | Path,
        *,
        class_manager: ClassManager | None = None,
    ) -> CocoExportSummary:
        root = Path(root_dir)
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        dataset = DatasetService()
        image_paths = dataset.scan(root)

        cm = ClassManager()
        if class_manager is not None:
            cm.restore(class_manager.snapshot())
            cm.root_dir = root
        else:
            cm.load_from_root(root)

        images_payload: list[dict[str, Any]] = []
        annotations_payload: list[dict[str, Any]] = []
        ann_id = 1
        skipped_corrupt = 0

        for image_id, image_path in enumerate(image_paths, start=1):
            width, height = read_image_size(image_path)
            rel_name = dataset.display_name(image_path).replace("\\", "/")
            images_payload.append(
                {
                    "id": image_id,
                    "file_name": rel_name,
                    "width": width,
                    "height": height,
                }
            )

            label_path = dataset.find_label_for_image(image_path)
            if not label_path:
                continue

            load_res = self.annotation_io.load_annotation_with_diagnostics(label_path, (width, height), cm)
            if load_res.has_errors and not load_res.boxes:
                skipped_corrupt += 1
                continue

            for box in load_res.boxes:
                cat_id = cm.ensure_name(box.class_name)
                ordered = box.ordered()
                bbox_w = float(ordered.x2 - ordered.x1)
                bbox_h = float(ordered.y2 - ordered.y1)
                bbox = [float(ordered.x1), float(ordered.y1), bbox_w, bbox_h]
                poly_pts = box.polygon_points()
                flat_seg = [float(coord) for pt in poly_pts for coord in pt]
                area = float(box.area())
                annotations_payload.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": int(cat_id),
                        "bbox": bbox,
                        "area": area,
                        "segmentation": [flat_seg] if len(flat_seg) >= 6 else [],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        categories_payload = [
            {"id": int(cid), "name": name, "supercategory": "object"}
            for cid, name in cm.sorted_items()
        ]
        coco_doc = {
            "info": {"description": "Exported by DPTools LabelBox CocoIO", "version": "1.0"},
            "licenses": [],
            "images": images_payload,
            "annotations": annotations_payload,
            "categories": categories_payload,
        }
        out_path.write_text(json.dumps(coco_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return CocoExportSummary(
            output_path=out_path,
            image_count=len(images_payload),
            annotation_count=len(annotations_payload),
            category_count=len(categories_payload),
            skipped_corrupt_files=skipped_corrupt,
        )

    def load_coco(self, coco_json: str | Path) -> tuple[dict[str, tuple[tuple[int, int], list[Box]]], dict[int, str]]:
        path = Path(coco_json)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"COCO JSON root must be an object: {path}")

        categories: dict[int, str] = {}
        for cat in data.get("categories", []):
            cid = int(cat["id"])
            categories[cid] = str(cat.get("name", f"ID {cid}")).strip() or f"ID {cid}"

        images_by_id: dict[int, tuple[str, tuple[int, int]]] = {}
        boxes_by_file: dict[str, tuple[tuple[int, int], list[Box]]] = {}
        for img in data.get("images", []):
            img_id = int(img["id"])
            fname = str(img.get("file_name", f"{img_id}.jpg"))
            size = (int(img.get("width", 0)), int(img.get("height", 0)))
            images_by_id[img_id] = (fname, size)
            boxes_by_file[fname] = (size, [])

        for ann in data.get("annotations", []):
            img_id = int(ann["image_id"])
            if img_id not in images_by_id:
                continue
            fname, (width, height) = images_by_id[img_id]
            cid = int(ann["category_id"])
            class_name = categories.setdefault(cid, f"ID {cid}")
            box = self._annotation_to_box(ann, class_name, width, height)
            if box is not None:
                boxes_by_file[fname][1].append(box)

        return boxes_by_file, categories

    def import_coco(
        self,
        coco_json: str | Path,
        output_dir: str | Path,
        *,
        target_format: str = "json",
    ) -> CocoImportSummary:
        if target_format not in {"json", "txt", "xml"}:
            raise ValueError(f"Unsupported import target_format: {target_format}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        boxes_by_file, categories = self.load_coco(coco_json)

        cm = ClassManager()
        cm.root_dir = out_dir
        cm.yaml_path = out_dir / "data.yaml"
        for cid, name in sorted(categories.items()):
            cm.ensure_id(cid, name)
        cm.sync_to_yaml(force=True)

        suffix = {"json": ".json", "txt": ".txt", "xml": ".xml"}[target_format]
        files_written = 0
        total_annotations = 0

        for file_name, (size, boxes) in boxes_by_file.items():
            stem = Path(file_name).stem
            target_file = out_dir / f"{stem}{suffix}"
            self.annotation_io.save_annotation(
                target_file,
                boxes,
                size,
                cm,
                image_name=Path(file_name).name,
            )
            files_written += 1
            total_annotations += len(boxes)

        return CocoImportSummary(
            output_dir=out_dir,
            files_written=files_written,
            annotation_count=total_annotations,
            category_count=len(categories),
        )

    def _annotation_to_box(
        self,
        ann: dict[str, Any],
        class_name: str,
        width: int,
        height: int,
    ) -> Box | None:
        bbox = ann.get("bbox")
        seg = ann.get("segmentation")

        # Distinguish true polygon vs 4-corner axis-aligned rectangle stored in segmentation
        if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
            coords = [float(v) for v in seg[0]]
            pts = [(int(round(coords[i])), int(round(coords[i + 1]))) for i in range(0, len(coords) - 1, 2)]
            if not self._is_axis_aligned_rect(pts, bbox):
                box = Box.from_polygon(pts, class_name)
                return box.clamp(width, height) if width > 0 and height > 0 else box.ordered()

        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = [float(v) for v in bbox]
            box = Box(int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)), class_name)
            return box.clamp(width, height) if width > 0 and height > 0 else box.ordered()

        return None

    def _is_axis_aligned_rect(self, pts: list[tuple[int, int]], bbox: Any) -> bool:
        if len(pts) != 4 or not isinstance(bbox, list) or len(bbox) != 4:
            return False
        x, y, w, h = [int(round(float(v))) for v in bbox]
        expected = {(x, y), (x + w, y), (x + w, y + h), (x, y + h)}
        return set(pts) == expected
