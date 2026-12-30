"""Pure headless COCO JSON bidirectional export and import service (path-safe & read-only export)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from ..models import Box
from .annotation_io import AnnotationIO
from .class_manager import ClassManager
from .dataset import DatasetService
from .geometry import shoelace_area, validate_safe_rel_path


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
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        dataset = DatasetService()
        image_paths = dataset.scan(root)

        # Detached read-only ClassManager: never mutates source data.yaml on disk (P0-3)
        cm = ClassManager()
        if class_manager is not None:
            cm.restore(class_manager.snapshot())
        else:
            cm.load_from_root(root)
        cm.root_dir = None
        cm.yaml_path = None

        images_payload: list[dict[str, Any]] = []
        annotations_payload: list[dict[str, Any]] = []
        ann_id = 1
        skipped_corrupt = 0

        for image_id, image_path in enumerate(image_paths, start=1):
            try:
                width, height = read_image_size(image_path)
            except (OSError, ValueError):
                skipped_corrupt += 1
                continue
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

            load_res = self.annotation_io.load_annotation_with_diagnostics(
                label_path, (width, height), cm, sync_yaml=False
            )
            if load_res.has_errors and not load_res.boxes:
                skipped_corrupt += 1
                continue

            for box in load_res.boxes:
                cat_id = cm.ensure_name(box.class_name)
                ordered = box.ordered()
                bbox_w = float(ordered.x2 - ordered.x1)
                bbox_h = float(ordered.y2 - ordered.y1)
                if bbox_w <= 0.0 or bbox_h <= 0.0:
                    continue
                poly_pts = [(float(x), float(y)) for x, y in box.polygon_points()]
                area = shoelace_area(poly_pts) if box.is_polygon else (bbox_w * bbox_h)
                if area <= 0.0:
                    continue
                flat_seg = [coord for pt in poly_pts for coord in pt]
                annotations_payload.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": int(cat_id),
                        "bbox": [float(ordered.x1), float(ordered.y1), bbox_w, bbox_h],
                        "area": round(area, 4),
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
            fname = str(img.get("file_name", "")).strip() or f"{img_id}.jpg"
            if fname in boxes_by_file:
                raise ValueError(f"Duplicate image file_name in COCO JSON: {fname!r}")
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
            boxes_by_file[fname][1].extend(self._annotation_to_boxes(ann, class_name, width, height))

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

        suffix = {"json": ".json", "txt": ".txt", "xml": ".xml"}[target_format]
        resolved_targets: list[tuple[str, Path, tuple[int, int], list[Box]]] = []
        seen_targets: set[Path] = set()

        # Validate ALL paths and sizes up front before writing any file (P0-1 & P1-7)
        for file_name, (size, boxes) in boxes_by_file.items():
            if target_format == "txt" and (size[0] <= 0 or size[1] <= 0):
                raise ValueError(f"Cannot export YOLO TXT without positive image dimensions for {file_name!r}")
            target_file = validate_safe_rel_path(file_name, out_dir, suffix)
            if target_file in seen_targets:
                raise ValueError(f"Target annotation path collision detected for {file_name!r} -> {target_file}")
            seen_targets.add(target_file)
            resolved_targets.append((file_name, target_file, size, boxes))

        cm = ClassManager()
        cm.root_dir = out_dir
        cm.yaml_path = out_dir / "data.yaml"
        for cid, name in sorted(categories.items()):
            cm.ensure_id(cid, name)
        cm.sync_to_yaml(force=True)

        files_written = 0
        total_annotations = 0
        for file_name, target_file, size, boxes in resolved_targets:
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

    def _annotation_to_boxes(
        self,
        ann: dict[str, Any],
        class_name: str,
        width: int,
        height: int,
    ) -> list[Box]:
        bbox = ann.get("bbox")
        seg = ann.get("segmentation")
        results: list[Box] = []

        if isinstance(seg, list) and seg:
            for part in seg:
                if not isinstance(part, list) or len(part) < 6 or len(part) % 2 != 0:
                    continue
                try:
                    coords = [float(v) for v in part]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in coords):
                    continue
                pts = [(int(round(coords[i])), int(round(coords[i + 1]))) for i in range(0, len(coords), 2)]
                if len(seg) == 1 and self._is_axis_aligned_rect(pts, bbox):
                    break
                if shoelace_area([(float(x), float(y)) for x, y in pts]) <= 0.0:
                    continue
                box = Box.from_polygon(pts, class_name)
                results.append(box.clamp(width, height) if width > 0 and height > 0 else box.ordered())
            if results:
                return results

        if isinstance(bbox, list) and len(bbox) == 4:
            try:
                x, y, w, h = [float(v) for v in bbox]
            except (TypeError, ValueError):
                return []
            if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0.0 or h <= 0.0:
                return []
            box = Box(int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)), class_name)
            return [box.clamp(width, height) if width > 0 and height > 0 else box.ordered()]

        return []

    def _is_axis_aligned_rect(self, pts: list[tuple[int, int]], bbox: Any) -> bool:
        if len(pts) != 4 or not isinstance(bbox, list) or len(bbox) != 4:
            return False
        try:
            x, y, w, h = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            return False
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        return set(pts) == {(x1, y1), (x2, y1), (x2, y2), (x1, y2)}
