"""Pure headless CV Dataset Quality Audit Engine (zero PyQt6 / OpenCV required)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from .annotation_io import AnnotationIO
from .class_manager import ClassManager
from .coco_io import read_image_size
from .dataset import DatasetService
from .geometry import RawShape, shape_iou, shoelace_area

_STRICT_UINT_RE = re.compile(r"^\d+$")
_YOLO_BOUND_EPS = 1e-3  # Guard against 6-decimal YOLO serialization rounding (P1-5)


def _escape_md(text: object) -> str:
    cleaned = str(text).replace("\r", " ").replace("\n", " ")
    return cleaned.replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;").replace("`", "'")


@dataclass(slots=True)
class AuditIssue:
    code: str
    severity: str  # "error" | "warning" | "info"
    file: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "file": self.file,
            "message": self.message,
            "details": self.details,
        }


@dataclass(slots=True)
class AuditReport:
    root_dir: str
    total_images: int
    total_labels: int
    labeled_images: int
    unlabeled_images: int
    total_boxes: int
    class_counts: dict[str, int]
    issues: list[AuditIssue] = field(default_factory=list)
    quality_score: float = 100.0

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "info")

    def to_dict(self) -> dict[str, Any]:
        by_code: dict[str, int] = {}
        for issue in self.issues:
            by_code[issue.code] = by_code.get(issue.code, 0) + 1
        return {
            "root_dir": self.root_dir,
            "summary": {
                "total_images": self.total_images,
                "total_labels": self.total_labels,
                "labeled_images": self.labeled_images,
                "unlabeled_images": self.unlabeled_images,
                "total_boxes": self.total_boxes,
                "error_count": self.error_count,
                "warning_count": self.warning_count,
                "info_count": self.info_count,
                "quality_score": round(self.quality_score, 2),
                "issue_counts": by_code,
            },
            "class_counts": self.class_counts,
            "issues": [i.to_dict() for i in self.issues],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        lines = [
            "# DPTools 数据集质量体检报告",
            "",
            f"- **数据集目录**: `{_escape_md(self.root_dir)}`",
            f"- **综合质量评分**: **{self.quality_score:.1f} / 100**",
            f"- **图像 / 标注文件**: {self.total_images} / {self.total_labels}（已标注 {self.labeled_images}，无标注 {self.unlabeled_images}，总框数 {self.total_boxes}）",
            f"- **诊断汇总**: Error `{self.error_count}` | Warning `{self.warning_count}` | Info `{self.info_count}`",
            "",
            "## 类别分布",
        ]
        if self.class_counts:
            for cls_name, cnt in sorted(self.class_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"- `{_escape_md(cls_name)}`: {cnt}")
        else:
            lines.append("- （暂无有效标注类别）")

        lines.extend(["", "## 发现的问题明细"])
        if not self.issues:
            lines.append("- 未发现任何数据质量缺陷。")
        else:
            lines.append("| 严重级 | 缺陷码 | 文件 | 说明 |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for item in self.issues:
                lines.append(
                    f"| {_escape_md(item.severity.upper())} | `{_escape_md(item.code)}` | "
                    f"`{_escape_md(item.file)}` | {_escape_md(item.message)} |"
                )
        return "\n".join(lines) + "\n"


class DatasetAuditService:
    """Headless pre-training dataset quality auditor catching 6 CV defect classes."""

    def __init__(
        self,
        *,
        duplicate_iou_threshold: float = 0.90,
        imbalance_ratio_threshold: float = 10.0,
        annotation_io: AnnotationIO | None = None,
    ) -> None:
        if not (0.0 < float(duplicate_iou_threshold) <= 1.0):
            raise ValueError("duplicate_iou_threshold must be in (0.0, 1.0]")
        if float(imbalance_ratio_threshold) <= 1.0:
            raise ValueError("imbalance_ratio_threshold must be > 1.0")
        self.duplicate_iou_threshold = float(duplicate_iou_threshold)
        self.imbalance_ratio_threshold = float(imbalance_ratio_threshold)
        self.annotation_io = annotation_io or AnnotationIO()

    def audit(self, root_dir: str | Path) -> AuditReport:
        root = Path(root_dir).resolve()
        if not root.exists() or not root.is_dir():
            issue = AuditIssue("MISSING_DATASET_DIR", "error", str(root), f"Dataset directory does not exist: {root}")
            return AuditReport(str(root), 0, 0, 0, 0, 0, {}, [issue], quality_score=0.0)

        dataset = DatasetService()
        image_paths = dataset.scan(root)

        # Read-only ClassManager snapshot (never writes data.yaml during audit, P0-3)
        cm = ClassManager()
        cm.load_from_root(root)
        declared_ids: set[int] | None = set(cm.id_to_name.keys()) if cm.yaml_path and cm.id_to_name else None
        class_counts: dict[str, int] = {name: 0 for name in cm.id_to_name.values()} if declared_ids else {}
        cm.root_dir = None
        cm.yaml_path = None

        issues: list[AuditIssue] = []
        if not image_paths:
            issues.append(AuditIssue("EMPTY_DATASET", "error", str(root), "Dataset directory contains 0 images"))
            return AuditReport(str(root), 0, len(dataset.label_paths), 0, 0, 0, class_counts, issues, quality_score=0.0)

        matched_labels: set[Path] = set()
        labeled_images = 0
        unlabeled_images = 0
        total_boxes = 0

        for image_path in image_paths:
            rel_img = dataset.display_name(image_path).replace("\\", "/")
            try:
                width, height = read_image_size(image_path)
            except (OSError, ValueError) as exc:
                issues.append(AuditIssue("CORRUPT_IMAGE", "error", rel_img, f"Unable to open image: {exc}"))
                continue

            label_path = dataset.find_label_for_image(image_path)
            if label_path is None:
                unlabeled_images += 1
                issues.append(AuditIssue("UNLABELED_IMAGE", "warning", rel_img, "Image has no matching label file"))
                continue

            matched_labels.add(label_path.resolve())
            rel_lbl = dataset.display_name(label_path).replace("\\", "/")
            raw_issues, raw_shapes, has_corrupt = self._inspect_label_file(
                label_path, rel_lbl, width, height, cm, declared_ids
            )
            issues.extend(raw_issues)

            if has_corrupt and not raw_shapes:
                continue
            if not raw_shapes:
                unlabeled_images += 1
                issues.append(AuditIssue("UNLABELED_IMAGE", "warning", rel_img, f"Label file {rel_lbl} contains 0 valid boxes"))
                continue

            labeled_images += 1
            total_boxes += len(raw_shapes)
            for shp in raw_shapes:
                if declared_ids is None or shp.class_name in class_counts:
                    class_counts[shp.class_name] = class_counts.get(shp.class_name, 0) + 1
            self._check_duplicate_shapes(raw_shapes, rel_lbl, issues)

        for label_path in dataset.label_paths:
            if label_path.resolve() not in matched_labels:
                rel_lbl = dataset.display_name(label_path).replace("\\", "/")
                issues.append(AuditIssue("ORPHAN_LABEL", "warning", rel_lbl, "Label file has no matching image"))

        # Check long-tail class imbalance including 0-instance declared classes (P1-2)
        if len(class_counts) >= 2:
            max_cls, max_cnt = max(class_counts.items(), key=lambda kv: kv[1])
            min_cls, min_cnt = min(class_counts.items(), key=lambda kv: kv[1])
            if max_cnt > 0 and min_cnt == 0:
                issues.append(
                    AuditIssue(
                        "CLASS_IMBALANCE",
                        "warning",
                        "data.yaml",
                        f"Declared class '{min_cls}' has 0 instances while '{max_cls}' has {max_cnt}",
                        details={"max_class": max_cls, "max_count": max_cnt, "min_class": min_cls, "min_count": 0, "ratio": None},
                    )
                )
            elif min_cnt > 0 and (max_cnt / min_cnt) >= self.imbalance_ratio_threshold:
                ratio = max_cnt / min_cnt
                issues.append(
                    AuditIssue(
                        "CLASS_IMBALANCE",
                        "warning",
                        "data.yaml",
                        f"Severe class imbalance: '{max_cls}' ({max_cnt}) vs '{min_cls}' ({min_cnt}), ratio={ratio:.1f}x",
                        details={"max_class": max_cls, "max_count": max_cnt, "min_class": min_cls, "min_count": min_cnt, "ratio": round(ratio, 2)},
                    )
                )

        score = self._compute_quality_score(len(image_paths), issues)
        return AuditReport(
            root_dir=str(root),
            total_images=len(image_paths),
            total_labels=len(dataset.label_paths),
            labeled_images=labeled_images,
            unlabeled_images=unlabeled_images,
            total_boxes=total_boxes,
            class_counts=class_counts,
            issues=issues,
            quality_score=score,
        )

    def _inspect_label_file(
        self,
        path: Path,
        rel_lbl: str,
        width: int,
        height: int,
        cm: ClassManager,
        declared_ids: set[int] | None,
    ) -> tuple[list[AuditIssue], list[RawShape], bool]:
        suffix = path.suffix.lower()
        if suffix == ".json":
            return self._inspect_json(path, rel_lbl, width, height, cm)
        if suffix == ".xml":
            return self._inspect_xml(path, rel_lbl, width, height, cm)
        if suffix == ".txt":
            return self._inspect_txt(path, rel_lbl, width, height, cm, declared_ids)

        res = self.annotation_io.load_annotation_with_diagnostics(path, (width, height), cm, sync_yaml=False)
        issues = [
            AuditIssue("CORRUPT_LABEL", "error", rel_lbl, diag.message, details={"raw_code": diag.code})
            for diag in res.diagnostics
        ]
        shapes = [
            RawShape(
                b.class_name,
                b.is_polygon,
                float(b.ordered().x1),
                float(b.ordered().y1),
                float(b.ordered().x2),
                float(b.ordered().y2),
                [(float(x), float(y)) for x, y in b.polygon_points()],
            )
            for b in res.boxes
        ]
        return issues, shapes, res.has_errors

    def _inspect_json(
        self, path: Path, rel_lbl: str, width: int, height: int, cm: ClassManager
    ) -> tuple[list[AuditIssue], list[RawShape], bool]:
        issues: list[AuditIssue] = []
        shapes: list[RawShape] = []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Corrupt JSON: {exc}")], [], True

        if not isinstance(data, dict) or "shapes" not in data or not isinstance(data["shapes"], list):
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, "JSON missing valid 'shapes' list")], [], True

        for idx, shape in enumerate(data["shapes"], 1):
            if not isinstance(shape, dict):
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Shape #{idx} is not a JSON object"))
                continue
            raw_pts = shape.get("points")
            if not isinstance(raw_pts, list):
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Shape #{idx} points is not a list"))
                continue
            try:
                pts = [(float(p[0]), float(p[1])) for p in raw_pts]
            except (TypeError, ValueError, IndexError):
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Shape #{idx} has invalid point format"))
                continue
            if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in pts):
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Shape #{idx} contains NaN/Inf coordinate"))
                continue

            label = cm.resolve_label_token(str(shape.get("label", "object")))
            shape_type = str(shape.get("shape_type", "") or "").strip().lower()
            is_poly = shape_type == "polygon" or len(pts) >= 3

            if any(x < 0 or y < 0 or x > width or y > height for x, y in pts):
                issues.append(AuditIssue("OUT_OF_BOUNDS", "warning", rel_lbl, f"Shape #{idx} ({label}) exceeds {width}x{height}"))

            if is_poly:
                if len(pts) < 3 or shoelace_area(pts) <= 0.0:
                    issues.append(AuditIssue("DEGENERATE_POLYGON", "error", rel_lbl, f"Polygon #{idx} ({label}) has <3 points or zero area"))
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                shapes.append(RawShape(label, True, min(xs), min(ys), max(xs), max(ys), pts))
            else:
                if len(pts) < 2:
                    issues.append(AuditIssue("ZERO_AREA_BOX", "error", rel_lbl, f"Rectangle #{idx} ({label}) has <2 points"))
                    continue
                (x1, y1), (x2, y2) = pts[0], pts[1]
                if abs(x2 - x1) <= 0.0 or abs(y2 - y1) <= 0.0:
                    issues.append(AuditIssue("ZERO_AREA_BOX", "error", rel_lbl, f"Rectangle #{idx} ({label}) has zero width or height"))
                    continue
                shapes.append(RawShape(label, False, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), []))

        return issues, shapes, any(i.code == "CORRUPT_LABEL" for i in issues)

    def _inspect_xml(
        self, path: Path, rel_lbl: str, width: int, height: int, cm: ClassManager
    ) -> tuple[list[AuditIssue], list[RawShape], bool]:
        issues: list[AuditIssue] = []
        shapes: list[RawShape] = []
        try:
            raw_xml = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Unreadable XML: {exc}")], [], True
        if "<!ENTITY" in raw_xml.upper() or "<!DOCTYPE" in raw_xml.upper():
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, "Rejected XML containing DTD/ENTITY")], [], True
        try:
            root = ET.fromstring(raw_xml)
        except ET.ParseError as exc:
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Corrupt XML: {exc}")], [], True

        for idx, obj in enumerate(root.findall("object"), 1):
            name_node, bnd = obj.find("name"), obj.find("bndbox")
            if name_node is None or bnd is None:
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"XML object #{idx} missing name or bndbox"))
                continue
            try:
                x1, y1, x2, y2 = (
                    float(bnd.findtext("xmin", "")),
                    float(bnd.findtext("ymin", "")),
                    float(bnd.findtext("xmax", "")),
                    float(bnd.findtext("ymax", "")),
                )
            except ValueError as exc:
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"XML object #{idx} non-numeric bbox: {exc}"))
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"XML object #{idx} has NaN/Inf"))
                continue
            label = cm.resolve_label_token(name_node.text or "object")
            if min(x1, x2) < 0 or min(y1, y2) < 0 or max(x1, x2) > width or max(y1, y2) > height:
                issues.append(AuditIssue("OUT_OF_BOUNDS", "warning", rel_lbl, f"XML object #{idx} ({label}) exceeds {width}x{height}"))
            if x2 <= x1 or y2 <= y1:
                issues.append(AuditIssue("ZERO_AREA_BOX", "error", rel_lbl, f"XML object #{idx} ({label}) has inverted or zero-area bbox"))
                continue
            shapes.append(RawShape(label, False, x1, y1, x2, y2, []))
        return issues, shapes, any(i.code == "CORRUPT_LABEL" for i in issues)

    def _inspect_txt(
        self,
        path: Path,
        rel_lbl: str,
        width: int,
        height: int,
        cm: ClassManager,
        declared_ids: set[int] | None,
    ) -> tuple[list[AuditIssue], list[RawShape], bool]:
        issues: list[AuditIssue] = []
        shapes: list[RawShape] = []
        try:
            raw_lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            return [AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Unreadable TXT: {exc}")], [], True

        has_corrupt = False
        for line_no, raw_line in enumerate(raw_lines, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                has_corrupt = True
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Line {line_no}: expected >= 5 columns, got {len(parts)}"))
                continue
            if not _STRICT_UINT_RE.match(parts[0]):
                has_corrupt = True
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Line {line_no}: invalid non-integer/negative class ID {parts[0]!r}"))
                continue
            try:
                vals = [float(v) for v in parts[1:]]
            except ValueError:
                has_corrupt = True
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Line {line_no}: non-numeric coordinate"))
                continue
            if not all(math.isfinite(v) for v in vals):
                has_corrupt = True
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Line {line_no}: NaN/Inf coordinate"))
                continue

            cid = int(parts[0])
            if declared_ids is not None and cid not in declared_ids:
                issues.append(AuditIssue("UNDEFINED_CLASS_ID", "error", rel_lbl, f"Line {line_no}: class ID {cid} is not defined in data.yaml"))
            class_name = cm.ensure_id(cid)

            if len(parts) == 5:
                cx, cy, bw, bh = vals
                if bw <= 0.0 or bh <= 0.0:
                    issues.append(AuditIssue("ZERO_AREA_BOX", "error", rel_lbl, f"Line {line_no}: non-positive YOLO width/height ({bw}, {bh})"))
                    continue
                x1, y1 = (cx - bw / 2.0) * width, (cy - bh / 2.0) * height
                x2, y2 = (cx + bw / 2.0) * width, (cy + bh / 2.0) * height
                if x1 < -_YOLO_BOUND_EPS or y1 < -_YOLO_BOUND_EPS or x2 > width + _YOLO_BOUND_EPS or y2 > height + _YOLO_BOUND_EPS:
                    issues.append(AuditIssue("OUT_OF_BOUNDS", "warning", rel_lbl, f"Line {line_no}: YOLO box extends outside {width}x{height}"))
                shapes.append(RawShape(class_name, False, x1, y1, x2, y2, []))
            elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                pts = [(vals[i] * width, vals[i + 1] * height) for i in range(0, len(vals), 2)]
                if any(x < -_YOLO_BOUND_EPS or y < -_YOLO_BOUND_EPS or x > width + _YOLO_BOUND_EPS or y > height + _YOLO_BOUND_EPS for x, y in pts):
                    issues.append(AuditIssue("OUT_OF_BOUNDS", "warning", rel_lbl, f"Line {line_no}: YOLO polygon extends outside {width}x{height}"))
                if shoelace_area(pts) <= 0.0:
                    issues.append(AuditIssue("DEGENERATE_POLYGON", "error", rel_lbl, f"Line {line_no}: degenerate zero-area YOLO polygon"))
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                shapes.append(RawShape(class_name, True, min(xs), min(ys), max(xs), max(ys), pts))
            else:
                has_corrupt = True
                issues.append(AuditIssue("CORRUPT_LABEL", "error", rel_lbl, f"Line {line_no}: malformed YOLO column count ({len(parts)})"))

        return issues, shapes, has_corrupt

    def _check_duplicate_shapes(self, shapes: list[RawShape], rel_lbl: str, issues: list[AuditIssue]) -> None:
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                if shapes[i].class_name != shapes[j].class_name:
                    continue
                iou = shape_iou(shapes[i], shapes[j])
                if iou >= self.duplicate_iou_threshold:
                    issues.append(
                        AuditIssue(
                            "DUPLICATE_BOX",
                            "warning",
                            rel_lbl,
                            f"Shapes #{i + 1} & #{j + 1} ({shapes[i].class_name}) overlap with IoU={iou:.3f} >= {self.duplicate_iou_threshold:.2f}",
                            details={"box_indices": [i, j], "class_name": shapes[i].class_name, "iou": round(iou, 4)},
                        )
                    )

    def _compute_quality_score(self, total_images: int, issues: list[AuditIssue]) -> float:
        if total_images == 0:
            return 0.0
        penalty = sum(12.0 if i.severity == "error" else (4.0 if i.severity == "warning" else 1.0) for i in issues)
        return max(0.0, round(100.0 - penalty, 2))
