"""Structured diagnostic annotation parser (never silently swallows corruption or mutates disk)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Callable
import xml.etree.ElementTree as ET

from ..models import Box
from .class_manager import ClassManager
from .geometry import shoelace_area

_STRICT_UINT_RE = re.compile(r"^\d+$")


@dataclass(slots=True)
class LoadDiagnostic:
    code: str
    message: str
    severity: str = "error"
    line: int | None = None


@dataclass(slots=True)
class LoadResult:
    boxes: list[Box] = field(default_factory=list)
    diagnostics: list[LoadDiagnostic] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(item.severity == "error" for item in self.diagnostics)


def load_with_diagnostics(
    label_path: str | Path | None,
    image_size: tuple[int, int],
    class_manager: ClassManager,
    mask_loader: Callable[[Path, ClassManager, int, int], list[Box]] | None = None,
    *,
    sync_yaml: bool = False,
) -> LoadResult:
    if not label_path:
        return LoadResult()

    path = Path(label_path)
    if not path.exists():
        return LoadResult(diagnostics=[LoadDiagnostic("MISSING_LABEL", f"Label file not found: {path}")])

    width, height = image_size
    suffix = path.suffix.lower()
    diagnostics: list[LoadDiagnostic] = []
    boxes: list[Box] = []

    if suffix == ".json":
        boxes, diagnostics = _load_json_diag(path, class_manager, width, height)
    elif suffix == ".xml":
        boxes, diagnostics = _load_xml_diag(path, class_manager, width, height)
    elif suffix == ".txt":
        boxes, diagnostics = _load_txt_diag(path, class_manager, width, height)
    elif suffix == ".png" and mask_loader is not None:
        try:
            boxes = mask_loader(path, class_manager, width, height)
        except (ImportError, OSError, ValueError) as exc:
            diagnostics.append(LoadDiagnostic("CORRUPT_MASK", f"Failed to load mask PNG {path.name}: {exc}"))
    else:
        diagnostics.append(LoadDiagnostic("UNSUPPORTED_FORMAT", f"Unsupported label format: {path.suffix}"))

    if sync_yaml and class_manager.is_dirty:
        class_manager.sync_to_yaml()
    return LoadResult(boxes=boxes, diagnostics=diagnostics)


def _load_json_diag(path: Path, cm: ClassManager, width: int, height: int) -> tuple[list[Box], list[LoadDiagnostic]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [], [LoadDiagnostic("CORRUPT_JSON", f"Invalid JSON in {path.name}: {exc}")]
    if not isinstance(data, dict) or "shapes" not in data or not isinstance(data["shapes"], list):
        return [], [LoadDiagnostic("CORRUPT_JSON", f"Missing valid 'shapes' list in {path.name}")]

    boxes: list[Box] = []
    diagnostics: list[LoadDiagnostic] = []
    for idx, shape in enumerate(data["shapes"], 1):
        if not isinstance(shape, dict):
            diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Shape #{idx} is not an object"))
            continue
        raw_points = shape.get("points")
        if not isinstance(raw_points, list) or len(raw_points) < 2:
            diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Shape #{idx} has fewer than 2 points"))
            continue
        pts: list[tuple[float, float]] = []
        bad_pt = False
        non_finite = False
        for pt in raw_points:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                bad_pt = True
                break
            try:
                fx, fy = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                bad_pt = True
                break
            if not (math.isfinite(fx) and math.isfinite(fy)):
                non_finite = True
                break
            pts.append((fx, fy))
        if non_finite:
            diagnostics.append(LoadDiagnostic("NON_FINITE_COORD", f"Shape #{idx} contains NaN/Inf coordinate"))
            continue
        if bad_pt:
            diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Shape #{idx} contains malformed vertex"))
            continue

        class_name = cm.resolve_label_token(str(shape.get("label", "object")))
        shape_type = str(shape.get("shape_type", "") or "").strip().lower()
        if shape_type == "polygon" or len(pts) >= 3:
            if len(pts) < 3 or shoelace_area(pts) <= 0.0:
                diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Polygon #{idx} has <3 vertices or zero area"))
                continue
            boxes.append(Box.from_polygon(pts, class_name).clamp(width, height))
        else:
            (x1, y1), (x2, y2) = pts[0], pts[1]
            if abs(x2 - x1) <= 0.0 or abs(y2 - y1) <= 0.0:
                diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Rectangle #{idx} has zero width or height"))
                continue
            boxes.append(Box.from_points(pts[:2], class_name).clamp(width, height))
    return boxes, diagnostics


def _load_xml_diag(path: Path, cm: ClassManager, width: int, height: int) -> tuple[list[Box], list[LoadDiagnostic]]:
    try:
        raw_xml = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [LoadDiagnostic("CORRUPT_XML", f"Cannot read XML {path.name}: {exc}")]
    if "<!ENTITY" in raw_xml.upper() or "<!DOCTYPE" in raw_xml.upper():
        return [], [LoadDiagnostic("CORRUPT_XML", f"Rejected XML with DTD/ENTITY declaration: {path.name}")]
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        return [], [LoadDiagnostic("CORRUPT_XML", f"Invalid XML in {path.name}: {exc}")]

    boxes: list[Box] = []
    diagnostics: list[LoadDiagnostic] = []
    for idx, obj in enumerate(root.findall("object"), 1):
        name_node = obj.find("name")
        bndbox = obj.find("bndbox")
        if name_node is None or bndbox is None:
            diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"XML object #{idx} missing name or bndbox"))
            continue
        try:
            x1 = float(bndbox.findtext("xmin", ""))
            y1 = float(bndbox.findtext("ymin", ""))
            x2 = float(bndbox.findtext("xmax", ""))
            y2 = float(bndbox.findtext("ymax", ""))
        except ValueError as exc:
            diagnostics.append(LoadDiagnostic("CORRUPT_XML", f"XML object #{idx} invalid bbox: {exc}"))
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            diagnostics.append(LoadDiagnostic("NON_FINITE_COORD", f"XML object #{idx} has NaN/Inf coordinate"))
            continue
        if x2 <= x1 or y2 <= y1:
            diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"XML object #{idx} has inverted or zero-area bbox"))
            continue
        class_name = cm.resolve_label_token(name_node.text or "object")
        boxes.append(Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), class_name).clamp(width, height))
    return boxes, diagnostics


def _load_txt_diag(path: Path, cm: ClassManager, width: int, height: int) -> tuple[list[Box], list[LoadDiagnostic]]:
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [], [LoadDiagnostic("CORRUPT_TXT_LINE", f"Cannot read UTF-8 text in {path.name}: {exc}")]

    boxes: list[Box] = []
    diagnostics: list[LoadDiagnostic] = []
    for line_no, raw_line in enumerate(raw_lines, 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            diagnostics.append(LoadDiagnostic("CORRUPT_TXT_LINE", f"Line {line_no} has {len(parts)} columns (expected >= 5)", line=line_no))
            continue
        if not _STRICT_UINT_RE.match(parts[0]):
            diagnostics.append(LoadDiagnostic("CORRUPT_TXT_LINE", f"Line {line_no} has invalid class ID token {parts[0]!r}", line=line_no))
            continue
        try:
            values = [float(v) for v in parts[1:]]
        except ValueError:
            diagnostics.append(LoadDiagnostic("CORRUPT_TXT_LINE", f"Line {line_no} contains non-numeric coordinates", line=line_no))
            continue
        if not all(math.isfinite(v) for v in values):
            diagnostics.append(LoadDiagnostic("NON_FINITE_COORD", f"Line {line_no} contains NaN or Inf coordinate", line=line_no))
            continue
        class_name = cm.ensure_id(int(parts[0]))
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            pts = [(values[i] * width, values[i + 1] * height) for i in range(0, len(values), 2)]
            if shoelace_area(pts) <= 0.0:
                diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Line {line_no} polygon has zero area", line=line_no))
                continue
            boxes.append(Box.from_polygon(pts, class_name).clamp(width, height))
        elif len(parts) == 5:
            cx, cy, bw, bh = values
            if bw <= 0.0 or bh <= 0.0:
                diagnostics.append(LoadDiagnostic("DEGENERATE_SHAPE", f"Line {line_no} YOLO box has non-positive width/height", line=line_no))
                continue
            boxes.append(
                Box(
                    int(round((cx - bw / 2.0) * width)),
                    int(round((cy - bh / 2.0) * height)),
                    int(round((cx + bw / 2.0) * width)),
                    int(round((cy + bh / 2.0) * height)),
                    class_name,
                ).clamp(width, height)
            )
        else:
            diagnostics.append(LoadDiagnostic("CORRUPT_TXT_LINE", f"Line {line_no} has odd polygon coordinate count", line=line_no))
    return boxes, diagnostics
