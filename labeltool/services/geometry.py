"""Pure geometry, true polygon IoU, and path-confinement helpers (zero PyQt6 / cv2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw


@dataclass(slots=True)
class RawShape:
    """Unclamped raw annotation geometry preserved before Box.clamp() hides defects."""

    class_name: str
    is_polygon: bool
    x1: float
    y1: float
    x2: float
    y2: float
    points: list[tuple[float, float]]


def shoelace_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def rect_iou(ax1: float, ay1: float, ax2: float, ay2: float, bx1: float, by1: float, bx2: float, by2: float) -> float:
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def shape_iou(a: RawShape, b: RawShape) -> float:
    """Exact rectangle IoU, or true local-ROI rasterized polygon IoU when polygons are present."""
    aabb = rect_iou(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2)
    if aabb <= 0.0:
        return 0.0
    if not a.is_polygon and not b.is_polygon:
        return aabb

    # Tight union ROI rasterization via Pillow (exact for concave/convex polygons, zero cv2 needed)
    min_x = min(a.x1, b.x1)
    min_y = min(a.y1, b.y1)
    max_x = max(a.x2, b.x2)
    max_y = max(a.y2, b.y2)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)

    # Cap raster resolution at 256px longest side for bounded O(1) memory & speed
    scale = min(1.0, 256.0 / max(span_x, span_y))
    if max(span_x, span_y) < 64.0:
        scale = min(4.0, 128.0 / max(span_x, span_y))
    grid_w = max(2, int(round(span_x * scale)) + 2)
    grid_h = max(2, int(round(span_y * scale)) + 2)

    def _to_pts(shape: RawShape) -> list[tuple[float, float]]:
        pts = shape.points if shape.is_polygon else [
            (shape.x1, shape.y1),
            (shape.x2, shape.y1),
            (shape.x2, shape.y2),
            (shape.x1, shape.y2),
        ]
        return [((x - min_x) * scale, (y - min_y) * scale) for x, y in pts]

    mask_a = Image.new("1", (grid_w, grid_h), 0)
    mask_b = Image.new("1", (grid_w, grid_h), 0)
    ImageDraw.Draw(mask_a).polygon(_to_pts(a), fill=1)
    ImageDraw.Draw(mask_b).polygon(_to_pts(b), fill=1)

    bytes_a = mask_a.tobytes()
    bytes_b = mask_b.tobytes()
    inter_bits = sum((ba & bb).bit_count() for ba, bb in zip(bytes_a, bytes_b))
    union_bits = sum((ba | bb).bit_count() for ba, bb in zip(bytes_a, bytes_b))
    return (inter_bits / union_bits) if union_bits > 0 else 0.0


def validate_safe_rel_path(file_name: str, out_dir: Path, suffix: str) -> Path:
    """Confine untrusted COCO file_name strictly inside out_dir while preserving safe subdirs."""
    raw = str(file_name or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Unsafe empty or NUL file_name: {file_name!r}")
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized:
        raise ValueError(f"Absolute or drive-prefixed file_name rejected: {file_name!r}")

    posix = PurePosixPath(normalized)
    parts = [part for part in posix.parts if part != ""]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError(f"Path traversal component rejected in file_name: {file_name!r}")

    stem = Path(parts[-1]).stem
    if not stem or stem in {".", ".."}:
        raise ValueError(f"Invalid filename stem in file_name: {file_name!r}")

    parent_parts = list(parts[:-1])
    if parent_parts and parent_parts[0].lower() in {"image", "images", "img", "imgs", "jpegimages"}:
        parent_parts = parent_parts[1:]
    rel_parent = Path(*parent_parts) if parent_parts else Path()
    target = (out_dir / rel_parent / f"{stem}{suffix}").resolve()
    root_resolved = out_dir.resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Resolved output path escapes target directory: {file_name!r}")
    return target
