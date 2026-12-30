"""Headless CLI entrypoint for DPTools (runs without PyQt6 on Linux servers / CI).

Usage:
  python -m labeltool.cli audit <dataset_dir> [--json-out report.json] [--md-out report.md] [--fail-on-error]
  python -m labeltool.cli export-coco <dataset_dir> -o annotations.json
  python -m labeltool.cli import-coco <annotations.json> -o <output_dir> [--format json|txt|xml]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .services.coco_io import CocoIO
from .services.dataset_audit import DatasetAuditService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m labeltool.cli", description="DPTools headless CV dataset CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run 6-category CV dataset quality audit")
    p_audit.add_argument("dataset_dir", help="Dataset root directory")
    p_audit.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    p_audit.add_argument("--md-out", default=None, help="Optional path to write Markdown report")
    p_audit.add_argument("--iou-threshold", type=float, default=0.90, help="Duplicate box IoU threshold (default 0.90)")
    p_audit.add_argument("--imbalance-ratio", type=float, default=10.0, help="Class imbalance warning ratio (default 10.0)")
    p_audit.add_argument("--fail-on-error", action="store_true", help="Exit with code 2 if error-level issues are found")

    p_exp = sub.add_parser("export-coco", help="Export dataset annotations to standard COCO JSON")
    p_exp.add_argument("dataset_dir", help="Dataset root directory")
    p_exp.add_argument("-o", "--output", required=True, help="Output COCO JSON file path")

    p_imp = sub.add_parser("import-coco", help="Import COCO JSON annotations into LabelMe/YOLO/VOC files")
    p_imp.add_argument("coco_json", help="Source COCO JSON file")
    p_imp.add_argument("-o", "--output-dir", required=True, help="Target output directory for label files")
    p_imp.add_argument("--format", dest="target_format", default="json", choices=["json", "txt", "xml"])

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)

    if args.command == "audit":
        try:
            svc = DatasetAuditService(
                duplicate_iou_threshold=args.iou_threshold,
                imbalance_ratio_threshold=args.imbalance_ratio,
            )
            report = svc.audit(args.dataset_dir)
        except ValueError as exc:
            print(f"[AUDIT ERROR] {exc}", file=sys.stderr)
            return 2

        if args.json_out:
            out_json = Path(args.json_out)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(report.to_json(), encoding="utf-8")
        if args.md_out:
            out_md = Path(args.md_out)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(report.to_markdown(), encoding="utf-8")
        print(
            f"[AUDIT] score={report.quality_score:.1f}/100 | "
            f"images={report.total_images} boxes={report.total_boxes} | "
            f"errors={report.error_count} warnings={report.warning_count}"
        )
        if args.fail_on_error and report.error_count > 0:
            return 2
        return 0

    if args.command == "export-coco":
        try:
            summary = CocoIO().export_dataset(args.dataset_dir, args.output)
        except (FileNotFoundError, OSError, ValueError) as exc:
            print(f"[COCO EXPORT ERROR] {exc}", file=sys.stderr)
            return 2
        print(
            f"[COCO EXPORT] wrote {summary.output_path} | "
            f"images={summary.image_count} annotations={summary.annotation_count} categories={summary.category_count}"
        )
        return 0

    if args.command == "import-coco":
        try:
            summary = CocoIO().import_coco(args.coco_json, args.output_dir, target_format=args.target_format)
        except (FileNotFoundError, OSError, ValueError) as exc:
            print(f"[COCO IMPORT ERROR] {exc}", file=sys.stderr)
            return 2
        print(
            f"[COCO IMPORT] wrote {summary.files_written} files to {summary.output_dir} | "
            f"annotations={summary.annotation_count} categories={summary.category_count}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
