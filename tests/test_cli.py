"""EARS-11: Headless CLI tests for audit, export-coco, and import-coco."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from PIL import Image


def test_cli_audit_and_coco_roundtrip_headless(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir(parents=True)
    (ds / "data.yaml").write_text("nc: 1\nnames:\n  0: fire\n", encoding="utf-8")
    Image.new("RGB", (200, 100)).save(ds / "images" / "a.jpg")
    (ds / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    json_report = tmp_path / "audit.json"
    md_report = tmp_path / "audit.md"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "labeltool.cli",
            "audit",
            str(ds),
            "--json-out",
            str(json_report),
            "--md-out",
            str(md_report),
            "--fail-on-error",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert json_report.exists() and md_report.exists()
    parsed = json.loads(json_report.read_text(encoding="utf-8"))
    assert parsed["summary"]["error_count"] == 0

    coco_file = tmp_path / "out_coco.json"
    res_exp = subprocess.run(
        [sys.executable, "-m", "labeltool.cli", "export-coco", str(ds), "-o", str(coco_file)],
        capture_output=True,
        text=True,
    )
    assert res_exp.returncode == 0, res_exp.stderr
    assert coco_file.exists()

    imp_dir = tmp_path / "reimported"
    res_imp = subprocess.run(
        [sys.executable, "-m", "labeltool.cli", "import-coco", str(coco_file), "-o", str(imp_dir), "--format", "json"],
        capture_output=True,
        text=True,
    )
    assert res_imp.returncode == 0, res_imp.stderr
    assert (imp_dir / "a.json").exists()


def test_cli_audit_fail_on_error_returns_exit_code_2(tmp_path: Path) -> None:
    ds = tmp_path / "bad_ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir(parents=True)
    Image.new("RGB", (100, 100)).save(ds / "images" / "bad.jpg")
    (ds / "labels" / "bad.json").write_text("{corrupt", encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-m", "labeltool.cli", "audit", str(ds), "--fail-on-error"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
