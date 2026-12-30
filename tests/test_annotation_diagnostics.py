"""EARS-02: Diagnostic annotation loading without silent data-corruption swallowing."""

from __future__ import annotations

from pathlib import Path

from labeltool.services.annotation_io import AnnotationIO
from labeltool.services.class_manager import ClassManager


def test_corrupt_json_emits_diagnostic_instead_of_silent_empty(tmp_path: Path) -> None:
    bad_json = tmp_path / "broken.json"
    bad_json.write_text('{"shapes": [{"label": "fire", "points": [[1,2]', encoding="utf-8")

    io = AnnotationIO()
    cm = ClassManager()
    result = io.load_annotation_with_diagnostics(bad_json, (640, 480), cm)

    assert result.boxes == []
    assert any(d.code == "CORRUPT_JSON" for d in result.diagnostics)
    assert result.has_errors is True


def test_corrupt_xml_emits_diagnostic(tmp_path: Path) -> None:
    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<annotation><object><name>fire</object>", encoding="utf-8")

    io = AnnotationIO()
    cm = ClassManager()
    result = io.load_annotation_with_diagnostics(bad_xml, (640, 480), cm)

    assert result.boxes == []
    assert any(d.code == "CORRUPT_XML" for d in result.diagnostics)


def test_yolo_txt_nan_and_malformed_lines_emit_diagnostics_while_preserving_valid_boxes(tmp_path: Path) -> None:
    txt = tmp_path / "mixed.txt"
    txt.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "0 nan 0.5 0.2 0.2\n"
        "bad_row_only_two_cols 0.1\n"
        "0 0.3 0.3 inf 0.1\n",
        encoding="utf-8",
    )

    io = AnnotationIO()
    cm = ClassManager()
    cm.ensure_id(0, "fire")
    result = io.load_annotation_with_diagnostics(txt, (100, 100), cm)

    assert len(result.boxes) == 1
    codes = {d.code for d in result.diagnostics}
    assert "NON_FINITE_COORD" in codes
    assert "CORRUPT_TXT_LINE" in codes


def test_legacy_load_annotation_remains_backwards_compatible(tmp_path: Path) -> None:
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    io = AnnotationIO()
    cm = ClassManager()
    assert io.load_annotation(bad_json, (640, 480), cm) == []
