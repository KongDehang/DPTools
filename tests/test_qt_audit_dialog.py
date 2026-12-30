"""EARS-12: Offscreen PyQt6 integration test for DatasetAuditDialog and MainWindow wiring."""

from __future__ import annotations

import os
import pytest

PyQt6 = pytest.importorskip("PyQt6")


def test_qt_audit_dialog_and_main_window_buttons() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QAbstractItemView, QApplication

    from labeltool.services.dataset_audit import AuditIssue, AuditReport
    from labeltool.ui.audit_dialog import DatasetAuditDialog
    from labeltool.ui.main_window import AnnotationMainWindow

    app = QApplication.instance() or QApplication([])
    window = AnnotationMainWindow()
    assert window.export_audit_button is not None
    assert window.export_coco_button is not None

    report = AuditReport(
        root_dir="demo",
        total_images=3,
        total_labels=3,
        labeled_images=2,
        unlabeled_images=1,
        total_boxes=5,
        class_counts={"fire": 4, "smoke": 1},
        issues=[AuditIssue("DUPLICATE_BOX", "warning", "a.txt", "IoU=0.95")],
        quality_score=96.0,
    )
    dialog = DatasetAuditDialog(report, window)
    assert dialog.table.rowCount() == 1
    assert dialog.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert "DUPLICATE_BOX" in dialog.preview.toPlainText()
    dialog.close()
    window.close()
    app.processEvents()
