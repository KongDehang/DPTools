"""Thin PyQt6 dialog wrapping pure headless DatasetAuditService."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..services.dataset_audit import AuditReport


class DatasetAuditDialog(QDialog):
    def __init__(self, report: AuditReport, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.report = report
        self.setWindowTitle("数据集质量体检报告 (Dataset Quality Audit)")
        self.setStyleSheet("QDialog { background: #161d26; color: #e7edf5; }")
        self.resize(860, 560)

        layout = QVBoxLayout(self)

        summary_label = QLabel(
            f"综合评分：{report.quality_score:.1f} / 100  |  "
            f"图像：{report.total_images}（未标注 {report.unlabeled_images}）  |  "
            f"总框数：{report.total_boxes}  |  "
            f"Error：{report.error_count}  Warning：{report.warning_count}"
        )
        summary_label.setStyleSheet("font-weight: 600; font-size: 13px; padding: 6px 0;")
        layout.addWidget(summary_label)

        self.table = QTableWidget(len(report.issues), 4, self)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(["严重级", "缺陷码", "文件", "详细说明"])
        self.table.horizontalHeader().setStretchLastSection(True)
        for row, issue in enumerate(report.issues):
            self.table.setItem(row, 0, QTableWidgetItem(issue.severity.upper()))
            self.table.setItem(row, 1, QTableWidgetItem(issue.code))
            self.table.setItem(row, 2, QTableWidgetItem(issue.file))
            self.table.setItem(row, 3, QTableWidgetItem(issue.message))
        self.table.resizeColumnsToContents()
        layout.addWidget(self.table, 3)

        self.preview = QPlainTextEdit(self)
        self.preview.setReadOnly(True)
        self.preview.setPlainText(report.to_markdown())
        layout.addWidget(self.preview, 2)

        btn_row = QHBoxLayout()
        export_json_btn = QPushButton("导出 JSON 报告", self)
        export_json_btn.clicked.connect(self._export_json)
        export_md_btn = QPushButton("导出 Markdown 报告", self)
        export_md_btn.clicked.connect(self._export_markdown)
        close_btn = QPushButton("关闭", self)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(export_json_btn)
        btn_row.addWidget(export_md_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _export_json(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, "导出 JSON 体检报告", "dataset_audit.json", "JSON (*.json)")
        if not target:
            return
        try:
            Path(target).write_text(self.report.to_json(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", f"无法写入文件：{exc}")
            return
        QMessageBox.information(self, "导出成功", f"已保存 JSON 报告至：{target}")

    def _export_markdown(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, "导出 Markdown 体检报告", "dataset_audit.md", "Markdown (*.md)")
        if not target:
            return
        try:
            Path(target).write_text(self.report.to_markdown(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", f"无法写入文件：{exc}")
            return
        QMessageBox.information(self, "导出成功", f"已保存 Markdown 报告至：{target}")
