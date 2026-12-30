from __future__ import annotations

from .annotation_io import AnnotationIO, LoadDiagnostic, LoadResult
from .class_manager import ClassManager
from .coco_io import CocoExportSummary, CocoImportSummary, CocoIO
from .dataset import DatasetService
from .dataset_audit import AuditIssue, AuditReport, DatasetAuditService
from .history import DocumentHistory

_LAZY_QT_EXPORTS: dict[str, tuple[str, str]] = {
    "AutosaveController": (".autosave", "AutosaveController"),
    "SHORTCUT_DEFINITIONS": (".shortcut_manager", "SHORTCUT_DEFINITIONS"),
    "SHORTCUT_DEFINITIONS_BY_KEY": (".shortcut_manager", "SHORTCUT_DEFINITIONS_BY_KEY"),
    "default_shortcut_bindings": (".shortcut_manager", "default_shortcut_bindings"),
    "format_shortcut_for_display": (".shortcut_manager", "format_shortcut_for_display"),
    "load_shortcut_bindings": (".shortcut_manager", "load_shortcut_bindings"),
    "save_shortcut_bindings": (".shortcut_manager", "save_shortcut_bindings"),
    "to_key_sequence": (".shortcut_manager", "to_key_sequence"),
}


def __getattr__(name: str):
    if name in _LAZY_QT_EXPORTS:
        import importlib

        module_name, attr_name = _LAZY_QT_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AnnotationIO",
    "AuditIssue",
    "AuditReport",
    "AutosaveController",
    "ClassManager",
    "CocoExportSummary",
    "CocoImportSummary",
    "CocoIO",
    "DatasetAuditService",
    "DatasetService",
    "DocumentHistory",
    "LoadDiagnostic",
    "LoadResult",
    "SHORTCUT_DEFINITIONS",
    "SHORTCUT_DEFINITIONS_BY_KEY",
    "default_shortcut_bindings",
    "format_shortcut_for_display",
    "load_shortcut_bindings",
    "save_shortcut_bindings",
    "to_key_sequence",
]
