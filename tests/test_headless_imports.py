"""EARS-01: Headless core modules MUST import cleanly without PyQt6."""

from __future__ import annotations

import subprocess
import sys


def test_headless_services_import_without_pyqt6() -> None:
    code = (
        "import sys\n"
        "sys.modules['PyQt6'] = None\n"
        "sys.modules['PyQt6.QtCore'] = None\n"
        "sys.modules['PyQt6.QtGui'] = None\n"
        "sys.modules['PyQt6.QtWidgets'] = None\n"
        "from labeltool.models import Box, AnnotationDocument\n"
        "from labeltool.services import AnnotationIO, ClassManager, DatasetService, DocumentHistory\n"
        "from labeltool.services.coco_io import CocoIO\n"
        "from labeltool.services.dataset_audit import DatasetAuditService\n"
        "import labeltool.cli as cli\n"
        "assert Box is not None and CocoIO is not None and DatasetAuditService is not None and cli is not None\n"
        "print('HEADLESS_OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Headless import failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "HEADLESS_OK" in res.stdout
