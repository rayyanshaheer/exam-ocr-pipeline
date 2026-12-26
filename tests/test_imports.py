"""Verify all exam_ocr package modules import cleanly after refactoring."""

import importlib
import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "exam_ocr",
        "exam_ocr.clean",
        "exam_ocr.verify",
        "exam_ocr.run_pipeline",
        "exam_ocr.export_pdf",
        "exam_ocr.hardware",
        "exam_ocr.github_pr",
        "exam_ocr.queue",
        "exam_ocr.cli",
        "exam_ocr.engines.ocr_engines",
        "exam_ocr.engines.ollama_vlm",
        "exam_ocr.reconstruct.schema",
        "exam_ocr.reconstruct.figures",
    ],
)
def test_imports_cleanly(module_name: str):
    mod = importlib.import_module(module_name)
    assert mod is not None
