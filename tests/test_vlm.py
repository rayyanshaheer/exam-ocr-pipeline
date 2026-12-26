"""Unit tests for VLM Markdown assembly."""

import json

from exam_ocr.engines.ollama_vlm import write_vlm_markdowns


def test_write_vlm_markdowns_heading_and_no_trailing_hr(tmp_path):
    target_root = tmp_path / "legacy-quiz-old"
    vlm_json = target_root / "OCR_Output" / "vlm" / "json"
    vlm_json.mkdir(parents=True)
    (vlm_json / "page_01.json").write_text(
        json.dumps(
            {
                "ok": True,
                "source_relpath": "page_01.jpg",
                "model": "qwen2.5vl:3b",
                "elapsed_sec": 12.3,
                "text": "Question 1: Test",
            }
        ),
        encoding="utf-8",
    )

    write_vlm_markdowns(target_root)
    md = (target_root / "OCR_Output" / "vlm" / "by_paper" / "root.md").read_text(encoding="utf-8")
    assert md.startswith("# legacy-quiz-old\n")
    assert "page_01.jpg" not in md
    assert "Transcribed by" not in md
    assert not md.rstrip().endswith("---")


def test_write_vlm_markdowns_separator_between_pages(tmp_path):
    target_root = tmp_path / "2026-spring-final"
    vlm_json = target_root / "OCR_Output" / "vlm" / "json" / "Finals"
    vlm_json.mkdir(parents=True)
    for idx in (1, 2):
        (vlm_json / f"page_0{idx}.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "source_relpath": f"Finals/page_0{idx}.jpg",
                    "model": "qwen2.5vl:3b",
                    "elapsed_sec": 1.0,
                    "text": f"Question {idx}: Hello",
                }
            ),
            encoding="utf-8",
        )

    write_vlm_markdowns(target_root)
    md = (target_root / "OCR_Output" / "vlm" / "by_paper" / "Finals.md").read_text(encoding="utf-8")
    assert md.startswith("# Finals\n")
    assert "<!-- page 2 -->" in md
    assert "page_01.jpg" not in md
    assert "Transcribed by" not in md
    assert not md.rstrip().endswith("---")
