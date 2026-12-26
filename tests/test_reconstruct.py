"""Unit tests for the layout-adaptive XeLaTeX reconstruction engine."""

from unittest.mock import patch

import numpy as np
from PIL import Image

from exam_ocr.reconstruct.extract import classify_layout_preset, extract_exam_document
from exam_ocr.reconstruct.render import (
    compile_exam_pdf,
    escape_latex_preserving_math,
    render_exam_tex,
)
from exam_ocr.reconstruct.schema import (
    PRESET_IDS,
    ExamDocument,
    ExamHeader,
    ExamQuestion,
    ExamSection,
    LayoutConfig,
)


def _sample_doc(preset: str = "fast_modern_two_col") -> ExamDocument:
    return ExamDocument(
        header=ExamHeader(
            title="Design and Analysis of Algorithms",
            course_code="CS2009",
            exam_type="Final Exam",
            date="Spring 2026",
            instructors="Qasim Jan",
            total_time="3",
            total_marks="60",
            total_questions="2",
            program="CS",
            semester="Spring 2026",
        ),
        layout=LayoutConfig(preset=preset, note_lines=["Attempt all questions."]),
        sections=[
            ExamSection(
                heading="CLO 1: Analyze complexity",
                questions=[
                    ExamQuestion(
                        label="Q1",
                        prompt_latex="Explain Big-O & 100% tight bounds for $T(n) = 2T(n/2) + n$.",
                        marks="10 marks",
                        blocks=[
                            {"type": "subparts", "style": "a)", "items": ["Part A", "Part B"], "marks": ["5 marks", "5 marks"]},
                            {"type": "answer_space", "height_cm": 2.0},
                        ],
                    )
                ],
            )
        ],
    )


def test_escape_latex_preserving_math():
    raw = "Compute 50% of A & B for $T_1(n) = n^2$ and user_name #1."
    out = escape_latex_preserving_math(raw)
    assert r"50\%" in out
    assert r"A \& B" in out
    assert r"$T_1(n) = n^2$" in out  # math untouched
    assert r"user\_name \#1" in out


def test_schema_round_trip():
    doc = _sample_doc("fast_classic_letterhead")
    restored = ExamDocument.from_dict(doc.to_dict())
    assert restored.layout.preset == "fast_classic_letterhead"
    assert restored.header.course_code == "CS2009"
    assert restored.sections[0].questions[0].blocks[0]["type"] == "subparts"


def test_all_four_presets_render_valid_tex(tmp_path):
    for preset in PRESET_IDS:
        tex = render_exam_tex(_sample_doc(preset), tmp_path / "assets")
        assert r"\documentclass[" in tex
        assert r"\qmarks{" in tex
        assert r"\marks{" not in tex  # avoid exam.cls collision
        assert r"\begin{document}" in tex and r"\end{document}" in tex
        if preset == "fast_classic_letterhead":
            assert "NOTE:" in tex
            assert "Student Name:" in tex
        if preset == "fast_modern_two_col":
            assert "Do not write below this line:" in tex


def test_classify_layout_preset():
    assert classify_layout_preset("Quiz No 1\nTime Allowed: 10 Minutes") == "fast_compact_quiz"
    assert classify_layout_preset("NOTE: NO ANSWER-SHEET REQUIRED\nProgram: CS") == "fast_classic_letterhead"
    assert classify_layout_preset("Course Instructor(s)\nDo not write below this line") == "fast_modern_two_col"
    assert classify_layout_preset("Midterm Exam\nSection A") == "generic_clean_exam"


def test_extract_exam_document_offline():
    md = "# CS2009\n\n### Q1: Prove $f(n)=O(n^2)$ [10 marks]\nShow steps."
    doc = extract_exam_document(md, meta={"course": "CS2009", "title": "DAA", "exam": "Quiz", "year": 2018, "semester": "Spring"})
    assert doc.header.course_code == "CS2009"
    assert len(doc.sections[0].questions) == 1


def test_compile_tikz_fallback_to_crop(tmp_path):
    scan = tmp_path / "page_01.jpg"
    arr = np.full((200, 200, 3), 240, dtype=np.uint8)
    Image.fromarray(arr).save(scan)

    doc = _sample_doc("fast_classic_letterhead")
    doc.sections[0].questions[0].blocks.append(
        {
            "type": "figure",
            "mode": "tikz",
            "tikz_code": r"\begin{tikzpicture}\BROKEN\end{tikzpicture}",
            "norm_box": [0.1, 0.1, 0.9, 0.9],
            "source_page_idx": 0,
        }
    )

    calls = []

    def fake_xelatex(tex_path, out_dir):
        calls.append(tex_path.read_text(encoding="utf-8"))
        m = type("Proc", (), {"returncode": 1 if len(calls) == 1 else 0, "stdout": "err"})()
        if len(calls) == 2:
            (out_dir / "paper.pdf").write_bytes(b"%PDF-1.4 dummy")
        return m

    with patch("exam_ocr.reconstruct.render.shutil.which", return_value="/usr/bin/xelatex"), patch(
        "exam_ocr.reconstruct.render._run_xelatex", side_effect=fake_xelatex
    ):
        res = compile_exam_pdf(doc, tmp_path / "out", source_pages=[scan])
    assert res.ok is True
    assert res.used_fallback is True
    assert r"\includegraphics" in calls[1]
