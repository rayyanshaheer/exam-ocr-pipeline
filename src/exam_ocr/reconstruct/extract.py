"""Layout preset classifier and structured ExamDocument v2 extractor.

Works offline deterministically from `paper.md` + `meta.yaml`, and optionally
refines layout classification & JSON extraction via local Ollama `qwen3-vl`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from ..engines.ollama_vlm import call_ollama_vision, default_ollama_host, encode_image_b64
from .schema import (
    PRESET_IDS,
    ExamDocument,
    ExamHeader,
    ExamQuestion,
    ExamSection,
    LayoutConfig,
)

_Q_SPLIT_RE = re.compile(
    r"(?=^(?:#{2,4}\s*(?:Question|Q\.?\s*\d+)|Q\.?\s*\d+[\):\.]|Question\s+\d+[:\.]?))",
    re.MULTILINE | re.IGNORECASE,
)


def classify_layout_preset(header_text: str) -> str:
    """Fast heuristic classifier mapping exam header text to one of 4 presets."""
    t = (header_text or "").lower()
    if re.search(r"\bquiz\s*(?:no\.?)?\s*\d", t):
        return "fast_compact_quiz"
    if "no answer-sheet" in t or "no answer sheet" in t or "instructor name:" in t or "program:" in t:
        return "fast_classic_letterhead"
    if "course instructor(s)" in t or "do not write below" in t or "clo 1" in t or "clo # 1" in t or "clo #" in t:
        return "fast_modern_two_col"
    if "national university" in t and "peshawar" in t:
        return "fast_classic_letterhead"
    return "generic_clean_exam"


def _parse_questions_from_md(paper_md: str) -> List[ExamSection]:
    parts = [p.strip() for p in _Q_SPLIT_RE.split(paper_md) if p.strip()]
    questions: List[ExamQuestion] = []
    for p in parts:
        lines = [ln.rstrip() for ln in p.splitlines()]
        first = lines[0].strip() if lines else ""
        if not re.match(r"^(?:#{2,4}\s*)?(?:Question|Q\.?)\s*\d+", first, re.IGNORECASE):
            continue
        clean_first = re.sub(r"^#{2,4}\s*", "", first)
        lbl_m = re.match(r"((?:Question|Q\.?)\s*\d+[a-z]?)[:\.\)]?\s*(.*)$", clean_first, re.IGNORECASE)
        label = lbl_m.group(1) if lbl_m else "Q?"
        rest_first = lbl_m.group(2).strip() if lbl_m else clean_first
        marks_m = re.search(r"\[([^\]]*mark[^\]]*)\]", p, re.IGNORECASE)
        marks = marks_m.group(1).strip() if marks_m else None
        prompt = rest_first
        body_lines = lines[1:]
        blocks = []
        if body_lines:
            body_text = "\n".join(body_lines).strip()
            if body_text:
                blocks.append({"type": "text", "latex": body_text})
        questions.append(ExamQuestion(label=label, prompt_latex=prompt, marks=marks, blocks=blocks))
    if not questions:
        clean = paper_md.strip()
        if clean:
            questions.append(ExamQuestion(label="Q1", prompt_latex="", blocks=[{"type": "text", "latex": clean}]))
    return [ExamSection(heading=None, questions=questions)]


def _extract_json_from_text(raw: str) -> Optional[Dict]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(s[start : end + 1])
    except json.JSONDecodeError:
        return None


def extract_exam_document(
    paper_md: str,
    meta: Optional[Dict] = None,
    scan_pages: Optional[List[Path]] = None,
    preset: str = "auto",
    use_vlm: bool = False,
    ollama_host: Optional[str] = None,
    model: str = "qwen3-vl:4b-instruct",
) -> ExamDocument:
    """Build a structured `ExamDocument` v2 from `paper.md` + `meta.yaml` (+ optional VLM refinement)."""
    meta = meta or {}
    chosen_preset = preset if preset in PRESET_IDS else classify_layout_preset(paper_md[:1800])

    if use_vlm and scan_pages:
        try:
            b64 = encode_image_b64(scan_pages[0], max_dim=1024)
            host = (ollama_host or default_ollama_host()).rstrip("/")
            res = call_ollama_vision(host=host, model=model, image_b64=b64, timeout_sec=180)
            parsed = _extract_json_from_text(res.get("text", ""))
            if parsed and "header" in parsed and "sections" in parsed:
                return ExamDocument.from_dict(parsed)
        except Exception:
            pass

    instructors = meta.get("instructors") or ["Unknown"]
    if isinstance(instructors, list):
        inst_str = ", ".join(str(x) for x in instructors)
    else:
        inst_str = str(instructors)

    semester = str(meta.get("semester") or "")
    year = meta.get("year")
    sem_str = f"{semester} {year}".strip() if year else semester
    title = str(meta.get("title") or meta.get("course") or "Exam Paper")
    code = str(meta.get("course") or "")
    exam_type = str(meta.get("exam") or "Exam").replace("_", " ")
    total_marks = str(meta.get("total_marks") or "")
    sections = _parse_questions_from_md(paper_md)
    q_count = sum(len(s.questions) for s in sections)

    header = ExamHeader(
        title=title,
        exam_type=exam_type,
        date=sem_str,
        instructors=inst_str,
        total_time="",
        total_marks=total_marks,
        total_questions=str(q_count),
        campus=str(meta.get("campus") or "Peshawar Campus"),
        course_code=code,
        semester=sem_str,
    )
    layout = LayoutConfig(preset=chosen_preset)
    return ExamDocument(header=header, sections=sections, layout=layout)
