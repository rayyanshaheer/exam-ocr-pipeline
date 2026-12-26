"""Structured schema for exact print-ready exam paper reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ExamHeader:
    title: str
    exam_type: str
    date: str
    instructors: str
    total_time: str
    total_marks: str
    total_questions: str
    university: str = ""
    campus: str = ""
    course_code: str = ""
    student_fields_left: List[str] = field(default_factory=lambda: ["Roll No", "Section"])
    student_fields_right: List[str] = field(default_factory=lambda: ["Student Signature"])


@dataclass
class ExamQuestion:
    label: str
    prompt_latex: str
    marks: Optional[str] = None
    subitems: List[str] = field(default_factory=list)
    table_headers: Optional[List[str]] = None
    table_rows: Optional[List[List[str]]] = None
    code_block: Optional[str] = None
    figure_path: Optional[str] = None
    tikz_code: Optional[str] = None


@dataclass
class ExamSection:
    heading: Optional[str] = None
    questions: List[ExamQuestion] = field(default_factory=list)


@dataclass
class ExamDocument:
    header: ExamHeader
    sections: List[ExamSection] = field(default_factory=list)
    page_footer: str = r"Page \thepage\ of \numpages"
