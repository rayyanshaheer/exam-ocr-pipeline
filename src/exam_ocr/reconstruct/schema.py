"""Structured v2 schema for layout-adaptive print-ready exam paper reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

PRESET_IDS = (
    "fast_modern_two_col",
    "fast_classic_letterhead",
    "fast_compact_quiz",
    "generic_clean_exam",
)


@dataclass
class LayoutConfig:
    preset: str = "fast_modern_two_col"
    font_family: str = "auto"  # "auto" | "sans" | "serif"
    font_size_pt: int = 10
    columns: int = 1
    show_logos: bool = True
    logo_left_path: Optional[str] = None
    logo_right_path: Optional[str] = None
    note_title: str = "NOTE:"
    note_lines: List[str] = field(default_factory=list)
    do_not_write_line: bool = True
    footer_text: str = r"Page \thepage\ of \numpages"

    def resolved_font_family(self) -> str:
        if self.font_family in ("sans", "serif"):
            return self.font_family
        return "sans" if self.preset == "fast_modern_two_col" else "serif"


@dataclass
class ExamHeader:
    title: str
    exam_type: str
    date: str
    instructors: str
    total_time: str
    total_marks: str
    total_questions: str
    university: str = "National University of Computer and Emerging Sciences"
    campus: str = "Peshawar Campus"
    course_code: str = ""
    program: str = ""
    semester: str = ""
    weightage: str = ""
    student_fields_left: List[str] = field(default_factory=lambda: ["Roll No", "Section"])
    student_fields_right: List[str] = field(default_factory=lambda: ["Student Signature"])


@dataclass
class TextBlock:
    latex: str
    type: str = "text"


@dataclass
class SubpartsBlock:
    items: List[str]
    style: str = "a)"  # "a)" | "(a)" | "(i)" | "1."
    inline: bool = False
    marks: List[Optional[str]] = field(default_factory=list)
    type: str = "subparts"


@dataclass
class MathDisplayBlock:
    latex: str
    type: str = "math_display"


@dataclass
class CodeBlock:
    code: str
    align: str = "left"  # "left" | "center"
    type: str = "code"


@dataclass
class TableBlock:
    headers: List[str]
    rows: List[List[str]]
    caption: str = ""
    type: str = "table"


@dataclass
class McqBlock:
    options: List[str]
    columns: int = 2
    type: str = "mcq"


@dataclass
class AnswerSpaceBlock:
    height_cm: float = 3.0
    ruled: bool = False
    type: str = "answer_space"


@dataclass
class FigureBlock:
    mode: str = "crop_clean"  # "tikz" | "crop_clean" | "placeholder"
    tikz_code: str = ""
    image_path: str = ""
    source_page_idx: int = 0
    norm_box: Optional[Tuple[float, float, float, float]] = None
    width_frac: float = 0.72
    caption: str = ""
    type: str = "figure"


@dataclass
class PageBreakBlock:
    type: str = "page_break"


@dataclass
class ExamQuestion:
    label: str
    prompt_latex: str = ""
    marks: Optional[str] = None
    time_hint: Optional[str] = None
    clo_tag: Optional[str] = None
    subitems: List[str] = field(default_factory=list)
    table_headers: Optional[List[str]] = None
    table_rows: Optional[List[List[str]]] = None
    code_block: Optional[str] = None
    figure_path: Optional[str] = None
    tikz_code: Optional[str] = None
    blocks: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ExamSection:
    heading: Optional[str] = None
    questions: List[ExamQuestion] = field(default_factory=list)


@dataclass
class ExamDocument:
    header: ExamHeader
    sections: List[ExamSection] = field(default_factory=list)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    page_footer: str = r"Page \thepage\ of \numpages"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExamDocument":
        hdr = ExamHeader(**dict(data.get("header", {})))
        lay_raw = dict(data.get("layout", {}))
        layout = LayoutConfig(**lay_raw)
        sections: List[ExamSection] = []
        for sraw in data.get("sections", []):
            qs: List[ExamQuestion] = []
            for qraw in sraw.get("questions", []):
                qs.append(ExamQuestion(**dict(qraw)))
            sections.append(ExamSection(heading=sraw.get("heading"), questions=qs))
        return cls(
            header=hdr,
            sections=sections,
            layout=layout,
            page_footer=data.get("page_footer", layout.footer_text),
        )
