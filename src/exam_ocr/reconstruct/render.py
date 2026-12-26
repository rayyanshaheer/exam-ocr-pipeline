"""Deterministic layout-adaptive XeLaTeX renderer & compiler for exam reconstruction.

Converts a declarative `ExamDocument` v2 JSON schema into guaranteed-valid XeLaTeX
matching one of 4 FAST-NUCES layout presets (`fast_modern_two_col`,
`fast_classic_letterhead`, `fast_compact_quiz`, `generic_clean_exam`).
Includes automatic TikZ -> shadow-flattened cropped figure fallback on compile failure.
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .figures import crop_and_clean_figure
from .schema import ExamDocument, ExamQuestion


@dataclass
class CompileResult:
    ok: bool
    tex_path: Path
    pdf_path: Optional[Path]
    page_count: int = 0
    overfull_warnings: List[str] = field(default_factory=list)
    used_fallback: bool = False
    error_tail: str = ""


_MATH_SPLIT_RE = re.compile(r"(\$\$.*?\$\$|\$[^$\n]+\$|\\\(.*?\\\)|\\\[.*?\\\])", re.DOTALL)
_CMD_PROTECT_RE = re.compile(r"(\\(?:textbf|textit|underline|examu|texttt|textsuperscript|mbox)\{[^{}]*\})")


def _escape_plain_latex(text: str) -> str:
    # Escape prose-only LaTeX specials while keeping already-escaped sequences intact.
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in "%&#_${}~^\\":
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch in "%&#_":
            out.append("\\" + ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def escape_latex_preserving_math(text: str) -> str:
    """Escape prose special characters (`%`, `&`, `#`, `_`) while preserving LaTeX math and trusted formatting commands."""
    if not text:
        return ""
    parts = _MATH_SPLIT_RE.split(text)
    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            subparts = _CMD_PROTECT_RE.split(part)
            for sidx, sp in enumerate(subparts):
                if sidx % 2 == 1:
                    rebuilt.append(sp)
                else:
                    rebuilt.append(_escape_plain_latex(sp))
    return "".join(rebuilt)


def _logo_box(label: str, img_path: Optional[Path], width_cm: float = 2.0) -> str:
    if img_path and img_path.exists():
        return rf"\includegraphics[width={width_cm:.1f}cm,keepaspectratio]{{{img_path.as_posix()}}}"
    return (
        rf"\fbox{{\parbox[c][1.15cm][c]{{{width_cm:.1f}cm}}{{\centering\small\textbf{{{_escape_plain_latex(label)}}}}}}}"
    )


def _render_header_modern_two_col(doc: ExamDocument) -> str:
    h = doc.header
    title_str = escape_latex_preserving_math(h.title)
    if h.course_code and h.course_code not in h.title:
        title_str = f"{title_str} ({_escape_plain_latex(h.course_code)})"
    uni_banner = ""
    if h.university:
        uni_banner = (
            rf"\begin{{center}}\vspace{{-4pt}}{{\large\textbf{{{_escape_plain_latex(h.university)}}}}}"
            + (rf"\\[2pt]{{\small {_escape_plain_latex(h.campus)}}}" if h.campus else "")
            + r"\end{center}\vspace{4pt}" + "\n"
        )
    lines = [
        uni_banner,
        r"\noindent",
        r"\begin{minipage}[t]{0.56\textwidth}",
        r"  \vspace{0pt}",
        rf"  {{\fontsize{{16}}{{20}}\selectfont\textbf{{{title_str}}}}}\\[6pt]",
        rf"  Date: {escape_latex_preserving_math(h.date)}\\[4pt]" if h.date else "",
        r"  \textbf{Course Instructor(s)}\\[2pt]",
        rf"  {escape_latex_preserving_math(h.instructors)}",
        r"\end{minipage}%",
        r"\hfill",
        r"\begin{minipage}[t]{0.40\textwidth}",
        r"  \vspace{0pt}",
        rf"  {{\fontsize{{16}}{{20}}\selectfont\textbf{{{escape_latex_preserving_math(h.exam_type)}}}}}\\[8pt]",
        r"  \begin{tabular}{@{}p{0.68\linewidth}r@{}}",
        rf"    \textbf{{Total Time (Hrs):}} & \textbf{{{_escape_plain_latex(h.total_time)}}}\\[2pt]" if h.total_time else "",
        rf"    \textbf{{Total Marks:}} & \textbf{{{_escape_plain_latex(h.total_marks)}}}\\[2pt]" if h.total_marks else "",
        rf"    \textbf{{Total Questions:}} & \textbf{{{_escape_plain_latex(h.total_questions)}}}" if h.total_questions else "",
        r"  \end{tabular}",
        r"\end{minipage}",
        r"\vspace{14pt}",
        r"\noindent",
        r"\begin{tabular}{@{}p{0.26\textwidth}@{\hspace{0.03\textwidth}}p{0.26\textwidth}@{\hspace{0.10\textwidth}}p{0.35\textwidth}@{}}",
        r"  \rule{\linewidth}{0.6pt} & \rule{\linewidth}{0.6pt} & \rule{\linewidth}{0.6pt}\\",
        r"  Roll No & Section & Student Signature",
        r"\end{tabular}\par",
        r"\vspace{6pt}",
    ]
    if doc.layout.do_not_write_line:
        lines.append(r"\noindent{\small\textbf{Do not write below this line:}}\par\vspace{-3pt}")
    lines.append(r"\noindent\rule{\textwidth}{1.0pt}\par")
    return "\n".join(x for x in lines if x != "")


def _render_header_classic_letterhead(doc: ExamDocument, logo_dir: Optional[Path] = None) -> str:
    h = doc.header
    left_img = Path(doc.layout.logo_left_path) if doc.layout.logo_left_path else ((logo_dir / "fast_logo.png") if logo_dir else None)
    right_img = Path(doc.layout.logo_right_path) if doc.layout.logo_right_path else ((logo_dir / "nuces_seal.png") if logo_dir else None)

    parts: List[str] = []
    if doc.layout.show_logos:
        parts.extend([
            r"\noindent",
            r"\begin{minipage}[c]{0.16\textwidth}\raggedright " + _logo_box("FAST", left_img, 1.8) + r"\end{minipage}%",
            r"\begin{minipage}[c]{0.68\textwidth}\centering",
            r"  {\fontsize{18}{21}\selectfont\textbf{National University}}\\[2pt]",
            rf"  {{\small\textbf{{of Computer \& Emerging Sciences — {_escape_plain_latex(h.campus or 'Peshawar Campus')}}}}}",
            r"\end{minipage}%",
            r"\begin{minipage}[c]{0.16\textwidth}\raggedleft " + _logo_box("NUCES", right_img, 1.8) + r"\end{minipage}",
        ])
    else:
        parts.extend([
            r"\begin{center}",
            r"  {\fontsize{18}{21}\selectfont\textbf{National University}}\\[2pt]",
            rf"  {{\small\textbf{{of Computer \& Emerging Sciences — {_escape_plain_latex(h.campus or 'Peshawar Campus')}}}}}",
            r"\end{center}",
        ])

    course_disp = escape_latex_preserving_math(h.title)
    if h.course_code and h.course_code not in h.title:
        course_disp = f"{course_disp} ({_escape_plain_latex(h.course_code)})"

    marks_line = _escape_plain_latex(h.total_marks)
    if h.weightage:
        marks_line += rf"\quad\textbf{{Weightage:}} {_escape_plain_latex(h.weightage)}"

    parts.extend([
        r"\par\vspace{8pt}",
        r"\noindent Student Name: \rule{5.0cm}{0.5pt}\hfill Section: \rule{1.8cm}{0.5pt}\hfill Roll No: \rule{2.8cm}{0.5pt}\par",
        r"\vspace{6pt}",
        r"\noindent\begin{minipage}[t]{0.52\textwidth}",
        rf"  \textbf{{Program:}} {escape_latex_preserving_math(h.program)}\\" if h.program else "",
        rf"  \textbf{{Semester:}} {escape_latex_preserving_math(h.semester)}\\" if h.semester else "",
        rf"  \textbf{{Time Allowed:}} {escape_latex_preserving_math(h.total_time)}\\" if h.total_time else "",
        rf"  \textbf{{Course:}} {course_disp}",
        r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.45\textwidth}",
        rf"  \textbf{{Examination:}} {escape_latex_preserving_math(h.exam_type)}\\",
        rf"  \textbf{{Total Marks:}} {marks_line}\\",
        rf"  \textbf{{Date:}} {escape_latex_preserving_math(h.date)}\\" if h.date else "",
        rf"  \textbf{{Instructor:}} {escape_latex_preserving_math(h.instructors)}",
        r"\end{minipage}\par",
        r"\vspace{5pt}",
        r"\noindent\rule{\textwidth}{0.9pt}\par",
    ])
    if doc.layout.note_lines:
        parts.append(r"\vspace{2pt}\noindent\textbf{" + _escape_plain_latex(doc.layout.note_title) + "} " + " ".join(escape_latex_preserving_math(x) for x in doc.layout.note_lines) + r"\par")
        parts.append(r"\vspace{1pt}\noindent\rule{\textwidth}{0.9pt}\par")
    return "\n".join(x for x in parts if x != "")


def _render_header_compact_quiz(doc: ExamDocument, logo_dir: Optional[Path] = None) -> str:
    h = doc.header
    left_img = Path(doc.layout.logo_left_path) if doc.layout.logo_left_path else ((logo_dir / "fast_logo.png") if logo_dir else None)
    right_img = Path(doc.layout.logo_right_path) if doc.layout.logo_right_path else ((logo_dir / "nuces_seal.png") if logo_dir else None)
    lines = [
        r"\noindent",
        r"\begin{minipage}[c]{0.15\textwidth}\raggedright " + _logo_box("FAST", left_img, 1.6) + r"\end{minipage}%",
        r"\begin{minipage}[c]{0.70\textwidth}\centering",
        r"  {\fontsize{15}{18}\selectfont\textbf{National University}}\\[1pt]",
        rf"  {{\footnotesize\textbf{{of Computer \& Emerging Sciences — {_escape_plain_latex(h.campus or 'Peshawar Campus')}}}}}\\[4pt]",
        rf"  {{\large\textbf{{{escape_latex_preserving_math(h.exam_type)}}}}}",
        r"\end{minipage}%",
        r"\begin{minipage}[c]{0.15\textwidth}\raggedleft " + _logo_box("NUCES", right_img, 1.6) + r"\end{minipage}\par",
        r"\vspace{6pt}",
        r"\noindent Student Name: \rule{4.6cm}{0.5pt}\hfill Section: \rule{1.5cm}{0.5pt}\hfill Roll No: \rule{2.6cm}{0.5pt}\\[3pt]",
        rf"\noindent\textbf{{Semester:}} {escape_latex_preserving_math(h.semester)} \hfill \textbf{{Course:}} {escape_latex_preserving_math(h.title)} \hfill \textbf{{Total Marks:}} {_escape_plain_latex(h.total_marks)}\\[2pt]",
        rf"\noindent\textbf{{Time Allowed:}} {escape_latex_preserving_math(h.total_time)} \hfill \textbf{{Date:}} {escape_latex_preserving_math(h.date)}\par",
        r"\vspace{3pt}\noindent\rule{\textwidth}{0.9pt}\par",
    ]
    return "\n".join(lines)


def _render_header_generic(doc: ExamDocument) -> str:
    h = doc.header
    title_str = escape_latex_preserving_math(h.title)
    if h.course_code and h.course_code not in h.title:
        title_str = f"{_escape_plain_latex(h.course_code)} — {title_str}"
    lines = [
        r"\noindent\fbox{\begin{minipage}{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}",
        rf"  \textbf{{\large {title_str}}} \hfill \textbf{{\large {escape_latex_preserving_math(h.exam_type)}}}\\[3pt]",
        rf"  \small\textbf{{Campus:}} {_escape_plain_latex(h.campus)} \hfill \textbf{{Date:}} {escape_latex_preserving_math(h.date)} \hfill \textbf{{Time:}} {escape_latex_preserving_math(h.total_time)} \hfill \textbf{{Marks:}} {_escape_plain_latex(h.total_marks)}\\",
        rf"  \small\textbf{{Instructor(s):}} {escape_latex_preserving_math(h.instructors)}",
        r"\end{minipage}}",
        r"\vspace{8pt}",
    ]
    return "\n".join(lines)


def _render_block(blk: Dict[str, Any], assets_dir: Path) -> str:
    btype = blk.get("type", "text")
    if btype == "text":
        return escape_latex_preserving_math(str(blk.get("latex", ""))) + "\n"
    if btype == "math_display":
        return "\\[\n" + str(blk.get("latex", "")).strip() + "\n\\]\n"
    if btype == "code":
        code = str(blk.get("code", "")).rstrip("\n")
        align = blk.get("align", "left")
        if align == "center":
            return "\\begin{center}\n\\begin{BVerbatim}\n" + code + "\n\\end{BVerbatim}\n\\end{center}\n"
        return "\\begin{verbatim}\n" + code + "\n\\end{verbatim}\n"
    if btype == "table":
        headers = [escape_latex_preserving_math(str(c)) for c in blk.get("headers", [])]
        rows = blk.get("rows", [])
        if not headers:
            return ""
        colspec = "|" + "|".join(["X"] * len(headers)) + "|"
        out = [
            r"\vspace{4pt}",
            rf"\noindent\begin{{tabularx}}{{\textwidth}}{{{colspec}}}",
            r"  \hline",
            "  " + " & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\",
            r"  \hline",
        ]
        for row in rows:
            cells = [escape_latex_preserving_math(str(c)) for c in row]
            while len(cells) < len(headers):
                cells.append("")
            out.append("  " + " & ".join(cells[: len(headers)]) + r" \\")
            out.append(r"  \hline")
        out.append(r"\end{tabularx}")
        if blk.get("caption"):
            out.append(rf"\begin{{center}}\small\textit{{{escape_latex_preserving_math(blk['caption'])}}}\end{{center}}")
        return "\n".join(out) + "\n"
    if btype == "subparts":
        items = blk.get("items", [])
        marks = blk.get("marks", []) or []
        style = blk.get("style", "a)")
        if blk.get("inline"):
            chunks = []
            for idx, it in enumerate(items):
                lbl = f"{chr(97 + idx)})" if "a" in style else f"{idx + 1}."
                m_str = f" \\textbf{{[{_escape_plain_latex(marks[idx])}]}}" if idx < len(marks) and marks[idx] else ""
                chunks.append(rf"\textbf{{{lbl}}} {escape_latex_preserving_math(it)}{m_str}")
            return r"\noindent " + r"\hfill ".join(chunks) + "\\\\\n"
        label_fmt = {
            "a)": r"\textbf{\alph*)}",
            "(a)": r"\textbf{(\alph*)}",
            "(i)": r"\textbf{(\roman*)}",
            "1.": r"\textbf{\arabic*.}",
        }.get(style, r"\textbf{\alph*)}")
        lines = [rf"\begin{{enumerate}}[label={label_fmt},leftmargin=2.2em,itemsep=2pt,topsep=2pt]"]
        for idx, it in enumerate(items):
            m_str = f" \\qmarks{{{_escape_plain_latex(marks[idx])}}}" if idx < len(marks) and marks[idx] else ""
            lines.append(f"  \\item {escape_latex_preserving_math(it)}{m_str}")
        lines.append(r"\end{enumerate}")
        return "\n".join(lines) + "\n"
    if btype == "mcq":
        opts = blk.get("options", [])
        cols = max(1, min(4, int(blk.get("columns", 2))))
        out = [rf"\begin{{multicols}}{{{cols}}}\begin{{enumerate}}[label=\textbf{{(\Alph*)}},leftmargin=2em,itemsep=1pt,topsep=2pt]"]
        for o in opts:
            out.append(f"  \\item {escape_latex_preserving_math(str(o))}")
        out.append(r"\end{enumerate}\end{multicols}")
        return "\n".join(out) + "\n"
    if btype == "answer_space":
        hcm = max(0.5, float(blk.get("height_cm", 3.0)))
        if blk.get("ruled"):
            n_lines = max(1, int(round(hcm / 0.75)))
            lines = [r"\vspace{4pt}"] + [r"\noindent\rule{\textwidth}{0.3pt}\\[14pt]" for _ in range(n_lines)]
            return "\n".join(lines) + "\n"
        return rf"\vspace{{{hcm:.1f}cm}}" + "\n"
    if btype == "figure":
        mode = blk.get("mode", "crop_clean")
        cap = blk.get("caption", "")
        cap_tex = rf"\\[3pt]{{\small\textit{{{escape_latex_preserving_math(cap)}}}}}" if cap else ""
        if mode == "tikz" and blk.get("tikz_code"):
            return "\\begin{center}\n" + str(blk["tikz_code"]).strip() + cap_tex + "\n\\end{center}\n"
        if mode == "crop_clean" and blk.get("image_path"):
            wf = float(blk.get("width_frac", 0.72))
            img_p = Path(blk["image_path"])
            if not img_p.is_absolute():
                img_p = assets_dir / img_p.name
            return (
                "\\begin{center}\n"
                rf"\includegraphics[width={wf:.2f}\textwidth,keepaspectratio]{{{img_p.as_posix()}}}"
                f"{cap_tex}\n\\end{{center}}\n"
            )
        return (
            "\\begin{center}\n"
            r"\fbox{\parbox[c][2.6cm][c]{0.65\textwidth}{\centering\small\textit{[Diagram from original scan]}}}"
            f"{cap_tex}\n\\end{{center}}\n"
        )
    if btype == "page_break":
        return "\\newpage\n"
    return ""


def _render_question(q: ExamQuestion, assets_dir: Path) -> str:
    meta_bits = []
    if q.time_hint:
        meta_bits.append(rf"\textbf{{({_escape_plain_latex(q.time_hint)})}}")
    if q.marks:
        meta_bits.append(rf"\qmarks{{{_escape_plain_latex(q.marks)}}}")
    if q.clo_tag:
        meta_bits.append(rf"\textit{{({_escape_plain_latex(q.clo_tag)})}}")
    suffix = (" " + " ".join(meta_bits)) if meta_bits else ""
    lbl_clean = q.label.strip()
    lbl_disp = lbl_clean if lbl_clean.endswith((":", ")", ".")) else f"{lbl_clean}:"
    parts = [rf"\vspace{{5pt}}", rf"\noindent\textbf{{{_escape_plain_latex(lbl_disp)}}} {escape_latex_preserving_math(q.prompt_latex)}{suffix}\par"]

    if q.blocks:
        for blk in q.blocks:
            parts.append(_render_block(blk, assets_dir))
    else:
        if q.subitems:
            parts.append(_render_block({"type": "subparts", "items": q.subitems}, assets_dir))
        if q.code_block:
            parts.append(_render_block({"type": "code", "code": q.code_block}, assets_dir))
        if q.table_headers:
            parts.append(_render_block({"type": "table", "headers": q.table_headers, "rows": q.table_rows or []}, assets_dir))
        if q.tikz_code:
            parts.append(_render_block({"type": "figure", "mode": "tikz", "tikz_code": q.tikz_code}, assets_dir))
        elif q.figure_path:
            parts.append(_render_block({"type": "figure", "mode": "crop_clean", "image_path": q.figure_path}, assets_dir))
    return "\n".join(parts) + "\n"


def render_exam_tex(doc: ExamDocument, assets_dir: Path, logo_dir: Optional[Path] = None) -> str:
    font_name = "Liberation Sans" if doc.layout.resolved_font_family() == "sans" else "Liberation Serif"
    fs = int(doc.layout.font_size_pt or 10)
    footer = doc.layout.footer_text or doc.page_footer or r"Page \thepage\ of \numpages"

    preamble = [
        rf"\documentclass[{fs}pt,a4paper]{{exam}}",
        r"\usepackage[a4paper,top=12mm,bottom=15mm,left=15mm,right=15mm]{geometry}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{array,tabularx,multicol}",
        r"\usepackage{graphicx}",
        r"\usepackage{enumitem}",
        r"\usepackage{fancyvrb}",
        r"\usepackage{tikz}",
        r"\usepackage{fontspec}",
        rf"\setmainfont{{{font_name}}}",
        r"\pagestyle{foot}",
        rf"\footer{{}}{{\textbf{{{footer}}}}}{{}}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{3pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\newcommand{\qmarks}[1]{\hfill\mbox{\textbf{[#1]}}}",
        r"\newcommand{\cloheader}[1]{\vspace{5pt}\noindent\textbf{\textit{#1}}\par\vspace{1pt}}",
        r"\newcommand{\examu}[1]{\underline{#1}}",
        r"\begin{document}",
    ]

    preset = doc.layout.preset
    if preset == "fast_classic_letterhead":
        header_tex = _render_header_classic_letterhead(doc, logo_dir=logo_dir)
    elif preset == "fast_compact_quiz":
        header_tex = _render_header_compact_quiz(doc, logo_dir=logo_dir)
    elif preset == "generic_clean_exam":
        header_tex = _render_header_generic(doc)
    else:
        header_tex = _render_header_modern_two_col(doc)

    body_parts = [header_tex, r"\vspace{6pt}"]
    use_multicol = doc.layout.columns == 2
    if use_multicol:
        body_parts.append(r"\begin{multicols}{2}")

    for sec in doc.sections:
        if sec.heading:
            body_parts.append(rf"\cloheader{{{escape_latex_preserving_math(sec.heading)}}}")
        for q in sec.questions:
            body_parts.append(_render_question(q, assets_dir))

    if use_multicol:
        body_parts.append(r"\end{multicols}")
    body_parts.append(r"\end{document}")
    return "\n\n".join(preamble + body_parts) + "\n"


def _prepare_figures(doc: ExamDocument, assets_dir: Path, source_pages: Optional[List[Path]]) -> None:
    if not source_pages:
        return
    assets_dir.mkdir(parents=True, exist_ok=True)
    fig_idx = 0
    for sec in doc.sections:
        for q in sec.questions:
            for blk in q.blocks:
                if blk.get("type") == "figure" and blk.get("mode") == "crop_clean" and blk.get("norm_box"):
                    fig_idx += 1
                    pidx = int(blk.get("source_page_idx", 0))
                    if 0 <= pidx < len(source_pages):
                        out_p = assets_dir / f"fig_{fig_idx:02d}.png"
                        box = tuple(float(x) for x in blk["norm_box"])
                        crop_and_clean_figure(source_pages[pidx], out_p, box)  # type: ignore[arg-type]
                        blk["image_path"] = str(out_p)


def _swap_tikz_to_crop(doc: ExamDocument, assets_dir: Path, source_pages: List[Path]) -> bool:
    swapped = False
    fig_idx = 100
    for sec in doc.sections:
        for q in sec.questions:
            for blk in q.blocks:
                if blk.get("type") == "figure" and blk.get("mode") == "tikz" and blk.get("norm_box"):
                    fig_idx += 1
                    pidx = int(blk.get("source_page_idx", 0))
                    if 0 <= pidx < len(source_pages):
                        out_p = assets_dir / f"fig_fallback_{fig_idx}.png"
                        box = tuple(float(x) for x in blk["norm_box"])
                        crop_and_clean_figure(source_pages[pidx], out_p, box)  # type: ignore[arg-type]
                        blk["mode"] = "crop_clean"
                        blk["image_path"] = str(out_p)
                        swapped = True
    return swapped


def _run_xelatex(tex_path: Path, out_dir: Path) -> subprocess.CompletedProcess:
    cmd = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name]
    last = None
    for _ in range(2):
        last = subprocess.run(cmd, cwd=str(out_dir), capture_output=True, text=True, timeout=120, check=False)
        if last.returncode != 0:
            break
    return last  # type: ignore[return-value]


def _count_pdf_pages(pdf_path: Path) -> int:
    try:
        import pymupdf
        d = pymupdf.open(str(pdf_path))
        n = d.page_count
        d.close()
        return n
    except Exception:
        return 0


def compile_exam_pdf(
    doc: ExamDocument,
    out_dir: Path,
    source_pages: Optional[List[Path]] = None,
    logo_dir: Optional[Path] = None,
) -> CompileResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    work_doc = copy.deepcopy(doc)
    _prepare_figures(work_doc, assets_dir, source_pages)

    tex_path = out_dir / "paper.tex"
    pdf_path = out_dir / "paper.pdf"
    tex_path.write_text(render_exam_tex(work_doc, assets_dir, logo_dir=logo_dir), encoding="utf-8")

    used_fallback = False
    if not shutil.which("xelatex"):
        return CompileResult(ok=False, tex_path=tex_path, pdf_path=None, error_tail="xelatex not found")

    proc = _run_xelatex(tex_path, out_dir)
    if proc.returncode != 0 and source_pages and _swap_tikz_to_crop(work_doc, assets_dir, source_pages):
        used_fallback = True
        tex_path.write_text(render_exam_tex(work_doc, assets_dir, logo_dir=logo_dir), encoding="utf-8")
        proc = _run_xelatex(tex_path, out_dir)

    log_text = (out_dir / "paper.log").read_text(encoding="utf-8", errors="ignore") if (out_dir / "paper.log").exists() else ""
    overfull = [ln.strip() for ln in log_text.splitlines() if "Overfull \\hbox" in ln]
    if proc.returncode == 0 and pdf_path.exists():
        return CompileResult(
            ok=True,
            tex_path=tex_path,
            pdf_path=pdf_path,
            page_count=_count_pdf_pages(pdf_path),
            overfull_warnings=overfull,
            used_fallback=used_fallback,
        )
    tail = "\n".join((proc.stdout or "").splitlines()[-20:])
    return CompileResult(
        ok=False,
        tex_path=tex_path,
        pdf_path=None,
        overfull_warnings=overfull,
        used_fallback=used_fallback,
        error_tail=tail,
    )
