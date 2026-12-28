"""Build clean, print-ready joined PDFs per paper + master ALL_PAPERS_JOINED.pdf.

Produces:
  OCR_Output/pdfs/by_paper/<slug>.pdf          — searchable Markdown+LaTeX PDF (joined per paper)
  OCR_Output/pdfs/by_paper_images/<slug>.pdf   — cleaned exam page images joined per paper (instant via PyMuPDF)
  OCR_Output/pdfs/ALL_PAPERS_JOINED.pdf        — single master searchable PDF of all papers

Prefers Qwen3-VL Instruct transcription (`OCR_Output/vlm/json/`) whenever available,
falling back cleanly to the multi-engine PaddleOCR + Pix2Text output (`OCR_Output/json/`).
Uses Pandoc + XeLaTeX for crisp math typesetting, with automatic plain-Markdown
fallback if a noisy OCR fragment triggers a LaTeX syntax error.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf

PRIORITY_ORDER = ["Finals", "Sessional_1", "Sessional_2", "Unknowns_Legacy"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_pdfs")

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def paper_slug_for(rel: str) -> str:
    parent = Path(rel).parent.as_posix()
    return "root" if parent in ("", ".") else parent.replace("/", "__")


def sort_key_folder(folder: str) -> Tuple[int, str]:
    top = folder.split("/")[0]
    prio = PRIORITY_ORDER.index(top) if top in PRIORITY_ORDER else len(PRIORITY_ORDER)
    return (prio, folder)


def clean_md_for_pandoc(md: str) -> str:
    md = _CTRL_RE.sub("", md)
    # Strip HTML review comments and collapsible AI-readable diagram blocks so PDF stays clean.
    md = re.sub(r"<!--\s*REVIEW:.*?-->", "", md)
    md = re.sub(r"<details\b[^>]*>.*?</details>", "", md, flags=re.I | re.S)
    replacements = {
        "Ω": r"$\Omega$",
        "Θ": r"$\Theta$",
        "Δ": r"$\Delta$",
        "Σ": r"$\Sigma$",
        "η": r"$\eta$",
        "σ": r"$\sigma$",
        "α": r"$\alpha$",
        "β": r"$\beta$",
        "γ": r"$\gamma$",
        "λ": r"$\lambda$",
        "μ": r"$\mu$",
        "π": r"$\pi$",
        "θ": r"$\theta$",
        "φ": r"$\phi$",
        "∞": r"$\infty$",
        "±": r"$\pm$",
        "≈": r"$\approx$",
        "∑": r"$\sum$",
        "∏": r"$\prod$",
        "∫": r"$\int$",
        "₀": r"$_0$",
        "₁": r"$_1$",
        "₂": r"$_2$",
        "₃": r"$_3$",
        "₄": r"$_4$",
        "₅": r"$_5$",
        "₆": r"$_6$",
        "₇": r"$_7$",
        "₈": r"$_8$",
        "₉": r"$_9$",
        "⁰": r"$^0$",
        "¹": r"$^1$",
        "²": r"$^2$",
        "³": r"$^3$",
        "⁴": r"$^4$",
        "⁵": r"$^5$",
        "⁶": r"$^6$",
        "⁷": r"$^7$",
        "⁸": r"$^8$",
        "⁹": r"$^9$",
        "⁺": r"$^+$",
        "⁻": r"$^-$",
        "ⁿ": r"$^n$",
        "√": r"$\sqrt{}$",
        "÷": r"$\div$",
        "·": r"$\cdot$",
        "≤": r"$\le$",
        "≥": r"$\ge$",
        "≠": r"$\neq$",
        "×": r"$\times$",
        "→": r"$\to$",
        "←": r"$\leftarrow$",
        "↔": r"$\leftrightarrow$",
        "⇒": r"$\Rightarrow$",
        "⇔": r"$\Leftrightarrow$",
        "∈": r"$\in$",
        "⊂": r"$\subset$",
        "⊆": r"$\subseteq$",
        "∪": r"$\cup$",
        "∩": r"$\cap$",
        "∅": r"$\emptyset$",
        "∧": r"$\land$",
        "∨": r"$\lor$",
        "¬": r"$\neg$",
        "∀": r"$\forall$",
        "∃": r"$\exists$",
    }
    math_split_re = re.compile(r"(\$\$[^$]+\$\$|\$[^$\n]+\$)")
    out_lines = []
    in_code = False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            out_lines.append(line)
            continue
        if in_code:
            out_lines.append(line)
            continue
        if line.strip().startswith("|"):
            line = re.sub(r"<br\s*/?>", " ", line, flags=re.I)
        else:
            line = re.sub(r"<br\s*/?>", "  \n", line, flags=re.I)
        parts = math_split_re.split(line)
        for p_idx in range(0, len(parts), 2):
            seg = parts[p_idx]
            for k, v in replacements.items():
                seg = seg.replace(k, v)
            parts[p_idx] = seg
        out_lines.append("".join(parts))
    return "\n".join(out_lines)


def load_all_pages(target_root: Path) -> Dict[str, List[Dict]]:
    """Collect best available text per page grouped by paper folder."""
    json_root = target_root / "OCR_Output" / "json"
    vlm_root = target_root / "OCR_Output" / "vlm" / "json"
    cleaned_root = target_root / "OCR_Output" / "cleaned_images"

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for jf in sorted(json_root.rglob("*.json")):
        if "_cache" in jf.parts:
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        summary = data["summary"]
        rel = summary["source_relpath"]
        stem = Path(rel).with_suffix("").as_posix()

        vlm_jf = vlm_root / f"{stem}.json"
        if vlm_jf.exists():
            vd = json.loads(vlm_jf.read_text(encoding="utf-8"))
            if vd.get("ok") and vd.get("text", "").strip():
                text = vd["text"].strip()
                engine = vd.get("model", "qwen3-vl:4b-instruct")
            else:
                text = summary["markdown"].strip()
                engine = "paddleocr+pix2text"
        else:
            text = summary["markdown"].strip()
            engine = "paddleocr+pix2text"

        color_path = cleaned_root / f"{stem}_color.jpg"
        gray_path = cleaned_root / f"{stem}_gray.png"
        grouped[summary["paper_folder"]].append(
            {
                "source_relpath": rel,
                "page_name": Path(rel).name,
                "paper_folder": summary["paper_folder"],
                "paper_slug": summary["paper_slug"],
                "text": text,
                "engine": engine,
                "color_path": color_path if color_path.exists() else None,
                "gray_path": gray_path if gray_path.exists() else None,
            }
        )

    for folder in grouped:
        grouped[folder].sort(key=lambda x: x["source_relpath"])
    return grouped


def build_image_pdf(pages: List[Dict], out_pdf: Path) -> None:
    """Join cleaned color page images into one crisp PDF per paper via PyMuPDF."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for pg in pages:
        img_p = pg["color_path"] or pg["gray_path"]
        if not img_p:
            continue
        img_doc = pymupdf.open(str(img_p))
        pdf_bytes = img_doc.convert_to_pdf()
        img_doc.close()
        src_pdf = pymupdf.open("pdf", pdf_bytes)
        doc.insert_pdf(src_pdf)
        src_pdf.close()
    if doc.page_count > 0:
        doc.save(str(out_pdf), deflate=True)
    doc.close()


_IO_LABEL_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:\*\*)?((?:(?:Sample|Example|Expected)\s+)?(?:Input|Output)(?:\s*\d+)?)\s*:?(?:\*\*)?\s*$",
    re.I,
)
_IO_STOP_RE = re.compile(
    r"^\s*(?:#{1,6}\s|```|\||(?:\*\*)?(?:Q\.?\s*\d|Question\s+\d|Note:|Attempt\b))",
    re.I,
)
_HEADER_STOP_RE = re.compile(
    r"^\s*(?:#|```|\||-\s|\*\s|(?:\*\*)?(?:Q\.?\s*\d|Question\s*#?\s*\d|Attempt\b|Note:|CLO\b))",
    re.I,
)
_IO_PAIR_RE = re.compile(
    r"(?m)^\*\*(?P<in_label>(?:(?:Sample|Example|Expected)\s+)?Input(?:\s*\d+)?):?\*\*\s*\n+"
    r"```[^\n]*\n(?P<in_body>.*?)\n```\s*\n+"
    r"\*\*(?P<out_label>(?:(?:Sample|Example|Expected)\s+)?Output(?:\s*\d+)?):?\*\*\s*\n+"
    r"```[^\n]*\n(?P<out_body>.*?)\n```[ \t]*$",
    re.S | re.I,
)

_EXAM_LATEX_HEADER = r"""\usepackage{xcolor}
\usepackage{tcolorbox}
\tcbuselibrary{breakable,skins}
\usepackage{fvextra}
\usepackage{fancyhdr}
\usepackage{lastpage}
\usepackage{booktabs}
\usepackage{array}
\makeatletter
\def\maxwidth{\ifdim\Gin@nat@width>0.88\linewidth 0.88\linewidth\else\Gin@nat@width\fi}
\def\maxheight{\ifdim\Gin@nat@height>0.42\textheight 0.42\textheight\else\Gin@nat@height\fi}
\makeatother
\setkeys{Gin}{width=\maxwidth,height=\maxheight,keepaspectratio}
\setlength{\tabcolsep}{5pt}

\tcbset{
  exambox/.style={
    colback=gray!5,
    colframe=gray!65,
    boxrule=0.6pt,
    arc=2pt,
    left=6pt,
    right=6pt,
    top=5pt,
    bottom=5pt,
    fonttitle=\bfseries\small,
    coltitle=black,
    colbacktitle=gray!16
  }
}

\AtBeginDocument{%
  \ifcsname Shaded\endcsname
    \renewenvironment{Shaded}{%
      \begin{tcolorbox}[colback=gray!5, colframe=gray!55, boxrule=0.6pt, arc=2pt, left=7pt, right=7pt, top=5pt, bottom=5pt, breakable]%
    }{\end{tcolorbox}}%
  \fi
  \ifcsname Highlighting\endcsname
    \RecustomVerbatimEnvironment{Highlighting}{Verbatim}{commandchars=\\\{\}, breaklines=true, breakanywhere=true, fontsize=\small}%
  \fi
}

\renewcommand{\arraystretch}{1.25}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}

\makeatletter
\newcommand{\examSubtitle}{}
\providecommand{\subtitle}[1]{\gdef\examSubtitle{#1}}
\renewcommand{\@maketitle}{%
  \begin{center}%
    {\large\bfseries \@title \par}%
    \ifx\examSubtitle\@empty\else
      \vskip 0.25em
      {\small\color{gray} \examSubtitle \par}%
    \fi
  \end{center}%
  \vskip 0.4em
  \hrule height 0.5pt
  \vskip 0.8em
}
\makeatother

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\cfoot{\small\color{gray}Page \thepage\ of \pageref{LastPage}}
"""


def _escape_tex_title(text: str) -> str:
    repls = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "#": r"\#",
    }
    return "".join(repls.get(ch, ch) for ch in text)


_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_SUBPART_LINE_RE = re.compile(
    r"^\s*(?:(?:\*\*)?(?:Question\s*#?\s*\d+|Q\.?\s*\d+|NOTE:|Note:)\b|\[Marks:|[A-Ha-h]\.\s+\S|\([a-zA-Z0-9]+\)\s+\S)"
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*]\s+\S|\d+[.)]\s+\S)")


def structure_exam_markdown(md_text: str) -> str:
    """Preserve exam header line breaks, ensure blank lines & separators around
    Markdown tables, and auto-fence unfenced Input/Output blocks.

    Never alters content inside existing fenced code blocks.
    """
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    in_fence = False
    in_header = True
    header_seen = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            in_fence = not in_fence
            in_header = False
            out.append(line)
            i += 1
            continue

        if in_fence:
            out.append(line)
            i += 1
            continue

        if stripped.startswith("<!-- page "):
            in_header = False
            out.append(line)
            i += 1
            continue

        # Reset header tracking at legacy page boundaries
        if stripped.startswith("## ") and (".jpg" in stripped or ".png" in stripped or "Page " in stripped):
            in_header = True
            header_seen = 0
            out.append(line)
            i += 1
            continue

        if stripped.startswith("# ") or stripped.startswith("_Transcribed by"):
            out.append(line)
            i += 1
            continue

        # Auto-fence standalone Input / Output blocks
        lm = _IO_LABEL_RE.match(line)
        if lm and i + 1 < len(lines):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            body: List[str] = []
            k = j
            while k < len(lines):
                cand = lines[k]
                if not cand.strip():
                    break
                if _IO_LABEL_RE.match(cand) or _IO_STOP_RE.match(cand):
                    break
                body.append(cand)
                k += 1
            if len(body) >= 2:
                label = lm.group(1).strip()
                in_header = False
                if out and out[-1].strip():
                    out.append("")
                out.append(f"**{label}:**")
                out.append("")
                out.append("```text")
                out.extend(body)
                out.append("```")
                out.append("")
                i = k
                continue

        # Ensure blank lines around Markdown pipe tables & repair missing separator row
        if stripped.startswith("|") and stripped.endswith("|"):
            in_header = False
            tbl_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            if len(tbl_lines) >= 2 and not _TABLE_SEP_RE.match(tbl_lines[1]):
                ncols = max(1, tbl_lines[0].strip().strip("|").count("|") + 1)
                sep = "| " + " | ".join(["---"] * ncols) + " |"
                tbl_lines.insert(1, sep)
            if out and out[-1].strip():
                out.append("")
            out.extend(tbl_lines)
            if i < len(lines) and lines[i].strip():
                out.append("")
            continue

        # Preserve line breaks in top exam header block
        if in_header:
            if not stripped:
                out.append(line)
                i += 1
                continue
            if _HEADER_STOP_RE.match(line) or header_seen >= 20:
                in_header = False
            else:
                header_seen += 1
                if len(stripped) <= 75 and i + 1 < len(lines):
                    nxt = lines[i + 1].strip()
                    if nxt and not _HEADER_STOP_RE.match(lines[i + 1]) and not stripped.endswith("  "):
                        out.append(line.rstrip() + "  ")
                        i += 1
                        continue

        if (
            out
            and out[-1].strip()
            and not out[-1].strip().startswith(("#", "<!--", "|"))
            and _SUBPART_LINE_RE.match(line)
        ):
            out.append("")
        elif (
            out
            and out[-1].strip()
            and not out[-1].strip().startswith(("#", "<!--", "|", "-", "*"))
            and not re.match(r"^\s*\d+[.)]\s+", out[-1])
            and _LIST_ITEM_RE.match(line)
        ):
            out.append("")
        out.append(line)
        i += 1

    return "\n".join(out)


def _pair_io_boxes_for_latex(md_text: str) -> str:
    """Render adjacent short Input/Output fenced blocks as side-by-side tcolorbox minipages."""
    def _replace(m: re.Match) -> str:
        in_label = m.group("in_label").strip()
        in_body = m.group("in_body").strip("\n")
        out_label = m.group("out_label").strip()
        out_body = m.group("out_body").strip("\n")
        in_lines = in_body.splitlines()
        out_lines = out_body.splitlines()
        if (
            len(in_lines) > 35
            or len(out_lines) > 35
            or max((len(x) for x in in_lines), default=0) > 48
            or max((len(x) for x in out_lines), default=0) > 48
            or r"\end{Verbatim}" in in_body
            or r"\end{Verbatim}" in out_body
        ):
            return m.group(0)
        return (
            "\\noindent\n"
            "\\begin{minipage}[t]{0.485\\textwidth}\n"
            "\\vspace{0pt}\n"
            f"\\begin{{tcolorbox}}[exambox, title={{{_escape_tex_title(in_label)}}}]\n"
            "\\begin{Verbatim}[fontsize=\\small, breaklines=true, breakanywhere=true]\n"
            f"{in_body}\n"
            "\\end{Verbatim}\n"
            "\\end{tcolorbox}\n"
            "\\end{minipage}\\hfill\n"
            "\\begin{minipage}[t]{0.485\\textwidth}\n"
            "\\vspace{0pt}\n"
            f"\\begin{{tcolorbox}}[exambox, title={{{_escape_tex_title(out_label)}}}]\n"
            "\\begin{Verbatim}[fontsize=\\small, breaklines=true, breakanywhere=true]\n"
            f"{out_body}\n"
            "\\end{Verbatim}\n"
            "\\end{tcolorbox}\n"
            "\\end{minipage}\n"
            "\\par\\medskip"
        )

    return _IO_PAIR_RE.sub(_replace, md_text)


def normalize_latex_math(md_text: str) -> str:
    """Normalize \\[...\\] and \\(...\\) delimiters into Pandoc-friendly $$...$$ / $...$."""
    txt = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: f"\n$${m.group(1).strip()}$$\n", md_text, flags=re.S)
    txt = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1).strip()}$", txt, flags=re.S)
    return txt


def render_md_to_pdf(md_text: str, out_pdf: Path, title: str, header_extra: str = "") -> bool:
    """Render Markdown+LaTeX -> PDF via Pandoc+XeLaTeX.

    Falls back to safe headless XeLaTeX (works on Colab/Docker without Chrome),
    then Chrome HTML->PDF only if `google-chrome` is installed.
    """
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = out_pdf.with_suffix(".tmp.md")
    tmp_header = out_pdf.with_suffix(".tmp.header.tex")
    structured = structure_exam_markdown(clean_md_for_pandoc(normalize_latex_math(md_text)))
    paired_md = _pair_io_boxes_for_latex(structured)
    tmp_md.write_text(paired_md, encoding="utf-8")
    tmp_header.write_text(_EXAM_LATEX_HEADER, encoding="utf-8")

    # Attempt 1: Pandoc + XeLaTeX with styled exam boxes & compact header
    cmd = [
        "pandoc",
        str(tmp_md),
        "-f", "markdown-implicit_figures",
        "--pdf-engine=xelatex",
        f"--resource-path={out_pdf.parent}",
        "-H", str(tmp_header),
        "-V", "geometry:margin=0.65in",
        "-V", "fontsize=10pt",
        "-V", "colorlinks=true",
        "-V", f"title={title}",
        "--metadata", f"subtitle={header_extra}",
        "-o", str(out_pdf),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if proc.returncode == 0 and out_pdf.exists() and out_pdf.stat().st_size > 1000:
        tmp_md.unlink(missing_ok=True)
        tmp_header.unlink(missing_ok=True)
        return True

    # Attempt 2: Headless safe XeLaTeX (no raw LaTeX boxes or inline math parsing)
    logger.warning("XeLaTeX failed on %s (%s); retrying safe headless XeLaTeX", out_pdf.name, (proc.stderr or "")[:120].strip())
    tmp_md.write_text(structured, encoding="utf-8")
    safe_cmd = [
        "pandoc",
        str(tmp_md),
        "-f", "markdown-implicit_figures-tex_math_dollars-raw_tex",
        "--pdf-engine=xelatex",
        f"--resource-path={out_pdf.parent}",
        "-H", str(tmp_header),
        "-V", "geometry:margin=0.65in",
        "-V", "fontsize=10pt",
        "-V", "colorlinks=true",
        "-V", f"title={title}",
        "--metadata", f"subtitle={header_extra}",
        "-o", str(out_pdf),
    ]
    safe_proc = subprocess.run(safe_cmd, capture_output=True, text=True, timeout=90, check=False)
    if safe_proc.returncode == 0 and out_pdf.exists() and out_pdf.stat().st_size > 1000:
        tmp_md.unlink(missing_ok=True)
        tmp_header.unlink(missing_ok=True)
        return True

    # Attempt 3: Pandoc -> HTML -> headless Chrome PDF (only when Chrome is available)
    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome_bin:
        logger.warning("Chrome not available; skipping HTML->PDF fallback for %s", out_pdf.name)
        tmp_md.unlink(missing_ok=True)
        tmp_header.unlink(missing_ok=True)
        return False

    html_file = out_pdf.with_suffix(".tmp.html")
    css = """
    body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; margin: 0.6in; color: #1a1a1a; }
    h1 { font-size: 18pt; border-bottom: 2px solid #2b4c7e; padding-bottom: 4px; color: #1d3557; }
    h2 { font-size: 13pt; margin-top: 18px; color: #2b4c7e; border-bottom: 1px solid #d0d7de; padding-bottom: 2px; }
    h3, h4 { font-size: 11pt; color: #333; margin-top: 12px; }
    table { border-collapse: collapse; margin: 10px 0; width: 100%; font-size: 9.5pt; }
    th, td { border: 1px solid #888; padding: 5px 8px; text-align: left; }
    th { background: #eef2f7; font-weight: 600; }
    pre, code { font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; background: #f6f8fa; }
    pre { padding: 8px 10px; border: 1px solid #d0d7de; border-radius: 4px; overflow-x: auto; }
    hr { border: none; border-top: 1px solid #ccc; margin: 16px 0; }
    .meta { color: #555; font-size: 9pt; font-style: italic; margin-bottom: 8px; }
    @page { size: A4; margin: 14mm; }
    """
    html_proc = subprocess.run(
        ["pandoc", str(tmp_md), "-f", "markdown-implicit_figures", "-t", "html5", "--standalone", "--metadata", f"title={html.escape(title)}"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if html_proc.returncode == 0:
        body_html = html_proc.stdout.replace("</head>", f"<style>{css}</style></head>")
    else:
        body_html = f"<html><head><style>{css}</style></head><body><h1>{html.escape(title)}</h1><pre>{html.escape(structured)}</pre></body></html>"
    html_file.write_text(body_html, encoding="utf-8")

    chrome_proc = subprocess.run(
        [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_file.as_uri(),
        ],
        capture_output=True, text=True, timeout=90, check=False,
    )
    tmp_md.unlink(missing_ok=True)
    tmp_header.unlink(missing_ok=True)
    html_file.unlink(missing_ok=True)
    return chrome_proc.returncode == 0 and out_pdf.exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build joined per-paper PDFs")
    parser.add_argument("target_folder", type=Path)
    args = parser.parse_args()

    target_root = args.target_folder.resolve()
    pdf_root = target_root / "OCR_Output" / "pdfs"
    by_paper_pdf = pdf_root / "by_paper"
    by_paper_img_pdf = pdf_root / "by_paper_images"
    by_paper_pdf.mkdir(parents=True, exist_ok=True)
    by_paper_img_pdf.mkdir(parents=True, exist_ok=True)

    grouped = load_all_pages(target_root)
    folders = sorted(grouped.keys(), key=sort_key_folder)

    logger.info("Building joined PDFs for %d paper folders...", len(folders))
    merged_text_pdfs: List[Path] = []
    merged_img_pdfs: List[Path] = []

    for folder in folders:
        pages = grouped[folder]
        slug = pages[0]["paper_slug"]
        pretty_title = folder.replace("/", " — ").replace("_", " ")

        # 1. Joined cleaned-image PDF (instant, exact visual fidelity)
        img_pdf = by_paper_img_pdf / f"{slug}_images.pdf"
        build_image_pdf(pages, img_pdf)
        merged_img_pdfs.append(img_pdf)

        # 2. Joined searchable text+LaTeX PDF
        md_parts: List[str] = []
        vlm_count = sum(1 for p in pages if "qwen" in p["engine"].lower())
        header_extra = f"{len(pages)} pages | VLM-transcribed: {vlm_count}/{len(pages)}"
        for i, pg in enumerate(pages):
            if i > 0:
                md_parts.append("\n\\newpage\n")
            md_parts.append(f"## Page {i + 1} — `{pg['page_name']}`")
            md_parts.append(f"_Engine: {pg['engine']}_\n")
            md_parts.append(clean_md_for_pandoc(pg["text"]))
            md_parts.append("")

        out_pdf = by_paper_pdf / f"{slug}.pdf"
        ok = render_md_to_pdf("\n".join(md_parts), out_pdf, title=pretty_title, header_extra=header_extra)
        logger.info("  [%s] %s (%d pages, VLM=%d) -> %s", "OK" if ok else "FAIL", slug, len(pages), vlm_count, out_pdf.name)
        if ok:
            merged_text_pdfs.append(out_pdf)

    # 3. Merge into one master searchable joined PDF
    master_pdf = pdf_root / "ALL_PAPERS_JOINED.pdf"
    master_doc = pymupdf.open()
    for p in merged_text_pdfs:
        src = pymupdf.open(str(p))
        master_doc.insert_pdf(src)
        src.close()
    master_doc.save(str(master_pdf), deflate=True)
    master_pages = master_doc.page_count
    master_doc.close()
    logger.info("Saved %s (%d pages)", master_pdf, master_pages)

    # 4. Merge cleaned image PDFs into one master visual PDF too
    master_img_pdf = pdf_root / "ALL_PAPERS_IMAGES_JOINED.pdf"
    master_img_doc = pymupdf.open()
    for p in merged_img_pdfs:
        src = pymupdf.open(str(p))
        master_img_doc.insert_pdf(src)
        src.close()
    master_img_doc.save(str(master_img_pdf), deflate=True)
    master_img_pages = master_img_doc.page_count
    master_img_doc.close()
    logger.info("Saved %s (%d pages)", master_img_pdf, master_img_pages)


if __name__ == "__main__":
    main()
