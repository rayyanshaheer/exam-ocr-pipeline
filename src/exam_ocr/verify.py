"""Stage 3: Cleaning, layout grouping, verification & consensus flagging.

- Clean control chars / excessive blank lines without altering math or numbering.
- Group PaddleOCR boxes into reading-order rows.
- Detect simple Markdown tables and indented pseudocode blocks.
- Flag lines when:
  * PaddleOCR confidence < 0.75
  * PaddleOCR and Tesseract disagree on numbers, question labels (Q1, (a), (i)),
    or marks ([10 marks])
  * Very low confidence / ambiguous text -> mark [UNCLEAR]
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from .engines.ocr_engines import OcrLine

LOW_CONF_THRESHOLD = 0.75
UNCLEAR_CONF_THRESHOLD = 0.40

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_QLABEL_RE = re.compile(r"\b(?:Q(?:uestion)?\s*\d+|\([a-zivx]{1,4}\))\b", re.IGNORECASE)
_MARKS_RE = re.compile(r"\[\s*\d+\s*marks?\s*\]", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+\b")

_CODE_HINT_RE = re.compile(
    r"^\s*(?:for\s*\(|while\s*\(|if\s*\(|else\b|return\b|cin\s*>>|cout\s*<<|"
    r"[a-zA-Z_]\w*\s*(?:=|:=|←)\s*|[{}]|\bbreak\s*;|\bcontinue\s*;|\bprocedure\b|\balgorithm\b)",
    re.IGNORECASE,
)


@dataclass
class VerifiedRow:
    text: str
    confidence: float
    x_min: float
    y_min: float
    flags: List[str] = field(default_factory=list)
    is_table_row: bool = False
    cells: List[str] = field(default_factory=list)
    is_code: bool = False


def sanitize_text(text: str) -> str:
    """Remove control characters and stray edge noise without modifying math/labels."""
    text = _CTRL_RE.sub("", text)
    # Collapse repeated spaces inside prose while keeping leading indent handling to caller.
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Strip stray isolated pipe/tilde noise at boundaries only.
    text = text.strip()
    return text


def group_lines_into_rows(lines: List[OcrLine]) -> List[List[OcrLine]]:
    """Cluster OCR boxes into reading-order horizontal rows using y-overlap."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: (ln.center_y, ln.x_min))
    rows: List[List[OcrLine]] = []
    for ln in ordered:
        placed = False
        for row in rows:
            row_y = sum(r.center_y for r in row) / len(row)
            row_h = max(sum(r.height for r in row) / len(row), 10.0)
            if abs(ln.center_y - row_y) <= 0.55 * max(row_h, ln.height):
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    for row in rows:
        row.sort(key=lambda r: r.x_min)
    rows.sort(key=lambda r: sum(x.center_y for x in r) / len(r))
    return rows


def _extract_tokens(text: str) -> Dict[str, Set[str]]:
    return {
        "qlabels": {re.sub(r"\s+", "", m.group(0).lower()) for m in _QLABEL_RE.finditer(text)},
        "marks": {re.sub(r"\s+", "", m.group(0).lower()) for m in _MARKS_RE.finditer(text)},
        "numbers": set(_NUMBER_RE.findall(text)),
    }


def _cross_check_against_tesseract(
    paddle_full_text: str, tesseract_text: str
) -> List[Dict[str, str]]:
    """Compare high-signal tokens (question labels, marks, standalone numbers)
    between PaddleOCR and Tesseract for the whole page.
    """
    mismatches: List[Dict[str, str]] = []
    p_tok = _extract_tokens(paddle_full_text)
    t_tok = _extract_tokens(tesseract_text)

    for category in ("qlabels", "marks"):
        only_p = sorted(p_tok[category] - t_tok[category])
        only_t = sorted(t_tok[category] - p_tok[category])
        if only_p or only_t:
            mismatches.append(
                {
                    "category": category,
                    "paddle_only": ", ".join(only_p) if only_p else "—",
                    "tesseract_only": ", ".join(only_t) if only_t else "—",
                }
            )

    only_p_num = sorted(p_tok["numbers"] - t_tok["numbers"])
    only_t_num = sorted(t_tok["numbers"] - p_tok["numbers"])
    if only_p_num or only_t_num:
        mismatches.append(
            {
                "category": "numbers",
                "paddle_only": ", ".join(only_p_num[:20]) if only_p_num else "—",
                "tesseract_only": ", ".join(only_t_num[:20]) if only_t_num else "—",
            }
        )
    return mismatches


def verify_and_format_page(
    paddle_lines: List[OcrLine],
    tesseract_text: str,
    pix2text_formulas: List[str],
    source_relpath: str,
) -> Tuple[str, List[Dict[str, str]], List[Dict[str, str]]]:
    """Verify PaddleOCR rows, cross-check Tesseract, format Markdown with
    tables / pseudocode blocks / LaTeX formula section.

    Returns:
      (markdown_body, flagged_entries, page_mismatches)
    """
    rows_raw = group_lines_into_rows(paddle_lines)
    if not rows_raw:
        return "[UNCLEAR — no text detected]\n", [
            {"source": source_relpath, "reason": "no_text", "detail": "No OCR lines detected"}
        ], []

    page_w = max(ln.x_max for ln in paddle_lines) or 1.0
    min_margin_x = min(ln.x_min for ln in paddle_lines)

    verified_rows: List[VerifiedRow] = []
    flagged: List[Dict[str, str]] = []

    for row in rows_raw:
        confs = [r.confidence for r in row]
        min_conf = min(confs)
        avg_conf = sum(confs) / len(confs)
        parts = [sanitize_text(r.text) for r in row]
        parts = [p for p in parts if p]
        if not parts:
            continue

        # Detect likely table row: 4+ widely separated cells on one horizontal row.
        is_table = len(parts) >= 4
        if is_table:
            joined = " | ".join(parts)
        else:
            joined = "  ".join(parts) if len(parts) > 1 else parts[0]

        flags: List[str] = []
        if avg_conf < UNCLEAR_CONF_THRESHOLD:
            flags.append(f"unclear(conf={avg_conf:.2f})")
            joined = f"[UNCLEAR: {joined}]"
        elif min_conf < LOW_CONF_THRESHOLD:
            flags.append(f"low_conf(min={min_conf:.2f},avg={avg_conf:.2f})")

        is_code = (not is_table) and bool(_CODE_HINT_RE.match(parts[0]))
        vr = VerifiedRow(
            text=joined,
            confidence=avg_conf,
            x_min=row[0].x_min,
            y_min=row[0].y_min,
            flags=flags,
            is_table_row=is_table,
            cells=parts if is_table else [],
            is_code=is_code,
        )
        verified_rows.append(vr)

        if flags:
            flagged.append(
                {
                    "source": source_relpath,
                    "reason": ", ".join(flags),
                    "detail": vr.text,
                }
            )

    paddle_full = "\n".join(vr.text for vr in verified_rows)
    page_mismatches = _cross_check_against_tesseract(paddle_full, tesseract_text)
    for mm in page_mismatches:
        flagged.append(
            {
                "source": source_relpath,
                "reason": f"engine_mismatch({mm['category']})",
                "detail": f"Paddle-only: [{mm['paddle_only']}] | Tesseract-only: [{mm['tesseract_only']}]",
            }
        )

    # Render Markdown: group contiguous table rows into Markdown tables and
    # contiguous code rows into fenced code blocks with preserved relative indent.
    md_lines: List[str] = []
    i = 0
    n = len(verified_rows)
    while i < n:
        vr = verified_rows[i]
        if vr.is_table_row:
            tbl: List[VerifiedRow] = []
            while i < n and verified_rows[i].is_table_row:
                tbl.append(verified_rows[i])
                i += 1
            if len(tbl) >= 2:
                ncols = max(len(r.cells) for r in tbl)
                for r_idx, tr in enumerate(tbl):
                    padded = tr.cells + [""] * (ncols - len(tr.cells))
                    md_lines.append("| " + " | ".join(padded) + " |")
                    if r_idx == 0:
                        md_lines.append("| " + " | ".join(["---"] * ncols) + " |")
                md_lines.append("")
                continue
            else:
                vr = tbl[0]
                md_lines.append(vr.text)
                continue

        if vr.is_code:
            code_block: List[VerifiedRow] = []
            while i < n and verified_rows[i].is_code:
                code_block.append(verified_rows[i])
                i += 1
            if len(code_block) >= 2:
                base_x = min(c.x_min for c in code_block)
                step = max(24.0, page_w * 0.025)
                md_lines.append("```text")
                for c in code_block:
                    indent_level = max(0, int(round((c.x_min - base_x) / step)))
                    md_lines.append(("  " * indent_level) + c.text)
                md_lines.append("```")
                md_lines.append("")
                continue
            else:
                md_lines.append(code_block[0].text)
                continue

        # Preserve slight heading formatting for obvious section headers.
        line_out = vr.text
        if vr.flags:
            line_out = f"{line_out}  <!-- REVIEW: {', '.join(vr.flags)} -->"
        md_lines.append(line_out)
        i += 1

    if pix2text_formulas:
        md_lines.append("")
        md_lines.append("#### Extracted Math / LaTeX Formulas (Pix2Text)")
        for f in pix2text_formulas:
            md_lines.append(f"- {f}")

    # Collapse excessive blank lines while preserving intentional breaks.
    body = "\n".join(md_lines)
    body = re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"
    return body, flagged, page_mismatches
