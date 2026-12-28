"""Run local Ollama Qwen3-VL (Instruct) on cleaned color exam images.

100% offline after pulling the model. Automatically pulls `qwen3-vl:4b-instruct` (CPU),
`qwen3-vl:8b-instruct` (>=5.25 GB usable VRAM), `qwen3-vl:30b-a3b-instruct` (>=22 GB),
or `qwen3-vl:32b-instruct` (>=38 GB) via Ollama's HTTP API.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image

PRIORITY_PREFIXES = ("Finals/", "Sessional_1/", "Sessional_2/")

def build_prompt(img_w: Optional[int] = None, img_h: Optional[int] = None) -> str:
    size_hint = (
        f"of this {img_w}x{img_h} image"
        if img_w and img_h
        else "of this image"
    )
    return f"""Transcribe this printed university exam paper image verbatim into clean, structured Markdown.

Strict rules:
1. Ignore ALL handwritten ink AND ALL student PII fields (Student Name, Roll No, Reg No, Section, Student Signature), even if printed inside a header table. Also ignore grades, redaction boxes, and handwritten solutions.
2. Preserve exact printed header metadata ONLY if actually printed on this page (one `**Label:** Value` line or a clean Markdown table separated from the body by a blank line). On continuation pages (Page 2, Page 3, ...) that do not have an exam header block, start directly with the first printed question or text — NEVER invent or output `[UNCLEAR]` metadata lines like `Date: [UNCLEAR]` or `CLO Headings: [UNCLEAR]`.
3. Write ALL math expressions, Greek letters (\\eta, \\Delta, \\sigma, \\Omega, \\Theta), subscripts (x_0, W_i), superscripts (x_0^2), fractions, square roots, and recurrences in clean LaTeX using $...$ for inline and $$...$$ for display equations.
4. Format ALL tabular data (grids, matrices, schedules, comparison tables) as valid GitHub-Flavored Markdown tables (`| Col 1 | Col 2 |` followed by `| --- | --- |`) with a blank line BEFORE and AFTER every table. If any table cell is visually grayed-out, shaded, or crossed-out (e.g., unavailable time slots or don't-care cells), explicitly write [SHADED] inside that cell instead of leaving it blank.
5. Format ALL pseudocode, source code, and **Input / Output / Sample Input / Sample Output / Console trace boxes** inside fenced code blocks (```text ... ``` or ```cpp ... ```), preserving indentation and preceded by a standalone `**Input:**` or `**Output:**` label.
6. Visual Diagrams / Figures: ONLY emit a figure tag when a visual diagram, graph, tree, state machine, perceptron, circuit, chessboard/grid graphic, or plot is ACTUALLY PRINTED on THIS page — NEVER emit a figure tag for blank answer space, printed question prose, "Draw an example..." prompts, or when text references a figure on another page (e.g., "shown in Figure 1" when Figure 1 is on page 2). Do NOT draw ASCII art and do NOT fake it as an empty table. Emit a standalone placeholder line at its exact place in the question:
   [[FIGURE: x1,y1,x2,y2 | concise description]]
   using TIGHT normalized integer coordinates (x1, y1) top-left to (x2, y2) bottom-right on a 0 to 1000 scale (0,0 = top-left, 1000,1000 = bottom-right) around ONLY the graphic and its diagram labels, excluding surrounding question prose, equations above, and footers below.
7. Do NOT solve the questions, add commentary, or repeat page footers like `Page 2 of 3`.
8. If a genuinely printed word or symbol is smudged or unreadable, write [UNCLEAR] instead of guessing.
9. Output ONLY the transcribed Markdown."""


PROMPT = build_prompt()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("vlm_ollama")


def default_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def check_ollama_health(host: Optional[str] = None, timeout: int = 5) -> Tuple[bool, List[str]]:
    """Return (is_reachable, installed_model_names)."""
    url = f"{(host or default_ollama_host()).rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def ensure_model_pulled(
    model: str,
    host: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    timeout: int = 3600,
) -> None:
    """Pull `model` via Ollama streaming `/api/pull` if not already installed."""
    base = (host or default_ollama_host()).rstrip("/")
    ok, installed = check_ollama_health(base)
    if not ok:
        raise RuntimeError(f"Ollama server is not reachable at {base}")
    if any(m == model or m.startswith(f"{model}:") or (":" not in model and m == f"{model}:latest") for m in installed):
        return

    msg = f"Pulling Ollama model '{model}' (one-time download)..."
    logger.info(msg)
    if progress_callback:
        progress_callback(msg)

    req = urllib.request.Request(
        f"{base}/api/pull",
        data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_pct = -1
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            evt = json.loads(line)
            if evt.get("error"):
                raise RuntimeError(f"Ollama pull failed for {model}: {evt['error']}")
            total = evt.get("total")
            completed = evt.get("completed")
            if total and completed is not None:
                pct = int((completed / total) * 100)
                if pct >= last_pct + 5 or pct == 100:
                    last_pct = pct
                    status = f"Pulling {model}: {pct}% ({completed / 1e9:.2f}/{total / 1e9:.2f} GB)"
                    if progress_callback:
                        progress_callback(status)
            elif evt.get("status") and progress_callback:
                progress_callback(f"Pulling {model}: {evt['status']}")


def encode_image_b64_with_size(img_path: Path, max_dim: int = 1280) -> Tuple[str, int, int]:
    """Load image, cap longest edge to max_dim for efficient VLM tokenization.

    Returns (jpeg_base64, sent_width, sent_height).
    """
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            w, h = int(round(w * scale)), int(round(h * scale))
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), w, h


def encode_image_b64(img_path: Path, max_dim: int = 1280) -> str:
    """Load image, cap longest edge to max_dim for efficient VLM tokenization, return JPEG base64."""
    b64, _w, _h = encode_image_b64_with_size(img_path, max_dim=max_dim)
    return b64


def needs_verification_pass(md_text: str) -> bool:
    """Return True when a page has tables, math/subscripts/Greek, or figures worth auditing."""
    if not md_text:
        return False
    if "[[FIGURE:" in md_text or "![" in md_text:
        return True
    if re.search(r"(?m)^\s*\|.*\|\s*$", md_text):
        return True
    if re.search(r"[\$\\ηΔσΩΘαβγλμπΣθ]|_[A-Za-z0-9]|\^[A-Za-z0-9{]", md_text):
        return True
    return False


def build_verify_prompt(
    draft_md: str,
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
) -> str:
    return f"""You are a strict university exam OCR auditor. Compare the DRAFT MARKDOWN below carefully against the attached exam paper image (use 0 to 1000 normalized coordinates for any [[FIGURE: ...]] box) and fix EVERY error.

Audit checklist:
1. TABLES: Check every single cell (especially small 0/1 digits, blank cells, labels, and row alignment) against the printed image. Do NOT guess or leave a clearly printed digit blank. If any table cell is visually grayed-out, shaded, or crossed-out (e.g., unavailable time slots or don't-care cells), explicitly write [SHADED] inside that cell instead of leaving it blank.
2. MATH & NUMBERS: Check every numeric tuple/vector (e.g., `(0.0, 0.0, 0.0)` — count the exact number of elements!), subscript (`w_0`, `x_0`), exponent (`x_0^2`), Greek symbol (`\\eta`, `\\Delta`, `\\sigma`, `\\Omega`, `\\Theta`), and equation term against the printed image.
3. FIGURES: Audit every `[[FIGURE: x1,y1,x2,y2 | description]]` tag:
   - DELETE any false figure tag placed on blank answer space, printed question prose, a "Draw an example..." prompt, or a reference to a figure on another page (ONLY box an actual drawing/diagram visibly rendered on THIS page).
   - TIGHTEN any box that includes surrounding question prose, equations above, or footers below so it wraps ONLY the printed graphic and its own labels.
   - ADD a tight `[[FIGURE: x1,y1,x2,y2 | description]]` tag if any printed diagram, graph, chessboard/grid, or perceptron was missed.
4. CLEANLINESS: Keep zero handwritten ink, zero student PII (Student Name, Roll No, Section, Signature even inside tables), zero fake `[UNCLEAR]` continuation headers, and zero duplicate `Page X of Y` footers.
5. Output ONLY the corrected Markdown — no commentary, no explanations, no diff notes.

DRAFT MARKDOWN:
{draft_md}"""


def build_figure_analysis_prompt(desc: str) -> str:
    return f"""You are a precise exam diagram parser inspecting a zoomed-in crop labeled: "{desc}".
Ignore any handwritten student ink.

FIRST — False-crop gate:
If this cropped image contains ONLY printed question text/paragraphs, blank answer space, or headers/footers with NO actual visual diagram, graph, tree, grid, circuit, plot, or schematic, output ONLY the exact token:
NOT_A_FIGURE

Otherwise, produce a concise, exact, AI-readable representation of ONLY the printed graphic:
1. For trees, search graphs, Min/Max game trees, neural networks, flowcharts, FSM/automata, or ER diagrams:
   - Output a valid ```mermaid``` code block (e.g. `graph TD`, `graph LR`, or `stateDiagram-v2`) preserving EVERY node label, directed arrow, edge weight/cost, and leaf value.
   - Add 1-3 short bullet notes below the block for extra visual annotations (e.g., Min/Max levels, start/accept states, heuristic table refs).
2. For chessboards / N-Queens grids, matrices, Karnaugh maps, or shaded schedules:
   - Output an exact Markdown table or 1-indexed `(row, col)` coordinate list marking every symbol and any `[SHADED]` cell.
3. For digital logic circuits, plots, or curves:
   - Output an exact gate/input/output wiring list or axis labels and key plotted coordinates.

Output ONLY `NOT_A_FIGURE` OR the Markdown/Mermaid diagram specification — no preamble or commentary."""


def call_ollama_vision(
    host: str,
    model: str,
    image_b64: str,
    timeout_sec: int = 600,
    num_ctx: int = 4096,
    num_thread: int = 6,
    num_gpu: int = -1,
    img_size: Optional[Tuple[int, int]] = None,
    prompt_override: Optional[str] = None,
) -> Dict:
    url = f"{host.rstrip('/')}/api/chat"
    prompt_text = (
        prompt_override
        if prompt_override is not None
        else (build_prompt(img_size[0], img_size[1]) if img_size else PROMPT)
    )
    options: Dict = {
        "temperature": 0.0,
        "num_ctx": num_ctx,
        "num_thread": num_thread,
        "num_predict": 4096,
    }
    if num_gpu >= 0:
        options["num_gpu"] = num_gpu

    payload: Dict = {
        "model": model,
        "stream": False,
        "options": options,
        "messages": [
            {
                "role": "user",
                "content": prompt_text,
                "images": [image_b64],
            }
        ],
    }
    if any(tok in model.lower() for tok in ("qwen3", "deepseek-r1")) and "-instruct" not in model.lower():
        payload["think"] = False

    t0 = time.time()
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "think" in payload:
            payload.pop("think", None)
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        else:
            raise
    elapsed = time.time() - t0
    content = raw.get("message", {}).get("content", "").strip()
    content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.S).strip()
    if content.startswith("```markdown") and content.endswith("```"):
        content = content[len("```markdown"):].strip()
        if content.endswith("```"):
            content = content[:-3].strip()
    return {
        "ok": True,
        "text": content,
        "elapsed_sec": round(elapsed, 2),
        "eval_count": raw.get("eval_count"),
        "prompt_eval_count": raw.get("prompt_eval_count"),
        "model": model,
    }


def list_targets(target_root: Path, mode: str, samples: List[str] | None) -> List[Tuple[str, Path]]:
    """Return list of (source_relpath, image_path) preferring cleaned color copies."""
    cleaned_root = target_root / "OCR_Output" / "cleaned_images"
    json_root = target_root / "OCR_Output" / "json"

    if samples:
        out = []
        for s in samples:
            rel = Path(s).as_posix()
            stem = Path(rel).with_suffix("").as_posix()
            cp = cleaned_root / f"{stem}_color.jpg"
            src = cp if cp.exists() else (target_root / rel)
            if not src.exists():
                raise FileNotFoundError(f"Image not found: {src}")
            out.append((rel, src))
        return out

    rels: List[str] = []
    if json_root.exists():
        for jf in sorted(json_root.rglob("*.json")):
            if "_cache" in jf.parts:
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            rels.append(data["summary"]["source_relpath"])

    # Fallback: discover raw images directly if running Full VLM before OCR.
    if not rels:
        img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        for p in sorted(target_root.rglob("*")):
            if p.is_file() and "OCR_Output" not in p.parts and p.suffix.lower() in img_exts:
                rels.append(p.relative_to(target_root).as_posix())

    def sort_key(rel: str) -> Tuple[int, str]:
        for idx, pref in enumerate(PRIORITY_PREFIXES):
            if rel.startswith(pref):
                return (idx, rel)
        return (len(PRIORITY_PREFIXES), rel)

    rels.sort(key=sort_key)
    if mode == "priority":
        pr = [r for r in rels if r.startswith(PRIORITY_PREFIXES)]
        if pr:
            rels = pr

    out = []
    for rel in rels:
        stem = Path(rel).with_suffix("").as_posix()
        cp = cleaned_root / f"{stem}_color.jpg"
        out.append((rel, cp if cp.exists() else (target_root / rel)))
    return out


def paper_slug_for(rel: str) -> str:
    parent = Path(rel).parent.as_posix()
    return "root" if parent in ("", ".") else parent.replace("/", "__")


_ROLL_PATTERNS = [
    re.compile(r"\b\d{2}\s*[PFKIL]\s*[-–]\s*\d{4}\b", re.I),
    re.compile(r"\b[A-Z]{1,2}\d{0,2}\s*[-–]\s*\d{4}\b"),
]
_PII_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|[-*•]\s*)?(?:\*\*)?(?:student\s+name|student\s+information|roll\s*no\.?|reg\.?\s*no\.?|student\s+signature|signature|section)(?:\*\*)?\s*[:.]",
    re.I,
)
_PII_TABLE_ROW_RE = re.compile(
    r"^\s*\|\s*(?:\*\*)?(?:student\s+name|student\s+information|roll\s*no\.?|reg\.?\s*no\.?|student\s+signature|signature|section)(?:\*\*)?\s*[:.]?\s*\|",
    re.I,
)
_FAKE_META_UNCLEAR_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*)?(?:course|date|instructor(?:\(s\)|s)?|course\s+instructor(?:\(s\)|s)?|time|time\s+allowed|total\s+time(?:\s*\([^)]*\))?|total\s+marks|total\s+questions|clo(?:\s+headings?)?|semester|exam(?:ination)?|program|weightage)(?:\*\*)?\s*:?\s*(?:\*\*)?\s*\[UNCLEAR\]\s*$",
    re.I,
)
_PAGE_FOOTER_RE = re.compile(r"^\s*(?:\*\*)?Page\s+\d+\s+of\s+\d+(?:\*\*)?\s*$", re.I)
_WATERMARK_OR_FORM_RE = re.compile(
    r"^\s*(?:(?:CS\s+)?Scanned\s+with\s+CamScanner|Scanned\s+by\s+TapScanner|"
    r"(?:Roll\s*No\.?|Student\s+Name|Section|Student\s+Signature)\s*[_\-.]{3,}.*|"
    r"Do\s+not\s+write\s+below\s+this\s+line)\s*$",
    re.I,
)
_SEP_ROW_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_FIGURE_TAG_RE = re.compile(
    r"\[\[FIGURE:\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\|\s*([^\]]+)\]\]"
)
_SOLUTION_HEAD_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*\s*)(?:solution|answer|sol\.?)\s*[:.]?\s*(?:\*\*)?\s*[:.]?\s*$",
    re.I,
)
_INLINE_SOL_RE = re.compile(
    r"^\s*(?:[-*]\s*|\d+[.)]\s*)?\*\*(?:solution|answer|sol\.?):?\*\*",
    re.I,
)
_RESUME_Q_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:q\.?\s*\d|question\s+\d|\*\*q\.?\s*\d|best\s+of\s+luck|page\s+\d+\s+of\s+\d+|---)",
    re.I,
)
_BAD_INST_WORDS = {
    "unknown", "student", "name", "roll", "section", "total", "marks", "hours",
    "hour", "time", "date", "semester", "exam", "examination", "course", "program",
    "signature", "weightage", "page", "questions", "department", "peshawar", "campus",
    "final", "mid", "midterm", "sessional", "quiz", "spring", "fall", "summer",
    "online", "paper",
}
_WEAK_SLUG_RE = re.compile(
    r"^(?:legacy-unsorted|rescued-fb|final|sessional-[12]|mid-[12]|quiz|\d{4}|\d{4}-(?:spring|fall|summer)|(?:spring|fall|summer)(?:-(?:final|sessional-[12]|quiz))?|\d{4}-(?:spring|fall|summer)-(?:final|sessional-[12]|mid-[12]|quiz))$"
    r"|-(?:hours|total|taal-marke|tata-ike|que-stioms|marks)$",
    re.I,
)


def scrub_vlm_markdown(text: str) -> Tuple[str, int]:
    """Strip handwritten student PII (names, roll numbers, sections, signatures)
    and handwritten Solution/Answer blocks from VLM-transcribed exam Markdown.
    """
    redactions = 0
    for pat in _ROLL_PATTERNS:
        redactions += len(pat.findall(text))
        text = pat.sub("[REDACTED]", text)

    out_lines: List[str] = []
    skip_solution = False
    for line in text.splitlines():
        if _SOLUTION_HEAD_RE.match(line):
            skip_solution = True
            redactions += 1
            continue
        if skip_solution:
            if _RESUME_Q_RE.match(line):
                skip_solution = False
            else:
                redactions += 1
                continue
        if _INLINE_SOL_RE.match(line):
            redactions += 1
            continue
        if _PII_TABLE_ROW_RE.match(line) or _FAKE_META_UNCLEAR_RE.match(line) or _PAGE_FOOTER_RE.match(line) or _WATERMARK_OR_FORM_RE.match(line):
            redactions += 1
            continue
        if _PII_LINE_RE.match(line):
            redactions += 1
            continue
        out_lines.append(line)

    # Repair orphan Markdown table separator rows left when a header PII row was stripped
    repaired: List[str] = []
    i = 0
    while i < len(out_lines):
        cur = out_lines[i]
        prev_is_table = bool(repaired and repaired[-1].strip().startswith("|") and repaired[-1].strip().endswith("|"))
        if _SEP_ROW_RE.match(cur) and not prev_is_table:
            if i + 1 < len(out_lines) and out_lines[i + 1].strip().startswith("|") and out_lines[i + 1].strip().endswith("|"):
                repaired.append(out_lines[i + 1])
                repaired.append(cur)
                i += 2
                continue
            i += 1
            continue
        repaired.append(cur)
        i += 1
    out_lines = repaired

    while out_lines and out_lines[-1].strip() in ("---", "***", "___", ""):
        out_lines.pop()
    return "\n".join(out_lines).strip(), redactions


def materialize_figures(
    md_text: str,
    source_image_path: Optional[Path],
    assets_dir: Path,
    page_num: int,
    sent_size: Optional[Tuple[int, int]] = None,
    figure_specs: Optional[Dict[str, str]] = None,
) -> Tuple[str, List[Path]]:
    """Replace `[[FIGURE: x1,y1,x2,y2 | desc]]` placeholders with cropped, cleaned PNGs.

    When `figure_specs` maps `fig_pXX_YY.png` to:
      - `"NOT_A_FIGURE"`: deletes any cropped PNG and strips the tag completely.
      - a Markdown/Mermaid spec: attaches a collapsible `<details>` block below the image
        for AI agents (stripped during PDF export so printed PDFs stay clean).
    """
    created: List[Path] = []
    fig_idx = 0

    def _replace(m: re.Match) -> str:
        nonlocal fig_idx
        x1, y1, x2, y2 = (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
        desc = m.group(5).strip()
        if not source_image_path or not source_image_path.exists():
            return f"*[Figure: {desc}]*"

        max_v = max(x1, y1, x2, y2)
        if max_v <= 1.05:
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        elif max_v <= 1005:
            nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        elif sent_size:
            sw, sh = float(sent_size[0]), float(sent_size[1])
            nx1, ny1, nx2, ny2 = x1 / sw, y1 / sh, x2 / sw, y2 / sh
        else:
            try:
                with Image.open(source_image_path) as im:
                    iw, ih = im.size
                nx1, ny1, nx2, ny2 = x1 / float(iw), y1 / float(ih), x2 / float(iw), y2 / float(ih)
            except Exception:
                return f"*[Figure: {desc}]*"

        pad = 0.008
        nx1 = max(0.0, min(1.0, nx1 - pad))
        ny1 = max(0.0, min(1.0, ny1 - pad))
        nx2 = max(0.0, min(1.0, nx2 + pad))
        ny2 = max(0.0, min(1.0, ny2 + pad))

        area = (nx2 - nx1) * (ny2 - ny1)
        if nx2 <= nx1 or ny2 <= ny1 or area < 0.008 or area > 0.85:
            return f"*[Figure: {desc}]*"

        fig_idx += 1
        out_name = f"fig_p{page_num:02d}_{fig_idx:02d}.png"
        out_path = assets_dir / out_name
        spec = (figure_specs or {}).get(out_name)
        if spec and spec.strip().upper().startswith("NOT_A_FIGURE"):
            out_path.unlink(missing_ok=True)
            return ""
        try:
            from exam_ocr.reconstruct.figures import crop_and_clean_figure

            crop_and_clean_figure(source_image_path, out_path, (nx1, ny1, nx2, ny2))
            created.append(out_path)
            if spec and spec.strip():
                return (
                    f"\n![{desc}](assets/{out_name})\n\n"
                    "<details>\n"
                    "<summary>Diagram data (AI-readable)</summary>\n\n"
                    f"{spec.strip()}\n\n"
                    "</details>\n"
                )
            return f"\n![{desc}](assets/{out_name})\n"
        except Exception as exc:
            logger.warning("Failed to crop figure %s from %s: %s", out_name, source_image_path.name, exc)
            return f"*[Figure: {desc}]*"

    updated = _FIGURE_TAG_RE.sub(_replace, md_text)
    return updated, created


def _clean_instructor_slug(name: str) -> str:
    s = re.sub(r"\b(?:dr|mr|ms|mrs|prof|engr|sir|miss)\.?\s+", "", name.strip(), flags=re.I)
    tokens = [t for t in re.findall(r"[a-zA-Z]+", s.lower()) if t not in _BAD_INST_WORDS and len(t) >= 2]
    if not tokens or len(tokens) > 4:
        return ""
    return "-".join(tokens)


def extract_header_metadata_from_md(
    md_text: str,
    current_slug: str,
    base_meta: Dict,
) -> Dict:
    """Parse printed header fields from VLM Markdown to propose a canonical slug.

    Includes a mixed-folder safety guard: if 2+ pages report conflicting years
    or exam types, keeps `current_slug` unchanged (`is_mixed_bundle=True`).
    """
    # Split by page sections (`<!-- page N -->` or legacy `## ...`)
    chunks = re.split(r"(?m)^(?=(?:<!--\s*page\s+\d+\s*-->|##\s+\S))", md_text)
    header_cues = re.compile(r"\b(?:semester|examination|sessional|final\s+exam|mid\s+exam|instructor|total\s+marks|time\s+allowed|peshawar\s+campus)\b", re.I)

    years: List[int] = []
    semesters: List[str] = []
    exams: List[str] = []
    instructors: List[str] = []
    marks_list: List[int] = []

    for ch in chunks:
        head = "\n".join(ch.splitlines()[:35])
        if len(header_cues.findall(head)) < 2:
            continue
        ym = re.search(r"\b(201[4-9]|202[0-6])\b", head)
        if ym:
            years.append(int(ym.group(1)))

        if re.search(r"\bspring\b|\bsp[\s\-]*20\d{2}\b", head, re.I):
            semesters.append("Spring")
        elif re.search(r"\bfall\b|\bfa[\s\-]*20\d{2}\b", head, re.I):
            semesters.append("Fall")
        elif re.search(r"\bsummer\b", head, re.I):
            semesters.append("Summer")

        if re.search(r"\bsessional\s*[-–]?\s*(?:ii|2)\b|\bmid\s*[-–]?\s*(?:ii|2)\b", head, re.I):
            exams.append("Sessional_2")
        elif re.search(r"\bsessional\s*[-–]?\s*(?:i|1)\b|\bmid\s*[-–]?\s*(?:i|1|exam|term)\b", head, re.I):
            exams.append("Sessional_1")
        elif re.search(r"\bfinal\b", head, re.I):
            exams.append("Final")
        elif re.search(r"\bquiz\b", head, re.I):
            exams.append("Quiz")

        im = re.search(
            r"(?:course\s+)?instructor(?:\(s\)|s)?\s*(?:\*\*|\*|`)*\s*[:.|]?\s*(?:\*\*|\*|`)*"
            r"(?:[ \t]*\n[ \t]*|[ \t]+)([^\n|]{3,60})",
            head,
            re.I,
        )
        if im:
            raw_inst = re.sub(r"[*_`|]+", "", im.group(1)).strip(" :-.")
            slug_inst = _clean_instructor_slug(raw_inst)
            if slug_inst:
                instructors.append(raw_inst)

        mm = re.search(r"total\s+marks\s*[:.]?\s*\*?\*?(\d{1,3})\b", head, re.I)
        if mm:
            mv = int(mm.group(1))
            if 5 <= mv <= 200:
                marks_list.append(mv)

    is_mixed = len(set(years)) > 1 or len(set(exams)) > 1
    year = years[0] if (years and not is_mixed) else base_meta.get("year")
    semester = semesters[0] if (semesters and len(set(semesters)) == 1) else base_meta.get("semester", "Unknown")
    exam = exams[0] if (exams and not is_mixed) else base_meta.get("exam", "Unknown")
    total_marks = marks_list[0] if (marks_list and len(set(marks_list)) == 1) else None

    if instructors and not is_mixed:
        final_inst = [instructors[0]]
    else:
        valid_base_inst = [
            x for x in (base_meta.get("instructors") or [])
            if x and _clean_instructor_slug(str(x))
        ]
        final_inst = valid_base_inst if valid_base_inst else ["Unknown"]

    canonical_slug = current_slug
    source_scan_slug: Optional[str] = None
    notes = ""

    if is_mixed:
        notes = "Mixed multi-exam bundle detected; kept original scan folder slug."
    elif _WEAK_SLUG_RE.search(current_slug) and year and semester != "Unknown" and exam != "Unknown":
        parts = [str(year), semester.lower(), exam.lower().replace("_", "-")]
        if final_inst and final_inst[0].lower() != "unknown":
            i_slug = _clean_instructor_slug(final_inst[0])
            if i_slug:
                parts.append(i_slug)
        candidate = "-".join(parts)[:64].strip("-")
        if candidate and candidate != current_slug:
            canonical_slug = candidate
            source_scan_slug = current_slug

    return {
        "course_code": base_meta.get("course_code", ""),
        "course_title": base_meta.get("course_title", ""),
        "campus": base_meta.get("campus", "Peshawar"),
        "year": year,
        "semester": semester,
        "exam": exam,
        "instructors": final_inst,
        "total_marks": total_marks,
        "canonical_slug": canonical_slug,
        "source_scan_slug": source_scan_slug,
        "is_mixed_bundle": is_mixed,
        "notes": notes,
    }


def write_vlm_markdowns(target_root: Path) -> None:
    vlm_root = target_root / "OCR_Output" / "vlm"
    vlm_json_root = vlm_root / "json"
    by_paper_dir = vlm_root / "by_paper"
    by_paper_dir.mkdir(parents=True, exist_ok=True)
    if not vlm_json_root.exists():
        return

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for jf in sorted(vlm_json_root.rglob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        if d.get("ok"):
            grouped[paper_slug_for(d["source_relpath"])].append(d)

    from exam_ocr.export_pdf import structure_exam_markdown

    assets_dir = target_root / "assets"

    for slug, pages in sorted(grouped.items()):
        pages.sort(key=lambda x: x["source_relpath"])
        folder = Path(pages[0]["source_relpath"]).parent.as_posix()
        heading = target_root.name if folder in ("", ".") else folder
        parts: List[str] = [f"# {heading}"]
        for idx, pg in enumerate(pages):
            if idx > 0:
                parts.append(f"\n<!-- page {idx + 1} -->\n")
            else:
                parts.append("")
            cleaned, _ = scrub_vlm_markdown(pg["text"].strip())
            stem = Path(pg["source_relpath"]).with_suffix("").as_posix()
            src_img: Optional[Path] = None
            if pg.get("source_image"):
                cand = Path(pg["source_image"])
                if cand.exists():
                    src_img = cand
            if src_img is None:
                c1 = target_root / "OCR_Output" / "cleaned_images" / f"{stem}_color.jpg"
                c2 = target_root / pg["source_relpath"]
                src_img = c1 if c1.exists() else (c2 if c2.exists() else None)
            sent_size: Optional[Tuple[int, int]] = None
            if pg.get("sent_width") and pg.get("sent_height"):
                sent_size = (int(pg["sent_width"]), int(pg["sent_height"]))
            cleaned, _ = materialize_figures(
                cleaned,
                src_img,
                assets_dir,
                page_num=idx + 1,
                sent_size=sent_size,
                figure_specs=pg.get("figure_specs"),
            )
            cleaned = structure_exam_markdown(cleaned)
            parts.append(cleaned)
        (by_paper_dir / f"{slug}.md").write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")


def run_vlm_batch(
    target_root: Path,
    targets: List[Tuple[str, Path]],
    host: Optional[str] = None,
    model: str = "qwen3-vl:4b-instruct",
    max_dim: int = 1024,
    threads: int = 6,
    num_gpu: int = -1,
    num_ctx: int = 4096,
    timeout_sec: int = 600,
    resume: bool = True,
    auto_pull: bool = True,
    verify_pass: bool = False,
    analyze_figures: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict:
    base_host = (host or default_ollama_host()).rstrip("/")
    eff_ctx = max(num_ctx, 8192) if (verify_pass or max_dim >= 1800) else num_ctx
    if auto_pull:
        ensure_model_pulled(
            model,
            host=base_host,
            progress_callback=(lambda m: progress_callback(0, len(targets), m)) if progress_callback else None,
        )

    vlm_json_root = target_root / "OCR_Output" / "vlm" / "json"
    total_t = 0.0
    done_new = 0
    failed = 0

    for idx, (rel, color_path) in enumerate(targets, 1):
        stem = Path(rel).with_suffix("").as_posix()
        out_json = vlm_json_root / f"{stem}.json"
        if resume and out_json.exists():
            d = json.loads(out_json.read_text(encoding="utf-8"))
            if d.get("ok") and d.get("text"):
                if progress_callback:
                    progress_callback(idx, len(targets), f"[Cached] {rel}")
                continue

        if progress_callback:
            progress_callback(idx - 1, len(targets), f"[{idx}/{len(targets)}] {model} on {rel}...")
        logger.info("[%d/%d] Running %s on %s ...", idx, len(targets), model, rel)
        try:
            img_b64, sent_w, sent_h = encode_image_b64_with_size(color_path, max_dim=max_dim)
            res = call_ollama_vision(
                host=base_host,
                model=model,
                image_b64=img_b64,
                timeout_sec=timeout_sec,
                num_ctx=eff_ctx,
                num_thread=threads,
                num_gpu=num_gpu,
                img_size=(sent_w, sent_h),
            )
            if verify_pass and needs_verification_pass(res["text"]):
                logger.info("[%d/%d] Verifying %s (Pass 2) ...", idx, len(targets), rel)
                try:
                    v_res = call_ollama_vision(
                        host=base_host,
                        model=model,
                        image_b64=img_b64,
                        timeout_sec=timeout_sec,
                        num_ctx=eff_ctx,
                        num_thread=threads,
                        num_gpu=num_gpu,
                        prompt_override=build_verify_prompt(res["text"], sent_w, sent_h),
                    )
                    if v_res["text"] and len(v_res["text"]) >= len(res["text"]) * 0.4:
                        res["text"] = v_res["text"]
                        res["verified_pass"] = True
                        res["verify_elapsed_sec"] = v_res["elapsed_sec"]
                        res["verify_eval_count"] = v_res.get("eval_count")
                        res["verify_prompt_eval_count"] = v_res.get("prompt_eval_count")
                        res["elapsed_sec"] = round(res["elapsed_sec"] + v_res["elapsed_sec"], 2)
                        logger.info(
                            "[%d/%d] Pass-2 verified %s in %.1fs (eval=%s)",
                            idx, len(targets), rel, v_res["elapsed_sec"], v_res.get("eval_count"),
                        )
                    else:
                        logger.warning(
                            "[%d/%d] Pass-2 output too short/empty for %s (keeping Pass 1)",
                            idx, len(targets), rel,
                        )
                except Exception as vexc:
                    logger.warning("[%d/%d] Pass-2 verify skipped for %s (keeping Pass 1): %s", idx, len(targets), rel, vexc)
            if analyze_figures and "[[FIGURE:" in res["text"]:
                cleaned_for_figs, _ = scrub_vlm_markdown(res["text"].strip())
                fig_descs = [m.group(5).strip() for m in _FIGURE_TAG_RE.finditer(cleaned_for_figs)]
                _tmp_md, created_figs = materialize_figures(
                    cleaned_for_figs,
                    color_path,
                    target_root / "assets",
                    page_num=idx,
                    sent_size=(sent_w, sent_h),
                )
                figure_specs: Dict[str, str] = {}
                for f_idx, fig_path in enumerate(created_figs):
                    desc = fig_descs[f_idx] if f_idx < len(fig_descs) else fig_path.stem
                    try:
                        fig_b64, _fw, _fh = encode_image_b64_with_size(fig_path, max_dim=1536)
                        f_res = call_ollama_vision(
                            host=base_host,
                            model=model,
                            image_b64=fig_b64,
                            timeout_sec=min(timeout_sec, 180),
                            num_ctx=eff_ctx,
                            num_thread=threads,
                            num_gpu=num_gpu,
                            prompt_override=build_figure_analysis_prompt(desc),
                        )
                        ans = (f_res.get("text") or "").strip()
                        res["elapsed_sec"] = round(res["elapsed_sec"] + float(f_res.get("elapsed_sec") or 0.0), 2)
                        if ans.upper().startswith("NOT_A_FIGURE"):
                            fig_path.unlink(missing_ok=True)
                            figure_specs[fig_path.name] = "NOT_A_FIGURE"
                            logger.info(
                                "[%d/%d] Dropped false figure crop %s (NOT_A_FIGURE)",
                                idx, len(targets), fig_path.name,
                            )
                        elif ans:
                            figure_specs[fig_path.name] = ans
                            logger.info(
                                "[%d/%d] Analyzed diagram %s in %.1fs (eval=%s)",
                                idx, len(targets), fig_path.name, float(f_res.get("elapsed_sec") or 0.0), f_res.get("eval_count"),
                            )
                    except Exception as fexc:
                        logger.warning("[%d/%d] Diagram analysis skipped for %s: %s", idx, len(targets), fig_path.name, fexc)
                if figure_specs:
                    res["figure_specs"] = figure_specs
            res["source_relpath"] = rel
            res["sent_width"] = sent_w
            res["sent_height"] = sent_h
            res["source_image"] = str(color_path)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            done_new += 1
            total_t += res["elapsed_sec"]
            write_vlm_markdowns(target_root)
            if progress_callback:
                progress_callback(idx, len(targets), f"[{idx}/{len(targets)}] OK ({res['elapsed_sec']:.1f}s) {rel}")
        except Exception as exc:
            failed += 1
            logger.error("[%d/%d] FAILED %s: %s", idx, len(targets), rel, exc)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps({"ok": False, "source_relpath": rel, "error": str(exc)}, indent=2),
                encoding="utf-8",
            )
            if progress_callback:
                progress_callback(idx, len(targets), f"[{idx}/{len(targets)}] FAILED {rel}: {exc}")

    write_vlm_markdowns(target_root)
    return {"total": len(targets), "new": done_new, "failed": failed, "elapsed_sec": round(total_t, 2), "model": model}


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Ollama Qwen3-VL Instruct OCR runner")
    parser.add_argument("target_folder", type=Path)
    parser.add_argument("--host", default=default_ollama_host())
    parser.add_argument("--model", default="qwen3-vl:4b-instruct")
    parser.add_argument("--mode", choices=["priority", "all"], default="priority")
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--max-dim", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--num-gpu", type=int, default=-1)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--no-pull", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    target_root = args.target_folder.resolve()
    targets = list_targets(target_root, args.mode, args.samples)
    logger.info(
        "VLM target count: %d (mode=%s, model=%s, max_dim=%d, threads=%d)",
        len(targets), args.mode, args.model, args.max_dim, args.threads,
    )
    stats = run_vlm_batch(
        target_root=target_root,
        targets=targets,
        host=args.host,
        model=args.model,
        max_dim=args.max_dim,
        threads=args.threads,
        num_gpu=args.num_gpu,
        timeout_sec=args.timeout,
        resume=args.resume,
        auto_pull=not args.no_pull,
    )
    logger.info("Finished VLM run: %s", stats)


if __name__ == "__main__":
    main()
