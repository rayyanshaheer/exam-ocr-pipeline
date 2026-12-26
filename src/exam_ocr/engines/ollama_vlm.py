"""Run local Ollama Qwen2.5-VL on cleaned color exam images.

100% offline after pulling the model. Automatically pulls `qwen2.5vl:3b` (CPU)
or `qwen2.5vl:7b` (>=6 GB VRAM) when needed via Ollama's HTTP API.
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

PROMPT = """Transcribe this printed university exam paper image verbatim into clean, structured Markdown.

Strict rules:
1. Ignore ALL handwritten ink: pen ticks, checkmarks, underlines, doodles, margin scribbles, redaction boxes, handwritten student names/roll numbers/sections/grades, and handwritten solutions.
2. Preserve exact printed header metadata cleanly — put each field on its own line (`**Label:** Value`) or in a clean Markdown header table, separated from the exam body by a blank line. Include course name, code, date, instructor(s), time, total marks, total questions, CLO headings, exact printed question labels (`**Q1:**`, do NOT renumber Q1..Q6 or turn CLO lines into questions), and marks (`**[10 marks]**`).
3. Write ALL math expressions, recurrences, asymptotic symbols (O, \\Omega, \\Theta), fractions, square roots, superscripts, and subscripts in clean LaTeX using $...$ for inline and $$...$$ for display equations.
4. Format all tabular data (grids, matrices, schedules, comparison tables) as standard GitHub-Flavored Markdown tables.
5. Format ALL pseudocode, source code, and **Input / Output / Sample Input / Sample Output / Console trace boxes** inside fenced code blocks (```text ... ``` or ```cpp ... ```), preserving indentation and preceded by a standalone `**Input:**` or `**Output:**` label with blank lines separating paragraphs, questions, notes (`*Note: ...*`), and boxes.
6. Do NOT solve the questions. Do NOT add commentary or extra notes.
7. If a word or symbol is genuinely smudged or unreadable, write [UNCLEAR] instead of guessing.
8. Output ONLY the transcribed Markdown."""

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


def encode_image_b64(img_path: Path, max_dim: int = 1280) -> str:
    """Load image, cap longest edge to max_dim for efficient VLM tokenization, return JPEG base64."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_ollama_vision(
    host: str,
    model: str,
    image_b64: str,
    timeout_sec: int = 600,
    num_ctx: int = 4096,
    num_thread: int = 6,
    num_gpu: int = -1,
) -> Dict:
    url = f"{host.rstrip('/')}/api/chat"
    options: Dict = {
        "temperature": 0.0,
        "num_ctx": num_ctx,
        "num_thread": num_thread,
        "num_predict": 2048,
    }
    if num_gpu >= 0:
        options["num_gpu"] = num_gpu

    payload = {
        "model": model,
        "stream": False,
        "options": options,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [image_b64],
            }
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    content = raw.get("message", {}).get("content", "").strip()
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
        if _PII_LINE_RE.match(line):
            redactions += 1
            continue
        out_lines.append(line)

    while out_lines and out_lines[-1].strip() in ("---", "***", "___", ""):
        out_lines.pop()
    return "\n".join(out_lines).strip(), redactions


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
    # Split by page sections (`## ...`)
    chunks = re.split(r"(?m)^(?=##\s+\S)", md_text)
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

    for slug, pages in sorted(grouped.items()):
        pages.sort(key=lambda x: x["source_relpath"])
        folder = Path(pages[0]["source_relpath"]).parent.as_posix()
        heading = target_root.name if folder in ("", ".") else folder
        lines = [f"# {heading}", ""]
        for idx, pg in enumerate(pages):
            name = Path(pg["source_relpath"]).name
            cleaned, _ = scrub_vlm_markdown(pg["text"].strip())
            cleaned = structure_exam_markdown(cleaned)
            lines.append(f"## {name} (`{pg['source_relpath']}`)")
            lines.append(
                f"_Transcribed by `{pg.get('model','qwen2.5vl:3b')}` in {pg.get('elapsed_sec', 0):.1f}s_"
            )
            lines.append("")
            lines.append(cleaned)
            if idx < len(pages) - 1:
                lines.append("")
                lines.append("---")
            lines.append("")
        (by_paper_dir / f"{slug}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def run_vlm_batch(
    target_root: Path,
    targets: List[Tuple[str, Path]],
    host: Optional[str] = None,
    model: str = "qwen2.5vl:3b",
    max_dim: int = 1024,
    threads: int = 6,
    num_gpu: int = -1,
    num_ctx: int = 4096,
    timeout_sec: int = 600,
    resume: bool = True,
    auto_pull: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict:
    base_host = (host or default_ollama_host()).rstrip("/")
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
            img_b64 = encode_image_b64(color_path, max_dim=max_dim)
            res = call_ollama_vision(
                host=base_host,
                model=model,
                image_b64=img_b64,
                timeout_sec=timeout_sec,
                num_ctx=num_ctx,
                num_thread=threads,
                num_gpu=num_gpu,
            )
            res["source_relpath"] = rel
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
    parser = argparse.ArgumentParser(description="Local Ollama Qwen2.5-VL OCR runner")
    parser.add_argument("target_folder", type=Path)
    parser.add_argument("--host", default=default_ollama_host())
    parser.add_argument("--model", default="qwen2.5vl:3b")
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
