"""Stage 4: High-throughput, non-destructive parallel OCR pipeline CLI.

Architecture (tuned for multi-core CPU + limited RAM, 100% offline):
  Phase A: Stage 1 Image Cleaning   — ProcessPoolExecutor(clean_workers=cpu_count)
  Phase B: Tesseract 5.3.4          — ProcessPoolExecutor(tess_workers=cpu_count)
  Phase C: PaddleOCR (CPU)          — ProcessPoolExecutor(paddle_workers)
  Phase D: Pix2Text (CPU, math)     — ProcessPoolExecutor(p2t_workers)
  Phase E: Verify & write Markdown  — by_paper/, ALL_PAPERS_OCR.md, REVIEW_NEEDED.md

Staging each engine separately lets us saturate ALL CPU cores while keeping peak
RAM safely inside available memory (unlike running N copies of Pix2Text at once).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .clean import clean_image
from .engines.ocr_engines import OcrLine, PaddleEngine, Pix2TextEngine, run_tesseract
from .verify import verify_and_format_page

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PRIORITY_ORDER = ["Finals", "Sessional_1", "Sessional_2", "Unknowns_Legacy"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ocr_pipeline")


# ---------------------------------------------------------------------------
# Discovery & paths
# ---------------------------------------------------------------------------

def discover_images(root: Path, samples: List[str] | None = None) -> List[Path]:
    """Return images sorted with priority paper folders before legacy/unsorted scans."""
    if samples:
        out = []
        for s in samples:
            p = Path(s) if Path(s).is_absolute() else (root / s)
            if not p.exists():
                raise FileNotFoundError(f"Sample image not found: {p}")
            out.append(p)
        return out

    found: List[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if "OCR_Output" in p.parts:
            continue
        if p.suffix.lower() in IMG_EXTS:
            found.append(p)

    def sort_key(path: Path) -> Tuple[int, str]:
        rel = path.relative_to(root).as_posix()
        top = rel.split("/")[0]
        prio = PRIORITY_ORDER.index(top) if top in PRIORITY_ORDER else len(PRIORITY_ORDER)
        return (prio, rel)

    found.sort(key=sort_key)
    return found


def paper_slug_for(rel_path: Path) -> str:
    parent = rel_path.parent.as_posix()
    if parent in ("", "."):
        return "root"
    return parent.replace("/", "__")


def _paths_for(target_root: Path, img_path: Path) -> Dict[str, Path]:
    rel = img_path.relative_to(target_root)
    stem = rel.with_suffix("").as_posix()
    out_root = target_root / "OCR_Output"
    cache_root = out_root / "json" / "_cache"
    return {
        "rel": rel,
        "color": out_root / "cleaned_images" / f"{stem}_color.jpg",
        "gray": out_root / "cleaned_images" / f"{stem}_gray.png",
        "clean_meta": cache_root / "clean" / f"{stem}.json",
        "tess": cache_root / "tess" / f"{stem}.json",
        "paddle": cache_root / "paddle" / f"{stem}.json",
        "p2t": cache_root / "p2t" / f"{stem}.json",
        "final_json": out_root / "json" / f"{stem}.json",
    }


# ---------------------------------------------------------------------------
# Phase workers (each runs in a worker subprocess)
# ---------------------------------------------------------------------------

def _set_thread_env(threads: int) -> None:
    t = str(max(1, threads))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = t


def _worker_clean(args: Tuple[str, str, str, str, bool]) -> str:
    src_s, color_s, gray_s, meta_s, suppress_ink = args
    meta_p = Path(meta_s)
    skew_deg, (w, h) = clean_image(
        Path(src_s), Path(color_s), Path(gray_s), suppress_ink=suppress_ink
    )
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(
        json.dumps({"skew_deg": round(skew_deg, 3), "width": w, "height": h}),
        encoding="utf-8",
    )
    return src_s


def _worker_tess(args: Tuple[str, str, str]) -> str:
    rel_s, gray_s, out_s = args
    out_p = Path(out_s)
    res = run_tesseract(Path(gray_s), psm=6, lang="eng")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return rel_s


_WORKER_PADDLE: Optional[PaddleEngine] = None


def _init_paddle_worker(threads: int) -> None:
    _set_thread_env(threads)
    global _WORKER_PADDLE
    _WORKER_PADDLE = PaddleEngine(lang="en")
    _WORKER_PADDLE._ensure_loaded()


def _worker_paddle(args: Tuple[str, str, str]) -> Tuple[str, int]:
    rel_s, gray_s, out_s = args
    assert _WORKER_PADDLE is not None
    lines = _WORKER_PADDLE.run(Path(gray_s))
    out_p = Path(out_s)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps([ln.to_dict() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )
    return rel_s, len(lines)


_WORKER_P2T: Optional[Pix2TextEngine] = None


def _init_p2t_worker(threads: int) -> None:
    _set_thread_env(threads)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    global _WORKER_P2T
    _WORKER_P2T = Pix2TextEngine()
    _WORKER_P2T._ensure_loaded()


def _worker_p2t(args: Tuple[str, str, str]) -> Tuple[str, int]:
    rel_s, gray_s, out_s = args
    assert _WORKER_P2T is not None
    res = _WORKER_P2T.recognize_page_markdown(Path(gray_s))
    out_p = Path(out_s)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return rel_s, len(res.get("formulas", []))


# ---------------------------------------------------------------------------
# Output writer
# ---------------------------------------------------------------------------

def write_outputs(output_root: Path, results: List[Dict]) -> None:
    by_paper_dir = output_root / "by_paper"
    by_paper_dir.mkdir(parents=True, exist_ok=True)

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    all_flagged: List[Dict[str, str]] = []

    for r in results:
        grouped[r["paper_slug"]].append(r)
        all_flagged.extend(r["flagged"])

    master_parts: List[str] = [
        "# ALL PAPERS OCR",
        "",
        f"Total pages processed: **{len(results)}**",
        f"Total review flags: **{len(all_flagged)}**",
        "",
    ]

    for slug in sorted(grouped.keys()):
        pages = sorted(grouped[slug], key=lambda x: x["source_relpath"])
        paper_title = pages[0]["paper_folder"]
        paper_md: List[str] = [f"# {paper_title}", ""]
        master_parts.append(f"---\n\n# {paper_title}\n")

        for pg in pages:
            header = f"## {Path(pg['source_relpath']).name} (`{pg['source_relpath']}`)"
            meta = (
                f"_Skew corrected: {pg['skew_deg']:+.2f}° | "
                f"Paddle lines: {pg['paddle_line_count']} | "
                f"Avg conf: {pg['avg_conf']:.2f} | "
                f"Flags: {len(pg['flagged'])}_"
            )
            block = f"{header}\n{meta}\n\n{pg['markdown'].strip()}\n"
            paper_md.append(block)
            master_parts.append(block)

        (by_paper_dir / f"{slug}.md").write_text("\n".join(paper_md), encoding="utf-8")

    (output_root / "ALL_PAPERS_OCR.md").write_text(
        "\n".join(master_parts), encoding="utf-8"
    )

    review_lines: List[str] = [
        "# REVIEW NEEDED",
        "",
        "Lines flagged due to low PaddleOCR confidence (< 0.75), `[UNCLEAR]` text,",
        "or disagreement between PaddleOCR and Tesseract on numbers / question labels / marks.",
        "",
        f"Total flagged items: **{len(all_flagged)}**",
        "",
    ]
    if not all_flagged:
        review_lines.append("No flagged items! Every processed page passed checks.")
    else:
        by_src: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for item in all_flagged:
            by_src[item["source"]].append(item)
        for src in sorted(by_src.keys()):
            review_lines.append(f"## `{src}`")
            for item in by_src[src]:
                review_lines.append(f"- **{item['reason']}**: {item['detail']}")
            review_lines.append("")

    (output_root / "REVIEW_NEEDED.md").write_text(
        "\n".join(review_lines), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Main staged runner
# ---------------------------------------------------------------------------

def run_staged(
    target_root: Path,
    images: List[Path],
    suppress_ink: bool,
    skip_pix2text: bool,
    resume: bool,
    clean_workers: int,
    tess_workers: int,
    paddle_workers: int,
    p2t_workers: int,
    progress_callback: Optional[Callable[[str, int, int, str], None]] = None,
) -> Dict:
    def _emit(phase: str, done: int, total_n: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(phase, done, total_n, msg)

    t_start = time.time()
    output_root = target_root / "OCR_Output"
    cpus = os.cpu_count() or 4
    items = [(img, _paths_for(target_root, img)) for img in images]
    total = len(items)

    # Phase A: Stage 1 Image Cleaning (all cores)
    clean_todo = [
        (str(img), str(p["color"]), str(p["gray"]), str(p["clean_meta"]), suppress_ink)
        for img, p in items
        if not (resume and p["clean_meta"].exists() and p["gray"].exists())
    ]
    if clean_todo:
        t0 = time.time()
        logger.info("Phase A [Clean]: %d/%d image(s) with %d workers", len(clean_todo), total, clean_workers)
        with ProcessPoolExecutor(max_workers=clean_workers) as ex:
            futs = [ex.submit(_worker_clean, job) for job in clean_todo]
            for done, fut in enumerate(as_completed(futs), 1):
                fut.result()
                _emit("Clean", done, len(clean_todo), f"Cleaned {done}/{len(clean_todo)}")
                if done % 10 == 0 or done == len(clean_todo):
                    logger.info("  [Clean] %d/%d (%.1fs)", done, len(clean_todo), time.time() - t0)
    else:
        logger.info("Phase A [Clean]: all %d cached", total)

    # Phase B: Tesseract 5.3.4 cross-check (all cores)
    tess_todo = [
        (p["rel"].as_posix(), str(p["gray"]), str(p["tess"]))
        for _, p in items
        if not (resume and p["tess"].exists())
    ]
    if tess_todo:
        t0 = time.time()
        logger.info("Phase B [Tesseract]: %d/%d image(s) with %d workers", len(tess_todo), total, tess_workers)
        with ProcessPoolExecutor(max_workers=tess_workers) as ex:
            futs = [ex.submit(_worker_tess, job) for job in tess_todo]
            for done, fut in enumerate(as_completed(futs), 1):
                fut.result()
                _emit("Tesseract", done, len(tess_todo), f"Tesseract {done}/{len(tess_todo)}")
                if done % 10 == 0 or done == len(tess_todo):
                    logger.info("  [Tesseract] %d/%d (%.1fs)", done, len(tess_todo), time.time() - t0)
    else:
        logger.info("Phase B [Tesseract]: all %d cached", total)

    # Phase C: PaddleOCR (CPU, parallel workers)
    paddle_todo = [
        (p["rel"].as_posix(), str(p["gray"]), str(p["paddle"]))
        for _, p in items
        if not (resume and p["paddle"].exists())
    ]
    if paddle_todo:
        t0 = time.time()
        nw = min(paddle_workers, len(paddle_todo))
        thr = max(1, cpus // nw)
        logger.info(
            "Phase C [PaddleOCR]: %d/%d image(s) with %d workers (%d threads each)",
            len(paddle_todo), total, nw, thr,
        )
        with ProcessPoolExecutor(
            max_workers=nw, initializer=_init_paddle_worker, initargs=(thr,)
        ) as ex:
            futs = [ex.submit(_worker_paddle, job) for job in paddle_todo]
            for done, fut in enumerate(as_completed(futs), 1):
                rel_s, nlines = fut.result()
                _emit("PaddleOCR", done, len(paddle_todo), f"PaddleOCR {done}/{len(paddle_todo)}: {rel_s}")
                if done % 5 == 0 or done == len(paddle_todo) or done == 1:
                    logger.info("  [PaddleOCR] %d/%d (%.1fs) last=%s (%d lines)", done, len(paddle_todo), time.time() - t0, rel_s, nlines)
    else:
        logger.info("Phase C [PaddleOCR]: all %d cached", total)

    # Phase D: Pix2Text (CPU, math -> LaTeX, memory-aware parallelism)
    if not skip_pix2text:
        p2t_todo = [
            (p["rel"].as_posix(), str(p["gray"]), str(p["p2t"]))
            for _, p in items
            if not (resume and p["p2t"].exists())
        ]
        if p2t_todo:
            t0 = time.time()
            nw = min(p2t_workers, len(p2t_todo))
            thr = max(1, cpus // nw)
            logger.info(
                "Phase D [Pix2Text]: %d/%d image(s) with %d workers (%d threads each)",
                len(p2t_todo), total, nw, thr,
            )
            with ProcessPoolExecutor(
                max_workers=nw, initializer=_init_p2t_worker, initargs=(thr,)
            ) as ex:
                futs = [ex.submit(_worker_p2t, job) for job in p2t_todo]
                for done, fut in enumerate(as_completed(futs), 1):
                    rel_s, nform = fut.result()
                    _emit("Pix2Text", done, len(p2t_todo), f"Pix2Text {done}/{len(p2t_todo)}: {rel_s}")
                    logger.info("  [Pix2Text] %d/%d (%.1fs) last=%s (%d formulas)", done, len(p2t_todo), time.time() - t0, rel_s, nform)
        else:
            logger.info("Phase D [Pix2Text]: all %d cached", total)
    else:
        logger.info("Phase D [Pix2Text]: skipped")

    # Phase E: Merge, verify, and write final JSON + Markdown outputs
    logger.info("Phase E [Verify & Write]: merging %d page(s)...", total)
    results: List[Dict] = []
    for _, p in items:
        rel = p["rel"]
        rel_str = rel.as_posix()
        clean_meta = json.loads(p["clean_meta"].read_text(encoding="utf-8"))
        tess = json.loads(p["tess"].read_text(encoding="utf-8"))
        paddle_raw = json.loads(p["paddle"].read_text(encoding="utf-8"))
        paddle_lines = [OcrLine(**d) for d in paddle_raw]

        if not skip_pix2text and p["p2t"].exists():
            p2t_res = json.loads(p["p2t"].read_text(encoding="utf-8"))
        else:
            p2t_res = {"ok": False, "text": "", "formulas": [], "error": "skipped"}

        avg_conf = (
            sum(ln.confidence for ln in paddle_lines) / len(paddle_lines)
            if paddle_lines
            else 0.0
        )

        md_body, flagged, mismatches = verify_and_format_page(
            paddle_lines=paddle_lines,
            tesseract_text=tess.get("text", ""),
            pix2text_formulas=p2t_res.get("formulas", []),
            source_relpath=rel_str,
        )

        summary = {
            "source_relpath": rel_str,
            "paper_folder": rel.parent.as_posix() or ".",
            "paper_slug": paper_slug_for(rel),
            "color_image": p["color"].relative_to(output_root).as_posix(),
            "gray_image": p["gray"].relative_to(output_root).as_posix(),
            "width": clean_meta["width"],
            "height": clean_meta["height"],
            "skew_deg": clean_meta["skew_deg"],
            "paddle_line_count": len(paddle_lines),
            "avg_conf": round(avg_conf, 4),
            "flagged": flagged,
            "mismatches": mismatches,
            "markdown": md_body,
        }

        payload = {
            "summary": summary,
            "paddle_lines": paddle_raw,
            "tesseract": tess,
            "pix2text": p2t_res,
        }
        p["final_json"].parent.mkdir(parents=True, exist_ok=True)
        p["final_json"].write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results.append(summary)

    write_outputs(output_root, results)
    elapsed = time.time() - t_start
    _emit("Done", total, total, f"Completed {total} page(s) in {elapsed:.1f}s")
    logger.info(
        "ALL DONE! Processed %d page(s) in %.1fs -> %s",
        total,
        elapsed,
        output_root,
    )
    return {
        "total_pages": total,
        "elapsed_sec": round(elapsed, 2),
        "output_root": str(output_root),
        "flagged_pages": [r["source_relpath"] for r in results if r["flagged"]],
    }


def main() -> None:
    cpus = os.cpu_count() or 4
    parser = argparse.ArgumentParser(description="High-throughput offline OCR pipeline")
    parser.add_argument("target_folder", type=Path, help="Folder containing past-paper images")
    parser.add_argument("--samples", nargs="+", default=None, help="Optional subset of relative image paths")
    parser.add_argument("--no-suppress-ink", action="store_true", help="Disable blue/red pen ink suppression")
    parser.add_argument("--skip-pix2text", action="store_true", help="Skip Pix2Text math extraction")
    parser.add_argument("--resume", action="store_true", help="Skip cached per-phase outputs")
    parser.add_argument("--clean-workers", type=int, default=cpus)
    parser.add_argument("--tess-workers", type=int, default=cpus)
    parser.add_argument("--paddle-workers", type=int, default=4)
    parser.add_argument("--p2t-workers", type=int, default=2)
    args = parser.parse_args()

    target_root = args.target_folder.resolve()
    images = discover_images(target_root, samples=args.samples)
    logger.info("Found %d image(s) to process in %s (CPUs=%d)", len(images), target_root, cpus)

    run_staged(
        target_root=target_root,
        images=images,
        suppress_ink=not args.no_suppress_ink,
        skip_pix2text=args.skip_pix2text,
        resume=args.resume,
        clean_workers=args.clean_workers,
        tess_workers=args.tess_workers,
        paddle_workers=args.paddle_workers,
        p2t_workers=args.p2t_workers,
    )


if __name__ == "__main__":
    main()
