"""Unified CLI entrypoint: `exam-ocr doctor | queue | worker | run | vlm | ui`."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from .clean import clean_image
from .engines.ollama_vlm import (
    check_ollama_health,
    default_ollama_host,
    extract_header_metadata_from_md,
    list_targets,
    run_vlm_batch,
)
from .export_pdf import render_md_to_pdf
from .github_pr import (
    GitHubError,
    build_meta_yaml,
    build_pr_zip,
    commit_files_and_open_pr,
    course_batch_branch_name,
    ensure_fork,
    queue_branch_name,
    upsert_course_batch_pr,
)
from .hardware import detect_hardware, estimate_eta, plan_resources
from .queue import (
    actionable_items,
    compute_queue,
    download_paper_images,
    fetch_branch_paper_slugs,
    infer_metadata_from_slug,
)

DEFAULT_ARCHIVE_REPO = os.environ.get("EXAM_OCR_ARCHIVE_REPO", "rayyanshaheer/fast-nuces-peshawar-past-papers")
DEFAULT_SCANS_REPO = os.environ.get("EXAM_OCR_SCANS_REPO", "rayyanshaheer/fast-nuces-peshawar-past-papers-scans")
DEFAULT_WORK_DIR = Path(os.environ.get("EXAM_OCR_WORK_DIR", "/app/output/workdir"))


def _parse_repo(repo_str: str) -> tuple[str, str]:
    s = repo_str.strip().strip("/")
    if "/" not in s:
        raise ValueError(f"Expected 'owner/repo', got: {repo_str}")
    owner, repo = s.split("/", 1)
    return owner.strip(), repo.strip()


def cmd_doctor(_args: argparse.Namespace) -> int:
    hw = detect_hardware()
    plan = plan_resources(hw, preset="balanced")
    print("=== Hardware Detected ===")
    print(f"  {hw.summary_line()}")
    print("=== Balanced Plan ===")
    print(f"  clean_workers={plan.clean_workers}, tess_workers={plan.tess_workers}")
    print(f"  paddle_workers={plan.paddle_workers}, p2t_workers={plan.p2t_workers}")
    print(f"  vlm_model={plan.vlm_model} (max_dim={plan.vlm_max_dim}, use_gpu={plan.use_gpu})")
    print("=== Tools ===")
    for tool in ("tesseract", "pandoc", "xelatex", "pdftoppm", "google-chrome", "nvidia-smi"):
        found = shutil.which(tool)
        print(f"  {'OK' if found else 'MISSING':7s} {tool}" + (f" -> {found}" if found else ""))
    ok, models = check_ollama_health()
    host = default_ollama_host()
    print(f"  {'OK' if ok else 'OFFLINE':7s} ollama -> {host}" + (f" (models: {models})" if models else ""))
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    token = os.environ.get("EXAM_OCR_GITHUB_TOKEN") or None
    try:
        items = compute_queue(
            scans_repo=args.scans_repo,
            archive_repo=args.archive_repo,
            include_legacy_upgrades=args.include_legacy,
            token=token,
        )
    except Exception as exc:
        print(f"Could not fetch queue ({args.scans_repo} vs {args.archive_repo}): {exc}")
        return 1

    print(f"{'STATUS':11s} {'COURSE':10s} {'PAGES':>5s}  {'PAPER SLUG'}")
    print("-" * 72)
    for it in items:
        print(f"{it.status:11s} {it.course_code:10s} {it.page_count:5d}  {it.paper_slug}")
    todo = actionable_items(items, include_legacy_upgrades=args.include_legacy)
    print(f"\nTotal: {len(items)} paper(s) | Actionable: {len(todo)}")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    plan = plan_resources(hw, preset=args.preset)
    token = os.environ.get("EXAM_OCR_GITHUB_TOKEN") or None
    vlm_model = args.model or plan.vlm_model
    vlm_max_dim = args.max_dim or plan.vlm_max_dim

    print(f"Hardware: {hw.summary_line()}")
    print(f"Worker Plan ({args.preset}): model={vlm_model}, max_dim={vlm_max_dim}, verify={args.verify}, GPU={'ON' if plan.use_gpu else 'CPU'}")

    try:
        items = compute_queue(
            scans_repo=args.scans_repo,
            archive_repo=args.archive_repo,
            include_legacy_upgrades=args.include_legacy,
            token=token,
        )
    except Exception as exc:
        print(f"Queue fetch failed: {exc}")
        return 1

    todo = actionable_items(items, include_legacy_upgrades=args.include_legacy)
    if args.course and args.course.strip().lower() != "all":
        wants = [c.strip().lower() for c in args.course.split(",") if c.strip()]
        todo = [
            it for it in todo
            if any(
                it.course_code.lower() == w
                or it.course_slug.lower() == w
                or it.course_slug.lower().startswith(w)
                for w in wants
            )
        ]
    if args.paper:
        want = args.paper.strip().lower()
        todo = [
            it for it in todo
            if it.paper_slug.lower() == want or f"{it.course_slug}/{it.paper_slug}".lower() == want
        ]
    if args.order == "desc":
        todo.reverse()
    if args.max_papers and args.max_papers > 0:
        todo = todo[: args.max_papers]

    if not todo:
        print("Queue is empty — every matching paper in scans repo is already OCR'd or in an open PR!")
        return 0

    print(f"Found {len(todo)} pending paper(s) to process (batch_pr={args.batch_pr}, order={args.order}).")
    if args.dry_run:
        for it in todo:
            print(f"  [DRY-RUN] {it.status} | {it.course_slug}/{it.paper_slug} ({it.page_count} pg) ETA={estimate_eta(it.page_count, plan, args.mode)}")
        return 0

    a_owner, a_repo = _parse_repo(args.archive_repo)
    fork_repo_full: str | None = None
    if args.batch_pr and args.auto_pr and token:
        try:
            fo, fr, _ = ensure_fork(token, a_owner, a_repo)
            fork_repo_full = f"{fo}/{fr}"
        except GitHubError as exc:
            print(f"Warning: could not pre-check fork for resume: {exc}")

    def _process_one(item, idx: int, total: int) -> tuple[str, str, Dict[str, bytes], Path, str]:
        meta_guess = infer_metadata_from_slug(item.course_slug, item.paper_slug)
        run_dir = args.work_dir / item.course_slug / item.paper_slug
        raw_dir = run_dir / "raw"
        print(f"\n=== [{idx}/{total}] Downloading {item.course_slug}/{item.paper_slug} ({item.page_count} pg) ===", flush=True)
        local_imgs, hashes = download_paper_images(args.scans_repo, item, raw_dir)

        cleaned_dir = run_dir / "OCR_Output" / "cleaned_images"
        targets = []
        for p in sorted(local_imgs):
            c_out = cleaned_dir / f"{p.stem}_color.jpg"
            g_out = cleaned_dir / f"{p.stem}_gray.png"
            clean_image(p, c_out, g_out, suppress_ink=True)
            targets.append((p.name, c_out))

        transcribed_by = vlm_model
        if args.mode in ("fast", "hybrid"):
            from .run_pipeline import run_staged

            res = run_staged(
                target_root=raw_dir,
                images=local_imgs,
                suppress_ink=True,
                skip_pix2text=False,
                resume=True,
                clean_workers=plan.clean_workers,
                tess_workers=plan.tess_workers,
                paddle_workers=plan.paddle_workers,
                p2t_workers=plan.p2t_workers,
            )
            transcribed_by = "paddleocr+pix2text"
            if args.mode == "hybrid":
                flagged_stems = {Path(f).stem for f in res["flagged_pages"]}
                targets = [(rel, p) for rel, p in targets if Path(rel).stem in flagged_stems]
                transcribed_by = f"hybrid({vlm_model})"
            else:
                targets = []

        if targets:
            run_vlm_batch(
                target_root=run_dir,
                targets=targets,
                model=vlm_model,
                max_dim=vlm_max_dim,
                threads=plan.ollama_threads,
                num_gpu=plan.vlm_num_gpu,
                num_ctx=plan.vlm_num_ctx,
                resume=True,
                auto_pull=True,
                verify_pass=bool(args.verify),
            )

        vlm_mds = sorted((run_dir / "OCR_Output" / "vlm" / "by_paper").glob("*.md")) if (run_dir / "OCR_Output" / "vlm" / "by_paper").exists() else []
        ocr_md = raw_dir / "OCR_Output" / "ALL_PAPERS_OCR.md"
        if vlm_mds:
            paper_md_text = "\n\n---\n\n".join(p.read_text(encoding="utf-8") for p in vlm_mds).strip() + "\n"
        elif ocr_md.exists():
            paper_md_text = ocr_md.read_text(encoding="utf-8")
        else:
            paper_md_text = f"# {item.course_code} — {item.paper_slug}\n\n[UNCLEAR]\n"

        meta_refined = extract_header_metadata_from_md(paper_md_text, item.paper_slug, meta_guess)
        canon_slug = meta_refined["canonical_slug"]
        source_scan_slug = meta_refined.get("source_scan_slug")
        if source_scan_slug:
            print(f"  Header identified canonical slug: {source_scan_slug} -> {canon_slug}", flush=True)

        pdf_path = run_dir / "paper.pdf"
        if not args.skip_pdf:
            render_md_to_pdf(
                paper_md_text,
                pdf_path,
                title=f"{meta_refined['course_code']} — {canon_slug}",
                header_extra=", ".join(meta_refined["instructors"]),
            )
        raw_url = f"https://github.com/{args.scans_repo}/tree/main/courses/{item.course_slug}/{item.paper_slug}"
        meta_yaml = build_meta_yaml(
            course_code=meta_refined["course_code"],
            course_title=meta_refined["course_title"],
            campus=meta_refined["campus"],
            paper_slug=canon_slug,
            year=meta_refined["year"],
            semester=meta_refined["semester"],
            exam=meta_refined["exam"],
            instructors=meta_refined["instructors"],
            pages=len(local_imgs),
            transcribed_by=transcribed_by,
            verified=False,
            raw_scans_url=raw_url,
            hashes=hashes,
            notes=meta_refined.get("notes", ""),
            total_marks=meta_refined.get("total_marks"),
            source_scan_slug=source_scan_slug,
        )

        base = f"courses/{item.course_slug}/papers/{canon_slug}"
        archive_files: Dict[str, bytes] = {
            f"{base}/meta.yaml": meta_yaml.encode("utf-8"),
            f"{base}/paper.md": paper_md_text.encode("utf-8"),
        }
        if not args.skip_pdf and pdf_path.exists():
            archive_files[f"{base}/paper.pdf"] = pdf_path.read_bytes()
        assets_dir = run_dir / "assets"
        if assets_dir.exists():
            for asset in sorted(assets_dir.glob("*.png")):
                archive_files[f"{base}/assets/{asset.name}"] = asset.read_bytes()
        return canon_slug, transcribed_by, archive_files, run_dir, raw_url

    if args.batch_pr:
        by_course: Dict[str, List] = defaultdict(list)
        for it in todo:
            by_course[it.course_slug].append(it)
        course_order = list(by_course.keys())
        total_done = 0
        commit_every = max(1, int(args.commit_every))

        for c_idx, course_slug in enumerate(course_order, 1):
            c_items = by_course[course_slug]
            branch = course_batch_branch_name(course_slug)
            already_on_branch = (
                fetch_branch_paper_slugs(fork_repo_full, branch, course_slug, token=token)
                if fork_repo_full
                else set()
            )
            pending_files: Dict[str, bytes] = {}
            pushed_slugs: List[str] = list(sorted(already_on_branch))
            used_slugs: set[str] = set(pushed_slugs)
            print(f"\n### Course [{c_idx}/{len(course_order)}] {course_slug}: {len(c_items)} paper(s) (branch: {branch})", flush=True)

            def _flush_batch() -> None:
                nonlocal pending_files
                if not pending_files:
                    return
                if args.auto_pr and token:
                    code = c_items[0].course_code
                    try:
                        pr_url = upsert_course_batch_pr(
                            token=token,
                            upstream_owner=a_owner,
                            upstream_repo=a_repo,
                            files=pending_files,
                            branch_name=branch,
                            commit_message=f"OCR {code} batch ({len(pushed_slugs)} paper(s))",
                            pr_title=f"OCR {code}: batch ({len(pushed_slugs)} paper(s))",
                            pr_body=(
                                f"Auto-processed via `exam-ocr worker --batch-pr` (`{vlm_model}`).\n\n"
                                f"Papers included ({len(pushed_slugs)}):\n"
                                + "\n".join(f"- `{s}`" for s in pushed_slugs)
                                + "\n\nAfter merging, run `exam-ocr sync-scans` to rename vault scans to canonical Option A filenames."
                            ),
                        )
                        print(f"  Batch PR updated: {pr_url} ({len(pushed_slugs)} paper(s))", flush=True)
                    except GitHubError as exc:
                        print(f"  Batch PR failed (saving ZIP instead): {exc}", flush=True)
                        build_pr_zip(pending_files, {}, args.work_dir / f"PR_BATCH_{course_slug}.zip")
                else:
                    zip_out = args.work_dir / f"PR_BATCH_{course_slug}.zip"
                    build_pr_zip(pending_files, {}, zip_out)
                    print(f"  Saved batch ZIP: {zip_out}", flush=True)
                pending_files = {}

            for p_idx, item in enumerate(c_items, 1):
                if item.paper_slug in already_on_branch:
                    print(f"  [Skip already on batch branch] {item.paper_slug}", flush=True)
                    continue
                total_done += 1
                try:
                    canon_slug, _tx, archive_files, _run_dir, _raw_url = _process_one(item, total_done, len(todo))
                except Exception as exc:
                    print(f"  [ERROR] {item.course_slug}/{item.paper_slug}: {exc}", flush=True)
                    continue

                unique_slug = canon_slug
                if unique_slug in used_slugs:
                    if item.paper_slug not in used_slugs:
                        unique_slug = item.paper_slug
                    else:
                        n = 2
                        while f"{canon_slug}-{n}" in used_slugs:
                            n += 1
                        unique_slug = f"{canon_slug}-{n}"
                    old_prefix = f"courses/{course_slug}/papers/{canon_slug}/"
                    new_prefix = f"courses/{course_slug}/papers/{unique_slug}/"
                    rewritten: Dict[str, bytes] = {}
                    for k, v in archive_files.items():
                        nk = new_prefix + k[len(old_prefix):] if k.startswith(old_prefix) else k
                        if nk.endswith("/meta.yaml"):
                            txt = v.decode("utf-8").replace(f"slug: {canon_slug}", f"slug: {unique_slug}", 1)
                            v = txt.encode("utf-8")
                        rewritten[nk] = v
                    archive_files = rewritten
                    print(f"  Slug collision avoided: {canon_slug} -> {unique_slug}", flush=True)

                pending_files.update(archive_files)
                used_slugs.add(unique_slug)
                if unique_slug not in pushed_slugs:
                    pushed_slugs.append(unique_slug)
                gc.collect()
                if p_idx % commit_every == 0:
                    _flush_batch()

            _flush_batch()
        return 0

    for idx, item in enumerate(todo, 1):
        canon_slug, transcribed_by, archive_files, run_dir, raw_url = _process_one(item, idx, len(todo))
        if args.auto_pr and token:
            branch = queue_branch_name(item.course_slug, canon_slug)
            try:
                pr_url = commit_files_and_open_pr(
                    token=token,
                    upstream_owner=a_owner,
                    upstream_repo=a_repo,
                    files=archive_files,
                    branch_name=branch,
                    commit_message=f"OCR {item.course_code} {canon_slug}",
                    pr_title=f"OCR {item.course_code}: {canon_slug}",
                    pr_body=f"Auto-processed via `exam-ocr worker` (`{transcribed_by}`). Raw scans: {raw_url}",
                )
                print(f"Opened PR: {pr_url}", flush=True)
            except GitHubError as exc:
                print(f"PR failed (saving ZIP instead): {exc}", flush=True)
                build_pr_zip(archive_files, {}, run_dir / f"PR_READY_{canon_slug}.zip")
        else:
            zip_out = build_pr_zip(archive_files, {}, run_dir / f"PR_READY_{canon_slug}.zip")
            print(f"Saved PR-ready bundle: {zip_out}", flush=True)
        gc.collect()
    return 0


def cmd_sync_scans(args: argparse.Namespace) -> int:
    from .sync_scans import sync_published_scans

    report = sync_published_scans(
        archive_dir=args.archive_dir,
        scans_dir=args.scans_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}, indent=2))
    if report["changes"]:
        print(f"\nChanges ({len(report['changes'])}):")
        for ch in report["changes"][:40]:
            print(f"  {ch['from']} -> {ch['to']} ({ch['files']} file(s))")
        if len(report["changes"]) > 40:
            print(f"  ... and {len(report['changes']) - 40} more")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .run_pipeline import discover_images, run_staged

    hw = detect_hardware()
    plan = plan_resources(hw, cpu_cores=args.cpu, ram_limit_gb=args.ram_gb, gpu_percent=args.gpu, preset=args.preset)
    target_root = args.target_folder.resolve()
    images = discover_images(target_root, samples=args.samples)
    print(f"Hardware: {hw.summary_line()}")
    print(f"Plan ({args.preset}): paddle={plan.paddle_workers}, p2t={plan.p2t_workers}, clean/tess={plan.clean_workers}, ETA={estimate_eta(len(images), plan, 'fast')}")
    run_staged(
        target_root=target_root,
        images=images,
        suppress_ink=not args.no_suppress_ink,
        skip_pix2text=args.skip_pix2text,
        resume=args.resume,
        clean_workers=plan.clean_workers,
        tess_workers=plan.tess_workers,
        paddle_workers=plan.paddle_workers,
        p2t_workers=plan.p2t_workers,
    )
    return 0


def cmd_vlm(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    plan = plan_resources(hw, preset=args.preset)
    target_root = args.target_folder.resolve()
    targets = list_targets(target_root, args.mode, args.samples)
    model = args.model or plan.vlm_model
    print(f"Hardware: {hw.summary_line()}")
    print(f"VLM: model={model}, max_dim={plan.vlm_max_dim}, pages={len(targets)}, ETA={estimate_eta(len(targets), plan, 'vlm')}")
    run_vlm_batch(
        target_root=target_root,
        targets=targets,
        host=args.host or default_ollama_host(),
        model=model,
        max_dim=plan.vlm_max_dim,
        threads=plan.ollama_threads,
        num_gpu=plan.vlm_num_gpu,
        resume=args.resume,
        auto_pull=not args.no_pull,
    )
    return 0


def cmd_reconstruct(args: argparse.Namespace) -> int:
    import json

    from .reconstruct.extract import extract_exam_document
    from .reconstruct.render import compile_exam_pdf
    from .reconstruct.schema import ExamDocument

    paper_dir = args.paper_dir.resolve()
    out_dir = (args.out_dir or (paper_dir / "reconstructed")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scan_pages: List[Path] = []
    if args.scans_dir and args.scans_dir.exists():
        scan_pages = sorted(
            p for p in args.scans_dir.resolve().iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )

    if args.from_json:
        doc = ExamDocument.from_dict(json.loads(args.from_json.read_text(encoding="utf-8")))
        if args.preset != "auto":
            doc.layout.preset = args.preset
    else:
        md_path = paper_dir / "paper.md"
        paper_md = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        meta: Dict = {}
        meta_p = paper_dir / "meta.yaml"
        if meta_p.exists():
            for ln in meta_p.read_text(encoding="utf-8").splitlines():
                if ":" in ln and not ln.startswith((" ", "#")):
                    k, v = ln.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"')
        doc = extract_exam_document(
            paper_md=paper_md,
            meta=meta,
            scan_pages=scan_pages,
            preset=args.preset,
            use_vlm=args.vlm,
            model=args.model,
        )

    layout_path = out_dir / "layout.json"
    layout_path.write_text(json.dumps(doc.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    res = compile_exam_pdf(doc, out_dir, source_pages=scan_pages or None, logo_dir=args.logo_dir)
    if res.ok:
        print(
            f"RECONSTRUCTED OK: {res.pdf_path} ({res.page_count} page(s), "
            f"overfull={len(res.overfull_warnings)}, fallback={res.used_fallback})"
        )
        return 0
    print(f"RECONSTRUCT FAILED (tex written to {res.tex_path}):\n{res.error_tail}")
    return 1


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui import launch_ui

    launch_ui(server_name=args.host, server_port=args.port)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="exam-ocr", description="100% offline exam OCR & GitHub auto-queue CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect CPU/RAM/GPU, external tools, and Ollama status")
    p_doc.set_defaults(func=cmd_doctor)

    p_q = sub.add_parser("queue", help="Show pending / in-PR / legacy / done papers from GitHub")
    p_q.add_argument("--scans-repo", default=DEFAULT_SCANS_REPO)
    p_q.add_argument("--archive-repo", default=DEFAULT_ARCHIVE_REPO)
    p_q.add_argument("--include-legacy", action="store_true")
    p_q.set_defaults(func=cmd_queue)

    p_w = sub.add_parser("worker", help="Auto-fetch pending papers from scans repo and process them")
    p_w.add_argument("--scans-repo", default=DEFAULT_SCANS_REPO)
    p_w.add_argument("--archive-repo", default=DEFAULT_ARCHIVE_REPO)
    p_w.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_w.add_argument("--preset", choices=["eco", "balanced", "full"], default="balanced")
    p_w.add_argument("--mode", choices=["vlm", "hybrid", "fast"], default="vlm")
    p_w.add_argument("--max-papers", type=int, default=0, help="0 = process all pending papers")
    p_w.add_argument("--course", default="all", help="Comma-separated course code/slug filters, or 'all'")
    p_w.add_argument("--paper", default=None, help="Process only this paper slug or course_slug/paper_slug")
    p_w.add_argument("--batch-pr", action="store_true", help="Open 1 PR per course (ocr/<course_slug>/batch)")
    p_w.add_argument("--commit-every", type=int, default=5, help="Push incremental batch commits every N papers")
    p_w.add_argument("--order", choices=["asc", "desc"], default="asc", help="Process queue forward or reverse")
    p_w.add_argument("--model", default=None, help="Override auto-selected Ollama VLM model")
    p_w.add_argument("--max-dim", type=int, default=None, help="Override auto-selected image longest edge")
    p_w.add_argument("--verify", action="store_true", help="Run Pass-2 VLM self-verification on table/math/diagram pages")
    p_w.add_argument("--skip-pdf", action="store_true", help="Skip XeLaTeX PDF generation")
    p_w.add_argument("--include-legacy", action="store_true")
    p_w.add_argument("--auto-pr", action="store_true", help="Open PRs automatically using EXAM_OCR_GITHUB_TOKEN")
    p_w.add_argument("--dry-run", action="store_true")
    p_w.set_defaults(func=cmd_worker)

    p_sync = sub.add_parser("sync-scans", help="Rename published scan folders & images to Option A <slug>_page_XX.jpg")
    p_sync.add_argument("--archive-dir", type=Path, required=True)
    p_sync.add_argument("--scans-dir", type=Path, required=True)
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.set_defaults(func=cmd_sync_scans)

    p_run = sub.add_parser("run", help="Run local staged Clean + Tesseract + PaddleOCR + Pix2Text pipeline")
    p_run.add_argument("target_folder", type=Path)
    p_run.add_argument("--preset", choices=["eco", "balanced", "full"], default="balanced")
    p_run.add_argument("--cpu", type=int, default=None)
    p_run.add_argument("--ram-gb", type=float, default=None)
    p_run.add_argument("--gpu", type=int, default=None)
    p_run.add_argument("--samples", nargs="+", default=None)
    p_run.add_argument("--no-suppress-ink", action="store_true")
    p_run.add_argument("--skip-pix2text", action="store_true")
    p_run.add_argument("--resume", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_vlm = sub.add_parser("vlm", help="Run local Ollama VLM transcription (auto-selects qwen2.5vl 3b/7b; override with --model qwen3-vl:...)")
    p_vlm.add_argument("target_folder", type=Path)
    p_vlm.add_argument("--preset", choices=["eco", "balanced", "full"], default="balanced")
    p_vlm.add_argument("--mode", choices=["priority", "all"], default="all")
    p_vlm.add_argument("--model", default=None)
    p_vlm.add_argument("--host", default=None)
    p_vlm.add_argument("--samples", nargs="+", default=None)
    p_vlm.add_argument("--no-pull", action="store_true")
    p_vlm.add_argument("--resume", action="store_true")
    p_vlm.set_defaults(func=cmd_vlm)

    p_rec = sub.add_parser("reconstruct", help="Build layout-adaptive print-ready XeLaTeX PDF")
    p_rec.add_argument("paper_dir", type=Path)
    p_rec.add_argument(
        "--preset",
        choices=["auto", "fast_modern_two_col", "fast_classic_letterhead", "fast_compact_quiz", "generic_clean_exam"],
        default="auto",
    )
    p_rec.add_argument("--scans-dir", type=Path, default=None)
    p_rec.add_argument("--from-json", type=Path, default=None)
    p_rec.add_argument("--out-dir", type=Path, default=None)
    p_rec.add_argument("--logo-dir", type=Path, default=None)
    p_rec.add_argument("--vlm", action="store_true")
    p_rec.add_argument("--model", default="qwen2.5vl:3b")
    p_rec.set_defaults(func=cmd_reconstruct)

    p_ui = sub.add_parser("ui", help="Launch local GitHub Auto-Queue Gradio web UI")
    p_ui.add_argument("--host", default="0.0.0.0")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
