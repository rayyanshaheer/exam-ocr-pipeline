"""Zero-input GitHub Auto-Queue Gradio web UI for `exam-ocr-pipeline`.

Strictly fetches pending papers directly from `fast-nuces-peshawar-past-papers-scans`
(no local file upload widgets or ./input folder mounts), skips papers already in
`data/catalog.json` or open PRs, runs OCR/VLM with CPU/RAM/GPU sliders, and opens
Pull Requests ONLY after processing finishes.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from .clean import clean_image
from .engines.ollama_vlm import check_ollama_health, default_ollama_host, run_vlm_batch
from .export_pdf import render_md_to_pdf
from .github_pr import (
    GitHubError,
    build_meta_yaml,
    build_pr_zip,
    commit_files_and_open_pr,
    get_authenticated_user,
    poll_device_token,
    queue_branch_name,
    start_device_flow,
)
from .hardware import detect_hardware, estimate_eta, plan_resources, preset_values
from .queue import QueueItem, actionable_items, compute_queue, download_paper_images, infer_metadata_from_slug
from .run_pipeline import run_staged

WORK_DIR = Path(os.environ.get("EXAM_OCR_WORK_DIR", "/app/output/workdir"))
AUTO_TARGET_LABEL = "Auto (next highest priority)"
DEFAULT_CLIENT_ID = os.environ.get("EXAM_OCR_GITHUB_CLIENT_ID", "Ov23liTGJi4eBwQ1cFJg")
DEFAULT_ARCHIVE_REPO = os.environ.get("EXAM_OCR_ARCHIVE_REPO", "rayyanshaheer/fast-nuces-peshawar-past-papers")
DEFAULT_SCANS_REPO = os.environ.get("EXAM_OCR_SCANS_REPO", "rayyanshaheer/fast-nuces-peshawar-past-papers-scans")


def _parse_repo(repo_str: str) -> Tuple[str, str]:
    s = repo_str.strip().strip("/")
    if "/" not in s:
        raise ValueError(f"Expected 'owner/repo' format, got: {repo_str}")
    owner, repo = s.split("/", 1)
    return owner.strip(), repo.strip()


def _plan_preview_text(cpu: int, ram: float, gpu: int, mode: str, page_count: int = 5) -> str:
    hw = detect_hardware()
    plan = plan_resources(hw, cpu_cores=cpu, ram_limit_gb=ram, gpu_percent=gpu)
    eta = estimate_eta(max(1, page_count), plan, mode)
    return (
        f"**Auto-selected plan** → "
        f"VLM: `{plan.vlm_model}` (`max_dim={plan.vlm_max_dim}`, GPU=`{'ON' if plan.use_gpu else 'CPU'}`) · "
        f"Clean/Tess: `{plan.clean_workers}` · Paddle: `{plan.paddle_workers}` · Pix2Text: `{plan.p2t_workers}` · "
        f"Est. time ({max(1, page_count)} pg): **{eta}**"
    )


def _queue_to_rows(items: List[QueueItem]) -> List[List]:
    prio_labels = {0: "Final", 1: "Sessional 1", 2: "Sessional 2", 3: "Quiz", 4: "Legacy"}
    return [
        [
            it.status,
            it.course_code,
            it.paper_slug,
            it.page_count,
            prio_labels.get(it.priority, "Other"),
            it.pr_url or "",
        ]
        for it in items
    ]


def _process_one_item(
    scans_repo: str,
    item: QueueItem,
    mode_val: str,
    plan,
    resume: bool,
    log_cb,
) -> Dict:
    meta_guess = infer_metadata_from_slug(item.course_slug, item.paper_slug)
    run_dir = WORK_DIR / item.course_slug / item.paper_slug
    raw_dir = run_dir / "raw"
    log_cb(f"Downloading {item.page_count} page(s) for {item.course_slug}/{item.paper_slug}...")
    local_imgs, hashes = download_paper_images(scans_repo, item, raw_dir)

    cleaned_dir = run_dir / "OCR_Output" / "cleaned_images"
    first_clean: Optional[Path] = None
    targets: List[Tuple[str, Path]] = []
    for p in sorted(local_imgs):
        c_out = cleaned_dir / f"{p.stem}_color.jpg"
        g_out = cleaned_dir / f"{p.stem}_gray.png"
        if not (resume and c_out.exists()):
            clean_image(p, c_out, g_out, suppress_ink=True)
        if first_clean is None:
            first_clean = c_out
        targets.append((p.name, c_out))
    log_cb(f"Cleaned {len(local_imgs)} page(s).")

    transcribed_by = plan.vlm_model
    if mode_val.startswith("Fast") or mode_val.startswith("Hybrid"):
        res = run_staged(
            target_root=raw_dir,
            images=local_imgs,
            suppress_ink=True,
            skip_pix2text=False,
            resume=resume,
            clean_workers=plan.clean_workers,
            tess_workers=plan.tess_workers,
            paddle_workers=plan.paddle_workers,
            p2t_workers=plan.p2t_workers,
        )
        transcribed_by = "paddleocr+pix2text"
        log_cb(f"OCR done in {res['elapsed_sec']}s (flagged: {len(res['flagged_pages'])}).")
        if mode_val.startswith("Hybrid"):
            flagged_stems = {Path(f).stem for f in res["flagged_pages"]}
            targets = [(rel, p) for rel, p in targets if Path(rel).stem in flagged_stems]
            transcribed_by = f"hybrid({plan.vlm_model})"
        else:
            targets = []

    if targets:
        log_cb(f"Running Ollama {plan.vlm_model} on {len(targets)} page(s)...")
        run_vlm_batch(
            target_root=run_dir,
            targets=targets,
            model=plan.vlm_model,
            max_dim=plan.vlm_max_dim,
            threads=plan.ollama_threads,
            num_gpu=plan.vlm_num_gpu,
            num_ctx=plan.vlm_num_ctx,
            resume=resume,
            auto_pull=True,
            progress_callback=lambda _d, _t, msg: log_cb(msg),
        )

    vlm_mds = sorted((run_dir / "OCR_Output" / "vlm" / "by_paper").glob("*.md")) if (run_dir / "OCR_Output" / "vlm" / "by_paper").exists() else []
    ocr_md = raw_dir / "OCR_Output" / "ALL_PAPERS_OCR.md"
    if vlm_mds:
        paper_md_text = "\n\n---\n\n".join(p.read_text(encoding="utf-8") for p in vlm_mds).strip() + "\n"
    elif ocr_md.exists():
        paper_md_text = ocr_md.read_text(encoding="utf-8")
    else:
        paper_md_text = f"# {item.course_code} — {item.paper_slug}\n\n[UNCLEAR]\n"

    from .engines.ollama_vlm import extract_header_metadata_from_md

    meta_refined = extract_header_metadata_from_md(paper_md_text, item.paper_slug, meta_guess)
    canon_slug = meta_refined["canonical_slug"]
    source_scan_slug = meta_refined.get("source_scan_slug")
    if source_scan_slug:
        log_cb(f"Header identified canonical slug: {source_scan_slug} -> {canon_slug}")

    pdf_path = run_dir / "paper.pdf"
    render_md_to_pdf(
        paper_md_text,
        pdf_path,
        title=f"{meta_refined['course_code']} — {canon_slug}",
        header_extra=", ".join(meta_refined["instructors"]),
    )
    raw_url = f"https://github.com/{scans_repo.strip()}/tree/main/courses/{item.course_slug}/{item.paper_slug}"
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
    if pdf_path.exists():
        archive_files[f"{base}/paper.pdf"] = pdf_path.read_bytes()
    assets_dir = run_dir / "assets"
    if assets_dir.exists():
        for asset in sorted(assets_dir.glob("*.png")):
            archive_files[f"{base}/assets/{asset.name}"] = asset.read_bytes()

    return {
        "item": item.to_dict(),
        "meta_guess": meta_guess,
        "run_dir": str(run_dir),
        "first_clean": str(first_clean) if first_clean else None,
        "paper_md": paper_md_text,
        "pdf_path": str(pdf_path) if pdf_path.exists() else None,
        "transcribed_by": transcribed_by,
        "archive_files": archive_files,
        "raw_url": raw_url,
    }


def build_app() -> gr.Blocks:
    hw = detect_hardware()
    bal_cpu, bal_ram, bal_gpu = preset_values(hw, "balanced")
    ollama_ok, ollama_models = check_ollama_health()
    ollama_status = (
        f"Ollama: Online ({default_ollama_host()}) · Cached: {', '.join(ollama_models) or 'none yet (auto-pulls on Run)'}"
        if ollama_ok
        else f"Ollama: Offline ({default_ollama_host()}) — Fast OCR mode still works"
    )

    with gr.Blocks(title="exam-ocr-pipeline (Auto-Queue Worker)") as demo:
        gr.Markdown(
            f"# exam-ocr-pipeline — Auto-Queue Worker\n"
            f"**Automatically fetches un-OCR'd papers from GitHub scans repo, runs locally, and opens a PR when finished.**\n\n"
            f"- {hw.summary_line()}\n- {ollama_status}"
        )

        queue_state = gr.State([])
        last_result_state = gr.State({})
        auth_state = gr.State({"token": None, "user": None, "device_code": None, "interval": 5})

        with gr.Tab("1. Auto-Queue Worker"):
            with gr.Row():
                scans_repo_in = gr.Textbox(label="Scans Repository (owner/repo)", value=DEFAULT_SCANS_REPO)
                archive_repo_in = gr.Textbox(label="Archive Repository (owner/repo)", value=DEFAULT_ARCHIVE_REPO)
            with gr.Row():
                include_legacy_chk = gr.Checkbox(label="Also include legacy OCR papers for VLM upgrade", value=False)
                resume_chk = gr.Checkbox(label="Resume from cached outputs", value=True)
                refresh_btn = gr.Button("Refresh Queue", variant="secondary")

            queue_summary = gr.Markdown("Click **Refresh Queue** to discover papers waiting for OCR.")
            queue_table = gr.Dataframe(
                headers=["Status", "Course", "Paper Slug", "Pages", "Priority", "Open PR"],
                datatype=["str", "str", "str", "number", "str", "str"],
                interactive=False,
                label="GitHub OCR Queue",
            )

            mode_radio = gr.Radio(
                choices=[
                    "Full VLM (Default — Auto qwen2.5vl)",
                    "Hybrid (OCR + VLM on flagged)",
                    "Fast (OCR only)",
                ],
                value="Full VLM (Default — Auto qwen2.5vl)",
                label="Processing Mode",
            )

            gr.Markdown("### Hardware Resource Controls")
            with gr.Row():
                eco_btn = gr.Button("Eco")
                bal_btn = gr.Button("Balanced (Default)")
                full_btn = gr.Button("Full Power")
            with gr.Row():
                cpu_sl = gr.Slider(1, hw.cpu_cores, value=bal_cpu, step=1, label="CPU Threads")
                ram_sl = gr.Slider(4, max(4, int(hw.total_ram_gb)), value=min(int(bal_ram), max(4, int(hw.total_ram_gb))), step=1, label="RAM Cap (GB)")
                gpu_sl = gr.Slider(0, 100, value=bal_gpu, step=10, label="GPU / VRAM Budget (%)")

            plan_md = gr.Markdown(_plan_preview_text(bal_cpu, bal_ram, bal_gpu, "Full VLM", 5))
            paper_select = gr.Dropdown(
                choices=[AUTO_TARGET_LABEL],
                value=AUTO_TARGET_LABEL,
                label="Target Paper (for Process Next Paper)",
                interactive=True,
            )
            with gr.Row():
                next_btn = gr.Button("Process Next Paper", variant="primary")
                all_btn = gr.Button("Process All Pending")
            status_box = gr.Textbox(label="Live Worker Log", lines=10, interactive=False)

        with gr.Tab("2. Review & Export"):
            verified_chk = gr.Checkbox(label="I visually verified the printed header (year, semester, instructor, marks)", value=False)
            with gr.Row():
                preview_img = gr.Image(label="Cleaned Scan Preview", interactive=False)
                preview_md = gr.Textbox(label="Transcribed Markdown + LaTeX", lines=20)
            zip_btn = gr.Button("Download PR-Ready ZIP", variant="secondary")
            zip_file = gr.File(label="PR-Ready ZIP")
            pdf_file = gr.File(label="Generated Typed PDF")
            export_msg = gr.Textbox(label="Export Status", interactive=False)

        with gr.Tab("3. Submit to GitHub (PR)"):
            gr.Markdown(
                "Uses **GitHub OAuth Device Flow** (works on Windows, macOS, Linux & Docker — **no `gh` CLI needed**).\n"
                "Opens a Pull Request on branch **`ocr/<course_slug>/<paper_slug>`** only **after** processing finishes."
            )
            client_id_in = gr.Textbox(label="GitHub OAuth App Client ID", value=DEFAULT_CLIENT_ID, placeholder="Set EXAM_OCR_GITHUB_CLIENT_ID or paste Client ID")
            pii_chk = gr.Checkbox(label="I checked this output contains no private grades/signatures", value=False)
            with gr.Row():
                connect_btn = gr.Button("1. Connect GitHub (Device Code)")
                finish_auth_btn = gr.Button("2. Complete Sign-In")
            auth_msg = gr.Markdown("Not connected.")
            pr_btn = gr.Button("Open Pull Request", variant="primary")
            pr_msg = gr.Textbox(label="PR Result", lines=4, interactive=False)

        # ---- Callbacks ----
        def _apply_preset(preset_name: str, mode_val: str):
            c, r, g = preset_values(hw, preset_name)
            return c, int(r), g, _plan_preview_text(c, r, g, mode_val, 5)

        eco_btn.click(lambda m: _apply_preset("eco", m), [mode_radio], [cpu_sl, ram_sl, gpu_sl, plan_md])
        bal_btn.click(lambda m: _apply_preset("balanced", m), [mode_radio], [cpu_sl, ram_sl, gpu_sl, plan_md])
        full_btn.click(lambda m: _apply_preset("full", m), [mode_radio], [cpu_sl, ram_sl, gpu_sl, plan_md])
        for ctrl in (cpu_sl, ram_sl, gpu_sl, mode_radio):
            ctrl.change(lambda c, r, g, m: _plan_preview_text(c, r, g, m, 5), [cpu_sl, ram_sl, gpu_sl, mode_radio], [plan_md])

        def _refresh_queue(srepo: str, arepo: str, inc_legacy: bool, ast: Dict):
            try:
                tok = (ast or {}).get("token") or os.environ.get("EXAM_OCR_GITHUB_TOKEN") or None
                items = compute_queue(srepo.strip(), arepo.strip(), include_legacy_upgrades=inc_legacy, token=tok)
                todo = actionable_items(items, include_legacy_upgrades=inc_legacy)
                in_pr = sum(1 for it in items if it.status == "in_pr")
                done = sum(1 for it in items if it.status == "done")
                summary = f"**Queue:** `{len(todo)}` pending · `{in_pr}` in PR · `{done}` done · `{len(items)}` total"
                choices = [AUTO_TARGET_LABEL] + [f"{it.course_slug}/{it.paper_slug}" for it in todo]
                return summary, _queue_to_rows(items), [it.to_dict() for it in items], gr.update(choices=choices, value=AUTO_TARGET_LABEL)
            except Exception as exc:
                return f"**Queue error:** {exc}", [], [], gr.update(choices=[AUTO_TARGET_LABEL], value=AUTO_TARGET_LABEL)

        refresh_btn.click(_refresh_queue, [scans_repo_in, archive_repo_in, include_legacy_chk, auth_state], [queue_summary, queue_table, queue_state, paper_select])

        def _run_queue(process_all: bool, srepo: str, arepo: str, inc_legacy: bool, resume: bool, mode_val: str, cpu: int, ram: float, gpu: int, selected_paper: str, ast: Dict):
            logs: List[str] = []

            def _log(msg: str) -> None:
                logs.append(msg)

            try:
                tok = (ast or {}).get("token") or os.environ.get("EXAM_OCR_GITHUB_TOKEN") or None
                items = compute_queue(srepo.strip(), arepo.strip(), include_legacy_upgrades=inc_legacy, token=tok)
                todo = actionable_items(items, include_legacy_upgrades=inc_legacy)
                if not todo:
                    yield "Queue is empty — no pending papers left!", None, "", {}, _queue_to_rows(items)
                    return

                if process_all:
                    batch = todo
                elif selected_paper and selected_paper != AUTO_TARGET_LABEL:
                    matched = [it for it in todo if f"{it.course_slug}/{it.paper_slug}" == selected_paper]
                    batch = matched[:1] if matched else [todo[0]]
                else:
                    batch = [todo[0]]
                plan = plan_resources(hw, cpu_cores=cpu, ram_limit_gb=ram, gpu_percent=gpu)
                _log(f"Picked {len(batch)} paper(s) | Model: {plan.vlm_model} (GPU={'ON' if plan.use_gpu else 'CPU'})")
                yield "\n".join(logs[-18:]), None, "", {}, _queue_to_rows(items)

                last_res: Dict = {}
                for idx, item in enumerate(batch, 1):
                    _log(f"--- [{idx}/{len(batch)}] {item.course_code} / {item.paper_slug} ---")
                    yield "\n".join(logs[-18:]), None, "", {}, _queue_to_rows(items)
                    res = _process_one_item(srepo.strip(), item, mode_val, plan, resume, _log)
                    last_res = res

                    # If user is authenticated, automatically open the PR after processing finishes.
                    if tok:
                        try:
                            a_owner, a_repo = _parse_repo(arepo)
                            branch = queue_branch_name(item.course_slug, item.paper_slug)
                            pr_url = commit_files_and_open_pr(
                                token=tok,
                                upstream_owner=a_owner,
                                upstream_repo=a_repo,
                                files=res["archive_files"],
                                branch_name=branch,
                                commit_message=f"OCR {item.course_code} {item.paper_slug}",
                                pr_title=f"OCR {item.course_code}: {item.paper_slug}",
                                pr_body=f"Auto-processed via `exam-ocr-pipeline` (`{res['transcribed_by']}`). Raw scans: {res['raw_url']}",
                            )
                            _log(f"Opened PR: {pr_url}")
                        except Exception as exc:
                            _log(f"PR skipped/failed (ZIP available in Tab 2): {exc}")
                    else:
                        _log("Not signed in to GitHub — open Tab 2 for ZIP or Tab 3 to connect GitHub & open PR.")

                    yield "\n".join(logs[-18:]), res.get("first_clean"), res.get("paper_md", ""), res, _queue_to_rows(items)

                # Refresh queue table at end so newly opened PRs show as `in_pr`.
                refreshed = compute_queue(srepo.strip(), arepo.strip(), include_legacy_upgrades=inc_legacy, token=tok)
                yield "\n".join(logs[-18:]), last_res.get("first_clean"), last_res.get("paper_md", ""), last_res, _queue_to_rows(refreshed)
            except Exception as exc:
                _log(f"ERROR: {exc}")
                yield "\n".join(logs[-18:]), None, "", {}, []

        next_btn.click(
            lambda *a: _run_queue(False, *a),
            [scans_repo_in, archive_repo_in, include_legacy_chk, resume_chk, mode_radio, cpu_sl, ram_sl, gpu_sl, paper_select, auth_state],
            [status_box, preview_img, preview_md, last_result_state, queue_table],
        )
        all_btn.click(
            lambda *a: _run_queue(True, *a),
            [scans_repo_in, archive_repo_in, include_legacy_chk, resume_chk, mode_radio, cpu_sl, ram_sl, gpu_sl, paper_select, auth_state],
            [status_box, preview_img, preview_md, last_result_state, queue_table],
        )

        def _export_zip(res: Dict, ver: bool):
            if not res or not res.get("archive_files"):
                return None, None, "Process a paper from the queue first."
            files = dict(res["archive_files"])
            for k in list(files.keys()):
                if k.endswith("/meta.yaml"):
                    txt = files[k].decode("utf-8").replace(
                        "printed_header_verified: false",
                        f"printed_header_verified: {'true' if ver else 'false'}",
                    )
                    files[k] = txt.encode("utf-8")
            run_dir = Path(res["run_dir"])
            slug = res["item"]["paper_slug"]
            zip_out = run_dir / f"PR_READY_{slug}.zip"
            build_pr_zip(files, {}, zip_out)
            return str(zip_out), res.get("pdf_path"), f"Saved {zip_out.name}."

        zip_btn.click(_export_zip, [last_result_state, verified_chk], [zip_file, pdf_file, export_msg])

        def _start_gh(cid: str, ast: Dict):
            try:
                data = start_device_flow(cid, scope="public_repo")
                ast = dict(ast or {})
                ast.update({"device_code": data["device_code"], "interval": data.get("interval", 5), "client_id": cid.strip()})
                msg = f"Open **{data['verification_uri']}** and enter code: **`{data['user_code']}`**\n\nThen click **2. Complete Sign-In**."
                return msg, ast
            except Exception as exc:
                return f"Error: {exc}", ast

        def _finish_gh(ast: Dict):
            try:
                if not ast or not ast.get("device_code"):
                    return "Click **1. Connect GitHub** first.", ast
                tok = poll_device_token(ast["client_id"], ast["device_code"], interval=ast.get("interval", 5), timeout_sec=180)
                user = get_authenticated_user(tok)
                ast = dict(ast)
                ast.update({"token": tok, "user": user, "device_code": None})
                return f"Connected as **`@{user}`** (token kept in session memory only).", ast
            except Exception as exc:
                return f"Sign-in failed: {exc}", ast

        connect_btn.click(_start_gh, [client_id_in, auth_state], [auth_msg, auth_state])
        finish_auth_btn.click(_finish_gh, [auth_state], [auth_msg, auth_state])

        def _open_pr(res: Dict, ast: Dict, arepo: str, pii_ok: bool, ver: bool):
            if not pii_ok:
                return "Please confirm the privacy check box first."
            if not res or not res.get("archive_files"):
                return "Process a paper from the queue first."
            if not ast or not ast.get("token"):
                return "Connect GitHub first (or use Download PR-Ready ZIP in Tab 2)."
            try:
                item = res["item"]
                files = dict(res["archive_files"])
                for k in list(files.keys()):
                    if k.endswith("/meta.yaml"):
                        txt = files[k].decode("utf-8").replace(
                            "printed_header_verified: false",
                            f"printed_header_verified: {'true' if ver else 'false'}",
                        )
                        files[k] = txt.encode("utf-8")
                a_owner, a_repo = _parse_repo(arepo)
                branch = queue_branch_name(item["course_slug"], item["paper_slug"])
                pr_url = commit_files_and_open_pr(
                    token=ast["token"],
                    upstream_owner=a_owner,
                    upstream_repo=a_repo,
                    files=files,
                    branch_name=branch,
                    commit_message=f"OCR {item['course_code']} {item['paper_slug']}",
                    pr_title=f"OCR {item['course_code']}: {item['paper_slug']}",
                    pr_body=f"Auto-processed via `exam-ocr-pipeline` (`{res['transcribed_by']}`). Raw scans: {res['raw_url']}",
                )
                return f"Opened PR: {pr_url}"
            except (GitHubError, ValueError) as exc:
                return f"PR submission failed: {exc}"

        pr_btn.click(_open_pr, [last_result_state, auth_state, archive_repo_in, pii_chk, verified_chk], [pr_msg])

    return demo


def launch_ui(server_name: str = "0.0.0.0", server_port: int = 7860) -> None:
    app = build_app()
    app.queue().launch(server_name=server_name, server_port=server_port, show_error=True)
