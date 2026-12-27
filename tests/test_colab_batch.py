"""Unit tests for backend-agnostic PII scrubbing, header slug extraction,
headless XeLaTeX export, course-batch PR upsert, and Option A scan syncing.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from exam_ocr.engines.ollama_vlm import (
    build_verify_prompt,
    call_ollama_vision,
    extract_header_metadata_from_md,
    materialize_figures,
    needs_verification_pass,
    run_vlm_batch,
    scrub_vlm_markdown,
)
from exam_ocr.export_pdf import (
    _pair_io_boxes_for_latex,
    clean_md_for_pandoc,
    normalize_latex_math,
    render_md_to_pdf,
    structure_exam_markdown,
)
from exam_ocr.github_pr import build_meta_yaml, course_batch_branch_name, upsert_course_batch_pr
from exam_ocr.queue import _match_open_pr, compute_queue
from exam_ocr.sync_scans import sync_published_scans


def test_scrub_vlm_markdown_strips_pii_and_solutions():
    raw = """# CS2009
## Student Name: Muhammad Aleem
## Roll No.: PB-6130
- **Section:** B
Roll 22P-1234 and B17-6142
### Q.1
State the Master Theorem. [5 marks]
**Solution:**
It has three cases.
More handwritten notes.
### Q.2
Explain Dijkstra's algorithm.
**Answer:** Greedy algorithm.
---
"""
    cleaned, count = scrub_vlm_markdown(raw)
    assert count >= 6
    assert "Muhammad Aleem" not in cleaned
    assert "PB-6130" not in cleaned
    assert "22P-1234" not in cleaned
    assert "B17-6142" not in cleaned
    assert "It has three cases." not in cleaned
    assert "Greedy algorithm." not in cleaned
    assert "State the Master Theorem." in cleaned
    assert "Explain Dijkstra's algorithm." in cleaned
    assert not cleaned.endswith("---")


def test_extract_header_metadata_upgrades_weak_slug():
    md = """## page_01.jpg (`page_01.jpg`)
# National University of Computer and Emerging Sciences Peshawar Campus
Course: Comp. Modeling and Simulation (CS4041)
Semester: Fall 2024
Examination: Sessional - I
Total Marks: 30
Course Instructor(s): Sara Rehmat
"""
    base = {
        "course_code": "CS4041",
        "course_title": "Computer Modeling And Simulation",
        "campus": "Peshawar",
        "year": 2024,
        "semester": "Fall",
        "exam": "Unknown",
        "instructors": ["Unknown"],
    }
    res = extract_header_metadata_from_md(md, "legacy-unsorted", base)
    assert res["is_mixed_bundle"] is False
    assert res["year"] == 2024
    assert res["semester"] == "Fall"
    assert res["exam"] == "Sessional_1"
    assert res["total_marks"] == 30
    assert res["canonical_slug"] == "2024-fall-sessional-1-sara-rehmat"
    assert res["source_scan_slug"] == "legacy-unsorted"


def test_extract_header_metadata_guards_mixed_bundle():
    md = """## page_01.jpg
Peshawar Campus
Semester: Spring 2019
Examination: Sessional - I
Instructor: Mr. Ali
## page_02.jpg
Peshawar Campus
Semester: Fall 2022
Examination: Final
Instructor: Mr. Bilal
"""
    base = {
        "course_code": "CS1002",
        "course_title": "Programming Fundamentals",
        "campus": "Peshawar",
        "year": None,
        "semester": "Unknown",
        "exam": "Unknown",
        "instructors": ["Unknown"],
    }
    res = extract_header_metadata_from_md(md, "legacy-unsorted", base)
    assert res["is_mixed_bundle"] is True
    assert res["canonical_slug"] == "legacy-unsorted"
    assert res["source_scan_slug"] is None


def test_normalize_latex_math_and_headless_fallback(tmp_path: Path):
    norm = normalize_latex_math(r"Inline \(a+b\) and block \[T(n) = T(n/2) + 1\]")
    assert "$a+b$" in norm
    assert "$$T(n) = T(n/2) + 1$$" in norm

    out_pdf = tmp_path / "paper.pdf"
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)

        class _Proc:
            returncode = 0 if "-tex_math_dollars" in " ".join(cmd) else 1
            stderr = "math error"
            stdout = ""

        if _Proc.returncode == 0:
            out_pdf.write_bytes(b"%PDF-1.4 " + b"0" * 1500)
        return _Proc()

    with patch("exam_ocr.export_pdf.subprocess.run", side_effect=fake_run):
        with patch("exam_ocr.export_pdf.shutil.which", return_value=None):
            assert render_md_to_pdf(r"\[bad \latex\]", out_pdf, "Test") is True
    assert len(calls) == 2  # Attempt 1 failed -> Attempt 2 safe XeLaTeX succeeded without Chrome


def test_queue_matches_batch_pr_and_source_scan_slug():
    prs = [{"head": {"ref": "ocr/CS1002-pf/batch"}, "title": "OCR CS1002: batch", "html_url": "https://github.com/o/r/pull/9"}]
    assert _match_open_pr(prs, "CS1002-pf", "2024-fall-final") == "https://github.com/o/r/pull/9"

    scans = {("CS4041-cms", "legacy-unsorted"): ["courses/CS4041-cms/legacy-unsorted/page_01.jpg"]}
    catalog = {
        ("CS4041-cms", "2024-fall-sessional-1-sara-rehmat"): {"pages": 1, "transcribed_by": "qwen2.5vl:7b"},
        ("CS4041-cms", "legacy-unsorted"): {"pages": 1, "transcribed_by": "qwen2.5vl:7b"},
    }
    with patch("exam_ocr.queue.fetch_scans_tree", return_value=scans):
        with patch("exam_ocr.queue.fetch_archive_catalog", return_value=catalog):
            with patch("exam_ocr.queue.fetch_open_prs", return_value=[]):
                items = compute_queue("o/scans", "o/archive")
    assert len(items) == 1
    assert items[0].status == "done"


def test_upsert_course_batch_pr_create_and_update():
    assert course_batch_branch_name("CS1002-pf") == "ocr/CS1002-pf/batch"
    meta = build_meta_yaml(
        course_code="CS4041",
        course_title="CMS",
        campus="Peshawar",
        paper_slug="2024-fall-sessional-1-sara-rehmat",
        year=2024,
        semester="Fall",
        exam="Sessional_1",
        instructors=["Sara Rehmat"],
        pages=2,
        transcribed_by="qwen2.5vl:7b",
        verified=False,
        raw_scans_url="https://github.com/o/scans/tree/main/courses/CS4041-cms/legacy-unsorted",
        hashes=["abc"],
        total_marks=30,
        source_scan_slug="legacy-unsorted",
    )
    assert "source_scan_slug: legacy-unsorted" in meta
    assert "total_marks: 30" in meta

    methods = []

    def fake_api(method, url, _tok, **_kw):
        methods.append((method, url))
        if method == "GET" and url.endswith("/git/ref/heads/ocr/CS1002-pf/batch"):
            return {"object": {"sha": "parent123"}}
        if method == "GET" and "/git/commits/" in url:
            return {"tree": {"sha": "tree123"}}
        if method == "POST" and url.endswith("/git/blobs"):
            return {"sha": "blob123"}
        if method == "POST" and url.endswith("/git/trees"):
            return {"sha": "newtree123"}
        if method == "POST" and url.endswith("/git/commits"):
            return {"sha": "newcommit123"}
        if method == "PATCH" and "/git/refs/heads/" in url:
            return {}
        if method == "GET" and "/pulls?state=open" in url:
            return [{"number": 42, "html_url": "https://github.com/o/r/pull/42"}]
        if method == "PATCH" and url.endswith("/pulls/42"):
            return {"html_url": "https://github.com/o/r/pull/42"}
        return {}

    with patch("exam_ocr.github_pr.ensure_fork", return_value=("me", "archive", "main")):
        with patch("exam_ocr.github_pr._api_request", side_effect=fake_api):
            url = upsert_course_batch_pr(
                token="tok",
                upstream_owner="o",
                upstream_repo="r",
                files={"courses/CS1002-pf/papers/p1/paper.md": b"# p1\n"},
                branch_name="ocr/CS1002-pf/batch",
                commit_message="msg",
                pr_title="title",
                pr_body="body",
            )
    assert url == "https://github.com/o/r/pull/42"
    assert any(m == "PATCH" and "/git/refs/heads/" in u for m, u in methods)
    assert any(m == "PATCH" and u.endswith("/pulls/42") for m, u in methods)


def test_sync_published_scans_option_a_and_idempotent(tmp_path: Path):
    archive = tmp_path / "archive"
    scans = tmp_path / "scans"

    pdir = archive / "courses" / "CS4041-cms" / "papers" / "2024-fall-sessional-1-sara-rehmat"
    pdir.mkdir(parents=True)
    meta_p = pdir / "meta.yaml"
    meta_p.write_text(
        'course: CS4041\nslug: 2024-fall-sessional-1-sara-rehmat\nsource_scan_slug: legacy-unsorted\n'
        'raw_scans_url: "https://github.com/u/scans/tree/main/courses/CS4041-cms/legacy-unsorted"\n',
        encoding="utf-8",
    )

    sdir = scans / "courses" / "CS4041-cms" / "legacy-unsorted"
    sdir.mkdir(parents=True)
    (sdir / "page_01.jpg").write_bytes(b"img1")
    (sdir / "page_02.jpg").write_bytes(b"img2")
    import hashlib
    h1 = hashlib.sha256(b"img1").hexdigest()
    h2 = hashlib.sha256(b"img2").hexdigest()
    (scans / "manifest.json").write_text(
        json.dumps({
            h1: "courses/CS4041-cms/legacy-unsorted/page_01.jpg",
            h2: "courses/CS4041-cms/legacy-unsorted/page_02.jpg",
        }),
        encoding="utf-8",
    )

    # Dry run does not mutate disk
    dry = sync_published_scans(archive, scans, dry_run=True)
    assert dry["folders_renamed"] == 1
    assert dry["files_renamed"] == 2
    assert (sdir / "page_01.jpg").exists()

    # Real run renames folder & files to Option A + updates manifest & meta
    real = sync_published_scans(archive, scans, dry_run=False)
    assert real["folders_renamed"] == 1
    assert real["files_renamed"] == 2
    assert real["meta_updated"] == 1
    assert not sdir.exists()
    target = scans / "courses" / "CS4041-cms" / "2024-fall-sessional-1-sara-rehmat"
    assert (target / "2024-fall-sessional-1-sara-rehmat_page_01.jpg").read_bytes() == b"img1"
    assert (target / "2024-fall-sessional-1-sara-rehmat_page_02.jpg").read_bytes() == b"img2"
    man = json.loads((scans / "manifest.json").read_text(encoding="utf-8"))
    assert man[h1] == "courses/CS4041-cms/2024-fall-sessional-1-sara-rehmat/2024-fall-sessional-1-sara-rehmat_page_01.jpg"
    meta_after = meta_p.read_text(encoding="utf-8")
    assert "source_scan_slug:" not in meta_after
    assert "courses/CS4041-cms/2024-fall-sessional-1-sara-rehmat" in meta_after

    # Second run is completely idempotent
    again = sync_published_scans(archive, scans, dry_run=True)
    assert again["folders_renamed"] == 0
    assert again["files_renamed"] == 0
    assert again["unchanged"] == 1


def test_extract_header_metadata_cl1004_newline_instructor():
    md = """## page_01.jpg (`page_01.jpg`)
National University of Computer and Emerging Sciences
Peshawar Campus

Object Oriented
Programming (CL1004)
Date: 12/05/2026
Course Instructor(s)
Mr. Zakia Bacha

Final Exam Spring-26
Total Time (Hrs): 3
Total Marks: 50
Total Questions: 5
"""
    base = {
        "course_code": "CL1004",
        "course_title": "Object Oriented Programming Lab",
        "campus": "Peshawar",
        "year": 2026,
        "semester": "Spring",
        "exam": "Final",
        "instructors": ["Unknown"],
    }
    res = extract_header_metadata_from_md(md, "2026-spring-final", base)
    assert res["instructors"] == ["Mr. Zakia Bacha"]
    assert res["total_marks"] == 50
    assert res["canonical_slug"] == "2026-spring-final-zakia-bacha"
    assert res["source_scan_slug"] == "2026-spring-final"


def test_structure_exam_markdown_and_pair_io_boxes():
    raw = """# 2026-spring-final

## page_01.jpg (`page_01.jpg`)
National University of Computer and Emerging Sciences
Peshawar Campus
Date: 12/05/2026

Q1: Write a C++ program.

Input:
Enter Admission ID: 101
Enter Patient Name: Ali Khan

Output:
Patient Records
Admission ID: 101
Patient Name: Ali Khan

Q2: Next question.
"""
    structured = structure_exam_markdown(raw)
    assert "National University of Computer and Emerging Sciences  " in structured
    assert "Peshawar Campus  " in structured
    assert "**Input:**\n\n```text\nEnter Admission ID: 101" in structured
    assert "**Output:**\n\n```text\nPatient Records" in structured

    paired = _pair_io_boxes_for_latex(structured)
    assert r"\begin{minipage}[t]{0.485\textwidth}" in paired
    assert r"title={Input}" in paired
    assert r"title={Output}" in paired
    assert "Enter Admission ID: 101" in paired
    assert "Patient Records" in paired

    # Wide block stays fenced instead of overflowing a half-width minipage
    wide = (
        "**Input:**\n\n```text\n"
        + "A" * 60
        + "\n```\n\n**Output:**\n\n```text\nShort output\n```"
    )
    assert _pair_io_boxes_for_latex(wide) == wide


def test_scrub_table_pii_and_fake_unclear_headers_and_footers():
    raw = """| Student Name: | **_________________________** |
| Roll No: | **120-613** |
| Program: | BS (CS-18) |
| Semester: | SPRING - 2021 |

**Date:** [UNCLEAR]
**Instructor(s):** [UNCLEAR]
**Time:** [UNCLEAR]
**Total Marks:** [UNCLEAR]
**Total Questions:** [UNCLEAR]
**CLO Headings:** [UNCLEAR]

**Question #05:**
Consider the data.
Page 3 of 3
"""
    cleaned, count = scrub_vlm_markdown(raw)
    assert count >= 8
    assert "Student Name" not in cleaned
    assert "120-613" not in cleaned
    assert "Date:" not in cleaned
    assert "CLO Headings" not in cleaned
    assert "Page 3 of 3" not in cleaned
    assert "BS (CS-18)" in cleaned
    assert "Question #05" in cleaned


def test_table_blank_lines_separator_repair_and_greek_math():
    raw = """Consider the following training data:
| Example | A1 | y (label) |
| X1 | 0 | 1 |
| X2 | 0 | 1 |
In the context of the above:
Assume learning rate η=0.1 and ΔW_i with σ(x) and $O(n)$."""
    structured = structure_exam_markdown(clean_md_for_pandoc(raw))
    assert "data:\n\n| Example | A1 | y (label) |\n| --- | --- | --- |\n| X1 | 0 | 1 |" in structured
    assert "| X2 | 0 | 1 |\n\nIn the context" in structured
    assert r"$\eta$=0.1" in structured
    assert r"$\Delta$W_i" in structured
    assert r"$\sigma$(x)" in structured
    assert "$O(n)$" in structured


def test_materialize_figures_crops_real_scan(tmp_path: Path):
    src = Path(
        "/home/rayyanshaheer/Desktop/hobby work/fast-nuces-peshawar-papers-workspace/"
        "fast-nuces-peshawar-past-papers-scans/courses/AI2002-artificial-intelligence/2021-final/page_03.jpg"
    )
    if not src.exists():
        return
    assets_dir = tmp_path / "assets"
    md = "Before\n[[FIGURE: 340,625,700,725 | Perceptron diagram]]\nAfter"
    out_md, created = materialize_figures(md, src, assets_dir, page_num=3, sent_size=(1536, 2048))
    assert len(created) == 1
    assert created[0].name == "fig_p03_01.png"
    assert created[0].exists() and created[0].stat().st_size > 1000
    assert "![Perceptron diagram](assets/fig_p03_01.png)" in out_md
    assert "[[FIGURE:" not in out_md
    from PIL import Image
    with Image.open(src) as orig_im, Image.open(created[0]) as crop_im:
        ow, oh = orig_im.size
        cw, ch = crop_im.size
    # Verify 0-1000 coords were NOT erroneously divided by sent_size=(1536, 2048)
    assert 0.30 <= cw / ow <= 0.42
    assert 0.08 <= ch / oh <= 0.15


def test_verify_pass_trigger_prompt_and_think_strip(tmp_path: Path):
    assert needs_verification_pass("Define polymorphism in OOP. Explain briefly.") is False
    assert needs_verification_pass("| A | B |\n| --- | --- |\n| 1 | 0 |") is True
    assert needs_verification_pass("Assume learning rate η = 0.1") is True
    assert needs_verification_pass("[[FIGURE: 10,20,300,400 | Graph]]") is True

    vp = build_verify_prompt("Draft table", 1536, 2048)
    assert "0 to 1000 normalized coordinates" in vp
    assert "Draft table" in vp
    assert "DELETE any false figure tag" in vp

    captured = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": "<think>checking cells</think>\n| A |\n| --- |\n| 1 |"}
            }).encode("utf-8")

    def _fake_urlopen(req, timeout=600):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    with patch("exam_ocr.engines.ollama_vlm.urllib.request.urlopen", side_effect=_fake_urlopen):
        out = call_ollama_vision("http://127.0.0.1:11434", "qwen3-vl:32b", "b64data", img_size=(1536, 2048))
    assert captured[0].get("think") is False
    assert "<think>" not in out["text"]
    assert out["text"] == "| A |\n| --- |\n| 1 |"

    from PIL import Image

    img_p = tmp_path / "page_01.jpg"
    Image.new("RGB", (100, 100), color="white").save(img_p)
    calls = []

    def _fake_call(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"ok": True, "text": "| X1 | 0 |", "elapsed_sec": 1.0, "model": "qwen3-vl:32b"}
        return {"ok": True, "text": "| X1 | 1 |", "elapsed_sec": 0.5, "model": "qwen3-vl:32b"}

    with patch("exam_ocr.engines.ollama_vlm.call_ollama_vision", side_effect=_fake_call):
        stats = run_vlm_batch(
            target_root=tmp_path,
            targets=[("page_01.jpg", img_p)],
            model="qwen3-vl:32b",
            max_dim=2048,
            auto_pull=False,
            verify_pass=True,
        )
    assert len(calls) == 2
    assert calls[0]["num_ctx"] == 8192
    assert calls[1]["prompt_override"] is not None
    assert stats["elapsed_sec"] == 1.5
    saved = json.loads((tmp_path / "OCR_Output" / "vlm" / "json" / "page_01.json").read_text(encoding="utf-8"))
    assert saved["text"] == "| X1 | 1 |"
    assert saved["verified_pass"] is True


def test_subpart_newlines_and_instruct_omits_think():
    raw = """# 2021-final

Question # 05:
[Marks: 5+5]
A. First subpart.
B. Second subpart.
Question # 06:
a. Derive formula.
b. Compute gradient."""
    structured = structure_exam_markdown(raw)
    assert "Question # 05:\n\n[Marks: 5+5]\n\nA. First subpart.\n\nB. Second subpart." in structured
    assert "B. Second subpart.\n\nQuestion # 06:\n\na. Derive formula.\n\nb. Compute gradient." in structured

    captured = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            return json.dumps({"message": {"content": "ok"}, "eval_count": 12}).encode("utf-8")

    def _fake_urlopen(req, timeout=600):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    with patch("exam_ocr.engines.ollama_vlm.urllib.request.urlopen", side_effect=_fake_urlopen):
        call_ollama_vision("http://127.0.0.1:11434", "qwen3-vl:32b-instruct", "b64", img_size=(1536, 2048))
        call_ollama_vision("http://127.0.0.1:11434", "qwen3-vl:32b", "b64", img_size=(1536, 2048))
    assert "think" not in captured[0]
    assert captured[1].get("think") is False


def test_pdf_maxwidth_header_subscripts_watermarks_and_lists(tmp_path: Path):
    from exam_ocr.export_pdf import _EXAM_LATEX_HEADER, render_md_to_pdf

    assert r"\def\maxwidth" in _EXAM_LATEX_HEADER
    assert r"\def\maxheight" in _EXAM_LATEX_HEADER
    assert "adjustbox" not in _EXAM_LATEX_HEADER

    # Attempt 2 safe_cmd must also pass -H so fallback XeLaTeX constrains images
    calls = []

    def _fake_run(cmd, **_kw):
        calls.append(cmd)
        class _P:
            returncode = 1 if len(calls) == 1 else 0
            stderr = "latex err"
            stdout = ""
        if len(calls) == 2:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"%PDF-1.4 " + b"0" * 1200)
        return _P()

    with patch("exam_ocr.export_pdf.subprocess.run", side_effect=_fake_run):
        ok = render_md_to_pdf("hello", tmp_path / "out.pdf", title="T", header_extra="H")
    assert ok is True
    assert "-H" in calls[1]

    # Subscripts / superscripts / <br> cleanup
    cleaned_md = clean_md_for_pandoc("Weights: w₃, w₄, w₅, w₆ and x⁹<br>next\n| A | B |\n| --- | --- |\n| p1<br>p2 | q |")
    assert r"w$_3$, w$_4$, w$_5$, w$_6$" in cleaned_md
    assert r"x$^9$" in cleaned_md
    assert "| p1 p2 | q |" in cleaned_md
    assert "<br>" not in cleaned_md

    # CamScanner + blank Roll No form line + "Do not write below this line"
    scrubbed, cnt = scrub_vlm_markdown(
        "CS Scanned with CamScanner\n"
        "Roll No ________ Section ________ Student Signature ________\n"
        "Do not write below this line\n"
        "Q1: Real question."
    )
    assert cnt == 3
    assert "CamScanner" not in scrubbed
    assert "Roll No" not in scrubbed
    assert "Do not write below" not in scrubbed
    assert "Q1: Real question." in scrubbed

    # List spacing after prose
    lst = structure_exam_markdown("Constraints:\n- First item\n- Second item")
    assert "Constraints:\n\n- First item\n- Second item" in lst


def test_option4_zoomed_crop_dual_mode_and_false_crop_gate(tmp_path: Path):
    from PIL import Image
    from exam_ocr.engines.ollama_vlm import build_figure_analysis_prompt

    img_p = tmp_path / "page_01.jpg"
    Image.new("RGB", (1000, 1000), color="white").save(img_p)
    assets_dir = tmp_path / "assets"

    # 1. False-crop gate deletes cropped PNG and strips placeholder
    md_in = "Before\n[[FIGURE: 100,100,600,400 | Prose paragraph]]\nAfter"
    out_drop, created_drop = materialize_figures(
        md_in, img_p, assets_dir, page_num=1, figure_specs={"fig_p01_01.png": "NOT_A_FIGURE"}
    )
    assert created_drop == []
    assert not (assets_dir / "fig_p01_01.png").exists()
    assert "[[FIGURE:" not in out_drop
    assert "![" not in out_drop

    # 2. Mermaid spec attaches collapsible <details> block; PDF export strips it
    mermaid = "```mermaid\ngraph TD\n  A -->|6| B\n```"
    out_ok, created_ok = materialize_figures(
        "Before\n[[FIGURE: 100,100,600,400 | Search tree]]\nAfter",
        img_p,
        assets_dir,
        page_num=1,
        figure_specs={"fig_p01_01.png": mermaid},
    )
    assert len(created_ok) == 1
    assert "![Search tree](assets/fig_p01_01.png)" in out_ok
    assert "<details>\n<summary>Diagram data (AI-readable)</summary>" in out_ok
    assert "graph TD" in out_ok

    pdf_md = clean_md_for_pandoc(out_ok)
    assert "![Search tree](assets/fig_p01_01.png)" in pdf_md
    assert "<details>" not in pdf_md
    assert "graph TD" not in pdf_md

    # 3. run_vlm_batch invokes zoomed-crop specialist call and persists figure_specs
    p_prompt = build_figure_analysis_prompt("Game tree")
    assert "NOT_A_FIGURE" in p_prompt
    assert "mermaid" in p_prompt

    calls = []

    def _fake_call(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {
                "ok": True,
                "text": "Q1: Solve.\n[[FIGURE: 100,100,600,400 | Game tree]]",
                "elapsed_sec": 1.0,
                "model": "qwen3-vl:32b-instruct",
            }
        return {
            "ok": True,
            "text": mermaid,
            "elapsed_sec": 0.4,
            "eval_count": 30,
            "model": "qwen3-vl:32b-instruct",
        }

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with patch("exam_ocr.engines.ollama_vlm.call_ollama_vision", side_effect=_fake_call):
        run_vlm_batch(
            target_root=run_dir,
            targets=[("page_01.jpg", img_p)],
            model="qwen3-vl:32b-instruct",
            max_dim=2048,
            auto_pull=False,
            verify_pass=False,
            analyze_figures=True,
        )
    assert len(calls) == 2
    assert calls[1]["num_ctx"] == calls[0]["num_ctx"]
    saved = json.loads((run_dir / "OCR_Output" / "vlm" / "json" / "page_01.json").read_text(encoding="utf-8"))
    assert saved["figure_specs"]["fig_p01_01.png"] == mermaid
    by_paper = list((run_dir / "OCR_Output" / "vlm" / "by_paper").glob("*.md"))
    assert len(by_paper) == 1
    assert "<summary>Diagram data (AI-readable)</summary>" in by_paper[0].read_text(encoding="utf-8")
