"""Unit tests for the zero-server GitHub Auto-Queue engine."""

from unittest.mock import MagicMock, patch

from exam_ocr.queue import (
    QueueItem,
    actionable_items,
    compute_queue,
    download_paper_images,
    infer_metadata_from_slug,
)


def _mock_resp(status: int, payload=None, content: bytes = b"") -> MagicMock:
    m = MagicMock()
    m.status_code = status
    m.text = "ok"
    m.content = content
    m.json.return_value = payload if payload is not None else {}
    return m


def test_infer_metadata_from_slug():
    m1 = infer_metadata_from_slug(
        "CS2009-design-and-analysis-of-algorithms",
        "2026-spring-final-qasim-jan",
    )
    assert m1["course_code"] == "CS2009"
    assert m1["year"] == 2026
    assert m1["semester"] == "Spring"
    assert m1["exam"] == "Final"
    assert m1["instructors"] == ["Qasim Jan"]

    m2 = infer_metadata_from_slug(
        "CS2009-design-and-analysis-of-algorithms",
        "legacy-final-old",
    )
    assert m2["year"] is None
    assert m2["exam"] == "Final"
    assert m2["instructors"] == ["Unknown"]

    m3 = infer_metadata_from_slug(
        "CL1004-object-oriented-programming-lab",
        "2026-spring-final",
    )
    assert m3["year"] == 2026
    assert m3["semester"] == "Spring"
    assert m3["exam"] == "Final"
    assert m3["instructors"] == ["Unknown"]


def test_compute_queue_classifies_all_states_and_orders_priority():
    tree_payload = {
        "tree": [
            {"type": "blob", "path": "courses/CS2009-daa/2026-spring-final-a/page_01.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2026-spring-final-a/page_02.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2025-fall-sessional-1-b/page_01.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2025-fall-sessional-1-b/page_02.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2024-spring-final-c/page_01.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/legacy-quiz-old/page_01.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2022-spring-final-d/page_01.jpg"},
            {"type": "blob", "path": "courses/CS2009-daa/2022-spring-final-d/notes.txt"},  # ignored
        ]
    }
    catalog_payload = {
        "courses": [
            {
                "course_slug": "CS2009-daa",
                "papers": [
                    {"slug": "2025-fall-sessional-1-b", "pages": 1, "transcribed_by": "qwen2.5vl:3b"},
                    {"slug": "legacy-quiz-old", "pages": 1, "transcribed_by": "paddleocr+pix2text"},
                    {"slug": "2022-spring-final-d", "pages": 1, "transcribed_by": "qwen2.5vl:3b"},
                ],
            }
        ]
    }
    open_prs_payload = [
        {
            "head": {"ref": "ocr/CS2009-daa/2024-spring-final-c"},
            "title": "OCR CS2009: 2024-spring-final-c",
            "html_url": "https://github.com/owner/archive/pull/7",
        }
    ]

    def fake_get(url, headers=None, timeout=30):
        if "/git/trees/" in url:
            return _mock_resp(200, tree_payload)
        if "raw.githubusercontent.com" in url and "catalog.json" in url:
            return _mock_resp(200, catalog_payload)
        if "/pulls?" in url:
            return _mock_resp(200, open_prs_payload)
        raise AssertionError(f"Unexpected GET: {url}")

    with patch("exam_ocr.queue.requests.get", side_effect=fake_get):
        # Default: legacy_ocr hidden
        q_default = compute_queue("owner/scans", "owner/archive", include_legacy_upgrades=False)
        by_slug = {it.paper_slug: it for it in q_default}
        assert by_slug["2026-spring-final-a"].status == "pending"
        assert by_slug["2025-fall-sessional-1-b"].status == "new_pages"
        assert by_slug["2024-spring-final-c"].status == "in_pr"
        assert by_slug["2024-spring-final-c"].pr_url == "https://github.com/owner/archive/pull/7"
        assert by_slug["2022-spring-final-d"].status == "done"
        assert "legacy-quiz-old" not in by_slug

        # With legacy toggle enabled
        q_all = compute_queue("owner/scans", "owner/archive", include_legacy_upgrades=True)
        by_slug_all = {it.paper_slug: it for it in q_all}
        assert by_slug_all["legacy-quiz-old"].status == "legacy_ocr"
        todo = actionable_items(q_all, include_legacy_upgrades=True)
        assert [it.paper_slug for it in todo] == [
            "2026-spring-final-a",
            "2025-fall-sessional-1-b",
            "legacy-quiz-old",
        ]


def test_download_paper_images_uses_raw_endpoint(tmp_path):
    item = QueueItem(
        course_slug="CS2009-daa",
        course_code="CS2009",
        paper_slug="2026-spring-final-a",
        image_paths=[
            "courses/CS2009-daa/2026-spring-final-a/page_01.jpg",
            "courses/CS2009-daa/2026-spring-final-a/page_02.jpg",
        ],
        status="pending",
        priority=0,
    )
    with patch("exam_ocr.queue.requests.get", return_value=_mock_resp(200, content=b"fakejpg")) as mock_get:
        paths, hashes = download_paper_images("owner/scans", item, tmp_path / "raw")
        assert len(paths) == 2
        assert all(p.exists() and p.read_bytes() == b"fakejpg" for p in paths)
        assert len(hashes) == 2 and all(len(h) == 64 for h in hashes)
        for call in mock_get.call_args_list:
            assert call.args[0].startswith("https://raw.githubusercontent.com/owner/scans/main/")


def test_fetch_archive_catalog_prefers_index_and_falls_back_to_main():
    from exam_ocr.queue import fetch_archive_catalog

    idx_payload = {
        "courses": [
            {"course_slug": "CS2009-daa", "papers": [{"slug": "from-index", "pages": 1, "transcribed_by": "qwen2.5vl:3b"}]}
        ]
    }
    main_payload = {
        "courses": [
            {"course_slug": "CS2009-daa", "papers": [{"slug": "from-main", "pages": 1, "transcribed_by": "qwen2.5vl:3b"}]}
        ]
    }

    calls = []

    def fake_index_ok(url, timeout=30):
        calls.append(url)
        if "/index/" in url:
            return _mock_resp(200, idx_payload)
        raise AssertionError(f"Should not fall back when index succeeds: {url}")

    with patch("exam_ocr.queue.requests.get", side_effect=fake_index_ok):
        cat = fetch_archive_catalog("owner/archive")
        assert ("CS2009-daa", "from-index") in cat
        assert len(calls) == 1 and "/index/" in calls[0]

    calls2 = []

    def fake_index_404(url, timeout=30):
        calls2.append(url)
        if "/index/" in url:
            return _mock_resp(404)
        return _mock_resp(200, main_payload)

    with patch("exam_ocr.queue.requests.get", side_effect=fake_index_404):
        cat2 = fetch_archive_catalog("owner/archive")
        assert ("CS2009-daa", "from-main") in cat2
        assert len(calls2) == 2 and "/index/" in calls2[0] and "/main/" in calls2[1]
