"""Unit tests for secretless GitHub OAuth Device Flow & atomic Git DB API PR creation."""

from unittest.mock import MagicMock, patch

from exam_ocr.github_pr import (
    build_meta_yaml,
    build_pr_zip,
    commit_files_and_open_pr,
    poll_device_token,
    queue_branch_name,
    start_device_flow,
)


def test_queue_branch_name():
    assert (
        queue_branch_name("CS2009-daa", "2026-spring-final-qasim-jan")
        == "ocr/CS2009-daa/2026-spring-final-qasim-jan"
    )


def _mock_resp(status: int, payload: dict) -> MagicMock:
    m = MagicMock()
    m.status_code = status
    m.text = "ok"
    m.json.return_value = payload
    return m


def test_device_flow_no_client_secret():
    with patch("exam_ocr.github_pr.requests.post") as mock_post:
        mock_post.return_value = _mock_resp(200, {
            "device_code": "dev123",
            "user_code": "ABCD-1234",
            "verification_uri": "https://github.com/login/device",
            "interval": 5,
        })
        res = start_device_flow("Iv1.testclientid", scope="public_repo")
        assert res["user_code"] == "ABCD-1234"
        assert mock_post.call_args.args[0] == "https://github.com/login/device/code"
        sent_data = mock_post.call_args.kwargs["data"]
        assert "client_secret" not in sent_data
        assert sent_data["scope"] == "public_repo"


def test_poll_device_token_handles_pending_and_slow_down():
    sleeps = []
    responses = [
        _mock_resp(200, {"error": "authorization_pending"}),
        _mock_resp(200, {"error": "slow_down"}),
        _mock_resp(200, {"access_token": "gho_secret_token"}),
    ]
    with patch("exam_ocr.github_pr.requests.post", side_effect=responses) as mock_post:
        tok = poll_device_token("Iv1.abc", "dev123", interval=2, sleep_fn=sleeps.append)
        assert tok == "gho_secret_token"
        assert sleeps == [2, 7]
        for call in mock_post.call_args_list:
            assert "client_secret" not in call.kwargs["data"]


def test_atomic_commit_and_pr_head_format():
    def fake_request(method, url, headers=None, timeout=60, **kwargs):
        if url.endswith("/forks"):
            return _mock_resp(202, {"owner": {"login": "student1"}, "name": "archive", "default_branch": "main"})
        if method == "GET" and "/git/ref/heads/main" in url:
            return _mock_resp(200, {"object": {"sha": "base_sha_1"}})
        if method == "GET" and "/git/commits/base_sha_1" in url:
            return _mock_resp(200, {"tree": {"sha": "base_tree_1"}})
        if method == "POST" and url.endswith("/git/blobs"):
            return _mock_resp(201, {"sha": "blob_sha"})
        if method == "POST" and url.endswith("/git/trees"):
            return _mock_resp(201, {"sha": "new_tree_sha"})
        if method == "POST" and url.endswith("/git/commits"):
            return _mock_resp(201, {"sha": "new_commit_sha"})
        if method == "POST" and url.endswith("/git/refs"):
            return _mock_resp(201, {"ref": "refs/heads/add-cs2009"})
        if method == "POST" and url.endswith("/pulls"):
            assert kwargs["json"]["head"] == "student1:add-cs2009"
            assert kwargs["json"]["base"] == "main"
            return _mock_resp(201, {"html_url": "https://github.com/owner/archive/pull/42"})
        raise AssertionError(f"Unexpected call: {method} {url}")

    with patch("exam_ocr.github_pr.requests.request", side_effect=fake_request):
        pr_url = commit_files_and_open_pr(
            token="gho_tok",
            upstream_owner="owner",
            upstream_repo="archive",
            files={"courses/CS2009/meta.yaml": b"course: CS2009\n", "courses/CS2009/paper.md": b"# Hi\n"},
            branch_name="add-cs2009",
            commit_message="Add CS2009",
            pr_title="Add CS2009",
            pr_body="Test PR",
        )
    assert pr_url == "https://github.com/owner/archive/pull/42"


def test_build_meta_and_zip(tmp_path):
    meta = build_meta_yaml(
        course_code="CS2009",
        course_title="DAA",
        campus="Peshawar",
        paper_slug="2026-spring-final-qasim-jan",
        year=2026,
        semester="Spring",
        exam="Final",
        instructors=["Qasim Jan"],
        pages=2,
        transcribed_by="qwen2.5vl:3b",
        verified=True,
        raw_scans_url="https://example.com/scans",
        hashes=["abc", "def"],
    )
    assert "printed_header_verified: true" in meta
    out_zip = build_pr_zip(
        {"courses/CS2009/meta.yaml": meta.encode("utf-8")},
        {"courses/CS2009/page_01.jpg": b"jpegdata"},
        tmp_path / "bundle.zip",
    )
    assert out_zip.exists()
    assert out_zip.stat().st_size > 0
