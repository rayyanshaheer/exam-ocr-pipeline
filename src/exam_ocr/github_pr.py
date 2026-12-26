"""Secretless GitHub OAuth Device Flow + Atomic Multi-File PR Submitter.

Works identically on Windows, macOS, Linux, and inside Docker using pure Python
`requests` — no host `gh` CLI or `client_secret` required.
Includes an offline `build_pr_zip()` fallback for users who skip GitHub sign-in.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageOps

GITHUB_DEVICE_CODE_URL = "https://github.com/login/device/code"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_API_BASE = "https://api.github.com"
API_VERSION = "2022-11-28"


class GitHubError(RuntimeError):
    """Raised on GitHub OAuth or REST API failures."""


def queue_branch_name(course_slug: str, paper_slug: str) -> str:
    """Deterministic PR branch name so workers detect in-flight papers reliably."""
    return f"ocr/{course_slug.strip('/')}/{paper_slug.strip('/')}"


def course_batch_branch_name(course_slug: str) -> str:
    """Deterministic branch name for 1-PR-per-course batch uploads."""
    return f"ocr/{course_slug.strip('/')}/batch"


def _auth_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": "exam-ocr-pipeline",
    }


def _api_request(method: str, url: str, token: str, **kwargs: Any) -> Any:
    resp = requests.request(method, url, headers=_auth_headers(token), timeout=60, **kwargs)
    if resp.status_code >= 400:
        raise GitHubError(f"GitHub API {resp.status_code} on {url}: {resp.text[:400]}")
    if not resp.text.strip():
        return {}
    return resp.json()


# ---------------------------------------------------------------------------
# OAuth Device Flow (NO client_secret!)
# ---------------------------------------------------------------------------

def start_device_flow(client_id: str, scope: str = "public_repo") -> Dict[str, Any]:
    """Request a device code + short user_code for browser authorization."""
    if not client_id.strip():
        raise GitHubError("GitHub OAuth App Client ID is not configured (EXAM_OCR_GITHUB_CLIENT_ID).")
    resp = requests.post(
        GITHUB_DEVICE_CODE_URL,
        headers={"Accept": "application/json", "User-Agent": "exam-ocr-pipeline"},
        data={"client_id": client_id.strip(), "scope": scope},
        timeout=30,
    )
    if resp.status_code >= 400:
        raise GitHubError(f"Device code request failed ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    if "device_code" not in data or "user_code" not in data:
        raise GitHubError(f"Unexpected Device Flow response: {data}")
    return data


def poll_device_token(
    client_id: str,
    device_code: str,
    interval: int = 5,
    timeout_sec: int = 900,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Poll GitHub until the user completes authorization in their browser.

    Handles `authorization_pending`, `slow_down` (+5s backoff), `expired_token`,
    and `access_denied`. Sends NO `client_secret`.
    """
    wait_s = max(1, int(interval))
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        resp = requests.post(
            GITHUB_TOKEN_URL,
            headers={"Accept": "application/json", "User-Agent": "exam-ocr-pipeline"},
            data={
                "client_id": client_id.strip(),
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=30,
        )
        data = resp.json()
        if "access_token" in data:
            return str(data["access_token"])

        err = data.get("error", "")
        if err == "authorization_pending":
            sleep_fn(wait_s)
            continue
        if err == "slow_down":
            wait_s += 5
            sleep_fn(wait_s)
            continue
        if err == "expired_token":
            raise GitHubError("GitHub authorization code expired. Please start again.")
        if err == "access_denied":
            raise GitHubError("GitHub authorization was denied by the user.")
        raise GitHubError(f"GitHub token polling failed: {data}")

    raise GitHubError("Timed out waiting for GitHub Device Flow authorization.")


def get_authenticated_user(token: str) -> str:
    data = _api_request("GET", f"{GITHUB_API_BASE}/user", token)
    return str(data["login"])


# ---------------------------------------------------------------------------
# Fork + Atomic Git DB API multi-file commit + Pull Request
# ---------------------------------------------------------------------------

def ensure_fork(
    token: str,
    upstream_owner: str,
    upstream_repo: str,
    max_retries: int = 10,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[str, str, str]:
    """Fork upstream repo (idempotent) and poll until ready.

    Returns (fork_owner, fork_repo, default_branch).
    """
    fork_data = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{upstream_owner}/{upstream_repo}/forks",
        token,
    )
    fork_owner = str(fork_data["owner"]["login"])
    fork_repo = str(fork_data["name"])
    default_branch = str(fork_data.get("default_branch", "main"))

    # Wait until async fork creation is readable.
    for attempt in range(max_retries):
        try:
            _api_request(
                "GET",
                f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/ref/heads/{default_branch}",
                token,
            )
            return fork_owner, fork_repo, default_branch
        except GitHubError:
            if attempt == max_retries - 1:
                raise
            sleep_fn(2.0)

    return fork_owner, fork_repo, default_branch


def commit_files_and_open_pr(
    token: str,
    upstream_owner: str,
    upstream_repo: str,
    files: Dict[str, bytes],
    branch_name: str,
    commit_message: str,
    pr_title: str,
    pr_body: str,
    base_branch: Optional[str] = None,
) -> str:
    """Create one atomic commit with all `files` (`repo_path -> raw_bytes`) on a
    new branch of the user's fork and open a Pull Request against upstream.

    Returns the PR HTML URL.
    """
    if not files:
        raise GitHubError("No files provided to commit.")

    fork_owner, fork_repo, detected_base = ensure_fork(token, upstream_owner, upstream_repo)
    base = base_branch or detected_base

    ref_data = _api_request(
        "GET",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/ref/heads/{base}",
        token,
    )
    base_sha = ref_data["object"]["sha"]

    commit_data = _api_request(
        "GET",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/commits/{base_sha}",
        token,
    )
    base_tree_sha = commit_data["tree"]["sha"]

    tree_items: List[Dict[str, str]] = []
    for repo_path, raw_bytes in sorted(files.items()):
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        blob = _api_request(
            "POST",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/blobs",
            token,
            json={"content": b64, "encoding": "base64"},
        )
        tree_items.append(
            {
                "path": repo_path.lstrip("/"),
                "mode": "100644",
                "type": "blob",
                "sha": blob["sha"],
            }
        )

    new_tree = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/trees",
        token,
        json={"base_tree": base_tree_sha, "tree": tree_items},
    )
    new_commit = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/commits",
        token,
        json={"message": commit_message, "tree": new_tree["sha"], "parents": [base_sha]},
    )
    _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/refs",
        token,
        json={"ref": f"refs/heads/{branch_name}", "sha": new_commit["sha"]},
    )

    pr = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{upstream_owner}/{upstream_repo}/pulls",
        token,
        json={
            "title": pr_title,
            "body": pr_body,
            "head": f"{fork_owner}:{branch_name}",
            "base": base,
        },
    )
    return str(pr["html_url"])


def upsert_course_batch_pr(
    token: str,
    upstream_owner: str,
    upstream_repo: str,
    files: Dict[str, bytes],
    branch_name: str,
    commit_message: str,
    pr_title: str,
    pr_body: str,
    base_branch: Optional[str] = None,
) -> str:
    """Create or incrementally update a single course-batch branch + Pull Request.

    Prevents PR rate limits (1 PR per course instead of 1 per paper) and lets
    Colab/GPU workers checkpoint safely every N papers.
    """
    if not files:
        raise GitHubError("No files provided to commit.")

    fork_owner, fork_repo, detected_base = ensure_fork(token, upstream_owner, upstream_repo)
    base = base_branch or detected_base

    # Check if batch branch already exists on fork
    branch_exists = False
    try:
        ref_data = _api_request(
            "GET",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/ref/heads/{branch_name}",
            token,
        )
        branch_exists = True
        parent_sha = ref_data["object"]["sha"]
    except GitHubError:
        ref_data = _api_request(
            "GET",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/ref/heads/{base}",
            token,
        )
        parent_sha = ref_data["object"]["sha"]

    commit_data = _api_request(
        "GET",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/commits/{parent_sha}",
        token,
    )
    base_tree_sha = commit_data["tree"]["sha"]

    tree_items: List[Dict[str, str]] = []
    for repo_path, raw_bytes in sorted(files.items()):
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        blob = _api_request(
            "POST",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/blobs",
            token,
            json={"content": b64, "encoding": "base64"},
        )
        tree_items.append(
            {
                "path": repo_path.lstrip("/"),
                "mode": "100644",
                "type": "blob",
                "sha": blob["sha"],
            }
        )

    new_tree = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/trees",
        token,
        json={"base_tree": base_tree_sha, "tree": tree_items},
    )
    new_commit = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/commits",
        token,
        json={"message": commit_message, "tree": new_tree["sha"], "parents": [parent_sha]},
    )

    if branch_exists:
        _api_request(
            "PATCH",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/refs/heads/{branch_name}",
            token,
            json={"sha": new_commit["sha"], "force": False},
        )
    else:
        _api_request(
            "POST",
            f"{GITHUB_API_BASE}/repos/{fork_owner}/{fork_repo}/git/refs",
            token,
            json={"ref": f"refs/heads/{branch_name}", "sha": new_commit["sha"]},
        )

    # Reuse existing open PR for this branch if present
    existing_prs = _api_request(
        "GET",
        f"{GITHUB_API_BASE}/repos/{upstream_owner}/{upstream_repo}/pulls?state=open&head={fork_owner}:{branch_name}",
        token,
    )
    if isinstance(existing_prs, list) and existing_prs:
        pr_num = existing_prs[0]["number"]
        updated = _api_request(
            "PATCH",
            f"{GITHUB_API_BASE}/repos/{upstream_owner}/{upstream_repo}/pulls/{pr_num}",
            token,
            json={"title": pr_title, "body": pr_body},
        )
        return str(updated.get("html_url") or existing_prs[0]["html_url"])

    pr = _api_request(
        "POST",
        f"{GITHUB_API_BASE}/repos/{upstream_owner}/{upstream_repo}/pulls",
        token,
        json={
            "title": pr_title,
            "body": pr_body,
            "head": f"{fork_owner}:{branch_name}",
            "base": base,
        },
    )
    return str(pr["html_url"])


# ---------------------------------------------------------------------------
# Scan compression + SHA-256 + Offline PR-ready ZIP fallback
# ---------------------------------------------------------------------------

def compress_scan_bytes(img_path: Path, max_dim: int = 2000, quality: int = 85) -> Tuple[bytes, str]:
    """Compress raw photo to JPEG bytes (<= max_dim) and return (bytes, sha256)."""
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def build_meta_yaml(
    course_code: str,
    course_title: str,
    campus: str,
    paper_slug: str,
    year: Optional[int],
    semester: str,
    exam: str,
    instructors: List[str],
    pages: int,
    transcribed_by: str,
    verified: bool,
    raw_scans_url: str,
    hashes: List[str],
    notes: str = "",
    total_marks: Optional[int] = None,
    source_scan_slug: Optional[str] = None,
) -> str:
    inst_yaml = "[" + ", ".join(f'"{i.strip()}"' for i in instructors if i.strip()) + "]"
    yr = "null" if year is None else str(year)
    tm = "null" if total_marks is None else str(total_marks)
    note_esc = notes.replace('"', '\\"')
    lines = [
        f"course: {course_code}",
        f"title: {course_title}",
        f"campus: {campus}",
        f"slug: {paper_slug}",
    ]
    if source_scan_slug and source_scan_slug != paper_slug:
        lines.append(f"source_scan_slug: {source_scan_slug}")
    lines.extend([
        f"year: {yr}",
        f"semester: {semester}",
        f"exam: {exam}",
        f"instructors: {inst_yaml}",
        f"total_marks: {tm}",
        f"pages: {pages}",
        f"printed_header_verified: {'true' if verified else 'false'}",
        f"transcribed_by: {transcribed_by}",
        f'raw_scans_url: "{raw_scans_url}"',
        f'notes: "{note_esc}"',
        "sha256:",
    ])
    lines.extend(f"  - {h}" for h in hashes)
    return "\n".join(lines) + "\n"


def build_pr_zip(
    archive_files: Dict[str, bytes],
    scans_files: Dict[str, bytes],
    out_zip: Path,
) -> Path:
    """Package PR-ready archive + compressed scans into one downloadable ZIP."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, raw in sorted(archive_files.items()):
            zf.writestr(f"archive/{path.lstrip('/')}", raw)
        for path, raw in sorted(scans_files.items()):
            zf.writestr(f"scans/{path.lstrip('/')}", raw)
    return out_zip
