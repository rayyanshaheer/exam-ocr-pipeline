"""Zero-server GitHub-backed OCR queue discovery and raw image fetcher.

Computes the pending queue directly from:
  1. Recursive Git tree of `scans_repo` (1 REST API call — catches web UI uploads
     even when `manifest.json` hasn't been regenerated yet).
  2. `raw.githubusercontent.com` fetch of `archive_repo/data/catalog.json` (0 API calls).
  3. Open PRs on `archive_repo` matching branch `ocr/<course_slug>/<paper_slug>` (1 API call).
  4. Image downloads directly from `raw.githubusercontent.com` (0 API calls).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"
API_VERSION = "2022-11-28"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_PATH_RE = re.compile(r"^courses/([^/]+)/([^/]+)/([^/]+)$")
_COURSE_CODE_RE = re.compile(r"^([A-Za-z]{2,4}\d{3,4}[A-Za-z]?)(?:-(.+))?$")


@dataclass
class QueueItem:
    course_slug: str
    course_code: str
    paper_slug: str
    image_paths: List[str]
    status: str  # "pending" | "new_pages" | "legacy_ocr" | "in_pr" | "done"
    priority: int  # 0=Final, 1=Sessional_1, 2=Sessional_2, 3=Quiz, 4=Legacy/Other
    catalog_pages: int = 0
    pr_url: Optional[str] = None

    @property
    def page_count(self) -> int:
        return len(self.image_paths)

    @property
    def branch_name(self) -> str:
        return f"ocr/{self.course_slug}/{self.paper_slug}"

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["page_count"] = self.page_count
        d["branch_name"] = self.branch_name
        return d


def _headers(token: Optional[str] = None) -> Dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": "exam-ocr-pipeline",
    }
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _priority_for_slug(paper_slug: str) -> int:
    s = paper_slug.lower()
    if "final" in s:
        return 0
    if "sessional-1" in s or "s1" in s or "mid-1" in s:
        return 1
    if "sessional-2" in s or "s2" in s or "mid-2" in s:
        return 2
    if "quiz" in s:
        return 3
    return 4


def _year_sort_key(paper_slug: str) -> int:
    m = re.match(r"^(\d{4})-", paper_slug)
    return -int(m.group(1)) if m else 0


def _split_course_slug(course_slug: str) -> Tuple[str, str]:
    m = _COURSE_CODE_RE.match(course_slug)
    if not m:
        return course_slug.upper(), course_slug.replace("-", " ").title()
    code = m.group(1).upper()
    title = (m.group(2) or code).replace("-", " ").title()
    return code, title


def infer_metadata_from_slug(course_slug: str, paper_slug: str) -> Dict:
    """Best-effort metadata parsed from standardized `<year>-<sem>-<exam>-<instructor>` slugs."""
    code, title = _split_course_slug(course_slug)
    s = paper_slug.lower()

    year_m = re.match(r"^(\d{4})-", s)
    year = int(year_m.group(1)) if year_m else None

    if "spring" in s:
        semester = "Spring"
    elif "summer" in s:
        semester = "Summer"
    elif "fall" in s:
        semester = "Fall"
    else:
        semester = "Unknown"

    if "final" in s:
        exam = "Final"
    elif "sessional-1" in s or "mid-1" in s:
        exam = "Sessional_1"
    elif "sessional-2" in s or "mid-2" in s:
        exam = "Sessional_2"
    elif "quiz" in s:
        exam = "Quiz"
    else:
        exam = "Unknown"

    # Instructor tail after exam token
    inst_part = re.sub(
        r"^(?:\d{4}(?:-|$))?(?:(?:spring|summer|fall)(?:-|$))?(?:(?:final|sessional-[12]|mid-[12]|quiz)(?:-|$))?(?:online(?:-|$))?",
        "",
        s,
    ).strip("-")
    _non_inst = {
        "", "final", "mid", "midterm", "sessional", "quiz",
        "spring", "fall", "summer", "online", "exam", "paper", "unknown",
    }
    if not inst_part or inst_part in _non_inst or inst_part.startswith(("legacy", "rescued")):
        instructors = ["Unknown"]
    else:
        instructors = [inst_part.replace("-", " ").title()]

    return {
        "course_code": code,
        "course_title": title,
        "campus": "Peshawar",
        "year": year,
        "semester": semester,
        "exam": exam,
        "instructors": instructors,
    }


def fetch_scans_tree(
    scans_repo: str,
    branch: str = "main",
    token: Optional[str] = None,
    timeout: int = 30,
) -> Dict[Tuple[str, str], List[str]]:
    """Fetch recursive Git tree of `scans_repo` (1 REST API call) and group image paths."""
    url = f"{GITHUB_API_BASE}/repos/{scans_repo.strip('/')}/git/trees/{branch}?recursive=1"
    resp = requests.get(url, headers=_headers(token), timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"Failed to read scans repo tree ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    grouped: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for node in data.get("tree", []):
        if node.get("type") != "blob":
            continue
        path = str(node.get("path", ""))
        m = _PATH_RE.match(path)
        if not m:
            continue
        course_slug, paper_slug, filename = m.groups()
        if Path(filename).suffix.lower() in IMG_EXTS:
            grouped[(course_slug, paper_slug)].append(path)
    for k in grouped:
        grouped[k].sort()
    return dict(grouped)


def fetch_archive_catalog(
    archive_repo: str,
    branch: str = "main",
    timeout: int = 30,
) -> Dict[Tuple[str, str], Dict]:
    """Fetch `data/catalog.json` via raw.githubusercontent.com (0 REST API calls).

    When `branch == "main"`, tries the live CI-published `index` branch first
    and falls back cleanly to `main` if `index` does not exist yet.
    """
    branches = ["index", "main"] if branch == "main" else [branch]
    last_err: Optional[Exception] = None
    data = None
    for br in branches:
        url = f"{GITHUB_RAW_BASE}/{archive_repo.strip('/')}/{br}/data/catalog.json"
        try:
            resp = requests.get(url, timeout=timeout)
        except Exception as exc:
            last_err = exc
            continue
        if resp.status_code == 404:
            continue
        if resp.status_code >= 400:
            last_err = RuntimeError(f"Failed to fetch catalog.json ({resp.status_code}): {resp.text[:300]}")
            continue
        data = resp.json()
        break

    if data is None:
        if last_err is not None and branch != "main":
            raise last_err
        return {}
    indexed: Dict[Tuple[str, str], Dict] = {}
    for course in data.get("courses", []):
        c_slug = str(course.get("course_slug", ""))
        for paper in course.get("papers", []):
            p_slug = str(paper.get("slug", ""))
            if c_slug and p_slug:
                indexed[(c_slug, p_slug)] = paper
                src_slug = str(paper.get("source_scan_slug") or "").strip()
                if src_slug and src_slug != p_slug:
                    indexed[(c_slug, src_slug)] = paper
    return indexed


def fetch_branch_paper_slugs(
    repo: str,
    branch: str,
    course_slug: str,
    token: Optional[str] = None,
    timeout: int = 30,
) -> set[str]:
    """Return paper directory slugs already committed under `courses/<course_slug>/papers/`
    on `branch` (used so resumed `--batch-pr` runs skip already-pushed papers).
    """
    url = f"{GITHUB_API_BASE}/repos/{repo.strip('/')}/git/trees/{branch}?recursive=1"
    resp = requests.get(url, headers=_headers(token), timeout=timeout)
    if resp.status_code == 404 or resp.status_code >= 400:
        return set()
    prefix = f"courses/{course_slug.strip('/')}/papers/"
    slugs: set[str] = set()
    for node in resp.json().get("tree", []):
        path = str(node.get("path", ""))
        if path.startswith(prefix):
            rest = path[len(prefix):]
            if "/" in rest:
                slugs.add(rest.split("/", 1)[0])
    return slugs


def fetch_open_prs(
    archive_repo: str,
    token: Optional[str] = None,
    timeout: int = 30,
) -> List[Dict]:
    """Fetch open Pull Requests on `archive_repo` (1 REST API call)."""
    url = f"{GITHUB_API_BASE}/repos/{archive_repo.strip('/')}/pulls?state=open&per_page=100"
    resp = requests.get(url, headers=_headers(token), timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"Failed to fetch open PRs ({resp.status_code}): {resp.text[:300]}")
    return list(resp.json())


def _match_open_pr(open_prs: List[Dict], course_slug: str, paper_slug: str) -> Optional[str]:
    expected_prefix = f"ocr/{course_slug}/{paper_slug}"
    batch_branch = f"ocr/{course_slug}/batch"
    for pr in open_prs:
        head_ref = str(pr.get("head", {}).get("ref", ""))
        title = str(pr.get("title", ""))
        if head_ref == batch_branch or head_ref.startswith(expected_prefix) or paper_slug in title:
            return str(pr.get("html_url", "")) or None
    return None


def compute_queue(
    scans_repo: str,
    archive_repo: str,
    include_legacy_upgrades: bool = False,
    scans_branch: str = "main",
    archive_branch: str = "main",
    token: Optional[str] = None,
) -> List[QueueItem]:
    """Compute exact OCR status for every paper folder inside `scans_repo`.

    Status priority:
      - `in_pr`:      open PR already covers this paper (skip to avoid duplicate work)
      - `pending`:    missing from `catalog.json`
      - `new_pages`:  more pages in `scans_repo` than recorded in `catalog.json`
      - `legacy_ocr`: in `catalog.json` with non-VLM OCR (`paddleocr+pix2text`)
      - `done`:       in `catalog.json` with VLM transcription & matching page count
    """
    scans_map = fetch_scans_tree(scans_repo, branch=scans_branch, token=token)
    catalog_map = fetch_archive_catalog(archive_repo, branch=archive_branch)
    open_prs = fetch_open_prs(archive_repo, token=token)

    items: List[QueueItem] = []
    for (course_slug, paper_slug), img_paths in scans_map.items():
        code, _ = _split_course_slug(course_slug)
        pr_url = _match_open_pr(open_prs, course_slug, paper_slug)
        cat = catalog_map.get((course_slug, paper_slug))
        cat_pages = int(cat.get("pages", 0) or 0) if cat else 0

        if pr_url:
            status = "in_pr"
        elif cat is None:
            status = "pending"
        elif len(img_paths) > cat_pages:
            status = "new_pages"
        else:
            tx = str(cat.get("transcribed_by", "")).lower()
            st_field = str(cat.get("status", "")).lower()
            is_vlm = ("qwen" in tx) or (st_field == "vlm")
            status = "done" if is_vlm else "legacy_ocr"

        items.append(
            QueueItem(
                course_slug=course_slug,
                course_code=code,
                paper_slug=paper_slug,
                image_paths=img_paths,
                status=status,
                priority=_priority_for_slug(paper_slug),
                catalog_pages=cat_pages,
                pr_url=pr_url,
            )
        )

    status_rank = {"pending": 0, "new_pages": 1, "legacy_ocr": 2, "in_pr": 3, "done": 4}
    items.sort(key=lambda x: (status_rank.get(x.status, 9), x.priority, _year_sort_key(x.paper_slug), x.course_slug, x.paper_slug))
    if not include_legacy_upgrades:
        return [it for it in items if it.status != "legacy_ocr"]
    return items


def actionable_items(items: List[QueueItem], include_legacy_upgrades: bool = False) -> List[QueueItem]:
    allowed = {"pending", "new_pages"} | ({"legacy_ocr"} if include_legacy_upgrades else set())
    return [it for it in items if it.status in allowed]


def download_paper_images(
    scans_repo: str,
    item: QueueItem,
    dest_dir: Path,
    branch: str = "main",
    timeout: int = 60,
) -> Tuple[List[Path], List[str]]:
    """Download all images for `item` from `raw.githubusercontent.com` (0 API calls).

    Returns (local_paths, sha256_hashes).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    hashes: List[str] = []

    for rel_path in item.image_paths:
        url = f"{GITHUB_RAW_BASE}/{scans_repo.strip('/')}/{branch}/{rel_path.lstrip('/')}"
        resp = requests.get(url, timeout=timeout)
        if resp.status_code >= 400 or not resp.content:
            raise RuntimeError(f"Failed to download {url} (HTTP {resp.status_code})")
        raw = resp.content
        out_p = dest_dir / Path(rel_path).name
        out_p.write_bytes(raw)
        paths.append(out_p)
        hashes.append(hashlib.sha256(raw).hexdigest())

    return paths, hashes
