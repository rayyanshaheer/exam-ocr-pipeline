"""Backend-agnostic post-publish scan organizer (`exam-ocr sync-scans`).

After an OCR PR is merged into the archive repo (`fast-nuces-peshawar-past-papers`),
this command renames matching scan folders & filenames inside the scans vault
(`fast-nuces-peshawar-past-papers-scans`) to Option A canonical naming:

    courses/<course_slug>/<canonical_slug>/<canonical_slug>_page_01.jpg
    courses/<course_slug>/<canonical_slug>/<canonical_slug>_page_02.jpg

Zero re-compression (exact bytes & SHA-256 preserved). Atomically updates
`manifest.json` in the scans repo and `raw_scans_url` (removing `source_scan_slug`)
in the archive repo's `meta.yaml`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _parse_simple_yaml(text: str) -> Dict:
    data: Dict = {}
    cur_list: Optional[str] = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        if line.startswith("  - ") and cur_list:
            data.setdefault(cur_list, []).append(line[4:].strip().strip('"'))
            continue
        cur_list = None
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if v == "":
            data[k] = []
            cur_list = k
        elif v.lower() == "null":
            data[k] = None
        elif v.lower() == "true":
            data[k] = True
        elif v.lower() == "false":
            data[k] = False
        elif re.fullmatch(r"-?\d+", v):
            data[k] = int(v)
        else:
            data[k] = v.strip('"')
    return data


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_scan_dir(
    scans_course_dir: Path,
    paper_slug: str,
    source_scan_slug: Optional[str],
    hashes: List[str],
    manifest: Dict[str, str],
) -> Optional[Path]:
    if not scans_course_dir.is_dir():
        return None
    if source_scan_slug:
        cand = scans_course_dir / source_scan_slug
        if cand.is_dir():
            return cand
    cand = scans_course_dir / paper_slug
    if cand.is_dir():
        return cand
    # Fallback: match by SHA-256 in manifest.json
    for sha in hashes:
        rel = manifest.get(sha)
        if rel:
            p = (scans_course_dir.parent.parent / rel).parent
            if p.is_dir() and p.parent == scans_course_dir:
                return p
    return None


def _update_meta_yaml(meta_path: Path, canonical_slug: str, course_slug: str) -> bool:
    txt = meta_path.read_text(encoding="utf-8")
    orig = txt

    # Update raw_scans_url while preserving repo prefix
    def _repl_url(m: re.Match) -> str:
        prefix = m.group(1)
        return f'raw_scans_url: "{prefix}/tree/main/courses/{course_slug}/{canonical_slug}"'

    txt = re.sub(
        r'^raw_scans_url:\s*"?(https://github\.com/[^/]+/[^/]+)/tree/[^/]+/courses/[^"\s]+"?\s*$',
        _repl_url,
        txt,
        flags=re.M,
    )
    # Remove source_scan_slug once vault folder is synced
    txt = re.sub(r"^source_scan_slug:.*\n?", "", txt, flags=re.M)

    if txt != orig:
        meta_path.write_text(txt, encoding="utf-8")
        return True
    return False


def sync_published_scans(
    archive_dir: Path,
    scans_dir: Path,
    dry_run: bool = False,
) -> Dict:
    """Rename published scan folders & images to Option A canonical naming."""
    archive_dir = archive_dir.resolve()
    scans_dir = scans_dir.resolve()
    manifest_path = scans_dir / "manifest.json"
    manifest: Dict[str, str] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    # Reverse index for quick updates
    path_to_sha: Dict[str, str] = {v: k for k, v in manifest.items()}

    courses_root = archive_dir / "courses"
    if not courses_root.is_dir():
        raise FileNotFoundError(f"Missing courses/ directory in archive: {archive_dir}")

    folders_renamed = 0
    files_renamed = 0
    meta_updated = 0
    unchanged = 0
    missing: List[str] = []
    changes: List[Dict[str, str]] = []

    for course_dir in sorted(d for d in courses_root.iterdir() if d.is_dir()):
        papers_dir = course_dir / "papers"
        if not papers_dir.is_dir():
            continue
        course_slug = course_dir.name
        scans_course_dir = scans_dir / "courses" / course_slug

        for pdir in sorted(d for d in papers_dir.iterdir() if d.is_dir()):
            meta_p = pdir / "meta.yaml"
            if not meta_p.exists():
                continue
            meta = _parse_simple_yaml(meta_p.read_text(encoding="utf-8"))
            paper_slug = str(meta.get("slug") or pdir.name).strip()
            source_scan_slug = str(meta.get("source_scan_slug") or "").strip() or None
            hashes = [str(h) for h in (meta.get("sha256") or []) if h]

            src_dir = _find_scan_dir(scans_course_dir, paper_slug, source_scan_slug, hashes, manifest)
            if src_dir is None:
                missing.append(f"{course_slug}/{paper_slug}")
                continue

            dst_dir = scans_course_dir / paper_slug
            imgs = sorted(
                f for f in src_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMG_EXTS
            )
            if not imgs:
                missing.append(f"{course_slug}/{paper_slug}")
                continue

            folder_changed = src_dir.resolve() != dst_dir.resolve()
            move_plan: List[Tuple[Path, Path]] = []
            for idx, img_p in enumerate(imgs, 1):
                ext = img_p.suffix.lower()
                new_name = f"{paper_slug}_page_{idx:02d}{ext}"
                target_p = dst_dir / new_name
                if img_p.resolve() != target_p.resolve():
                    move_plan.append((img_p, target_p))

            if not move_plan and not source_scan_slug:
                unchanged += 1
                continue

            if folder_changed:
                folders_renamed += 1
            files_renamed += len(move_plan)
            changes.append(
                {
                    "course": course_slug,
                    "from": src_dir.relative_to(scans_dir).as_posix(),
                    "to": dst_dir.relative_to(scans_dir).as_posix(),
                    "files": str(len(move_plan)),
                }
            )

            if not dry_run:
                dst_dir.mkdir(parents=True, exist_ok=True)
                # Stage via unique temp names first to prevent same-dir collisions
                staged: List[Tuple[Path, Path, str, str]] = []
                for idx, (old_p, new_p) in enumerate(move_plan, 1):
                    old_rel = old_p.relative_to(scans_dir).as_posix()
                    sha = path_to_sha.get(old_rel) or _file_sha256(old_p)
                    tmp_p = dst_dir / f".sync_tmp_{idx:03d}_{old_p.name}"
                    shutil.move(str(old_p), str(tmp_p))
                    staged.append((tmp_p, new_p, old_rel, sha))

                for tmp_p, new_p, old_rel, sha in staged:
                    shutil.move(str(tmp_p), str(new_p))
                    new_rel = new_p.relative_to(scans_dir).as_posix()
                    # Update manifest mapping atomically
                    path_to_sha.pop(old_rel, None)
                    path_to_sha[new_rel] = sha
                    manifest[sha] = new_rel

                if folder_changed and src_dir.is_dir():
                    try:
                        next(src_dir.iterdir())
                    except StopIteration:
                        src_dir.rmdir()

                if _update_meta_yaml(meta_p, paper_slug, course_slug):
                    meta_updated += 1

    if not dry_run and (folders_renamed > 0 or files_renamed > 0):
        sorted_manifest = dict(sorted(manifest.items(), key=lambda kv: kv[1]))
        manifest_path.write_text(json.dumps(sorted_manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "dry_run": dry_run,
        "folders_renamed": folders_renamed,
        "files_renamed": files_renamed,
        "meta_updated": meta_updated,
        "unchanged": unchanged,
        "missing": missing,
        "changes": changes,
    }
