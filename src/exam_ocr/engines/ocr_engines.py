"""Stage 2: Multi-engine 100% offline CPU OCR wrappers.

Engines:
1. PaddleOCR (CPU) — primary text, bounding boxes, and per-line confidence.
2. Pix2Text  (CPU) — math & formulas -> LaTeX (lazy-loaded).
3. Tesseract 5.3.4 — fast independent second opinion.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class OcrLine:
    bbox: List[List[float]]  # 4 corner points [[x,y], ...]
    text: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    center_y: float
    height: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _polygon_to_line(poly: List[List[float]], text: str, conf: float) -> OcrLine:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return OcrLine(
        bbox=[[float(p[0]), float(p[1])] for p in poly],
        text=str(text),
        confidence=float(conf),
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        center_y=(y_min + y_max) / 2.0,
        height=max(1.0, y_max - y_min),
    )


class PaddleEngine:
    """Lazy-initialized CPU PaddleOCR engine."""

    def __init__(self, lang: str = "en"):
        self.lang = lang
        self._ocr = None

    def _ensure_loaded(self) -> None:
        if self._ocr is None:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                use_angle_cls=True,
                lang=self.lang,
                use_gpu=False,
                show_log=False,
            )

    def run(self, image_path: Path) -> List[OcrLine]:
        self._ensure_loaded()
        result = self._ocr.ocr(str(image_path), cls=True)
        lines: List[OcrLine] = []
        if not result or not result[0]:
            return lines
        for item in result[0]:
            if not item or len(item) < 2:
                continue
            poly, (text, conf) = item[0], item[1]
            lines.append(_polygon_to_line(poly, text, conf))
        return lines


class Pix2TextEngine:
    """Lazy-initialized CPU Pix2Text engine for math/formulas -> LaTeX."""

    def __init__(self):
        self._p2t = None
        self._failed_init: Optional[str] = None

    def _ensure_loaded(self) -> bool:
        if self._p2t is not None:
            return True
        if self._failed_init is not None:
            return False
        try:
            from pix2text import Pix2Text

            self._p2t = Pix2Text.from_config(device="cpu")
            return True
        except Exception as exc:
            self._failed_init = str(exc)
            logger.warning("Pix2Text failed to initialize: %s", exc)
            return False

    def recognize_page_markdown(self, image_path: Path) -> Dict[str, Any]:
        """Run Pix2Text mixed text+formula recognition on a page image.

        Returns a dict with keys: ok, text, formulas, error.
        """
        if not self._ensure_loaded():
            return {
                "ok": False,
                "text": "",
                "formulas": [],
                "error": self._failed_init or "unavailable",
            }
        try:
            res = self._p2t.recognize_text_formula(str(image_path), resized_shape=1024)
            text = res if isinstance(res, str) else str(res)
            formulas = _extract_latex_snippets(text)
            return {"ok": True, "text": text, "formulas": formulas, "error": None}
        except Exception as exc:
            logger.warning("Pix2Text failed on %s: %s", image_path, exc)
            return {"ok": False, "text": "", "formulas": [], "error": str(exc)}


def _extract_latex_snippets(text: str) -> List[str]:
    """Pull inline $...$ and display $$...$$ LaTeX snippets from Pix2Text output."""
    import re

    snippets: List[str] = []
    for m in re.finditer(r"\$\$(.+?)\$\$", text, flags=re.DOTALL):
        s = m.group(1).strip()
        if s:
            snippets.append(f"$${s}$$")
    stripped = re.sub(r"\$\$.+?\$\$", " ", text, flags=re.DOTALL)
    for m in re.finditer(r"\$(.+?)\$", stripped):
        s = m.group(1).strip()
        if s:
            snippets.append(f"${s}$")
    return snippets


def run_tesseract(image_path: Path, psm: int = 6, lang: str = "eng") -> Dict[str, Any]:
    """Run local Tesseract 5.3.4 CLI as a fast independent second opinion."""
    import os

    cmd = ["tesseract", str(image_path), "stdout", "--psm", str(psm), "-l", lang]
    # Prevent Tesseract's internal OpenMP pool (default 4 threads) from
    # oversubscribing CPUs when we run multiple Tesseract workers in parallel.
    env = os.environ.copy()
    env["OMP_THREAD_LIMIT"] = "1"
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            return {"ok": False, "text": "", "error": proc.stderr.strip()}
        return {"ok": True, "text": proc.stdout, "error": None}
    except Exception as exc:
        return {"ok": False, "text": "", "error": str(exc)}
