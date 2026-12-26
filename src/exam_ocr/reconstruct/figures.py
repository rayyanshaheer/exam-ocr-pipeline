"""Reusable figure cropping and background-flattening helper for exam diagrams."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def crop_and_clean_figure(
    image_path: Path,
    out_path: Path,
    norm_box: Tuple[float, float, float, float],
) -> Path:
    """Crop a normalized region (x1, y1, x2, y2 in [0..1]) from a cleaned scan,
    flatten illumination shadows, and stretch contrast without harsh binarization.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    x1, y1, x2, y2 = norm_box
    crop = img[int(h * y1) : int(h * y2), int(w * x1) : int(w * x2)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    dilated = cv2.dilate(gray, np.ones((21, 21), np.uint8))
    bg = cv2.GaussianBlur(dilated, (101, 101), 0)
    bg = np.clip(bg, 1, 255).astype(np.float32)
    norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)

    p_lo, p_hi = np.percentile(norm, (1.0, 98.5))
    if p_hi - p_lo > 10:
        norm = np.clip((norm.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), norm)
    return out_path
