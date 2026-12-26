"""Stage 1: Non-destructive image cleaning for phone photos of exam papers.

- Auto-orient via EXIF metadata.
- Save gently illumination-normalized COLOR copy (for optional VLM review).
- Save shadow-removed, optionally ink-suppressed, deskewed, gently contrasted
  and sharpened GRAYSCALE copy for OCR (NO harsh binary thresholding).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_exif_oriented_bgr(image_path: Path) -> np.ndarray:
    """Open an image, apply EXIF orientation, and return a BGR uint8 array."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        rgb = np.array(im, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def suppress_colored_ink(bgr: np.ndarray, blue_diff: int = 40, red_diff: int = 65) -> np.ndarray:
    """Suppress genuine blue/red pen ink using color-channel dominance checks.

    Avoids touching slightly warm/cool tinted paper, neutral gray math symbols,
    or dark black toner.
    """
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)

    # True blue/cyan ink: blue channel clearly dominates red and green.
    blue_ink = (b - np.maximum(r, g)) > blue_diff
    # True red/pink ink: red channel clearly dominates green and blue.
    # Also guard against solid filled redaction boxes by keeping them untouched
    # unless they look like thin ink; simple dominance with v>35 works well for pen.
    red_ink = ((r - np.maximum(g, b)) > red_diff) & ((r + g + b) > 100)

    ink_mask = blue_ink | red_ink
    # Exclude very dark pixels that are likely black printed toner with chroma noise.
    max_ch = np.maximum(np.maximum(r, g), b)
    ink_mask = ink_mask & (max_ch > 70)

    if not np.any(ink_mask):
        return bgr

    # Dilate slightly to catch anti-aliased pen edges.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_mask_u8 = cv2.dilate(ink_mask.astype(np.uint8) * 255, kernel, iterations=1)

    # Estimate smooth paper background via large morphological close + Gaussian blur.
    bg_k = max(21, (min(bgr.shape[:2]) // 40) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
    bg = cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, bg_kernel)
    bg = cv2.GaussianBlur(bg, (bg_k, bg_k), 0)

    out = bgr.copy()
    mask_bool = ink_mask_u8 > 0
    out[mask_bool] = bg[mask_bool]
    return out


def shadow_remove_channel(channel: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    """Divide-by-blur illumination normalization on a single uint8 channel.

    Preserves thin strokes, subscripts, fractions, and faint math symbols without
    binary thresholding.
    """
    h, w = channel.shape[:2]
    # Scale blur kernel to image size (~1/20 of max dim, forced odd).
    ksize = max(51, (max(h, w) // 18) | 1)
    # Use a dilated background estimate to avoid dark text halos ("ringing").
    dil_k = max(15, (min(h, w) // 80) | 1)
    dilated = cv2.dilate(channel, np.ones((dil_k, dil_k), np.uint8))
    bg = cv2.GaussianBlur(dilated, (ksize, ksize), blur_sigma)
    bg = np.clip(bg, 1, 255).astype(np.float32)

    normalized = (channel.astype(np.float32) / bg) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def shadow_remove_color(bgr: np.ndarray) -> np.ndarray:
    """Apply gentle illumination normalization in LAB luminance space so color
    hue differences between black toner and blue/red pen ink stay intact.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_norm = shadow_remove_channel(l)
    # Blend slightly with original L so color appearance remains natural.
    l_out = cv2.addWeighted(l_norm, 0.85, l, 0.15, 0)
    merged = cv2.merge([l_out, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 10.0) -> float:
    """Estimate small page skew angle in degrees using median angle of long
    near-horizontal Hough line segments (bounded to [-max_angle, max_angle]).
    """
    h, w = gray.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Edge map + morphological horizontal dilation to join words into lines.
    edges = cv2.Canny(small, 50, 150, apertureSize=3)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(edges, dil_kernel, iterations=1)

    min_len = max(60, small.shape[1] // 6)
    lines = cv2.HoughLinesP(
        dilated, 1, np.pi / 720, threshold=80, minLineLength=min_len, maxLineGap=15
    )
    if lines is None:
        return 0.0

    angles = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        if -max_angle <= ang <= max_angle:
            angles.append(ang)

    if len(angles) < 3:
        return 0.0

    median_angle = float(np.median(angles))
    # Ignore negligible tilt (< 0.3 degrees) to avoid unnecessary resampling blur.
    return median_angle if abs(median_angle) >= 0.3 else 0.0


def rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by angle_deg around its center, filling borders with paper white."""
    if abs(angle_deg) < 0.05:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(
        img,
        m,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def gentle_contrast_and_sharpen(gray: np.ndarray) -> np.ndarray:
    """Gentle percentile contrast stretch + mild unsharp mask (NO binarization)."""
    p_low, p_high = np.percentile(gray, (0.5, 99.5))
    if p_high - p_low > 10:
        stretched = (gray.astype(np.float32) - p_low) * (255.0 / (p_high - p_low))
        gray = np.clip(stretched, 0, 255).astype(np.uint8)

    # Mild unsharp mask to crisp thin math glyphs (subscripts, fractions, sqrt).
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(gray, 1.25, blurred, -0.25, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def clean_image(
    src_path: Path,
    color_out_path: Path,
    gray_out_path: Path,
    suppress_ink: bool = True,
) -> Tuple[float, Tuple[int, int]]:
    """Clean one exam image non-destructively.

    Returns (skew_angle_deg, (width, height)).
    """
    bgr = load_exif_oriented_bgr(src_path)

    # Illumination-normalized color copy (keeps pen colors distinct from black toner).
    color_clean = shadow_remove_color(bgr)

    # Grayscale OCR copy: optionally suppress colored pen ink first.
    bgr_for_gray = suppress_colored_ink(bgr) if suppress_ink else bgr
    gray_raw = cv2.cvtColor(bgr_for_gray, cv2.COLOR_BGR2GRAY)
    gray_norm = shadow_remove_channel(gray_raw)

    # Estimate deskew angle from the cleaned grayscale image and apply to both.
    angle = estimate_skew_angle(gray_norm)
    color_clean = rotate_image(color_clean, angle)
    gray_deskew = rotate_image(gray_norm, angle)
    gray_clean = gentle_contrast_and_sharpen(gray_deskew)

    color_out_path.parent.mkdir(parents=True, exist_ok=True)
    gray_out_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(color_out_path), color_clean, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(gray_out_path), gray_clean)

    h, w = gray_clean.shape[:2]
    return angle, (w, h)
