"""Configurable image preprocessing and sharpness estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from config.settings import PreprocessingConfig


@dataclass
class PreprocessedImage:
    """Container holding original, normalized, enhanced, and edge representations."""

    bgr: np.ndarray
    gray: np.ndarray
    enhanced_gray: np.ndarray
    edges: np.ndarray
    scale_factor: float
    sharpness_laplacian: float


def compute_sharpness(gray: np.ndarray) -> float:
    """Estimate image sharpness via variance of Laplacian."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_aspect_preserving(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """Resize image so max(height, width) <= max_dim while preserving aspect ratio."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image.copy(), 1.0
    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interp), scale


def apply_color_normalization(bgr: np.ndarray) -> np.ndarray:
    """Normalize illumination using LAB L-channel CLAHE while preserving chromaticity."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def preprocess_image(
    bgr: np.ndarray,
    config: PreprocessingConfig,
    foreground_mask: np.ndarray | None = None,
) -> PreprocessedImage:
    """Run configurable preprocessing pipeline on an input BGR image."""
    work_bgr = bgr.copy()
    scale = 1.0
    if config.normalize_resolution:
        work_bgr, scale = resize_aspect_preserving(work_bgr, config.max_dimension)

    if config.color_normalization:
        work_bgr = apply_color_normalization(work_bgr)

    if config.background_suppression and foreground_mask is not None:
        fg = foreground_mask
        if fg.shape[:2] != work_bgr.shape[:2]:
            fg = cv2.resize(fg, (work_bgr.shape[1], work_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        work_bgr = cv2.bitwise_and(work_bgr, work_bgr, mask=(fg > 0).astype(np.uint8) * 255)

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY) if config.grayscale else work_bgr[:, :, 1].copy()
    sharpness = compute_sharpness(gray)

    enhanced = gray.copy()
    if config.gaussian_denoise:
        k = config.gaussian_kernel if config.gaussian_kernel % 2 == 1 else config.gaussian_kernel + 1
        enhanced = cv2.GaussianBlur(enhanced, (k, k), 0)

    if config.clahe_enhance:
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=(config.clahe_tile_grid, config.clahe_tile_grid),
        )
        enhanced = clahe.apply(enhanced)

    if config.edge_detection:
        edges = cv2.Canny(enhanced, config.canny_low, config.canny_high)
    else:
        gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        edges = np.clip(mag, 0, 255).astype(np.uint8)

    return PreprocessedImage(
        bgr=work_bgr,
        gray=gray,
        enhanced_gray=enhanced,
        edges=edges,
        scale_factor=scale,
        sharpness_laplacian=sharpness,
    )
