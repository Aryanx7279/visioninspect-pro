"""Difference heatmap generation for CAD-to-Real registered comparison."""

from __future__ import annotations

import cv2
import numpy as np


def generate_difference_heatmap(
    cad_gray: np.ndarray,
    warped_real_bgr: np.ndarray,
    cad_fg_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Generate a structural/gradient difference heatmap between CAD and registered Real.

    Uses CLAHE-normalized gradient magnitude differences rather than raw RGB differences
    so that uniform color/illumination shifts do not dominate structural discrepancies.
    Returns (heatmap_bgr, mean_normalized_diff).
    """
    real_gray = cv2.cvtColor(warped_real_bgr, cv2.COLOR_BGR2GRAY)
    if real_gray.shape != cad_gray.shape:
        real_gray = cv2.resize(real_gray, (cad_gray.shape[1], cad_gray.shape[0]))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    c_enh = clahe.apply(cv2.GaussianBlur(cad_gray, (5, 5), 0))
    r_enh = clahe.apply(cv2.GaussianBlur(real_gray, (5, 5), 0))

    def _grad_mag(img: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        m = cv2.GaussianBlur(cv2.magnitude(gx, gy), (9, 9), 0)
        mx = float(m.max())
        return (m / mx) if mx > 1e-6 else m

    g_cad = _grad_mag(c_enh)
    g_real = _grad_mag(r_enh)
    diff = np.abs(g_cad - g_real)

    if cad_fg_mask is not None:
        fg = cad_fg_mask
        if fg.shape[:2] != diff.shape[:2]:
            fg = cv2.resize(fg, (diff.shape[1], diff.shape[0]), interpolation=cv2.INTER_NEAREST)
        diff = diff * (fg > 0).astype(np.float32)
        mean_diff = float(diff[fg > 0].mean()) if (fg > 0).any() else 0.0
    else:
        mean_diff = float(diff.mean())

    diff_u8 = np.clip(diff * 255.0 / max(float(diff.max()), 1e-5), 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(diff_u8, cv2.COLORMAP_TURBO)
    blended = cv2.addWeighted(warped_real_bgr, 0.45, heatmap_color, 0.55, 0)
    return blended, mean_diff
