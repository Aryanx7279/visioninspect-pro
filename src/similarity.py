"""Structural, edge, gradient, and contour similarity metrics."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_masked_ssim(
    cad_patch_gray: np.ndarray,
    real_patch_gray: np.ndarray,
) -> float:
    """Compute SSIM normalized to [0, 1] between two equal-sized grayscale patches."""
    if cad_patch_gray.shape != real_patch_gray.shape or min(cad_patch_gray.shape[:2]) < 7:
        return 0.0
    win = min(7, min(cad_patch_gray.shape[:2]))
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return 0.0
    val = ssim(cad_patch_gray, real_patch_gray, win_size=win, data_range=255)
    return float(np.clip((val + 1.0) / 2.0, 0.0, 1.0))


def compute_edge_iou_and_gradient_corr(
    cad_patch_gray: np.ndarray,
    real_patch_gray: np.ndarray,
    comp_mask: np.ndarray,
) -> Tuple[float, float]:
    """Compute dilated edge IoU (recall-weighted) and Sobel gradient magnitude correlation.

    Designed specifically for CAD-to-Real domain shift where colors differ completely
    but geometric edges and surface boundaries persist.
    """
    if cad_patch_gray.shape != real_patch_gray.shape or cad_patch_gray.size == 0:
        return 0.0, 0.0

    # Dilate mask slightly to include component boundary edges
    k = np.ones((7, 7), np.uint8)
    roi_mask = cv2.dilate((comp_mask > 0).astype(np.uint8) * 255, k) > 0
    if roi_mask.sum() < 16:
        return 0.0, 0.0

    cad_blur = cv2.GaussianBlur(cad_patch_gray, (3, 3), 0)
    real_blur = cv2.GaussianBlur(real_patch_gray, (3, 3), 0)

    cad_edges = cv2.Canny(cad_blur, 35, 110)
    real_edges = cv2.Canny(real_blur, 35, 110)

    # Dilate real edges by 3 px to tolerate minor 2D registration / 3D parallax offset
    k3 = np.ones((5, 5), np.uint8)
    real_edges_dil = cv2.dilate(real_edges, k3) > 0
    cad_edges_b = (cad_edges > 0) & roi_mask

    cad_edge_cnt = int(cad_edges_b.sum())
    if cad_edge_cnt > 0:
        edge_recall = float((cad_edges_b & real_edges_dil).sum()) / float(cad_edge_cnt)
    else:
        edge_recall = 0.0

    # Gradient magnitude correlation inside ROI
    gx1 = cv2.Sobel(cad_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(cad_blur, cv2.CV_32F, 0, 1, ksize=3)
    g1 = cv2.GaussianBlur(cv2.magnitude(gx1, gy1), (5, 5), 0)[roi_mask]

    gx2 = cv2.Sobel(real_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(real_blur, cv2.CV_32F, 0, 1, ksize=3)
    g2 = cv2.GaussianBlur(cv2.magnitude(gx2, gy2), (5, 5), 0)[roi_mask]

    if g1.std() < 1e-4 or g2.std() < 1e-4:
        grad_corr = 0.0
    else:
        corr = float(np.corrcoef(g1, g2)[0, 1])
        grad_corr = float(np.clip(corr, 0.0, 1.0)) if not np.isnan(corr) else 0.0

    return float(np.clip(edge_recall, 0.0, 1.0)), grad_corr


def compute_contour_similarity(
    cad_comp_mask: np.ndarray,
    real_patch_gray: np.ndarray,
) -> float:
    """Compare dominant contour shape in real patch against CAD component contour via Hu moments."""
    if cad_comp_mask.shape != real_patch_gray.shape or min(cad_comp_mask.shape[:2]) < 12:
        return 0.0

    cad_cnts, _ = cv2.findContours((cad_comp_mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cad_cnts:
        return 0.0
    cad_c = max(cad_cnts, key=cv2.contourArea)
    if cv2.contourArea(cad_c) < 25:
        return 0.0

    blur = cv2.GaussianBlur(real_patch_gray, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    real_cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not real_cnts:
        return 0.0

    best_sim = 0.0
    cad_area = cv2.contourArea(cad_c)
    for rc in sorted(real_cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(rc) < 0.15 * cad_area:
            continue
        dist = cv2.matchShapes(cad_c, rc, cv2.CONTOURS_MATCH_I1, 0.0)
        sim = float(np.exp(-min(dist, 5.0)))
        if sim > best_sim:
            best_sim = sim
    return float(np.clip(best_sim, 0.0, 1.0))
