"""Normalized cross-correlation template matching on gradient/edge representations."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_edge_template_match(
    cad_patch_edges: np.ndarray,
    real_search_edges: np.ndarray,
) -> Tuple[float, Tuple[int, int]]:
    """Run normalized cross-correlation of CAD edge template inside Real search region.

    Returns (best_score in [0, 1], (dx_offset, dy_offset) relative to search region top-left).
    """
    th, tw = cad_patch_edges.shape[:2]
    sh, sw = real_search_edges.shape[:2]
    if th < 8 or tw < 8 or sh < th or sw < tw:
        return 0.0, (0, 0)

    # Smooth edges slightly so sub-pixel shifts still correlate
    t_f = cv2.GaussianBlur(cad_patch_edges.astype(np.float32), (5, 5), 0)
    s_f = cv2.GaussianBlur(real_search_edges.astype(np.float32), (5, 5), 0)

    if float(t_f.std()) < 1e-4 or float(s_f.std()) < 1e-4:
        return 0.0, (0, 0)

    res = cv2.matchTemplate(s_f, t_f, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(np.clip(max_val, 0.0, 1.0))
    return score, (int(max_loc[0]), int(max_loc[1]))
