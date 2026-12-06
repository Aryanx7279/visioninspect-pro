"""Local ORB feature matching for component-level verification."""

from __future__ import annotations

import cv2
import numpy as np


def compute_local_orb_score(
    cad_patch_gray: np.ndarray,
    real_patch_gray: np.ndarray,
    patch_mask: np.ndarray | None = None,
) -> float:
    """Compute normalized local ORB correspondence score in [0, 1] between CAD and Real patches."""
    if cad_patch_gray.size == 0 or real_patch_gray.size == 0:
        return 0.0
    if min(cad_patch_gray.shape[:2]) < 24 or min(real_patch_gray.shape[:2]) < 24:
        return 0.0

    orb = cv2.ORB_create(nfeatures=250, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(cad_patch_gray, patch_mask)
    kp2, des2 = orb.detectAndCompute(real_patch_gray, None)
    if des1 is None or des2 is None or len(des1) < 3 or len(des2) < 3:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = 0
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
            good += 1

    denom = max(1, min(len(des1), 25))
    return float(min(1.0, good / denom))
