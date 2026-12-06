"""Intelligent CAD-to-Real image registration with multi-diagnostic quality assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import cv2
import numpy as np

from config.settings import RegistrationConfig


@dataclass
class RegistrationResult:
    """Complete registration output and multi-diagnostic quality metrics."""

    status: str  # GOOD, ACCEPTABLE, POOR, FAILED
    method_used: str
    homography: Optional[np.ndarray]  # 3x3 CAD -> Real
    inv_homography: Optional[np.ndarray]  # 3x3 Real -> CAD
    warped_real_to_cad: Optional[np.ndarray]  # Real warped into CAD coordinate frame
    warped_cad_to_real: Optional[np.ndarray]  # CAD warped into Real coordinate frame
    cad_keypoints_count: int = 0
    real_keypoints_count: int = 0
    good_match_count: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    reprojection_error: float = float("inf")
    ecc_converged: bool = False
    ecc_correlation: float = 0.0
    mean_edge_residual_px: float = float("inf")
    orb_matching_status: str = "INSUFFICIENT"
    visual_overlay_assessment: str = "Not evaluated"
    registration_rationale: str = ""
    surface_note: str = (
        "Global 2D homography approximates planar front/cover surfaces; "
        "3D depth-offset faces may retain local parallax residuals."
    )
    diagnostic_image: Optional[np.ndarray] = field(default=None, repr=False)
    notes: List[str] = field(default_factory=list)


def _is_homography_plausible(
    H: Optional[np.ndarray], src_shape: Tuple[int, int], dst_shape: Tuple[int, int]
) -> Tuple[bool, str]:
    """Check geometric sanity of a 3x3 homography (determinant, scale, perspective)."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False, "Homography matrix is null or non-finite."
    if abs(H[2, 2]) < 1e-8:
        return False, "Degenerate homography H[2,2] near zero."
    Hn = H / H[2, 2]
    det = float(np.linalg.det(Hn[:2, :2]))
    if det <= 0.15 or det >= 6.0:
        return False, f"Implausible scale/reflection determinant ({det:.3f})."
    if abs(Hn[2, 0]) > 0.0025 or abs(Hn[2, 1]) > 0.0025:
        return False, "Extreme perspective warp detected."
    h, w = src_shape
    corners = np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(corners, Hn).reshape(-1, 2)
    area = cv2.contourArea(warped.astype(np.float32))
    if area < 0.05 * (dst_shape[0] * dst_shape[1]):
        return False, "Warped CAD footprint collapsed."
    return True, "OK"


def _compute_gradient_map(gray: np.ndarray) -> np.ndarray:
    """Compute smoothed gradient magnitude map (domain-invariant across CAD/Real colors)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.GaussianBlur(mag, (11, 11), 0)
    max_v = float(mag.max())
    if max_v > 1e-6:
        mag = mag / max_v
    return mag.astype(np.float32)


def _compute_edge_residual(
    cad_gray: np.ndarray,
    warped_real_gray: np.ndarray,
    cad_fg_mask: Optional[np.ndarray],
) -> float:
    """Compute mean Chamfer distance (px) from CAD foreground edges to nearest Real edges."""
    cad_edges = cv2.Canny(cv2.GaussianBlur(cad_gray, (3, 3), 0), 40, 120)
    real_edges = cv2.Canny(cv2.GaussianBlur(warped_real_gray, (3, 3), 0), 40, 120)
    if cad_fg_mask is not None:
        cad_edges = cv2.bitwise_and(cad_edges, cad_edges, mask=(cad_fg_mask > 0).astype(np.uint8) * 255)
    if cv2.countNonZero(cad_edges) < 20 or cv2.countNonZero(real_edges) < 20:
        return float("inf")
    inv_real = np.where(real_edges > 0, 0, 255).astype(np.uint8)
    dist_map = cv2.distanceTransform(inv_real, cv2.DIST_L2, 3)
    vals = dist_map[cad_edges > 0]
    return float(np.mean(vals)) if vals.size > 0 else float("inf")


def _try_feature_ransac(
    detector_name: str,
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    mask_cad: Optional[np.ndarray],
    config: RegistrationConfig,
) -> Tuple[Optional[np.ndarray], int, int, int, int, float, float, object, object, list, Optional[np.ndarray]]:
    """Run ORB or SIFT + BFMatcher + Lowe ratio + RANSAC homography."""
    if detector_name == "SIFT":
        if not hasattr(cv2, "SIFT_create"):
            return None, 0, 0, 0, 0, 0.0, float("inf"), None, None, [], None
        det = cv2.SIFT_create(nfeatures=config.orb_n_features)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=config.orb_n_features, fastThreshold=12)
        norm = cv2.NORM_HAMMING

    kp_cad, des_cad = det.detectAndCompute(cad_gray, mask_cad)
    kp_real, des_real = det.detectAndCompute(real_gray, None)
    n_kp_cad = len(kp_cad) if kp_cad else 0
    n_kp_real = len(kp_real) if kp_real else 0

    good_matches = []
    if des_cad is not None and des_real is not None and len(des_cad) >= 4 and len(des_real) >= 4:
        bf = cv2.BFMatcher(norm, crossCheck=False)
        raw_matches = bf.knnMatch(des_cad, des_real, k=2)
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < config.lowe_ratio * n.distance:
                    good_matches.append(m)

    if len(good_matches) < config.min_good_matches:
        return None, n_kp_cad, n_kp_real, len(good_matches), 0, 0.0, float("inf"), kp_cad, kp_real, good_matches, None

    src_pts = np.float32([kp_cad[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_real[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H_cand, mask_r = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, config.ransac_reproj_thresh)
    ok, _ = _is_homography_plausible(H_cand, cad_gray.shape[:2], real_gray.shape[:2])
    if not ok or mask_r is None:
        return None, n_kp_cad, n_kp_real, len(good_matches), 0, 0.0, float("inf"), kp_cad, kp_real, good_matches, None

    inlier_mask = mask_r.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    ratio = float(inliers) / float(len(good_matches))
    reproj = float("inf")
    if inliers >= 4:
        proj = cv2.perspectiveTransform(src_pts[inlier_mask], H_cand)
        errs = np.linalg.norm(proj.reshape(-1, 2) - dst_pts[inlier_mask].reshape(-1, 2), axis=1)
        reproj = float(np.mean(errs))
    return H_cand, n_kp_cad, n_kp_real, len(good_matches), inliers, ratio, reproj, kp_cad, kp_real, good_matches, inlier_mask


def _try_ecc_alignment(
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    cad_mask: Optional[np.ndarray],
    init_warp: Optional[np.ndarray],
    config: RegistrationConfig,
) -> Tuple[Optional[np.ndarray], float, bool]:
    """Run ECC alignment on smoothed gradient maps (robust to CAD-vs-Real color differences)."""
    cad_grad = _compute_gradient_map(cad_gray)
    real_grad = _compute_gradient_map(real_gray)

    warp = np.eye(3, 3, dtype=np.float32) if init_warp is None else init_warp.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.ecc_iterations, config.ecc_eps)
    input_mask = None
    if cad_mask is not None:
        kernel = np.ones((15, 15), np.uint8)
        input_mask = cv2.dilate((cad_mask > 0).astype(np.uint8) * 255, kernel)

    try:
        cc, refined_warp = cv2.findTransformECC(
            templateImage=cad_grad,
            inputImage=real_grad,
            warpMatrix=warp,
            motionType=cv2.MOTION_HOMOGRAPHY,
            criteria=criteria,
            inputMask=input_mask,
            gaussFiltSize=5,
        )
        return refined_warp.astype(np.float64), float(cc), True
    except cv2.error:
        try:
            warp_aff = warp[:2, :].copy()
            cc, refined_aff = cv2.findTransformECC(
                templateImage=cad_grad,
                inputImage=real_grad,
                warpMatrix=warp_aff,
                motionType=cv2.MOTION_AFFINE,
                criteria=criteria,
                inputMask=input_mask,
                gaussFiltSize=5,
            )
            H_aff = np.vstack([refined_aff.astype(np.float64), [0.0, 0.0, 1.0]])
            return H_aff, float(cc), True
        except cv2.error:
            return None, 0.0, False


def register_cad_to_real(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_gray: np.ndarray,
    real_gray: np.ndarray,
    cad_fg_mask: Optional[np.ndarray],
    config: RegistrationConfig,
) -> RegistrationResult:
    """Register CAD and Real images using ORB/SIFT+RANSAC and/or gradient-domain ECC."""
    h_cad, w_cad = cad_gray.shape[:2]
    h_real, w_real = real_gray.shape[:2]
    notes: List[str] = []

    mask_feat = None
    if config.mask_cad_foreground and cad_fg_mask is not None:
        mask_feat = cv2.dilate((cad_fg_mask > 0).astype(np.uint8) * 255, np.ones((21, 21), np.uint8))

    (
        H_feat,
        n_kp_cad,
        n_kp_real,
        n_good,
        inlier_count,
        inlier_ratio,
        reproj_err,
        kp_cad,
        kp_real,
        good_matches,
        inlier_mask_arr,
    ) = _try_feature_ransac("ORB", cad_gray, real_gray, mask_feat, config)

    feat_label = "ORB"
    if (H_feat is None or inlier_count < config.min_inliers) and config.method in {"AUTO", "ORB_PLUS_ECC"}:
        sift_res = _try_feature_ransac("SIFT", cad_gray, real_gray, mask_feat, config)
        if sift_res[0] is not None and sift_res[4] >= config.min_inliers:
            (
                H_feat,
                n_kp_cad,
                n_kp_real,
                n_good,
                inlier_count,
                inlier_ratio,
                reproj_err,
                kp_cad,
                kp_real,
                good_matches,
                inlier_mask_arr,
            ) = sift_res
            feat_label = "SIFT"
            notes.append(f"ORB insufficient; SIFT+RANSAC found {inlier_count} inliers (reproj={reproj_err:.2f} px).")
        else:
            notes.append(
                f"Feature matching insufficient (ORB good={n_good}, inliers={inlier_count}; "
                f"SIFT inliers={sift_res[4]}) due to CAD-vs-Real material/color domain gap."
            )

    H_final: Optional[np.ndarray] = None
    ecc_cc = 0.0
    ecc_conv = False
    method_used = config.method
    feat_usable = H_feat is not None and inlier_count >= config.min_inliers

    if config.method == "ORB_HOMOGRAPHY":
        H_final = H_feat if feat_usable else None
        method_used = f"{feat_label}_HOMOGRAPHY"
    elif config.method == "ECC":
        init_w = np.eye(3, dtype=np.float32) if (h_cad == h_real and w_cad == w_real) else None
        H_ecc, ecc_cc, ecc_conv = _try_ecc_alignment(cad_gray, real_gray, cad_fg_mask, init_w, config)
        if H_ecc is not None:
            ok, reason = _is_homography_plausible(H_ecc, (h_cad, w_cad), (h_real, w_real))
            if ok:
                H_final = H_ecc
            else:
                notes.append(f"ECC homography rejected: {reason}")
        method_used = "ECC"
    else:
        if feat_usable:
            H_final = H_feat
            method_used = f"{feat_label}_HOMOGRAPHY"
            if config.enable_ecc_refinement and h_cad == h_real and w_cad == w_real:
                H_ecc, ecc_cc, ecc_conv = _try_ecc_alignment(cad_gray, real_gray, cad_fg_mask, H_feat, config)
                if H_ecc is not None and ecc_cc > 0.35:
                    ok, _ = _is_homography_plausible(H_ecc, (h_cad, w_cad), (h_real, w_real))
                    if ok:
                        H_final = H_ecc
                        method_used = f"{feat_label}_PLUS_ECC"
                        notes.append(f"ECC refined {feat_label} homography (gradient CC={ecc_cc:.3f}).")
        else:
            init_w = np.eye(3, dtype=np.float32) if (h_cad == h_real and w_cad == w_real) else None
            H_ecc, ecc_cc, ecc_conv = _try_ecc_alignment(cad_gray, real_gray, cad_fg_mask, init_w, config)
            if H_ecc is not None:
                ok, reason = _is_homography_plausible(H_ecc, (h_cad, w_cad), (h_real, w_real))
                if ok and ecc_cc >= 0.25:
                    H_final = H_ecc
                    method_used = "ECC_GRADIENT_FALLBACK"
                    notes.append(f"Used gradient-domain ECC fallback (converged={ecc_conv}, CC={ecc_cc:.3f}).")
                else:
                    notes.append(f"ECC fallback insufficient (CC={ecc_cc:.3f}, valid={ok}: {reason}).")

    if H_final is None:
        notes.append("Registration FAILED: no geometrically valid transformation found.")
        diag = _build_diagnostic_matches_image(cad_bgr, real_bgr, kp_cad, kp_real, good_matches, inlier_mask_arr)
        return RegistrationResult(
            status="FAILED",
            method_used=method_used,
            homography=None,
            inv_homography=None,
            warped_real_to_cad=None,
            warped_cad_to_real=None,
            cad_keypoints_count=n_kp_cad,
            real_keypoints_count=n_kp_real,
            good_match_count=n_good,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            reprojection_error=reproj_err,
            ecc_converged=ecc_conv,
            ecc_correlation=ecc_cc,
            mean_edge_residual_px=float("inf"),
            diagnostic_image=diag,
            notes=notes,
        )

    inv_H = np.linalg.inv(H_final)
    warped_real_to_cad = cv2.warpPerspective(real_bgr, inv_H, (w_cad, h_cad))
    warped_cad_to_real = cv2.warpPerspective(cad_bgr, H_final, (w_real, h_real))
    warped_real_gray = cv2.cvtColor(warped_real_to_cad, cv2.COLOR_BGR2GRAY)

    if ecc_cc == 0.0:
        g1 = _compute_gradient_map(cad_gray)
        g2 = _compute_gradient_map(warped_real_gray)
        if cad_fg_mask is not None and (cad_fg_mask > 0).sum() > 100:
            m = cad_fg_mask > 0
            ecc_cc = float(np.corrcoef(g1[m], g2[m])[0, 1])
        else:
            ecc_cc = float(np.corrcoef(g1.ravel(), g2.ravel())[0, 1])
        if np.isnan(ecc_cc):
            ecc_cc = 0.0

    edge_residual_px = _compute_edge_residual(cad_gray, warped_real_gray, cad_fg_mask)
    notes.append(f"Foreground Chamfer edge residual: {edge_residual_px:.2f} px.")

    orb_status = "SUCCESS" if (feat_usable and feat_label == "ORB") else ("SIFT_FALLBACK" if feat_usable else "INSUFFICIENT")
    if edge_residual_px <= 3.5:
        vis_assess = f"Tight planar edge alignment ({edge_residual_px:.2f} px Chamfer residual)."
    elif edge_residual_px <= 8.5:
        vis_assess = f"Moderate alignment ({edge_residual_px:.2f} px Chamfer residual; local 3D parallax present)."
    else:
        vis_assess = f"High residual ({edge_residual_px:.2f} px); alignment degraded."

    if feat_usable and inlier_ratio >= config.min_inlier_ratio_good and reproj_err <= config.max_reproj_error_good and edge_residual_px <= 5.5:
        status = "GOOD"
        rationale = f"{feat_label}+RANSAC verified ({inlier_count} inliers, reproj={reproj_err:.2f} px, edge_res={edge_residual_px:.2f} px)."
    elif ecc_conv and ecc_cc >= 0.60 and edge_residual_px <= 3.5:
        status = "GOOD"
        rationale = (
            f"ORB/SIFT RANSAC yielded {inlier_count} inliers; gradient-domain ECC converged "
            f"(CC={ecc_cc:.3f}) with tight foreground edge residual ({edge_residual_px:.2f} px)."
        )
    elif (feat_usable and inlier_ratio >= config.min_inlier_ratio_acceptable) or (ecc_cc >= 0.34 and edge_residual_px <= 9.0):
        status = "ACCEPTABLE"
        rationale = (
            f"ORB/SIFT RANSAC yielded {inlier_count} inliers; ECC converged={ecc_conv} (CC={ecc_cc:.3f}), "
            f"but foreground edge residual is {edge_residual_px:.2f} px (>3.5 px), so graded ACCEPTABLE."
        )
    elif ecc_cc >= 0.22:
        status = "POOR"
        rationale = f"Weak alignment evidence (inliers={inlier_count}, CC={ecc_cc:.3f}, residual={edge_residual_px:.2f} px)."
    else:
        status = "FAILED"
        rationale = "Insufficient geometric or gradient correspondence."

    diag = _build_diagnostic_matches_image(cad_bgr, real_bgr, kp_cad, kp_real, good_matches, inlier_mask_arr)

    return RegistrationResult(
        status=status,
        method_used=method_used,
        homography=H_final,
        inv_homography=inv_H,
        warped_real_to_cad=warped_real_to_cad,
        warped_cad_to_real=warped_cad_to_real,
        cad_keypoints_count=n_kp_cad,
        real_keypoints_count=n_kp_real,
        good_match_count=n_good,
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        reprojection_error=reproj_err,
        ecc_converged=ecc_conv,
        ecc_correlation=ecc_cc,
        mean_edge_residual_px=edge_residual_px,
        orb_matching_status=orb_status,
        visual_overlay_assessment=vis_assess,
        registration_rationale=rationale,
        diagnostic_image=diag,
        notes=notes,
    )


def _build_diagnostic_matches_image(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    kp_cad,
    kp_real,
    good_matches,
    inlier_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Create side-by-side feature match visualization (inliers in green, outliers in red)."""
    if not kp_cad or not kp_real or not good_matches:
        h = max(cad_bgr.shape[0], real_bgr.shape[0])
        c1 = cv2.resize(cad_bgr, (int(cad_bgr.shape[1] * h / cad_bgr.shape[0]), h))
        c2 = cv2.resize(real_bgr, (int(real_bgr.shape[1] * h / real_bgr.shape[0]), h))
        return np.hstack([c1, c2])

    matches_mask = inlier_mask.astype(int).tolist() if inlier_mask is not None else None
    return cv2.drawMatches(
        cad_bgr,
        kp_cad,
        real_bgr,
        kp_real,
        good_matches[:120],
        None,
        matchColor=(0, 220, 120),
        singlePointColor=(120, 140, 160),
        matchesMask=matches_mask[:120] if matches_mask else None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
