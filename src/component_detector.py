"""Hybrid component presence and condition detection engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import DetectionConfig
from src.mask_processor import ComponentGeometry
from src.image_registration import RegistrationResult
from src.feature_matching import compute_local_orb_score
from src.template_matching import compute_edge_template_match
from src.similarity import (
    compute_masked_ssim,
    compute_edge_iou_and_gradient_corr,
    compute_contour_similarity,
)
from src.preprocessing import compute_sharpness


@dataclass
class ComponentDetectionResult:
    """Detailed per-component matching scores, observability, presence, and condition."""

    component_id: int
    name: str
    stencil_value: int
    component_type: str  # washer, fastener, housing, other
    is_observable: bool
    visibility_note: str
    cad_bbox: Tuple[int, int, int, int]
    expected_centroid: Tuple[float, float]
    search_region: Tuple[int, int, int, int]
    observed_bbox: Optional[Tuple[int, int, int, int]]
    observed_centroid: Optional[Tuple[float, float]]
    observed_area: Optional[int]
    observed_orientation_deg: Optional[float]
    scores: Dict[str, float] = field(default_factory=dict)
    combined_score: float = 0.0
    local_sharpness: float = 0.0
    local_entropy: float = 0.0
    status: str = "UNCERTAIN"  # PRESENT, ABSENT, UNCERTAIN, NOT_OBSERVABLE
    condition_status: str = "NOT_APPLICABLE"  # NORMAL, DAMAGED_OR_DEFACED, CONDITION_UNCERTAIN, NOT_APPLICABLE
    heuristic_confidence: float = 0.0
    explanation: str = ""
    recommended_action: str = ""


def _infer_component_type(name: str, area_px: int) -> str:
    nl = name.lower()
    if "washer" in nl:
        return "washer"
    if any(k in nl for k in ("bolt", "nut", "hex", "screw")):
        return "fastener"
    if any(k in nl for k in ("box", "cover", "plate")) or area_px > 50000:
        return "housing"
    return "other"


def _compute_shannon_entropy(gray_patch: np.ndarray) -> float:
    if gray_patch.size == 0:
        return 0.0
    hist = cv2.calcHist([gray_patch], [0], None, [64], [0, 256]).ravel()
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    p = hist / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _compute_washer_ring_metrics(
    real_patch_gray: np.ndarray,
    comp_mask_patch: np.ndarray,
) -> Tuple[float, float]:
    """Evaluate washer presence strictly on its outer annular rim, avoiding inner bolt contamination."""
    mask_u8 = (comp_mask_patch > 0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 0.0

    # Draw only the outer boundary contour (excludes inner hole/bolt)
    outer_rim = np.zeros_like(mask_u8)
    cv2.drawContours(outer_rim, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=4)
    rim_pts = outer_rim > 0
    if rim_pts.sum() < 12:
        return 0.0, 0.0

    blur = cv2.GaussianBlur(real_patch_gray, (3, 3), 0)
    real_edges = cv2.Canny(blur, 30, 100)
    real_edges_dil = cv2.dilate(real_edges, np.ones((5, 5), np.uint8)) > 0
    outer_rim_edge_iou = float((rim_pts & real_edges_dil).sum()) / float(rim_pts.sum())

    # Also measure gradient magnitude inside the washer's annular mask vs flat paint
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    annulus = mask_u8 > 0
    mean_g = float(gmag[annulus].mean()) if annulus.any() else 0.0
    annular_grad_score = float(np.clip(mean_g / 35.0, 0.0, 1.0))
    return float(np.clip(outer_rim_edge_iou, 0.0, 1.0)), annular_grad_score


def _compute_fastener_interior_metrics(
    real_patch_gray: np.ndarray,
    real_patch_bgr: Optional[np.ndarray],
    comp_mask_patch: np.ndarray,
) -> Tuple[float, float, float]:
    """Evaluate eroded fastener core structure (distinguishes bolts from empty holes) and defacement."""
    mask_u8 = (comp_mask_patch > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape[:2]
    k_size = max(7, int(round(min(h, w) * 0.40)) | 1)
    eroded = cv2.erode(mask_u8, np.ones((k_size, k_size), np.uint8))
    core = eroded > 0
    if core.sum() < 25:
        core = mask_u8 > 0
    if core.sum() < 10:
        return 0.0, 0.0, 0.0

    blur = cv2.GaussianBlur(real_patch_gray, (3, 3), 0)
    edges = cv2.Canny(blur, 35, 110) > 0
    edge_density = float((edges & core).sum()) / float(core.sum())

    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    core_grad_mean = float(gmag[core].mean())
    core_std = float(real_patch_gray[core].std())

    # Empty hole has near-zero interior edge density & low gradient mean; real bolt has hex/specular edges
    interior_score = float(np.clip(0.55 * (edge_density / 0.14) + 0.45 * (core_grad_mean / 28.0), 0.0, 1.0))

    # Check color/dark-scribble anomaly for defacement detection (e.g., TestImage3)
    chroma_anom = 0.0
    dark_frac = 0.0
    if real_patch_bgr is not None and real_patch_bgr.shape[:2] == core.shape:
        b = real_patch_bgr[:, :, 0].astype(np.float32)[core]
        g = real_patch_bgr[:, :, 1].astype(np.float32)[core]
        r = real_patch_bgr[:, :, 2].astype(np.float32)[core]
        chroma_anom = float(np.mean(np.abs(r - b)))
        dark_frac = float(np.mean((0.299 * r + 0.587 * g + 0.114 * b) < 95.0))
    else:
        dark_frac = float(np.mean(real_patch_gray[core] < 95.0))

    return interior_score, chroma_anom, dark_frac


def _estimate_observed_geometry(
    real_patch_gray: np.ndarray,
    search_origin: Tuple[int, int],
    template_offset: Tuple[int, int],
    cad_bbox_wh: Tuple[int, int],
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[float, float]], Optional[int], Optional[float]]:
    sx, sy = search_origin
    ox, oy = template_offset
    tw, th = cad_bbox_wh
    patch = real_patch_gray[oy : oy + th, ox : ox + tw]
    if patch.size == 0 or min(patch.shape[:2]) < 8:
        return None, None, None, None

    blur = cv2.GaussianBlur(patch, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 110)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, None, None

    best_c = max(cnts, key=cv2.contourArea)
    area = int(cv2.contourArea(best_c))
    if area < 20:
        return None, None, None, None

    bx, by, bw, bh = cv2.boundingRect(best_c)
    m = cv2.moments(best_c)
    if m["m00"] > 0:
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        mu20 = m["mu20"] / m["m00"]
        mu02 = m["mu02"] / m["m00"]
        mu11 = m["mu11"] / m["m00"]
        orient = float(np.degrees(0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)))
    else:
        cx, cy = bx + bw / 2.0, by + bh / 2.0
        orient = 0.0

    obs_bbox = (int(sx + ox + bx), int(sy + oy + by), int(bw), int(bh))
    obs_centroid = (float(sx + ox + cx), float(sy + oy + cy))
    return obs_bbox, obs_centroid, area, orient


def detect_components(
    cad_gray: np.ndarray,
    cad_edges: np.ndarray,
    components: List[ComponentGeometry],
    reg: RegistrationResult,
    scale_cad: float,
    config: DetectionConfig,
) -> List[ComponentDetectionResult]:
    """Evaluate observability, presence, and condition for every CAD component."""
    results: List[ComponentDetectionResult] = []
    h_img, w_img = cad_gray.shape[:2]

    reg_usable = reg.status in {"GOOD", "ACCEPTABLE"} and reg.warped_real_to_cad is not None
    if reg_usable:
        warped_real_bgr = reg.warped_real_to_cad
        warped_real_gray = cv2.cvtColor(warped_real_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        warped_real_enh = clahe.apply(cv2.GaussianBlur(warped_real_gray, (3, 3), 0))
        warped_real_edges = cv2.Canny(warped_real_enh, 35, 110)
    else:
        warped_real_bgr = None
        warped_real_gray = None
        warped_real_enh = None
        warped_real_edges = None

    for comp in components:
        comp_type = _infer_component_type(comp.name, comp.pixel_area)
        x0, y0, w0, h0 = comp.bbox
        sx = int(round(x0 * scale_cad))
        sy = int(round(y0 * scale_cad))
        sw = max(1, int(round(w0 * scale_cad)))
        sh = max(1, int(round(h0 * scale_cad)))
        cx = comp.centroid[0] * scale_cad
        cy = comp.centroid[1] * scale_cad
        scaled_area = int(round(comp.pixel_area * (scale_cad ** 2)))

        if comp.is_empty or comp.binary_mask is None:
            results.append(
                ComponentDetectionResult(
                    component_id=comp.component_id,
                    name=comp.name,
                    stencil_value=comp.stencil_value,
                    component_type=comp_type,
                    is_observable=False,
                    visibility_note="Empty CAD mask (0 px); component is occluded or out of view in this camera angle.",
                    cad_bbox=(sx, sy, sw, sh),
                    expected_centroid=(cx, cy),
                    search_region=(0, 0, 0, 0),
                    observed_bbox=None,
                    observed_centroid=None,
                    observed_area=None,
                    observed_orientation_deg=None,
                    status="NOT_OBSERVABLE",
                    condition_status="NOT_APPLICABLE",
                    heuristic_confidence=0.0,
                )
            )
            continue

        min_area_scaled = int(round(config.min_inspectable_area_px * (scale_cad ** 2)))
        min_dim_scaled = max(8, int(round(config.min_inspectable_bbox_px * scale_cad)))
        fill_ratio = float(scaled_area) / float(max(1, sw * sh))
        is_sparse_fragment = fill_ratio < 0.08 and scaled_area < 10000
        if scaled_area < max(60, min_area_scaled) or min(sw, sh) < min_dim_scaled or is_sparse_fragment:
            reason_vis = (
                f"Sparse/occluded fragments (fill={fill_ratio:.2%}, area={comp.pixel_area} px) "
                if is_sparse_fragment
                else f"Footprint too small/occluded in this view (area={comp.pixel_area} px, bbox={w0}x{h0} px) "
            )
            results.append(
                ComponentDetectionResult(
                    component_id=comp.component_id,
                    name=comp.name,
                    stencil_value=comp.stencil_value,
                    component_type=comp_type,
                    is_observable=False,
                    visibility_note=reason_vis + "— cannot be reliably inspected from this 2D viewpoint.",
                    cad_bbox=(sx, sy, sw, sh),
                    expected_centroid=(cx, cy),
                    search_region=(sx, sy, sw, sh),
                    observed_bbox=None,
                    observed_centroid=None,
                    observed_area=None,
                    observed_orientation_deg=None,
                    status="NOT_OBSERVABLE",
                    condition_status="NOT_APPLICABLE",
                    heuristic_confidence=0.0,
                )
            )
            continue

        if not reg_usable or warped_real_enh is None or warped_real_edges is None:
            results.append(
                ComponentDetectionResult(
                    component_id=comp.component_id,
                    name=comp.name,
                    stencil_value=comp.stencil_value,
                    component_type=comp_type,
                    is_observable=False,
                    visibility_note=f"Registration status '{reg.status}' is unreliable for projection.",
                    cad_bbox=(sx, sy, sw, sh),
                    expected_centroid=(cx, cy),
                    search_region=(sx, sy, sw, sh),
                    observed_bbox=None,
                    observed_centroid=None,
                    observed_area=None,
                    observed_orientation_deg=None,
                    status="UNCERTAIN",
                    condition_status="CONDITION_UNCERTAIN",
                    heuristic_confidence=0.0,
                )
            )
            continue

        margin_x = max(config.search_margin_min_px, int(round(sw * config.search_margin_ratio)))
        margin_y = max(config.search_margin_min_px, int(round(sh * config.search_margin_ratio)))
        rx1 = max(0, sx - margin_x)
        ry1 = max(0, sy - margin_y)
        rx2 = min(w_img, sx + sw + margin_x)
        ry2 = min(h_img, sy + sh + margin_y)
        search_reg = (rx1, ry1, rx2 - rx1, ry2 - ry1)

        cx1, cy1 = max(0, sx), max(0, sy)
        cx2, cy2 = min(w_img, sx + sw), min(h_img, sy + sh)
        cw, ch = cx2 - cx1, cy2 - cy1

        comp_mask_scaled = cv2.resize(comp.binary_mask, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
        cad_mask_patch = comp_mask_scaled[cy1:cy2, cx1:cx2]
        cad_gray_patch = cad_gray[cy1:cy2, cx1:cx2]
        cad_edge_patch = cad_edges[cy1:cy2, cx1:cx2]

        real_search_gray = warped_real_enh[ry1:ry2, rx1:rx2]
        real_search_edges = warped_real_edges[ry1:ry2, rx1:rx2]

        tmpl_score, (off_x, off_y) = compute_edge_template_match(cad_edge_patch, real_search_edges)
        if off_y + ch <= real_search_gray.shape[0] and off_x + cw <= real_search_gray.shape[1]:
            real_aligned_patch = real_search_gray[off_y : off_y + ch, off_x : off_x + cw]
            real_aligned_raw = warped_real_gray[ry1 + off_y : ry1 + off_y + ch, rx1 + off_x : rx1 + off_x + cw]
            real_aligned_bgr = warped_real_bgr[ry1 + off_y : ry1 + off_y + ch, rx1 + off_x : rx1 + off_x + cw] if warped_real_bgr is not None else None
        else:
            real_aligned_patch = warped_real_enh[cy1:cy2, cx1:cx2]
            real_aligned_raw = warped_real_gray[cy1:cy2, cx1:cx2]
            real_aligned_bgr = warped_real_bgr[cy1:cy2, cx1:cx2] if warped_real_bgr is not None else None
            off_x, off_y = cx1 - rx1, cy1 - ry1

        real_exact_patch = warped_real_enh[cy1:cy2, cx1:cx2]
        real_exact_raw = warped_real_gray[cy1:cy2, cx1:cx2]
        real_exact_bgr = warped_real_bgr[cy1:cy2, cx1:cx2] if warped_real_bgr is not None else None

        local_sharp = compute_sharpness(real_aligned_patch)
        local_ent = _compute_shannon_entropy(real_aligned_patch)

        edge_iou_a, grad_corr_a = compute_edge_iou_and_gradient_corr(cad_gray_patch, real_aligned_patch, cad_mask_patch)
        edge_iou_e, grad_corr_e = compute_edge_iou_and_gradient_corr(cad_gray_patch, real_exact_patch, cad_mask_patch)
        edge_iou = max(edge_iou_a, edge_iou_e)
        grad_corr = max(grad_corr_a, grad_corr_e)

        orb_score = compute_local_orb_score(cad_gray_patch, real_search_gray, cad_mask_patch)
        ssim_score = max(
            compute_masked_ssim(cad_gray_patch, real_aligned_patch),
            compute_masked_ssim(cad_gray_patch, real_exact_patch),
        )
        contour_score = max(
            compute_contour_similarity(cad_mask_patch, real_aligned_patch),
            compute_contour_similarity(cad_mask_patch, real_exact_patch),
        )

        # Component-specific cues
        rim_iou, annular_grad = 0.0, 0.0
        interior_score, chroma_anom, dark_frac = 0.0, 0.0, 0.0

        if comp_type == "washer":
            rim_a, ag_a = _compute_washer_ring_metrics(real_aligned_raw, cad_mask_patch)
            rim_e, ag_e = _compute_washer_ring_metrics(real_exact_raw, cad_mask_patch)
            rim_iou = max(rim_a, rim_e)
            annular_grad = max(ag_a, ag_e)
            combined = 0.55 * rim_iou + 0.30 * annular_grad + 0.15 * ssim_score
        elif comp_type == "fastener":
            int_a, ch_a, dk_a = _compute_fastener_interior_metrics(real_aligned_raw, real_aligned_bgr, cad_mask_patch)
            int_e, ch_e, dk_e = _compute_fastener_interior_metrics(real_exact_raw, real_exact_bgr, cad_mask_patch)
            if int_e >= int_a:
                interior_score, chroma_anom, dark_frac = int_e, ch_e, dk_e
            else:
                interior_score, chroma_anom, dark_frac = int_a, ch_a, dk_a
            combined = (
                0.40 * edge_iou
                + 0.35 * interior_score
                + 0.15 * ssim_score
                + 0.10 * tmpl_score
            )
        else:
            w_map = config.weights
            w_sum = sum(w_map.values()) or 1.0
            combined = (
                w_map.get("edge_iou", 0.50) * edge_iou
                + w_map.get("ssim", 0.20) * ssim_score
                + w_map.get("template_match", 0.15) * tmpl_score
                + w_map.get("gradient_corr", 0.10) * grad_corr
                + w_map.get("contour_sim", 0.05) * contour_score
            ) / w_sum

        scores = {
            "edge_iou": round(edge_iou, 4),
            "gradient_corr": round(grad_corr, 4),
            "template_match": round(tmpl_score, 4),
            "orb_local": round(orb_score, 4),
            "ssim": round(ssim_score, 4),
            "contour_sim": round(contour_score, 4),
            "washer_rim_iou": round(rim_iou, 4),
            "annular_grad": round(annular_grad, 4),
            "fastener_interior": round(interior_score, 4),
            "interior_chroma_anomaly": round(chroma_anom, 2),
            "interior_dark_fraction": round(dark_frac, 3),
        }

        obs_bbox, obs_centroid, obs_area, obs_orient = _estimate_observed_geometry(
            real_search_gray, (rx1, ry1), (off_x, off_y), (cw, ch)
        )

        vis_note = f"Observable {comp_type} in projected CAD region."
        if local_sharp < config.min_sharpness_laplacian and local_ent < config.occlusion_entropy_min:
            vis_note = f"Low local sharpness ({local_sharp:.1f}) and entropy ({local_ent:.2f}); possible blur or uniform occlusion."

        results.append(
            ComponentDetectionResult(
                component_id=comp.component_id,
                name=comp.name,
                stencil_value=comp.stencil_value,
                component_type=comp_type,
                is_observable=True,
                visibility_note=vis_note,
                cad_bbox=(cx1, cy1, cw, ch),
                expected_centroid=(cx, cy),
                search_region=search_reg,
                observed_bbox=obs_bbox,
                observed_centroid=obs_centroid,
                observed_area=obs_area,
                observed_orientation_deg=obs_orient,
                scores=scores,
                combined_score=round(float(combined), 4),
                local_sharpness=round(local_sharp, 2),
                local_entropy=round(local_ent, 2),
            )
        )

    return results
