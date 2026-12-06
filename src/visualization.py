"""Visual inspection annotation, defect evidence cards, and combined multi-panel rendering."""

from __future__ import annotations

from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

from src.component_detector import ComponentDetectionResult
from src.deviation_analyzer import ComponentDeviation


STATUS_COLORS_BGR = {
    "PRESENT": (80, 210, 90),             # Green
    "ABSENT": (60, 60, 240),              # Red
    "UNCERTAIN": (50, 210, 245),          # Yellow
    "NOT_OBSERVABLE": (140, 145, 155),    # Gray
    "DAMAGED_OR_DEFACED": (245, 160, 45), # Blue
}


def _place_non_overlapping_label(
    occupied: List[Tuple[int, int, int, int]],
    x: int,
    y: int,
    tw: int,
    th: int,
    img_h: int,
) -> int:
    """Adjust label baseline y to avoid overlapping previously drawn labels."""
    ly = max(th + 8, y - 4)
    for _ in range(6):
        rect = (x, ly - th - 6, x + tw + 8, ly + 2)
        overlap = any(
            not (rect[2] < ox1 or rect[0] > ox2 or rect[3] < oy1 or rect[1] > oy2)
            for (ox1, oy1, ox2, oy2) in occupied
        )
        if not overlap:
            occupied.append(rect)
            return ly
        ly = min(img_h - 6, ly + th + 12)
    occupied.append((x, ly - th - 6, x + tw + 8, ly + 2))
    return ly


def render_real_annotations(
    warped_real_bgr: np.ndarray,
    detections: List[ComponentDetectionResult],
    deviations: Optional[List[ComponentDeviation]] = None,
    show_present: bool = True,
    show_absent: bool = True,
    show_uncertain: bool = True,
    show_not_observable: bool = False,
    highlight_component_id: Optional[int] = None,
) -> np.ndarray:
    """Annotate the registered Real image with consistent color-coded boxes and readable labels."""
    canvas = warped_real_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    font_scale = max(0.40, min(0.70, w_img / 2300.0))
    thickness = max(1, int(round(w_img / 950.0)))
    occupied: List[Tuple[int, int, int, int]] = []

    for det in detections:
        if det.cad_bbox == (0, 0, 0, 0):
            continue

        if det.status == "PRESENT" and det.condition_status == "DAMAGED_OR_DEFACED":
            vis_status = "DAMAGED_OR_DEFACED"
        else:
            vis_status = det.status

        if vis_status == "PRESENT" and not show_present:
            continue
        if vis_status == "ABSENT" and not show_absent:
            continue
        if vis_status == "UNCERTAIN" and not show_uncertain:
            continue
        if vis_status == "NOT_OBSERVABLE" and not show_not_observable and highlight_component_id != det.component_id:
            continue

        color = STATUS_COLORS_BGR.get(vis_status, (200, 200, 200))
        x, y, w, h = det.cad_bbox
        box_thick = thickness + 2 if highlight_component_id == det.component_id else thickness

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, box_thick)
        if vis_status == "ABSENT":
            cv2.line(canvas, (x, y), (x + w, y + h), color, max(1, box_thick))
            cv2.line(canvas, (x + w, y), (x, y + h), color, max(1, box_thick))

        tag = "DEFACED" if vis_status == "DAMAGED_OR_DEFACED" else vis_status
        label = f"#{det.stencil_value} {det.name[:16]} [{tag}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ly = _place_non_overlapping_label(occupied, x, y, tw, th, h_img)
        cv2.rectangle(canvas, (x, ly - th - 6), (x + tw + 8, ly + 2), (16, 20, 30), -1)
        cv2.putText(
            canvas,
            label,
            (x + 4, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def render_registered_overlay(cad_bgr: np.ndarray, warped_real_bgr: np.ndarray) -> np.ndarray:
    """Create a registered comparison overlay (CAD edges in cyan over Real)."""
    cad_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(cad_gray, (5, 5), 0), 40, 120)
    edges_dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    overlay = warped_real_bgr.copy()
    overlay[edges_dil > 0] = (255, 220, 40)
    return cv2.addWeighted(warped_real_bgr, 0.65, overlay, 0.35, 0)


def render_defect_evidence_board(
    cad_bgr: np.ndarray,
    warped_real_bgr: np.ndarray,
    detections: List[ComponentDetectionResult],
) -> np.ndarray:
    """Create high-readability zoomed CAD vs Real defect evidence cards without name truncation."""
    import textwrap

    flagged = [
        d for d in detections
        if d.status in {"ABSENT", "UNCERTAIN"} or d.condition_status == "DAMAGED_OR_DEFACED"
    ]
    if not flagged:
        board = np.full((180, 1100, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(
            board,
            "No ABSENT, DAMAGED, or UNCERTAIN observable defects flagged.",
            (32, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (80, 210, 90),
            2,
            cv2.LINE_AA,
        )
        return board

    h_img, w_img = cad_bgr.shape[:2]
    crop_sz = 250
    info_w = 640
    total_w = crop_sz * 2 + info_w
    rows: List[np.ndarray] = []

    for det in flagged[:6]:
        x, y, w, h = det.cad_bbox
        pad = max(24, int(0.35 * max(w, h)))
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        cad_crop = cv2.resize(cad_bgr[y1:y2, x1:x2], (crop_sz, crop_sz), interpolation=cv2.INTER_AREA)
        real_crop = cv2.resize(warped_real_bgr[y1:y2, x1:x2], (crop_sz, crop_sz), interpolation=cv2.INTER_AREA)

        vis_st = "DAMAGED_OR_DEFACED" if det.condition_status == "DAMAGED_OR_DEFACED" else det.status
        col = STATUS_COLORS_BGR.get(vis_st, (200, 200, 200))

        info = np.full((crop_sz, info_w, 3), (18, 24, 38), dtype=np.uint8)
        y_cursor = 32
        name_lines = textwrap.wrap(f"#{det.stencil_value} {det.name}", width=38)[:2]
        for nl in name_lines:
            cv2.putText(info, nl, (16, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 255), 2, cv2.LINE_AA)
            y_cursor += 28

        y_cursor += 6
        cv2.putText(
            info,
            f"Presence: {det.status} | Cond: {det.condition_status}",
            (16, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            col,
            2,
            cv2.LINE_AA,
        )
        y_cursor += 30
        cv2.putText(
            info,
            f"Match Score: {det.combined_score:.2f} | Heuristic Conf: {det.heuristic_confidence:.2f}",
            (16, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (215, 225, 240),
            1,
            cv2.LINE_AA,
        )
        y_cursor += 28
        cv2.putText(
            info,
            f"Edge IoU={det.scores.get('edge_iou', 0):.2f} | Rim IoU={det.scores.get('washer_rim_iou', 0):.2f} | "
            f"Int={det.scores.get('fastener_interior', 0):.2f} | SSIM={det.scores.get('ssim', 0):.2f}",
            (16, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (175, 195, 220),
            1,
            cv2.LINE_AA,
        )
        y_cursor += 32
        for al in textwrap.wrap(f"Action: {det.recommended_action}", width=46)[:2]:
            cv2.putText(info, al, (16, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 205, 95), 1, cv2.LINE_AA)
            y_cursor += 24

        row = np.hstack([cad_crop, real_crop, info])
        sep = np.full((8, total_w, 3), (36, 48, 72), dtype=np.uint8)
        rows.extend([row, sep])

    header = np.full((40, total_w, 3), (12, 17, 28), dtype=np.uint8)
    cv2.putText(header, "CAD Expected", (52, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (230, 238, 250), 2, cv2.LINE_AA)
    cv2.putText(header, "Real Observed", (crop_sz + 52, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (230, 238, 250), 2, cv2.LINE_AA)
    cv2.putText(header, "Component Defect Diagnostics", (crop_sz * 2 + 16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (230, 238, 250), 2, cv2.LINE_AA)
    return np.vstack([header] + rows)


def render_combined_inspection_view(
    cad_annotated: np.ndarray,
    real_bgr: np.ndarray,
    registered_overlay: np.ndarray,
    real_annotated: np.ndarray,
    heatmap_bgr: np.ndarray,
) -> np.ndarray:
    """Compose a high-resolution 2x2 + legend industrial inspection board."""
    th, tw = 540, 720

    def _fit(img: np.ndarray, title: str) -> np.ndarray:
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        bar = np.full((38, tw, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(bar, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
        return np.vstack([bar, resized])

    p1 = _fit(cad_annotated, "1. CAD Component Map")
    p2 = _fit(registered_overlay, "2. Registered CAD-Edge / Real Overlay")
    p3 = _fit(real_annotated, "3. Real Assembly Inspection Annotations")
    p4 = _fit(heatmap_bgr, "4. Structural Difference Heatmap (Illum. Normalized)")

    grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])

    footer = np.full((52, grid.shape[1], 3), (14, 18, 28), dtype=np.uint8)
    legend_items = [
        ("PRESENT", STATUS_COLORS_BGR["PRESENT"]),
        ("ABSENT", STATUS_COLORS_BGR["ABSENT"]),
        ("UNCERTAIN", STATUS_COLORS_BGR["UNCERTAIN"]),
        ("NOT_OBSERVABLE", STATUS_COLORS_BGR["NOT_OBSERVABLE"]),
        ("DEFACED", STATUS_COLORS_BGR["DAMAGED_OR_DEFACED"]),
    ]
    x_pos = 20
    for text, col in legend_items:
        cv2.rectangle(footer, (x_pos, 14), (x_pos + 22, 38), col, -1)
        cv2.putText(footer, text, (x_pos + 30, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 235, 245), 2, cv2.LINE_AA)
        x_pos += 275

    return np.vstack([grid, footer])
