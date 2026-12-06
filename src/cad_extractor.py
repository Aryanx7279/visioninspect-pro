"""CAD component intelligence engine: deterministic coloring, crops, and annotation."""

from __future__ import annotations

import colorsys
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.mask_processor import ComponentGeometry


def get_deterministic_palette(count: int) -> List[Tuple[int, int, int]]:
    """Generate a deterministic, visually distinct BGR palette using golden-ratio hue stepping."""
    colors: List[Tuple[int, int, int]] = []
    golden_ratio = 0.618033988749895
    for i in range(max(count, 1)):
        hue = (i * golden_ratio) % 1.0
        sat = 0.78 if i % 2 == 0 else 0.92
        val = 0.92 if i % 3 != 0 else 0.78
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors


def render_annotated_cad(
    cad_bgr: np.ndarray,
    components: List[ComponentGeometry],
    min_label_area: int = 450,
    alpha: float = 0.40,
) -> Tuple[np.ndarray, Dict[int, Tuple[int, int, int]]]:
    """Render deterministic color overlays, contours, bounding boxes, and labels on CAD image."""
    canvas = cad_bgr.copy()
    overlay = cad_bgr.copy()
    palette = get_deterministic_palette(max((c.stencil_value for c in components), default=32) + 1)
    color_map: Dict[int, Tuple[int, int, int]] = {}

    for comp in components:
        color = palette[comp.stencil_value % len(palette)]
        color_map[comp.stencil_value] = color
        if comp.is_empty or comp.binary_mask is None:
            continue
        overlay[comp.binary_mask > 0] = color

    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)

    h_img, w_img = canvas.shape[:2]
    font_scale = max(0.42, min(0.8, w_img / 3600.0))
    thickness = max(1, int(round(w_img / 1600.0)))

    for comp in components:
        if comp.is_empty or comp.binary_mask is None:
            continue
        color = color_map[comp.stencil_value]
        if comp.contours:
            cv2.drawContours(canvas, comp.contours, -1, color, max(1, thickness))
        if comp.pixel_area >= min_label_area:
            x, y, w, h = comp.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
            label = f"#{comp.stencil_value} {comp.name[:22]}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            ly = max(th + 6, y - 4)
            cv2.rectangle(canvas, (x, ly - th - 4), (x + tw + 6, ly + 2), (18, 24, 38), -1)
            cv2.putText(
                canvas,
                label,
                (x + 3, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return canvas, color_map


def export_cad_artifacts(
    assembly_id: str,
    cad_bgr: np.ndarray,
    components: List[ComponentGeometry],
    output_root: Path,
    min_crop_area: int = 100,
) -> Dict[str, str]:
    """Save annotated CAD image, component metadata JSON, individual masks, and crops."""
    safe_id = assembly_id.replace("/", "_").replace("\\", "_")
    annotated_dir = output_root / "annotated" / safe_id
    masks_dir = output_root / "metadata" / safe_id / "masks"
    crops_dir = output_root / "metadata" / safe_id / "crops"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    annotated_cad, _ = render_annotated_cad(cad_bgr, components)
    cad_out_path = annotated_dir / "cad_annotated.png"
    cv2.imwrite(str(cad_out_path), annotated_cad)

    meta_list = [c.to_metadata_dict() for c in components]
    meta_path = output_root / "metadata" / safe_id / "cad_components.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"assembly_id": assembly_id, "components": meta_list}, f, indent=2)

    for comp in components:
        if comp.is_empty or comp.binary_mask is None or comp.pixel_area < min_crop_area:
            continue
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in comp.name)
        fname = f"{comp.stencil_value:02d}_{safe_name}.png"
        cv2.imwrite(str(masks_dir / fname), comp.binary_mask)
        x, y, w, h = comp.bbox
        crop = cad_bgr[y : y + h, x : x + w]
        if crop.size > 0:
            cv2.imwrite(str(crops_dir / fname), crop)

    return {
        "cad_annotated": str(cad_out_path),
        "cad_metadata": str(meta_path),
        "masks_dir": str(masks_dir),
        "crops_dir": str(crops_dir),
    }
