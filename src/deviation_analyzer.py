"""2D image-space component deviation analysis (extension module)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from config.settings import DeviationConfig
from src.component_detector import ComponentDetectionResult
from src.mask_processor import ComponentGeometry


@dataclass
class ComponentDeviation:
    """Image-space 2D geometric deviation metrics for a single component."""

    component_id: int
    name: str
    expected_centroid: tuple[float, float]
    observed_centroid: Optional[tuple[float, float]]
    dx_px: Optional[float]
    dy_px: Optional[float]
    euclidean_shift_px: Optional[float]
    width_diff_px: Optional[float]
    height_diff_px: Optional[float]
    relative_area_diff_pct: Optional[float]
    orientation_diff_deg: Optional[float]
    deviation_status: str  # WITHIN THRESHOLD, DEVIATION DETECTED, NOT MEASURABLE, MANUAL REVIEW
    measurement_unit: str = "image_pixels (uncalibrated 2D)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "name": self.name,
            "expected_centroid": [round(self.expected_centroid[0], 1), round(self.expected_centroid[1], 1)],
            "observed_centroid": (
                [round(self.observed_centroid[0], 1), round(self.observed_centroid[1], 1)]
                if self.observed_centroid
                else None
            ),
            "dx_px": round(self.dx_px, 2) if self.dx_px is not None else None,
            "dy_px": round(self.dy_px, 2) if self.dy_px is not None else None,
            "euclidean_shift_px": round(self.euclidean_shift_px, 2) if self.euclidean_shift_px is not None else None,
            "width_diff_px": round(self.width_diff_px, 2) if self.width_diff_px is not None else None,
            "height_diff_px": round(self.height_diff_px, 2) if self.height_diff_px is not None else None,
            "relative_area_diff_pct": round(self.relative_area_diff_pct, 2) if self.relative_area_diff_pct is not None else None,
            "orientation_diff_deg": round(self.orientation_diff_deg, 2) if self.orientation_diff_deg is not None else None,
            "deviation_status": self.deviation_status,
            "measurement_unit": self.measurement_unit,
        }


def analyze_deviations(
    detections: List[ComponentDetectionResult],
    cad_components: List[ComponentGeometry],
    scale_cad: float,
    config: DeviationConfig,
) -> List[ComponentDeviation]:
    """Compute image-space 2D centroid, size, area, and orientation deviations."""
    comp_map = {c.component_id: c for c in cad_components}
    deviations: List[ComponentDeviation] = []

    for det in detections:
        if det.status != "PRESENT" or det.observed_centroid is None or det.observed_bbox is None:
            status = "NOT MEASURABLE" if det.status in {"ABSENT", "UNCERTAIN"} else "MANUAL REVIEW"
            deviations.append(
                ComponentDeviation(
                    component_id=det.component_id,
                    name=det.name,
                    expected_centroid=det.expected_centroid,
                    observed_centroid=det.observed_centroid,
                    dx_px=None,
                    dy_px=None,
                    euclidean_shift_px=None,
                    width_diff_px=None,
                    height_diff_px=None,
                    relative_area_diff_pct=None,
                    orientation_diff_deg=None,
                    deviation_status=status,
                )
            )
            continue

        dx = det.observed_centroid[0] - det.expected_centroid[0]
        dy = det.observed_centroid[1] - det.expected_centroid[1]
        shift = float((dx ** 2 + dy ** 2) ** 0.5)

        _, _, cw, ch = det.cad_bbox
        _, _, ow, oh = det.observed_bbox
        w_diff = float(ow - cw)
        h_diff = float(oh - ch)

        cad_comp = comp_map.get(det.component_id)
        expected_area = float(cad_comp.pixel_area * (scale_cad ** 2)) if cad_comp else float(cw * ch)
        area_diff_pct = (
            100.0 * (det.observed_area - expected_area) / max(expected_area, 1.0)
            if det.observed_area is not None
            else None
        )
        orient_diff = (
            abs(det.observed_orientation_deg - cad_comp.orientation_deg)
            if (det.observed_orientation_deg is not None and cad_comp is not None)
            else None
        )
        if orient_diff is not None and orient_diff > 90.0:
            orient_diff = 180.0 - orient_diff

        area_ratio_ok = (
            det.observed_area is not None
            and expected_area > 0
            and (det.observed_area / expected_area) >= 0.25
        )
        is_large_housing = expected_area > 50000
        if is_large_housing or not area_ratio_ok:
            dev_status = "WITHIN THRESHOLD" if is_large_housing else "MANUAL REVIEW"
        else:
            exceeds = (
                shift > config.max_centroid_shift_px
                or abs(w_diff) / max(cw, 1) > config.max_bbox_size_diff_ratio
                or abs(h_diff) / max(ch, 1) > config.max_bbox_size_diff_ratio
            )
            dev_status = "DEVIATION DETECTED" if exceeds else "WITHIN THRESHOLD"

        deviations.append(
            ComponentDeviation(
                component_id=det.component_id,
                name=det.name,
                expected_centroid=det.expected_centroid,
                observed_centroid=det.observed_centroid,
                dx_px=dx,
                dy_px=dy,
                euclidean_shift_px=shift,
                width_diff_px=w_diff,
                height_diff_px=h_diff,
                relative_area_diff_pct=area_diff_pct,
                orientation_diff_deg=orient_diff,
                deviation_status=dev_status,
            )
        )

    return deviations
