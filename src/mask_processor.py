"""Mask processing and geometric descriptor extraction for CAD components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np

from src.data_loader import PartMappingEntry
from src.dataset_validator import extract_stencil_channel


@dataclass
class ComponentGeometry:
    """Extracted geometric properties and binary mask for one CAD component."""

    component_id: int
    name: str
    stencil_value: int
    is_empty: bool
    pixel_area: int
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    centroid: Tuple[float, float]  # cx, cy
    aspect_ratio: float
    perimeter: float
    circularity: float
    solidity: float
    orientation_deg: float
    hu_moments: List[float]
    connected_region_count: int
    filtered_noise_pixels: int
    binary_mask: Optional[np.ndarray] = field(default=None, repr=False)
    contours: List[np.ndarray] = field(default_factory=list, repr=False)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "name": self.name,
            "stencil_value": self.stencil_value,
            "is_empty": self.is_empty,
            "pixel_area": self.pixel_area,
            "bbox": list(self.bbox),
            "centroid": [round(self.centroid[0], 2), round(self.centroid[1], 2)],
            "aspect_ratio": round(self.aspect_ratio, 4),
            "perimeter": round(self.perimeter, 2),
            "circularity": round(self.circularity, 4),
            "solidity": round(self.solidity, 4),
            "orientation_deg": round(self.orientation_deg, 2),
            "hu_moments": [round(float(h), 6) for h in self.hu_moments],
            "connected_region_count": self.connected_region_count,
            "filtered_noise_pixels": self.filtered_noise_pixels,
        }


def _clean_component_mask(raw_mask: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Remove isolated stray rendering/antialiasing specks while preserving true sub-regions.

    If a component has a primary region >= 200 px, discard tiny disconnected specks
    that are both < 25 px and < 2% of the largest connected component's area.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    if num_labels <= 1:
        return raw_mask, 0, 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area < 200:
        return raw_mask, int((areas > 0).sum()), 0

    cleaned = np.zeros_like(raw_mask)
    kept_regions = 0
    filtered_px = 0
    min_keep = max(25, int(0.02 * max_area))
    for lbl in range(1, num_labels):
        a = int(stats[lbl, cv2.CC_STAT_AREA])
        if a >= min_keep:
            cleaned[labels == lbl] = 255
            kept_regions += 1
        else:
            filtered_px += a
    return cleaned, kept_regions, filtered_px


def extract_components_from_mask(
    mask_img: np.ndarray, entries: List[PartMappingEntry]
) -> Tuple[List[ComponentGeometry], str]:
    """Extract geometric descriptors for all mapped components in a mask image."""
    stencil_2d, encoding = extract_stencil_channel(mask_img)
    components: List[ComponentGeometry] = []

    for idx, entry in enumerate(entries, start=1):
        raw_bin = (stencil_2d == entry.stencil_value).astype(np.uint8) * 255
        raw_area = int(cv2.countNonZero(raw_bin))
        if raw_area == 0:
            components.append(
                ComponentGeometry(
                    component_id=idx,
                    name=entry.name,
                    stencil_value=entry.stencil_value,
                    is_empty=True,
                    pixel_area=0,
                    bbox=(0, 0, 0, 0),
                    centroid=(0.0, 0.0),
                    aspect_ratio=0.0,
                    perimeter=0.0,
                    circularity=0.0,
                    solidity=0.0,
                    orientation_deg=0.0,
                    hu_moments=[0.0] * 7,
                    connected_region_count=0,
                    filtered_noise_pixels=0,
                    binary_mask=None,
                    contours=[],
                )
            )
            continue

        clean_bin, region_cnt, filtered_px = _clean_component_mask(raw_bin)
        area = int(cv2.countNonZero(clean_bin))
        if area == 0:
            clean_bin = raw_bin
            area = raw_area
            filtered_px = 0

        contours, _ = cv2.findContours(clean_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, w, h = cv2.boundingRect(clean_bin)
        aspect_ratio = float(w) / float(max(h, 1))
        perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
        circularity = float(4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

        all_pts = np.vstack(contours) if contours else np.zeros((1, 1, 2), dtype=np.int32)
        hull = cv2.convexHull(all_pts)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 0 else 0.0

        moments = cv2.moments(clean_bin, binaryImage=True)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
            mu20 = moments["mu20"] / moments["m00"]
            mu02 = moments["mu02"] / moments["m00"]
            mu11 = moments["mu11"] / moments["m00"]
            orientation_rad = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)
            orientation_deg = float(np.degrees(orientation_rad))
        else:
            cx, cy = float(x + w / 2.0), float(y + h / 2.0)
            orientation_deg = 0.0

        hu = cv2.HuMoments(moments).flatten()
        hu_log = [float(-np.sign(val) * np.log10(abs(val) + 1e-12)) for val in hu]

        components.append(
            ComponentGeometry(
                component_id=idx,
                name=entry.name,
                stencil_value=entry.stencil_value,
                is_empty=False,
                pixel_area=area,
                bbox=(int(x), int(y), int(w), int(h)),
                centroid=(cx, cy),
                aspect_ratio=aspect_ratio,
                perimeter=perimeter,
                circularity=circularity,
                solidity=solidity,
                orientation_deg=orientation_deg,
                hu_moments=hu_log,
                connected_region_count=region_cnt,
                filtered_noise_pixels=filtered_px,
                binary_mask=clean_bin,
                contours=list(contours),
            )
        )

    return components, encoding
