"""Dataset validation and inventory generation for VISIONINSPECT PRO."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any

import cv2
import numpy as np

from src.data_loader import AssemblyGroup, parse_part_mapping_json


@dataclass
class GroupValidationReport:
    """Validation summary for a single assembly group."""

    assembly_id: str
    is_valid: bool
    cad_shape: tuple | None = None
    real_shape: tuple | None = None
    mask_shape: tuple | None = None
    mask_encoding: str = "unknown"
    total_json_components: int = 0
    nonzero_mask_components: int = 0
    empty_mask_components: List[str] = field(default_factory=list)
    unmapped_mask_values: List[int] = field(default_factory=list)
    background_pixel_count: int = 0
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def extract_stencil_channel(mask_img: np.ndarray) -> tuple[np.ndarray, str]:
    """Extract 2D stencil ID array from a grayscale or BGR mask image."""
    if mask_img.ndim == 2:
        return mask_img, "grayscale_2d"
    b_max = int(mask_img[:, :, 0].max())
    g_max = int(mask_img[:, :, 1].max())
    r_max = int(mask_img[:, :, 2].max())
    if b_max == 0 and g_max == 0 and r_max > 0:
        return mask_img[:, :, 2], "rgb_red_channel_stencil"
    if np.array_equal(mask_img[:, :, 0], mask_img[:, :, 1]) and np.array_equal(
        mask_img[:, :, 1], mask_img[:, :, 2]
    ):
        return mask_img[:, :, 0], "rgb_uniform_gray"
    # Fallback: encode RGB triplet into unique int or use red channel if dominant
    packed = (
        mask_img[:, :, 2].astype(np.int32) * 65536
        + mask_img[:, :, 1].astype(np.int32) * 256
        + mask_img[:, :, 0].astype(np.int32)
    )
    return packed, "rgb_packed_24bit"


def validate_assembly_group(group: AssemblyGroup) -> GroupValidationReport:
    """Validate file existence, resolution consistency, and mask-to-JSON integrity."""
    report = GroupValidationReport(assembly_id=group.assembly_id, is_valid=group.is_complete)
    if not group.is_complete:
        report.errors.append(f"Missing required files: {', '.join(group.missing_files)}")
        return report

    assert group.cad_path and group.real_path and group.mask_path and group.json_path
    cad = cv2.imread(str(group.cad_path), cv2.IMREAD_UNCHANGED)
    real = cv2.imread(str(group.real_path), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(group.mask_path), cv2.IMREAD_UNCHANGED)

    if cad is None:
        report.errors.append(f"Unreadable CAD image: {group.cad_path.name}")
    else:
        report.cad_shape = cad.shape
    if real is None:
        report.errors.append(f"Unreadable Real image: {group.real_path.name}")
    else:
        report.real_shape = real.shape
    if mask is None:
        report.errors.append(f"Unreadable Mask image: {group.mask_path.name}")
    else:
        report.mask_shape = mask.shape

    if report.errors:
        report.is_valid = False
        return report

    if cad.shape[:2] != mask.shape[:2]:
        report.errors.append(
            f"CAD shape {cad.shape[:2]} does not match Mask shape {mask.shape[:2]}"
        )
        report.is_valid = False

    entries, schema_info = parse_part_mapping_json(group.json_path, group.mask_path.name)
    report.total_json_components = len(entries)
    if schema_info.get("schema_type") == "mask_keyed_list_fallback":
        report.warnings.append(
            f"JSON key '{schema_info.get('matched_key')}' differs from mask filename '{group.mask_path.name}'."
        )

    stencil_2d, encoding = extract_stencil_channel(mask)
    report.mask_encoding = encoding
    vals, counts = np.unique(stencil_2d, return_counts=True)
    val_map = dict(zip(vals.tolist(), counts.tolist()))
    report.background_pixel_count = int(val_map.get(0, 0))

    json_svs = {e.stencil_value for e in entries}
    for entry in entries:
        cnt = val_map.get(entry.stencil_value, 0)
        if cnt == 0:
            report.empty_mask_components.append(entry.name)
        else:
            report.nonzero_mask_components += 1

    report.unmapped_mask_values = [int(v) for v in val_map if v != 0 and v not in json_svs]
    if report.unmapped_mask_values:
        report.warnings.append(f"Unmapped mask pixel values: {report.unmapped_mask_values}")
    if report.empty_mask_components:
        report.warnings.append(
            f"{len(report.empty_mask_components)} components have empty masks (occluded/out-of-view)."
        )

    return report
