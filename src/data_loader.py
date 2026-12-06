"""Data ingestion and assembly group discovery for VISIONINSPECT PRO.

Supports both the supplied dataset naming convention:
    FG_00.png (CAD), BG_00*.png (Real), Mask_00_00.bmp (Mask), 0000.json (Mapping)
and the standard specification naming convention:
    *_CAD.png, *_Real.jpeg/.jpg/.png, *_Mask.png/.bmp, *_PartNamesToPixelMap.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np


@dataclass
class PartMappingEntry:
    """Normalized representation of a single component entry from JSON."""

    name: str
    stencil_value: int
    node_id: int = 0
    raw_entry: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AssemblyGroup:
    """A matched inspection unit consisting of CAD, Real, Mask, and JSON mapping."""

    assembly_id: str
    folder: Path
    cad_path: Optional[Path]
    real_path: Optional[Path]
    mask_path: Optional[Path]
    json_path: Optional[Path]
    is_complete: bool
    missing_files: List[str] = field(default_factory=list)


def parse_part_mapping_json(
    json_path: Path, mask_filename: Optional[str] = None
) -> Tuple[List[PartMappingEntry], Dict[str, Any]]:
    """Parse part-to-pixel/stencil mapping JSON robustly.

    Handles:
      1. { "<mask_key>": [ {"NodeId": 0, "Name": "...", "StencilValue": 1}, ... ] }
      2. { "part_name": pixel_value, ... }
      3. [ {"Name": "...", "StencilValue": 1}, ... ]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries: List[PartMappingEntry] = []
    schema_info: Dict[str, Any] = {"top_keys": [], "matched_key": None, "schema_type": "unknown"}

    if isinstance(data, dict):
        schema_info["top_keys"] = list(data.keys())
        # Case 1: Dict of mask_filename -> list of component dicts
        if mask_filename and mask_filename in data and isinstance(data[mask_filename], list):
            items = data[mask_filename]
            schema_info["matched_key"] = mask_filename
            schema_info["schema_type"] = "mask_keyed_list"
        elif any(isinstance(v, list) for v in data.values()):
            first_key = next(k for k, v in data.items() if isinstance(v, list))
            items = data[first_key]
            schema_info["matched_key"] = first_key
            schema_info["schema_type"] = "mask_keyed_list_fallback"
        else:
            # Case 2: Flat dict { "part_name": int_or_rgb }
            schema_info["schema_type"] = "flat_name_to_value"
            for idx, (k, v) in enumerate(data.items(), start=1):
                sv = int(v) if isinstance(v, (int, float)) else idx
                entries.append(PartMappingEntry(name=str(k), stencil_value=sv, node_id=0, raw_entry={k: v}))
            return entries, schema_info

        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name") or item.get("name") or item.get("part_name") or f"Part_{len(entries)+1}")
            sv = item.get("StencilValue")
            if sv is None:
                sv = item.get("pixel_value", item.get("id", len(entries) + 1))
            node_id = int(item.get("NodeId", item.get("node_id", 0)))
            entries.append(
                PartMappingEntry(name=name, stencil_value=int(sv), node_id=node_id, raw_entry=item)
            )
    elif isinstance(data, list):
        schema_info["schema_type"] = "root_list"
        for item in data:
            if isinstance(item, dict):
                name = str(item.get("Name") or item.get("name") or f"Part_{len(entries)+1}")
                sv = int(item.get("StencilValue", item.get("pixel_value", len(entries) + 1)))
                node_id = int(item.get("NodeId", 0))
                entries.append(PartMappingEntry(name=name, stencil_value=sv, node_id=node_id, raw_entry=item))

    return entries, schema_info


def _discover_in_directory(folder: Path, root_dir: Path) -> List[AssemblyGroup]:
    """Discover assembly groups inside a single directory."""
    files = [p for p in folder.iterdir() if p.is_file()]
    if not files:
        return []

    rel = folder.relative_to(root_dir)
    prefix_label = "TestCase1" if str(rel) == "." else str(rel).replace("\\", "/")

    # Check standard *_CAD / *_Real / *_Mask / *_PartNamesToPixelMap pattern first
    cad_std = [f for f in files if f.stem.endswith("_CAD")]
    if cad_std:
        groups: List[AssemblyGroup] = []
        for cad_f in sorted(cad_std):
            base = cad_f.stem[: -len("_CAD")]
            real_f = next((f for f in files if f.stem.startswith(f"{base}_Real")), None)
            mask_f = next((f for f in files if f.stem.startswith(f"{base}_Mask")), None)
            json_f = next((f for f in files if f.stem.startswith(f"{base}_PartNamesToPixelMap")), None)
            missing = []
            if not real_f:
                missing.append(f"{base}_Real.*")
            if not mask_f:
                missing.append(f"{base}_Mask.*")
            if not json_f:
                missing.append(f"{base}_PartNamesToPixelMap.json")
            groups.append(
                AssemblyGroup(
                    assembly_id=f"{prefix_label}/{base}" if prefix_label != "TestCase1" else base,
                    folder=folder,
                    cad_path=cad_f,
                    real_path=real_f,
                    mask_path=mask_f,
                    json_path=json_f,
                    is_complete=len(missing) == 0,
                    missing_files=missing,
                )
            )
        return groups

    # Otherwise check FG_00 / BG_00* / Mask_00_00 / 0000.json pattern
    fg_f = next((f for f in files if f.name.lower().startswith("fg_") and f.suffix.lower() in {".png", ".jpg", ".jpeg"}), None)
    mask_f = next((f for f in files if "mask" in f.name.lower() and f.suffix.lower() in {".bmp", ".png"}), None)
    json_f = next((f for f in files if f.suffix.lower() == ".json"), None)
    bg_files = sorted(
        f for f in files
        if f.name.lower().startswith("bg_") and f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    if not (fg_f or mask_f or json_f or bg_files):
        return []

    if not bg_files:
        missing = []
        if not fg_f:
            missing.append("FG_00.png (CAD)")
        missing.append("BG_00.png (Real)")
        if not mask_f:
            missing.append("Mask_00_00.bmp (Mask)")
        if not json_f:
            missing.append("0000.json (Mapping)")
        return [
            AssemblyGroup(
                assembly_id=prefix_label,
                folder=folder,
                cad_path=fg_f,
                real_path=None,
                mask_path=mask_f,
                json_path=json_f,
                is_complete=False,
                missing_files=missing,
            )
        ]

    groups = []
    for bg_f in bg_files:
        missing = []
        if not fg_f:
            missing.append("FG_00.png (CAD)")
        if not mask_f:
            missing.append("Mask_00_00.bmp (Mask)")
        if not json_f:
            missing.append("0000.json (Mapping)")
        variant = bg_f.stem
        asm_id = f"{prefix_label}__{variant}"
        groups.append(
            AssemblyGroup(
                assembly_id=asm_id,
                folder=folder,
                cad_path=fg_f,
                real_path=bg_f,
                mask_path=mask_f,
                json_path=json_f,
                is_complete=len(missing) == 0,
                missing_files=missing,
            )
        )
    return groups


def discover_dataset(dataset_dir: Path) -> List[AssemblyGroup]:
    """Recursively discover all assembly inspection groups inside dataset_dir."""
    if not dataset_dir.exists():
        return []

    dirs_to_scan = [dataset_dir] + sorted(p for p in dataset_dir.rglob("*") if p.is_dir())
    all_groups: List[AssemblyGroup] = []
    for d in dirs_to_scan:
        all_groups.extend(_discover_in_directory(d, dataset_dir))
    return all_groups


def load_image_bgr(path: Path) -> np.ndarray:
    """Load an image as 3-channel BGR uint8, compositing alpha over black if present."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32) * alpha
        return np.clip(bgr, 0, 255).astype(np.uint8)
    return img[:, :, :3]
