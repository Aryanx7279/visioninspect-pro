"""Unit tests for data ingestion and dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

from src.data_loader import discover_dataset, parse_part_mapping_json
from src.dataset_validator import validate_assembly_group
from config.settings import DATASET_DIR


def test_parse_mask_keyed_json_and_fallback(tmp_path: Path) -> None:
    p = tmp_path / "0000.json"
    p.write_text(
        json.dumps({"0000_00.bmp": [{"NodeId": 0, "Name": "bolt_1", "StencilValue": 5}]}),
        encoding="utf-8",
    )
    entries, info = parse_part_mapping_json(p, mask_filename="Mask_00_00.bmp")
    assert len(entries) == 1
    assert entries[0].name == "bolt_1"
    assert entries[0].stencil_value == 5
    assert info["schema_type"] == "mask_keyed_list_fallback"


def test_parse_flat_json(tmp_path: Path) -> None:
    p = tmp_path / "map.json"
    p.write_text(json.dumps({"plate": 1, "nut": 2}), encoding="utf-8")
    entries, info = parse_part_mapping_json(p)
    assert len(entries) == 2
    assert info["schema_type"] == "flat_name_to_value"


def test_discover_missing_files_group(tmp_path: Path) -> None:
    sub = tmp_path / "incomplete"
    sub.mkdir()
    (sub / "BG_00.png").write_bytes(b"fake")
    groups = discover_dataset(tmp_path)
    assert len(groups) == 1
    assert not groups[0].is_complete
    assert len(groups[0].missing_files) == 3
    val = validate_assembly_group(groups[0])
    assert not val.is_valid


def test_discover_real_dataset() -> None:
    if not DATASET_DIR.exists():
        return
    groups = discover_dataset(DATASET_DIR)
    assert len(groups) == 5
    assert all(g.is_complete for g in groups)
