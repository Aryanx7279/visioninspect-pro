"""Unit tests for JSON/CSV/PDF report generation and fault-tolerant batch execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config.settings import InspectionConfig
from src.component_detector import ComponentDetectionResult
from src.data_loader import AssemblyGroup
from src.decision_engine import AssemblySummary
from src.deviation_analyzer import ComponentDeviation
from src.image_registration import RegistrationResult
from src.pipeline import run_batch_inspection
from src.report_generator import export_inspection_json, export_inspection_csv, generate_pdf_report


def test_export_json_csv_pdf(tmp_path: Path) -> None:
    cfg = InspectionConfig()
    summary = AssemblySummary(
        assembly_id="UNIT_ASM", total_expected=1, present_count=1, absent_count=0,
        uncertain_count=0, not_observable_count=0, damaged_count=0, misaligned_count=0,
        observable_count=1, inspection_coverage_pct=100.0, completeness_pct=100.0,
        overall_status="PASS", status_reason="All good.",
    )
    reg = RegistrationResult(
        status="GOOD", method_used="ECC", homography=np.eye(3), inv_homography=np.eye(3),
        warped_real_to_cad=None, warped_cad_to_real=None, ecc_converged=True, ecc_correlation=0.75,
        mean_edge_residual_px=1.5,
    )
    dets = [
        ComponentDetectionResult(
            component_id=1, name="bolt_1", stencil_value=1, component_type="fastener", is_observable=True,
            visibility_note="OK", cad_bbox=(10, 10, 40, 40), expected_centroid=(30.0, 30.0),
            search_region=(5, 5, 50, 50), observed_bbox=(10, 10, 40, 40),
            observed_centroid=(30.0, 30.0), observed_area=1200, observed_orientation_deg=0.0,
            scores={"edge_iou": 0.8, "ssim": 0.75, "washer_rim_iou": 0.0, "fastener_interior": 0.85},
            combined_score=0.72, status="PRESENT", condition_status="NORMAL",
            heuristic_confidence=0.85, explanation="Confirmed PRESENT.", recommended_action="Accept.",
        )
    ]
    devs = [
        ComponentDeviation(
            component_id=1, name="bolt_1", expected_centroid=(30.0, 30.0),
            observed_centroid=(30.0, 30.0), dx_px=0.0, dy_px=0.0, euclidean_shift_px=0.0,
            width_diff_px=0.0, height_diff_px=0.0, relative_area_diff_pct=0.0,
            orientation_diff_deg=0.0, deviation_status="WITHIN THRESHOLD",
        )
    ]

    p_json = export_inspection_json(tmp_path / "r.json", "VIP-TEST", "2026-12-04T18:00:00", summary, reg, dets, devs, cfg)
    p_csv = export_inspection_csv(tmp_path / "r.csv", dets, devs)
    p_pdf = generate_pdf_report(tmp_path / "r.pdf", "VIP-TEST", "2026-12-04T18:00:00", summary, reg, dets, devs, cfg, {})

    assert p_json.exists() and json.loads(p_json.read_text())["inspection_id"] == "VIP-TEST"
    assert p_csv.exists() and "bolt_1" in p_csv.read_text()
    assert p_pdf.exists() and p_pdf.stat().st_size > 1000


def test_batch_isolation_on_invalid_group(tmp_path: Path) -> None:
    bad_group = AssemblyGroup(
        assembly_id="BAD_GROUP", folder=tmp_path,
        cad_path=None, real_path=None, mask_path=None, json_path=None,
        is_complete=False, missing_files=["FG_00.png"],
    )
    results, rows, paths = run_batch_inspection([bad_group], output_root=tmp_path / "out")
    assert len(results) == 0
    assert len(rows) == 1
    assert rows[0]["inspection_status"] == "ERROR"
    assert paths["csv"].exists()
    assert paths["json"].exists()
