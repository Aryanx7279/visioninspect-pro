"""End-to-end inspection pipeline orchestrator for single and batch runs."""

from __future__ import annotations

import datetime as dt
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable

import cv2
import numpy as np

from config.settings import InspectionConfig, OUTPUTS_DIR
from src.data_loader import AssemblyGroup, parse_part_mapping_json, load_image_bgr
from src.dataset_validator import extract_stencil_channel, validate_assembly_group, GroupValidationReport
from src.mask_processor import extract_components_from_mask, ComponentGeometry
from src.cad_extractor import export_cad_artifacts, render_annotated_cad
from src.preprocessing import preprocess_image, PreprocessedImage
from src.image_registration import register_cad_to_real, RegistrationResult
from src.component_detector import detect_components, ComponentDetectionResult
from src.decision_engine import classify_components, compute_assembly_summary, AssemblySummary
from src.deviation_analyzer import analyze_deviations, ComponentDeviation
from src.explainability import generate_component_explanations
from src.heatmap_generator import generate_difference_heatmap
from src.visualization import (
    render_real_annotations,
    render_registered_overlay,
    render_defect_evidence_board,
    render_combined_inspection_view,
)
from src.report_generator import (
    export_inspection_json,
    export_inspection_csv,
    export_batch_reports,
    generate_pdf_report,
)


@dataclass
class InspectionRunResult:
    """Complete output of a single assembly inspection."""

    inspection_id: str
    timestamp: str
    assembly_id: str
    elapsed_sec: float
    validation: GroupValidationReport
    cad_bgr: np.ndarray
    real_bgr: np.ndarray
    cad_prep: PreprocessedImage
    real_prep: PreprocessedImage
    components: List[ComponentGeometry]
    registration: RegistrationResult
    detections: List[ComponentDetectionResult]
    deviations: List[ComponentDeviation]
    summary: AssemblySummary
    cad_annotated: np.ndarray
    real_annotated: np.ndarray
    registered_overlay: np.ndarray
    heatmap_bgr: np.ndarray
    defect_evidence_bgr: np.ndarray
    combined_view: np.ndarray
    mean_structural_diff: float
    output_paths: Dict[str, Path] = field(default_factory=dict)


def run_single_inspection(
    group: AssemblyGroup,
    config: Optional[InspectionConfig] = None,
    output_root: Path = OUTPUTS_DIR,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> InspectionRunResult:
    """Execute the full VISIONINSPECT PRO inspection pipeline on one AssemblyGroup."""
    t0 = time.perf_counter()
    cfg = config or InspectionConfig()
    inspection_id = f"VIP-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5].upper()}"
    timestamp = dt.datetime.now().isoformat(timespec="seconds")

    def _prog(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    _prog(0.05, "Validating assembly files and mappings...")
    validation = validate_assembly_group(group)
    if not validation.is_valid:
        raise ValueError(f"Invalid assembly group '{group.assembly_id}': {'; '.join(validation.errors)}")

    assert group.cad_path and group.real_path and group.mask_path and group.json_path
    _prog(0.15, "Loading CAD, Real, and Mask images...")
    cad_bgr = load_image_bgr(group.cad_path)
    real_bgr = load_image_bgr(group.real_path)
    mask_img = cv2.imread(str(group.mask_path), cv2.IMREAD_UNCHANGED)

    entries, _ = parse_part_mapping_json(group.json_path, group.mask_path.name)
    _prog(0.25, "Extracting CAD component masks and geometric descriptors...")
    components, _ = extract_components_from_mask(mask_img, entries)
    export_cad_artifacts(group.assembly_id, cad_bgr, components, output_root)

    stencil_2d, _ = extract_stencil_channel(mask_img)
    fg_mask = (stencil_2d > 0).astype(np.uint8) * 255

    _prog(0.38, "Running configurable image preprocessing...")
    cad_prep = preprocess_image(cad_bgr, cfg.preprocessing, foreground_mask=fg_mask)
    real_cfg = deepcopy(cfg.preprocessing)
    real_cfg.background_suppression = False
    real_prep = preprocess_image(real_bgr, real_cfg)

    fg_scaled = cv2.resize(fg_mask, (cad_prep.gray.shape[1], cad_prep.gray.shape[0]), interpolation=cv2.INTER_NEAREST)

    _prog(0.52, "Registering CAD rendering to physical assembly photograph...")
    reg = register_cad_to_real(
        cad_prep.bgr,
        real_prep.bgr,
        cad_prep.enhanced_gray,
        real_prep.enhanced_gray,
        fg_scaled,
        cfg.registration,
    )

    _prog(0.68, "Evaluating component-level presence with hybrid evidence model...")
    detections = detect_components(
        cad_prep.enhanced_gray,
        cad_prep.edges,
        components,
        reg,
        cad_prep.scale_factor,
        cfg.detection,
    )
    classify_components(detections, reg, cfg.detection)
    generate_component_explanations(detections, reg)

    _prog(0.78, "Computing 2D image-space geometric deviations...")
    deviations = analyze_deviations(detections, components, cad_prep.scale_factor, cfg.deviation)
    misaligned_cnt = sum(1 for dv in deviations if dv.deviation_status == "DEVIATION DETECTED")
    summary = compute_assembly_summary(group.assembly_id, detections, reg, misaligned_count=misaligned_cnt)

    _prog(0.86, "Rendering visual annotations and difference heatmap...")
    cad_annotated_full, _ = render_annotated_cad(cad_bgr, components)
    cad_annotated = cv2.resize(cad_annotated_full, (cad_prep.bgr.shape[1], cad_prep.bgr.shape[0]))

    warped_real_vis = reg.warped_real_to_cad if reg.warped_real_to_cad is not None else real_prep.bgr
    real_annotated = render_real_annotations(warped_real_vis, detections, deviations)
    reg_overlay = render_registered_overlay(cad_prep.bgr, warped_real_vis)
    heatmap_bgr, mean_diff = generate_difference_heatmap(cad_prep.gray, warped_real_vis, fg_scaled)
    defect_evidence = render_defect_evidence_board(cad_prep.bgr, warped_real_vis, detections)
    combined_view = render_combined_inspection_view(
        cad_annotated, real_prep.bgr, reg_overlay, real_annotated, heatmap_bgr
    )

    safe_id = group.assembly_id.replace("/", "_").replace("\\", "_")
    ann_dir = output_root / "annotated" / safe_id
    heat_dir = output_root / "heatmaps" / safe_id
    rep_dir = output_root / "reports" / safe_id
    ann_dir.mkdir(parents=True, exist_ok=True)
    heat_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    p_cad_ann = ann_dir / "cad_component_map.png"
    p_cad_ann_legacy = ann_dir / "cad_annotated.png"
    p_real_ann = ann_dir / "real_annotated.png"
    p_reg_ov = ann_dir / "registered_overlay.png"
    p_defect = ann_dir / "defect_evidence.png"
    p_comb = ann_dir / "comparison_result.png"
    p_comb_legacy = ann_dir / "combined_inspection.png"
    p_heat = heat_dir / "difference_heatmap.png"

    cv2.imwrite(str(p_cad_ann), cad_annotated)
    cv2.imwrite(str(p_cad_ann_legacy), cad_annotated)
    cv2.imwrite(str(p_real_ann), real_annotated)
    cv2.imwrite(str(p_reg_ov), reg_overlay)
    cv2.imwrite(str(p_defect), defect_evidence)
    cv2.imwrite(str(p_comb), combined_view)
    cv2.imwrite(str(p_comb_legacy), combined_view)
    cv2.imwrite(str(p_heat), heatmap_bgr)

    _prog(0.94, "Generating JSON, CSV, and PDF quality reports...")
    p_json = rep_dir / f"{safe_id}_inspection.json"
    p_csv = rep_dir / f"{safe_id}_components.csv"
    p_pdf = rep_dir / f"{safe_id}_report.pdf"

    export_inspection_json(p_json, inspection_id, timestamp, summary, reg, detections, deviations, cfg)
    export_inspection_csv(p_csv, detections, deviations)
    generate_pdf_report(
        p_pdf,
        inspection_id,
        timestamp,
        summary,
        reg,
        detections,
        deviations,
        cfg,
        {
            "cad_annotated": p_cad_ann,
            "real_annotated": p_real_ann,
            "heatmap": p_heat,
            "combined": p_comb,
        },
    )

    elapsed = round(time.perf_counter() - t0, 2)
    _prog(1.0, f"Inspection completed in {elapsed:.2f}s.")

    return InspectionRunResult(
        inspection_id=inspection_id,
        timestamp=timestamp,
        assembly_id=group.assembly_id,
        elapsed_sec=elapsed,
        validation=validation,
        cad_bgr=cad_bgr,
        real_bgr=real_bgr,
        cad_prep=cad_prep,
        real_prep=real_prep,
        components=components,
        registration=reg,
        detections=detections,
        deviations=deviations,
        summary=summary,
        cad_annotated=cad_annotated,
        real_annotated=real_annotated,
        registered_overlay=reg_overlay,
        heatmap_bgr=heatmap_bgr,
        defect_evidence_bgr=defect_evidence,
        combined_view=combined_view,
        mean_structural_diff=mean_diff,
        output_paths={
            "cad_annotated": p_cad_ann,
            "real_annotated": p_real_ann,
            "registered_overlay": p_reg_ov,
            "defect_evidence": p_defect,
            "combined": p_comb,
            "heatmap": p_heat,
            "json": p_json,
            "csv": p_csv,
            "pdf": p_pdf,
        },
    )


def run_batch_inspection(
    groups: List[AssemblyGroup],
    config: Optional[InspectionConfig] = None,
    output_root: Path = OUTPUTS_DIR,
) -> tuple[List[InspectionRunResult], List[Dict[str, Any]], Dict[str, Path]]:
    """Run inspection across multiple assembly groups without crashing on single failures."""
    results: List[InspectionRunResult] = []
    batch_rows: List[Dict[str, Any]] = []

    for g in groups:
        t0 = time.perf_counter()
        try:
            res = run_single_inspection(g, config=config, output_root=output_root)
            results.append(res)
            batch_rows.append(
                {
                    "assembly_id": res.assembly_id,
                    "total_expected": res.summary.total_expected,
                    "present": res.summary.present_count,
                    "absent": res.summary.absent_count,
                    "uncertain": res.summary.uncertain_count,
                    "not_observable": res.summary.not_observable_count,
                    "damaged": res.summary.damaged_count,
                    "completeness_pct": round(res.summary.completeness_pct, 1),
                    "registration_status": res.registration.status,
                    "inspection_status": res.summary.overall_status,
                    "processing_time_sec": res.elapsed_sec,
                    "error": "",
                }
            )
        except Exception as exc:
            batch_rows.append(
                {
                    "assembly_id": g.assembly_id,
                    "total_expected": 0,
                    "present": 0,
                    "absent": 0,
                    "uncertain": 0,
                    "completeness_pct": 0.0,
                    "registration_status": "FAILED",
                    "inspection_status": "ERROR",
                    "processing_time_sec": round(time.perf_counter() - t0, 2),
                    "error": str(exc),
                }
            )

    batch_paths = export_batch_reports(output_root / "reports", batch_rows)
    return results, batch_rows, batch_paths
