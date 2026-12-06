"""JSON, CSV, Batch, and professional ReportLab PDF inspection report generation."""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak,
)

from config.settings import InspectionConfig
from src.component_detector import ComponentDetectionResult
from src.decision_engine import AssemblySummary
from src.deviation_analyzer import ComponentDeviation
from src.explainability import build_explainability_records
from src.image_registration import RegistrationResult


def export_inspection_json(
    out_path: Path,
    inspection_id: str,
    timestamp: str,
    summary: AssemblySummary,
    reg: RegistrationResult,
    detections: List[ComponentDetectionResult],
    deviations: List[ComponentDeviation],
    config: InspectionConfig,
) -> Path:
    """Write complete structured inspection report to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "inspection_id": inspection_id,
        "timestamp": timestamp,
        "summary": summary.to_dict(),
        "registration": {
            "status": reg.status,
            "method_used": reg.method_used,
            "orb_matching_status": reg.orb_matching_status,
            "cad_keypoints_count": reg.cad_keypoints_count,
            "real_keypoints_count": reg.real_keypoints_count,
            "good_match_count": reg.good_match_count,
            "inlier_count": reg.inlier_count,
            "inlier_ratio": round(reg.inlier_ratio, 4),
            "reprojection_error": round(reg.reprojection_error, 3) if np.isfinite(reg.reprojection_error) else None,
            "ecc_converged": reg.ecc_converged,
            "ecc_correlation": round(reg.ecc_correlation, 4),
            "mean_edge_residual_px": round(reg.mean_edge_residual_px, 3) if np.isfinite(reg.mean_edge_residual_px) else None,
            "visual_overlay_assessment": reg.visual_overlay_assessment,
            "registration_rationale": reg.registration_rationale,
            "notes": reg.notes,
        },
        "components": build_explainability_records(detections, reg),
        "deviations": [d.to_dict() for d in deviations],
        "configuration": config.to_dict(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def export_inspection_csv(
    out_path: Path,
    detections: List[ComponentDetectionResult],
    deviations: List[ComponentDeviation],
) -> Path:
    """Write component-level inspection and deviation metrics to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_map = {d.component_id: d for d in deviations}
    fieldnames = [
        "component_id",
        "name",
        "stencil_value",
        "component_type",
        "status",
        "condition_status",
        "heuristic_confidence",
        "combined_score",
        "edge_iou",
        "washer_rim_iou",
        "fastener_interior",
        "gradient_corr",
        "template_match",
        "orb_local",
        "ssim",
        "contour_sim",
        "is_observable",
        "centroid_shift_px",
        "deviation_status",
        "recommended_action",
        "explanation",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for det in detections:
            dev = dev_map.get(det.component_id)
            writer.writerow(
                {
                    "component_id": det.component_id,
                    "name": det.name,
                    "stencil_value": det.stencil_value,
                    "component_type": det.component_type,
                    "status": det.status,
                    "condition_status": det.condition_status,
                    "heuristic_confidence": det.heuristic_confidence,
                    "combined_score": det.combined_score,
                    "edge_iou": det.scores.get("edge_iou", 0.0),
                    "washer_rim_iou": det.scores.get("washer_rim_iou", 0.0),
                    "fastener_interior": det.scores.get("fastener_interior", 0.0),
                    "gradient_corr": det.scores.get("gradient_corr", 0.0),
                    "template_match": det.scores.get("template_match", 0.0),
                    "orb_local": det.scores.get("orb_local", 0.0),
                    "ssim": det.scores.get("ssim", 0.0),
                    "contour_sim": det.scores.get("contour_sim", 0.0),
                    "is_observable": det.is_observable,
                    "centroid_shift_px": round(dev.euclidean_shift_px, 2) if (dev and dev.euclidean_shift_px is not None) else "",
                    "deviation_status": dev.deviation_status if dev else "",
                    "recommended_action": det.recommended_action,
                    "explanation": det.explanation,
                }
            )
    return out_path


def export_batch_reports(
    out_dir: Path,
    batch_rows: List[Dict[str, Any]],
) -> Dict[str, Path]:
    """Export batch inspection summary to JSON and CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "batch_summary.json"
    csv_path = out_dir / "batch_summary.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"generated_at": dt.datetime.now().isoformat(), "assemblies": batch_rows}, f, indent=2)

    if batch_rows:
        keys = list(batch_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(batch_rows)

    return {"json": json_path, "csv": csv_path}


def generate_pdf_report(
    out_path: Path,
    inspection_id: str,
    timestamp: str,
    summary: AssemblySummary,
    reg: RegistrationResult,
    detections: List[ComponentDetectionResult],
    deviations: List[ComponentDeviation],
    config: InspectionConfig,
    image_paths: Dict[str, Path],
) -> Path:
    """Generate an industrial-grade ReportLab PDF quality inspection document."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VIPTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=4
    )
    h2_style = ParagraphStyle(
        "VIPH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1E3A5F"), spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle("VIPBody", parent=styles["BodyText"], fontSize=9, leading=12)
    small_style = ParagraphStyle("VIPSmall", parent=styles["BodyText"], fontSize=7.5, leading=9.5)

    story: List[Any] = []

    # 1-3. Title, Timestamp, Dataset ID
    story.append(Paragraph("VISIONINSPECT PRO — Industrial Quality Inspection Report", title_style))
    story.append(
        Paragraph(
            f"<b>Inspection ID:</b> {inspection_id} &nbsp;|&nbsp; "
            f"<b>Timestamp:</b> {timestamp} &nbsp;|&nbsp; "
            f"<b>Assembly:</b> {summary.assembly_id}",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    # 8. Inspection Summary
    story.append(Paragraph("1. Executive Inspection Summary", h2_style))
    sum_data = [
        ["Overall Status", summary.overall_status, "Completeness", f"{summary.completeness_pct:.1f}%"],
        ["Total Expected", str(summary.total_expected), "Inspection Coverage", f"{summary.inspection_coverage_pct:.1f}%"],
        ["Confirmed Present", str(summary.present_count), "Confirmed Absent", str(summary.absent_count)],
        ["Uncertain / Review", str(summary.uncertain_count), "Not Observable", str(summary.not_observable_count)],
        ["Damaged / Defaced", str(summary.damaged_count), "Misaligned (2D)", str(summary.misaligned_count)],
    ]
    t_sum = Table(sum_data, colWidths=[40 * mm, 45 * mm, 42 * mm, 45 * mm])
    t_sum.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_sum)
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>Verdict Rationale:</b> {summary.status_reason}", body_style))

    # 12. Registration Diagnostics
    story.append(Paragraph("2. Image Registration Diagnostics", h2_style))
    reproj_str = f"{reg.reprojection_error:.2f} px" if np.isfinite(reg.reprojection_error) else "N/A"
    res_str = f"{reg.mean_edge_residual_px:.2f} px" if np.isfinite(reg.mean_edge_residual_px) else "N/A"
    reg_data = [
        ["Status", "Method", "Inliers (Ratio)", "Reproj Error", "ECC Conv / CC", "Edge Residual"],
        [
            reg.status,
            reg.method_used,
            f"{reg.inlier_count} ({reg.inlier_ratio:.2f})",
            reproj_str,
            f"{reg.ecc_converged} / {reg.ecc_correlation:.3f}",
            res_str,
        ],
    ]
    t_reg = Table(reg_data, colWidths=[24 * mm, 44 * mm, 26 * mm, 22 * mm, 30 * mm, 26 * mm])
    t_reg.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_reg)

    # 4-7. Visual Evidence (CAD Annotated, Real Annotated, Heatmap)
    story.append(Paragraph("3. Visual Inspection Evidence", h2_style))
    img_cells = []
    for key, label in [
        ("cad_annotated", "CAD Component Map"),
        ("real_annotated", "Real Assembly Annotations"),
        ("heatmap", "Structural Difference Heatmap"),
        ("combined", "Combined Inspection Board"),
    ]:
        p = image_paths.get(key)
        if p and p.exists():
            img_cells.append([Paragraph(f"<b>{label}</b>", body_style), RLImage(str(p), width=165 * mm, height=110 * mm, kind="proportional")])
    for cell in img_cells[:2]:
        story.append(cell[0])
        story.append(cell[1])
        story.append(Spacer(1, 4))

    story.append(PageBreak())
    for cell in img_cells[2:]:
        story.append(cell[0])
        story.append(cell[1])
        story.append(Spacer(1, 4))

    # 9-11. Component-Level Table, Missing & Uncertain
    story.append(Paragraph("4. Component-Level Inspection Results", h2_style))
    comp_rows = [["ID", "Component Name", "Status", "Score", "Edge IoU", "SSIM", "Rationale"]]
    for d in detections:
        comp_rows.append(
            [
                str(d.stencil_value),
                Paragraph(d.name, small_style),
                d.status,
                f"{d.combined_score:.2f}",
                f"{d.scores.get('edge_iou', 0.0):.2f}",
                f"{d.scores.get('ssim', 0.0):.2f}",
                Paragraph(d.explanation, small_style),
            ]
        )
    t_comp = Table(comp_rows, colWidths=[10 * mm, 38 * mm, 20 * mm, 14 * mm, 15 * mm, 14 * mm, 62 * mm], repeatRows=1)
    t_comp.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(t_comp)

    # 13-15. Algorithm Config, Deviation Summary, Limitations
    story.append(Paragraph("5. 2D Deviation Summary & Algorithm Configuration", h2_style))
    measured = [dv for dv in deviations if dv.deviation_status in {"WITHIN THRESHOLD", "DEVIATION DETECTED"}]
    story.append(
        Paragraph(
            f"Measured observable components: {len(measured)} "
            f"(All measurements are uncalibrated 2D image-space pixels; physical mm tolerances require camera calibration). "
            f"Thresholds: Present >= {config.detection.present_threshold}, Absent < {config.detection.absent_threshold}.",
            body_style,
        )
    )
    story.append(Paragraph("6. Limitations & QA Recommendations", h2_style))
    story.append(
        Paragraph(
            "1. Single-view 2D RGB inspection cannot verify occluded interior fasteners or true 3D depth/height tolerances. "
            "2. Components flagged as UNCERTAIN require manual operator verification. "
            "3. Structural difference heatmaps highlight gradient discrepancies that may also arise from specular reflections or lighting.",
            body_style,
        )
    )

    doc.build(story)
    return out_path


# Import numpy here for isfinite check in export_inspection_json
import numpy as np
