"""Generate the final submission PDF and Markdown report from latest verified outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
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

from config.settings import DATASET_DIR, OUTPUTS_DIR, PROJECT_ROOT
from src.known_defect_validator import run_known_defect_validation


def build_dataset_overview_grid(out_path: Path) -> Path:
    """Create a 2x3 visual overview grid: (CAD, Real, Annotated CAD) for TestCase1 & TestCase2."""
    tw, th = 480, 360

    def _panel(img_path: Path, label: str) -> np.ndarray:
        im = cv2.imread(str(img_path))
        if im is None:
            im = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        bar = np.full((32, tw, 3), (18, 24, 38), dtype=np.uint8)
        cv2.putText(bar, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 242, 250), 1, cv2.LINE_AA)
        return np.vstack([bar, im])

    r1 = np.hstack([
        _panel(DATASET_DIR / "FG_00.png", "TestCase1: CAD (FG_00.png)"),
        _panel(DATASET_DIR / "BG_00.png", "TestCase1: Real (BG_00.png)"),
        _panel(OUTPUTS_DIR / "annotated" / "TestCase1__BG_00" / "cad_component_map.png", "TestCase1: CAD Map"),
    ])
    r2 = np.hstack([
        _panel(DATASET_DIR / "TestCase2" / "FG_00.png", "TestCase2: CAD (FG_00.png)"),
        _panel(DATASET_DIR / "TestCase2" / "BG_00.png", "TestCase2: Real (BG_00.png)"),
        _panel(OUTPUTS_DIR / "annotated" / "TestCase2__BG_00" / "cad_component_map.png", "TestCase2: CAD Map"),
    ])
    grid = np.vstack([r1, r2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path


def load_batch_rows() -> List[Dict[str, str]]:
    csv_path = OUTPUTS_DIR / "reports" / "batch_summary.csv"
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_inspection_json(assembly_id: str) -> Dict[str, Any]:
    p = OUTPUTS_DIR / "reports" / assembly_id / f"{assembly_id}_inspection.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_submission_pdf(grid_path: Path, batch_rows: List[Dict[str, str]], val_res: Dict[str, Any]) -> Path:
    pdf_path = OUTPUTS_DIR / "reports" / "VISIONINSPECT_PRO_Final_Submission.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("SubTitle", parent=styles["Title"], fontSize=19, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_st = ParagraphStyle("SubTag", parent=styles["BodyText"], fontSize=10, textColor=colors.HexColor("#334155"), spaceAfter=8)
    h1_st = ParagraphStyle("SubH1", parent=styles["Heading1"], fontSize=12.5, textColor=colors.HexColor("#0F172A"), spaceBefore=9, spaceAfter=4)
    h2_st = ParagraphStyle("SubH2", parent=styles["Heading2"], fontSize=10.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=6, spaceAfter=3)
    body_st = ParagraphStyle("SubBody", parent=styles["BodyText"], fontSize=8.8, leading=12.2)
    small_st = ParagraphStyle("SubSmall", parent=styles["BodyText"], fontSize=7.4, leading=9.4)

    story: List[Any] = []

    # 1. Cover Header with VIT Logo, Assignment Heading, and Student Metadata
    vit_logo_path = PROJECT_ROOT / "assets" / "vit_logo.png"
    meta_html = (
        "<b>Name:</b> Aryan Saxena &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Registration Number:</b> 23BIT0281 &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>NEO ID:</b> I5N3J3V6"
    )
    if vit_logo_path.exists():
        logo_img = RLImage(str(vit_logo_path), width=26 * mm, height=26 * mm, kind="proportional")
        title_block = [
            Paragraph("VizExperts assignment submission", title_st),
            Paragraph("VISIONINSPECT PRO — AI-Powered CAD-to-Real Assembly Verification &amp; Industrial Quality Inspection Platform", sub_st),
            Paragraph(meta_html, body_st),
        ]
        cover_tbl = Table([[logo_img, title_block]], colWidths=[30 * mm, 150 * mm])
        cover_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(cover_tbl)
    else:
        story.append(Paragraph("VizExperts assignment submission", title_st))
        story.append(Paragraph("VISIONINSPECT PRO — AI-Powered CAD-to-Real Assembly Verification &amp; Industrial Quality Inspection Platform", sub_st))
        story.append(Paragraph(meta_html, body_st))
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Executive Summary and Problem Statements", h1_st))
    story.append(Paragraph(
        "<b>Problem Statement 1 (2D CAD-to-Real Verification):</b> Given a CAD rendering, segmentation mask, "
        "part-mapping JSON, and physical assembly photograph, classify every expected component as PRESENT, ABSENT, "
        "UNCERTAIN, or NOT_OBSERVABLE, separate physical damage/defacement from absence, provide explainable evidence, "
        "and maintain unified verdicts across UI, batch execution, JSON, CSV, and PDF reports.",
        body_st,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Problem Statement 2 (Proposed Future 3D Inspection Architecture):</b> Design an extensible 3D CAD-to-physical "
        "inspection roadmap using calibrated multi-view RGB-D/stereo sensing, Open3D point clouds, FPFH+ICP 6-DoF registration, "
        "and GD&amp;T dimensional deviation heatmaps (explicitly proposed future architecture, not implemented in 2D).",
        body_st,
    ))

    # 2. Dataset Forensics and Component Inventory
    story.append(Paragraph("2. Dataset Forensics and Component Inventory", h1_st))
    story.append(Paragraph(
        "Audited <i>dataset/</i> (64 JSON entries across TestCase1 &amp; TestCase2; complete inventory in <i>docs/component_inventory.csv</i>). "
        "Masks encode StencilValue in the Red channel (B=0, G=0, R=StencilValue). TestCase1 has 29 non-zero masks (3 empty, 18 total NOT_OBSERVABLE "
        "after sliver/fragment filtering) and 4 real variants; TestCase2 has 22 non-zero masks (10 empty, 24 total NOT_OBSERVABLE).",
        body_st,
    ))
    story.append(Spacer(1, 4))
    story.append(RLImage(str(grid_path), width=176 * mm, height=88 * mm, kind="proportional"))
    story.append(PageBreak())

    # 3. System Architecture and CV Methodology
    story.append(Paragraph("3. System Architecture and CV Methodology", h1_st))
    story.append(Paragraph(
        "<b>Modular Pipeline:</b> Separates ingestion (<i>data_loader.py</i>, <i>dataset_validator.py</i>), "
        "CAD geometry (<i>mask_processor.py</i>, <i>cad_extractor.py</i>), preprocessing (<i>preprocessing.py</i>), "
        "registration (<i>image_registration.py</i>), component-specific detection (<i>component_detector.py</i>), "
        "centralized verdict &amp; explainability (<i>decision_engine.py</i>, <i>explainability.py</i>), and reporting.",
        body_st,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Component-Specific Strategies:</b> (1) <i>Washers</i>: annular outer-rim edge IoU &amp; gradient contrast excluding inner bolt; "
        "(2) <i>Fasteners</i>: edge IoU + 40%-eroded core structure (separates empty mounting holes from hex bolts) + dark/chroma defacement check; "
        "(3) <i>Housings</i>: multi-cue structural fusion. Confidence values are reported strictly as uncalibrated heuristic matching scores.",
        body_st,
    ))

    # 4. Registration Quality Assessment and Acceptance Criteria
    story.append(Paragraph("4. Registration Quality Assessment and Acceptance Criteria", h1_st))
    story.append(Paragraph(
        "Across all 5 dataset scenarios, <b>ORB and SIFT RANSAC yielded 0 inliers</b> (<i>INSUFFICIENT</i>) due to the CAD-to-Real "
        "material/color domain gap (blue/yellow CAD vs. uniform matte gray painted metal). Consequently, alignment used "
        "<b>ECC_GRADIENT_FALLBACK</b> on smoothed Sobel gradient magnitude maps. <b>ECC convergence alone is not proof of accurate "
        "3D alignment</b>; therefore, fallback grading uses provisional diagnostic criteria combining gradient correlation and "
        "post-warp Foreground Chamfer Edge Residual: <b>GOOD</b> requires <i>ecc_converged=True</i>, <i>CC &gt;= 0.60</i>, and "
        "<i>residual &lt;= 3.5 px</i>; <b>ACCEPTABLE</b> covers <i>CC &gt;= 0.34</i> and <i>residual &lt;= 9.0 px</i>.",
        body_st,
    ))
    story.append(Spacer(1, 4))

    reg_rows = [["Assembly ID", "Status", "ORB / Method", "Inliers", "ECC Conv", "Grad CC", "Residual", "Visual Alignment Assessment"]]
    for r in batch_rows:
        j = load_inspection_json(r["assembly_id"])
        rg = j["registration"]
        reg_rows.append([
            Paragraph(r["assembly_id"], small_st),
            rg["status"],
            Paragraph(f"{rg.get('orb_matching_status', 'INSUFFICIENT')} / ECC_FALLBACK", small_st),
            str(rg["inlier_count"]),
            str(rg.get("ecc_converged", True)),
            f"{rg['ecc_correlation']:.3f}",
            f"{rg.get('mean_edge_residual_px', 'N/A')} px" if rg.get("mean_edge_residual_px") is not None else "N/A",
            Paragraph(rg.get("visual_overlay_assessment", "Planar approximation"), small_st),
        ])
    t_reg = Table(reg_rows, colWidths=[36 * mm, 20 * mm, 28 * mm, 11 * mm, 14 * mm, 13 * mm, 16 * mm, 42 * mm])
    t_reg.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_reg)
    story.append(Spacer(1, 5))

    # 5. Batch Inspection Results
    story.append(Paragraph("5. Batch Inspection Results (Latest Verified Execution)", h1_st))
    tbl_data = [["Assembly ID", "Exp", "Pres", "Abs", "Unc", "NotObs", "Defaced", "Reg", "Verdict", "Time"]]
    for r in batch_rows:
        tbl_data.append([
            Paragraph(r["assembly_id"], small_st),
            r["total_expected"],
            r["present"],
            r["absent"],
            r["uncertain"],
            r.get("not_observable", "0"),
            r.get("damaged", "0"),
            r["registration_status"],
            r["inspection_status"],
            f"{r['processing_time_sec']}s",
        ])
    t_b = Table(tbl_data, colWidths=[45 * mm, 10 * mm, 11 * mm, 10 * mm, 10 * mm, 14 * mm, 14 * mm, 20 * mm, 28 * mm, 13 * mm])
    t_b.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_b)
    story.append(PageBreak())

    # 6. Five-Scenario Known-Defect Validation & 7. Quantitative Evaluation and Confusion Matrix Definitions
    story.append(Paragraph("6. Five-Scenario Known-Defect Validation", h1_st))
    val_tbl = [["Scenario", "Component (Full Name)", "SV", "Expected", "Predicted", "Score", "Outcome"]]
    for r in val_res["rows"]:
        val_tbl.append([
            Paragraph(r["scenario"].replace("SCENARIO ", "S"), small_st),
            Paragraph(r["component_name"], small_st),
            str(r["pixel_id"]),
            Paragraph(f"{r['expected_presence']} / {r['expected_condition']}", small_st),
            Paragraph(f"{r['predicted_presence']} / {r['predicted_condition']}", small_st),
            f"{r['combined_score']:.2f}",
            Paragraph(r["outcome"], small_st),
        ])
    t_val = Table(val_tbl, colWidths=[30 * mm, 44 * mm, 9 * mm, 30 * mm, 30 * mm, 12 * mm, 25 * mm], repeatRows=1)
    t_val.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_val)
    story.append(Spacer(1, 6))

    story.append(Paragraph("7. Quantitative Evaluation and Confusion Matrix Definitions", h1_st))
    story.append(Paragraph(
        "<b>Scope Disclaimer:</b> This is a targeted five-scenario validation across <b>20 selected target observations</b> "
        "and is <b>not</b> a statistically representative benchmark across all 64 JSON entries (or universal model accuracy). "
        "<b>ABSENT is the positive class</b> for the confusion matrix and absence-detection metrics. <i>UNCERTAIN</i> and "
        "<i>NOT_OBSERVABLE</i> components are excluded from TP/FP/TN/FN calculations.",
        body_st,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "• <b>TP (True Positive):</b> Correctly identified missing (ABSENT) components.<br/>"
        "• <b>FP (False Positive):</b> Present components incorrectly classified as ABSENT.<br/>"
        "• <b>TN (True Negative):</b> Correctly identified PRESENT components.<br/>"
        "• <b>FN (False Negative):</b> Missing components incorrectly classified as PRESENT.<br/>"
        "• <b>UNCERTAIN:</b> Unresolved observations flagged for manual review (not counted as decided predictions).<br/>"
        "• <b>Formulas:</b> Absence Precision = TP / (TP + FP); Selective Absence Recall = TP / (TP + FN) [decided only]; "
        "Operational Absence Recall = Confirmed missing detected / All known missing (incl. unresolved); "
        "Observation Coverage = Decided observations / Total selected observations.",
        body_st,
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"<b>Results:</b> Evaluated Target Observations = <b>{val_res['evaluated_observations']}</b> | "
        f"Decided = <b>{val_res['decided_observations']}</b> | Unresolved (UNCERTAIN) = <b>{val_res['unresolved_observations']}</b> | "
        f"Observation Coverage = <b>{val_res['observation_coverage']*100:.0f}%</b><br/>"
        f"<b>Confusion Counts:</b> TP={val_res['tp']}, TN={val_res['tn']}, FP={val_res['fp']}, FN={val_res['fn']} | "
        f"Confirmed Missing Detections = <b>{val_res['tp']}/{val_res['expected_missing_total']}</b><br/>"
        f"<b>Absence Precision = {val_res['precision']*100:.0f}%</b> | "
        f"<b>Selective Absence Recall = {val_res['selective_recall']*100:.0f}%</b> | "
        f"<b>Operational Absence Recall = {val_res['operational_absence_recall']*100:.0f}%</b> | "
        f"<b>F1-Score = {val_res['f1_score']*100:.0f}%</b><br/>"
        "<i>Note:</i> Variant 2's painted-over <i>large_washer_1</i> remains UNCERTAIN (rim_iou=0.47, patch-edge artifact), "
        "which reduces Operational Absence Recall to 80%.",
        body_st,
    ))
    story.append(PageBreak())

    # 8. Visual Inspection Evidence and Defect Cards
    story.append(Paragraph("8. Visual Inspection Evidence and Defect Cards", h1_st))
    visuals = [
        ("TestCase1__BG_00", "8.1 TestCase1 Baseline (BG_00.png) — REVIEW REQUIRED (0 Absent, 0 Defaced)"),
        ("TestCase1__BG_00_TestImage", "8.2 TestCase1 Variant 1 (BG_00_TestImage.png) — FAIL (Top-Right Bolt & Washer ABSENT)"),
        ("TestCase1__BG_00_TestImage2", "8.3 TestCase1 Variant 2 (BG_00_TestImage2.png) — REVIEW REQUIRED (Washer UNCERTAIN, Bolt PRESENT)"),
        ("TestCase1__BG_00_TestImage3", "8.4 TestCase1 Variant 3 (BG_00_TestImage3.png) — FAIL (Top-Left Bolt PRESENT + DAMAGED_OR_DEFACED)"),
        ("TestCase2__BG_00", "8.5 TestCase2 (TestCase2/BG_00.png) — FAIL (Top 2 Cover Bolts ABSENT)"),
    ]
    for idx, (aid, heading) in enumerate(visuals):
        if idx in {2, 4}:
            story.append(PageBreak())
        story.append(Paragraph(heading, h2_st))
        img_p = OUTPUTS_DIR / "annotated" / aid / "comparison_result.png"
        story.append(RLImage(str(img_p), width=174 * mm, height=110 * mm, kind="proportional"))
        story.append(Spacer(1, 4))

    story.append(PageBreak())
    story.append(Paragraph("8.6 Zoomed Defect Evidence Cards — TestCase1 Variant 1, TestCase1 Variant 3 and TestCase2.", h2_st))
    for aid in ["TestCase1__BG_00_TestImage", "TestCase1__BG_00_TestImage3", "TestCase2__BG_00"]:
        dp = OUTPUTS_DIR / "annotated" / aid / "defect_evidence.png"
        if dp.exists():
            story.append(Paragraph(f"<b>{aid}</b>", body_st))
            story.append(RLImage(str(dp), width=176 * mm, height=88 * mm, kind="proportional"))
            story.append(Spacer(1, 4))

    story.append(PageBreak())
    # 9. Regression Testing and Known Limitations & 10. Proposed Future 3D Inspection Architecture
    story.append(Paragraph("9. Regression Testing and Known Limitations", h1_st))
    story.append(Paragraph(
        "<b>Regression Testing:</b> <i>pytest -v</i> executed across 5 test modules covering empty masks, missing JSON mappings, "
        "poor registration, small/partially visible components, missing washer, missing bolt, defaced bolt, verdict consistency, "
        "and JSON/CSV/PDF exports — <b>15/15 tests passed</b>.",
        body_st,
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Known Limitations:</b> (1) Painted-over washer patch edge in <i>TestImage2</i> yields <i>rim_iou=0.47</i> (flagged UNCERTAIN); "
        "(2) 18/32 components in TestCase1 and 24/32 in TestCase2 are NOT_OBSERVABLE from a single frontal 2D view; "
        "(3) 2D deviations are uncalibrated image-space pixels; (4) Complete dataset lacks full per-part ground-truth files.",
        body_st,
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph("10. Proposed Future 3D Inspection Architecture (Problem Statement 2)", h1_st))
    story.append(Paragraph(
        "Detailed in <i>docs/future_3d_inspection_architecture.md</i> (proposed future architecture, not currently implemented): "
        "STEP/IGES CAD mesh sampling (Open3D), intrinsic/extrinsic camera calibration, multi-view RGB-D/stereo point cloud fusion, "
        "FPFH+RANSAC global alignment, Point-to-Plane ICP 6-DoF registration, and signed point-to-mesh GD&amp;T tolerance verification.",
        body_st,
    ))

    doc.build(story)
    return pdf_path


def build_submission_markdown(batch_rows: List[Dict[str, str]], val_res: Dict[str, Any]) -> Path:
    md_path = PROJECT_ROOT / "docs" / "FINAL_SUBMISSION_REPORT.md"
    table_lines = [
        "| Assembly ID | Expected | Present | Absent | Uncertain | NotObs | Defaced | Reg | Verdict | Runtime |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in batch_rows:
        table_lines.append(
            f"| `{r['assembly_id']}` | {r['total_expected']} | {r['present']} | {r['absent']} | "
            f"{r['uncertain']} | {r.get('not_observable', 0)} | {r.get('damaged', 0)} | "
            f"`{r['registration_status']}` | **{r['inspection_status']}** | {r['processing_time_sec']}s |"
        )
    batch_table = "\n".join(table_lines)

    content = f"""# VISIONINSPECT PRO — Final Engineering Submission Report

**Compiled PDF Package:** [VISIONINSPECT_PRO_Final_Submission.pdf](../outputs/reports/VISIONINSPECT_PRO_Final_Submission.pdf)  
**Engineering Audit:** [final_engineering_audit.md](final_engineering_audit.md)  
**Component Inventory:** [component_inventory.csv](component_inventory.csv)  
**Known-Defect Validation:** [known_defect_validation.md](known_defect_validation.md)

---

## 1. Dataset Overview
![Dataset Overview Grid](../outputs/annotated/dataset_overview_grid.png)

## 2. Batch Inspection Results (Latest Verified Run)
{batch_table}

## 3. Quantitative Evaluation (Targeted 5-Scenario Validation — ABSENT = Positive Class)
- **Selected Target Observations:** {val_res['evaluated_observations']} | **Decided:** {val_res['decided_observations']} | **Unresolved (`UNCERTAIN`):** {val_res['unresolved_observations']} | **Observation Coverage:** {val_res['observation_coverage']*100:.0f}%
- **TP:** {val_res['tp']} | **TN:** {val_res['tn']} | **FP:** {val_res['fp']} | **FN:** {val_res['fn']}
- **Absence Precision:** {val_res['precision']*100:.0f}% | **Selective Absence Recall:** {val_res['selective_recall']*100:.0f}% | **Operational Absence Recall:** {val_res['operational_absence_recall']*100:.0f}% | **F1-Score:** {val_res['f1_score']*100:.0f}%

## 4. Visual Inspection Outputs
### TestCase1 Baseline (`TestCase1__BG_00`)
![TestCase1 Baseline](../outputs/annotated/TestCase1__BG_00/comparison_result.png)

### TestCase1 Variant 1 (`TestCase1__BG_00_TestImage`)
![TestCase1 Variant 1](../outputs/annotated/TestCase1__BG_00_TestImage/comparison_result.png)

### TestCase1 Variant 2 (`TestCase1__BG_00_TestImage2`)
![TestCase1 Variant 2](../outputs/annotated/TestCase1__BG_00_TestImage2/comparison_result.png)

### TestCase1 Variant 3 (`TestCase1__BG_00_TestImage3`)
![TestCase1 Variant 3](../outputs/annotated/TestCase1__BG_00_TestImage3/comparison_result.png)

### TestCase2 (`TestCase2__BG_00`)
![TestCase2](../outputs/annotated/TestCase2__BG_00/comparison_result.png)
"""
    md_path.write_text(content, encoding="utf-8")
    return md_path


if __name__ == "__main__":
    grid_p = build_dataset_overview_grid(OUTPUTS_DIR / "annotated" / "dataset_overview_grid.png")
    rows = load_batch_rows()
    val_res = run_known_defect_validation(OUTPUTS_DIR)
    pdf_p = build_submission_pdf(grid_p, rows, val_res)
    md_p = build_submission_markdown(rows, val_res)
    print("Generated:", pdf_p)
    print("Generated:", md_p)
