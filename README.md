# VISIONINSPECT PRO

**AI-Powered CAD-to-Real Assembly Verification & Industrial Quality Inspection System**

> Developed for the **VizExperts AI — AI Developer Intern Assignment**  
> **Author:** Aryan Saxena (23BIT0281, Vellore Institute of Technology)

---

## 1. Project Overview

**VISIONINSPECT PRO** is a modular Python + OpenCV + Streamlit industrial quality inspection platform that verifies physical assembly photographs against CAD renderings, component segmentation masks, and part-mapping JSON files. It provides domain-invariant CAD-to-Real registration, component-specific presence and condition verification, explainable AI rationales, 2D image-space deviation analysis, and automated PDF/CSV/JSON reporting.

---

## 2. Original Company Problem Statements

### Problem Statement 1 — Working Code (2D Component Verification)
Given a physical part image (`*_Real.*` / `BG_00*.png`), CAD model rendering (`*_CAD.png` / `FG_00.png`), segmentation mask (`*_Mask.*` / `Mask_00_00.bmp`), and JSON component mapping (`*_PartNamesToPixelMap.json` / `0000.json`), determine whether every expected component is **PRESENT**, **ABSENT**, **UNCERTAIN**, or **NOT_OBSERVABLE**, highlight present and missing parts visually, and produce explainable component-level evidence.

### Problem Statement 2 — High-Level Architecture (3D Location & Dimensions)
Design a high-level architecture to verify whether present components are at the **correct location**, of the **correct dimensions**, and **geometrically consistent** with the CAD model. See [`docs/future_3d_inspection_architecture.md`](docs/future_3d_inspection_architecture.md).

---

## 3. Implemented Features

- **Multi-Schema Data Ingestion & Validation:** Supports both `FG_00.png`/`BG_00*.png`/`Mask_00_00.bmp`/`0000.json` and `*_CAD.png`/`*_Real.*`/`*_Mask.*`/`*_PartNamesToPixelMap.json`.
- **CAD Component Intelligence:** Red-channel stencil extraction (`B=0, G=0, R=StencilValue`), connected-component speck filtering, geometric descriptors, and deterministic component color mapping.
- **Intelligent Registration:** ORB+RANSAC and SIFT+RANSAC with automatic **gradient-domain ECC fallback** (`ECC_GRADIENT_FALLBACK`) and Chamfer edge residual grading (`GOOD`, `ACCEPTABLE`, `POOR`, `FAILED`).
- **Component-Specific Hybrid Detection & Condition Separation:**
  - *Washers:* Annular outer-rim IoU & gradient contrast excluding inner bolt.
  - *Fasteners:* Edge IoU + 40%-eroded interior core structure (separating empty mounting holes from hex bolts) + dark/chroma defacement detection (`DAMAGED_OR_DEFACED`).
  - *Visibility Guards:* Explicit `NOT_OBSERVABLE` classification for empty masks (`0 px`), micro-slivers (`< 450 px`), and sparse fragments (`< 8%` fill ratio).
- **Unified Central Decision Engine:** Single verdict source (`PASS`, `FAIL`, `REVIEW REQUIRED`) shared across Streamlit UI, batch runs, JSON, CSV, and ReportLab PDF reports.
- **8-Page Industrial Streamlit Workbench:** Overview, Dataset Explorer, Inspection Workspace, Results Dashboard, Visual Analysis, Component Inspector, Algorithm Lab, and Reports.

---

## 4. Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.14.0)
- **Computer Vision & Scientific Computing:** OpenCV (`opencv-python`), NumPy, Pillow, scikit-image, SciPy, Pandas
- **UI & Visualization:** Streamlit, Plotly, Matplotlib
- **Reporting & Config:** ReportLab, PyYAML
- **Testing:** pytest

---

## 5. System Architecture

```mermaid
flowchart LR
    A["Input Dataset"] --> B["Preprocessing & CLAHE"]
    A --> C["CAD Component Segmentation"]
    B --> D["Physical Image Registration (ORB/SIFT + ECC Fallback)"]
    C --> D
    D --> E["Component-Specific Hybrid Matching"]
    E --> F["Central Decision & Explainability Engine"]
    F --> G["Visual Annotation & Heatmaps"]
    F --> H["CSV / JSON / ReportLab PDF Export"]
```

---

## 6. Project Directory Structure

```text
visioninspect-pro/
├── app.py                        # Streamlit entry point (Page 1: Overview)
├── pages/                        # Streamlit multipage UI (Pages 2–8)
├── src/                          # Core CV, registration, detection, decision & reporting modules
├── config/settings.py            # Centralized tunable thresholds & configuration
├── assets/vit_logo.png           # Institutional seal asset
├── docs/                         # Audit, dataset analysis, validation & 3D architecture docs
├── tests/                        # pytest regression suite (15 tests)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 7. Input Dataset Format (Authorized Local Setup)

> **Note:** Company-provided CAD, real photographs, segmentation masks, and JSON mappings are excluded from this public repository for confidentiality.

Place your assembly folders inside `dataset/` using either supported naming convention:
- `FG_00.png` (CAD), `BG_00*.png` (Real), `Mask_00_00.bmp` (Mask), `0000.json` (Mapping)
- Or `*_CAD.png`, `*_Real.jpeg`, `*_Mask.png`, `*_PartNamesToPixelMap.json`

---

## 8. Installation & Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser:
1. **Individual Inspection:** Open **Inspection Workspace**, select an assembly, and click **Run Inspection**.
2. **Batch Inspection:** Switch to **Batch Inspection (All Groups)** and click **Run Batch Inspection**.
3. **Export CSV / JSON / PDF:** Open **Reports** to download annotated PNGs, `*_components.csv`, `*_inspection.json`, `batch_summary.csv/json`, and PDF reports.

---

## 9. Regression Testing

```bash
pytest -v
```
Verified result: **15 / 15 tests passed**.

---

## 10. Five-Scenario Validation Summary

| Scenario | Present | Absent | Uncertain | Not Observable | Defaced | Reg Status | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `TestCase1__BG_00` (Baseline) | 13 | 0 | 1 | 18 | 0 | `GOOD` | **REVIEW REQUIRED** |
| `TestCase1__BG_00_TestImage` (Missing bolt+washer) | 10 | 2 | 2 | 18 | 0 | `ACCEPTABLE` | **FAIL** |
| `TestCase1__BG_00_TestImage2` (Missing washer) | 12 | 0 | 2 | 18 | 0 | `GOOD` | **REVIEW REQUIRED** |
| `TestCase1__BG_00_TestImage3` (Defaced bolt) | 12 | 0 | 2 | 18 | 1 | `GOOD` | **FAIL** |
| `TestCase2__BG_00` (2 missing cover bolts) | 6 | 2 | 0 | 24 | 0 | `ACCEPTABLE` | **FAIL** |

- **Targeted Quantitative Metrics (20 selected observations, `ABSENT` = positive class):** `TP=4, TN=15, FP=0, FN=0, UNCERTAIN=1`, Absence Precision = `100%`, Selective Absence Recall = `100%`, Operational Absence Recall = `80%`, Observation Coverage = `95%`.

---

## 11. Known Limitations & Future 3D Architecture

- **Limitations:** Variant 2's painted-over washer boundary remains `UNCERTAIN` (`rim_iou=0.47`); `18/32` (TestCase1) and `24/32` (TestCase2) parts are `NOT_OBSERVABLE` from one 2D view; 2D deviations are uncalibrated pixels. See [`docs/final_engineering_audit.md`](docs/final_engineering_audit.md).
- **Proposed Future 3D Architecture:** Detailed in [`docs/future_3d_inspection_architecture.md`](docs/future_3d_inspection_architecture.md) (STEP/IGES Open3D mesh sampling, multi-view RGB-D/stereo calibration, FPFH+RANSAC + Point-to-Plane ICP, and GD&T deviation heatmaps).
