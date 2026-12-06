"""VISIONINSPECT PRO — Page 1: Overview."""

from __future__ import annotations

import streamlit as st

from config.settings import DATASET_DIR
from src.data_loader import discover_dataset
from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(
    page_title="VISIONINSPECT PRO",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_industrial_theme()
init_session_state()

render_page_header(
    "VISIONINSPECT PRO",
    "Intelligent Visual Verification for Precision Manufacturing — CAD-to-Real Assembly Quality Inspection",
)

groups = st.session_state["dataset_groups"]
results = st.session_state["inspection_results"]
latest_id = st.session_state["latest_assembly_id"]
latest_res = results.get(latest_id) if latest_id else None

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="vip-card"><div class="vip-kpi-label">Loaded Assemblies</div>'
        f'<div class="vip-kpi-val">{len(groups)}</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="vip-card"><div class="vip-kpi-label">Inspections Completed</div>'
        f'<div class="vip-kpi-val">{len(results)}</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    status_str = latest_res.summary.overall_status if latest_res else "NOT RUN"
    badge_cls = (
        "badge-pass" if status_str == "PASS"
        else ("badge-fail" if status_str == "FAIL" else "badge-review")
    )
    st.markdown(
        f'<div class="vip-card"><div class="vip-kpi-label">Latest Inspection Status</div>'
        f'<div class="vip-kpi-val {badge_cls}">{status_str}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    comp_str = f"{latest_res.summary.completeness_pct:.1f}%" if latest_res else "—"
    st.markdown(
        f'<div class="vip-card"><div class="vip-kpi-label">Latest Completeness</div>'
        f'<div class="vip-kpi-val">{comp_str}</div></div>',
        unsafe_allow_html=True,
    )

col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    st.subheader("Inspection Pipeline Architecture")
    st.markdown(
        """
        1. **Dataset Forensics & Validation**: Discovers CAD (`FG_00.png` / `*_CAD.png`), physical photographs (`BG_00*.png` / `*_Real.*`), stencil masks, and part mappings.
        2. **CAD Component Intelligence**: Extracts binary masks, filters rendering specks, computes geometric descriptors, and assigns deterministic component colors.
        3. **Configurable Preprocessing**: Aspect-preserving normalization, Gaussian denoising, CLAHE contrast enhancement, and Canny/Sobel edge extraction.
        4. **Intelligent Registration**: ORB + RANSAC homography with automatic gradient-domain ECC fallback and strict registration quality gating (`GOOD` / `ACCEPTABLE` / `POOR` / `FAILED`).
        5. **Hybrid Component Verification**: Multi-cue fusion (`Edge IoU`, `SSIM`, `Template Matching`, `Gradient Correlation`, `Contour Similarity`, `Local ORB`) with visibility/occlusion guards.
        6. **Explainable QA & Reporting**: Component-level rationale, 2D image-space deviation metrics, difference heatmaps, and ReportLab PDF / JSON / CSV exports.
        """
    )

with col_right:
    st.subheader("Quick-Start Workflow")
    st.markdown(
        f"""
        - **Dataset Root**: `{DATASET_DIR}`
        - **Step 1**: Open **Dataset Explorer** to inspect matched assembly groups, resolutions, and stencil mappings.
        - **Step 2**: Open **Inspection Workspace** to configure thresholds and run a single or batch inspection.
        - **Step 3**: Review **Results Dashboard**, **Visual Analysis**, and **Component Inspector** for explainable decisions.
        - **Step 4**: Export annotated PNGs, JSON, CSV, and PDF reports in **Reports**.
        """
    )
    if st.button("Rescan Dataset Directory", use_container_width=True):
        st.session_state["dataset_groups"] = discover_dataset(DATASET_DIR)
        st.rerun()
