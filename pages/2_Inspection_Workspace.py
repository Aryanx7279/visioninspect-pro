"""VISIONINSPECT PRO — Page 3: Inspection Workspace."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import InspectionConfig
from src.pipeline import run_single_inspection, run_batch_inspection
from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(page_title="Inspection Workspace | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Inspection Workspace",
    "Configure preprocessing, registration, and detection thresholds, then execute single or batch inspection.",
)

groups = st.session_state["dataset_groups"]
if not groups:
    st.warning("No assembly groups found in `dataset/`.")
    st.stop()

cfg: InspectionConfig = st.session_state["inspection_config"]

with st.expander("Pipeline Configuration", expanded=True):
    col_p, col_r, col_d = st.columns(3)
    with col_p:
        st.markdown("**Preprocessing**")
        cfg.preprocessing.normalize_resolution = st.checkbox("Normalize Resolution", value=cfg.preprocessing.normalize_resolution)
        cfg.preprocessing.max_dimension = st.slider("Max Working Dimension (px)", 800, 2400, cfg.preprocessing.max_dimension, 200)
        cfg.preprocessing.gaussian_denoise = st.checkbox("Gaussian Denoise", value=cfg.preprocessing.gaussian_denoise)
        cfg.preprocessing.clahe_enhance = st.checkbox("CLAHE Contrast Enhance", value=cfg.preprocessing.clahe_enhance)
        cfg.preprocessing.color_normalization = st.checkbox("LAB Color Normalization", value=cfg.preprocessing.color_normalization)
        cfg.preprocessing.background_suppression = st.checkbox("CAD Foreground Masking", value=cfg.preprocessing.background_suppression)

    with col_r:
        st.markdown("**Image Registration**")
        methods = ["AUTO", "ORB_HOMOGRAPHY", "ECC", "ORB_PLUS_ECC"]
        cfg.registration.method = st.selectbox("Registration Strategy", methods, index=methods.index(cfg.registration.method))
        cfg.registration.orb_n_features = st.slider("ORB Max Keypoints", 1000, 8000, cfg.registration.orb_n_features, 500)
        cfg.registration.ransac_reproj_thresh = st.slider("RANSAC Threshold (px)", 2.0, 12.0, cfg.registration.ransac_reproj_thresh, 0.5)
        cfg.registration.enable_ecc_refinement = st.checkbox("Enable Gradient ECC Refinement", value=cfg.registration.enable_ecc_refinement)

    with col_d:
        st.markdown("**Detection & Deviation Thresholds**")
        cfg.detection.present_threshold = st.slider("Present Threshold", 0.30, 0.80, cfg.detection.present_threshold, 0.02)
        cfg.detection.absent_threshold = st.slider("Absent Threshold", 0.10, 0.50, cfg.detection.absent_threshold, 0.02)
        cfg.detection.min_inspectable_area_px = st.slider("Min Inspectable Area (px)", 100, 2000, cfg.detection.min_inspectable_area_px, 50)
        cfg.deviation.max_centroid_shift_px = st.slider("Max 2D Centroid Shift (px)", 5.0, 50.0, cfg.deviation.max_centroid_shift_px, 1.0)

st.divider()

tab_single, tab_batch = st.tabs(["Single Assembly Inspection", "Batch Inspection (All Groups)"])

with tab_single:
    selected_id = st.selectbox("Target Assembly", [g.assembly_id for g in groups], key="ws_single_sel")
    target_group = next(g for g in groups if g.assembly_id == selected_id)

    if st.button("Run Inspection", type="primary", use_container_width=True):
        prog_bar = st.progress(0.0, text="Starting inspection...")
        status_box = st.empty()

        def _cb(pct: float, msg: str) -> None:
            prog_bar.progress(min(max(pct, 0.0), 1.0), text=msg)
            status_box.caption(msg)

        try:
            res = run_single_inspection(target_group, config=cfg, progress_cb=_cb)
            st.session_state["inspection_results"][res.assembly_id] = res
            st.session_state["latest_assembly_id"] = res.assembly_id
            st.success(
                f"Completed `{res.assembly_id}` in {res.elapsed_sec:.2f}s — "
                f"Verdict: **{res.summary.overall_status}** | "
                f"Registration: **{res.registration.status}** ({res.registration.method_used})"
            )
        except Exception as exc:
            st.error(f"Inspection failed: {exc}")

with tab_batch:
    st.markdown(f"Run automated inspection across all **{len(groups)}** discovered assembly groups.")
    if st.button("Run Batch Inspection", type="primary", use_container_width=True):
        with st.spinner("Running batch inspection across all assemblies..."):
            batch_res, batch_rows, batch_paths = run_batch_inspection(groups, config=cfg)
            for r in batch_res:
                st.session_state["inspection_results"][r.assembly_id] = r
                st.session_state["latest_assembly_id"] = r.assembly_id
            st.session_state["batch_rows"] = batch_rows
            st.session_state["batch_paths"] = batch_paths
        st.success(f"Batch complete: {len(batch_res)}/{len(groups)} assemblies processed.")

    if st.session_state["batch_rows"]:
        st.subheader("Batch Summary Table")
        st.dataframe(pd.DataFrame(st.session_state["batch_rows"]), use_container_width=True, hide_index=True)
