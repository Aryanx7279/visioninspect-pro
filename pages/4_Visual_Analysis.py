"""VISIONINSPECT PRO — Page 5: Visual Analysis."""

from __future__ import annotations

import cv2
import streamlit as st

from src.visualization import render_real_annotations
from src.ui_theme import apply_industrial_theme, bgr_to_rgb, init_session_state, render_page_header

st.set_page_config(page_title="Visual Analysis | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Visual Analysis",
    "Interactive CAD-to-Real comparison, registration overlays, difference heatmaps, and component highlighting.",
)

results = st.session_state["inspection_results"]
if not results:
    st.info("No inspection results yet. Run an inspection in **Inspection Workspace** first.")
    st.stop()

ids = list(results.keys())
default_idx = ids.index(st.session_state["latest_assembly_id"]) if st.session_state["latest_assembly_id"] in ids else 0
sel_id = st.selectbox("Select Assembly", ids, index=default_idx)
res = results[sel_id]

with st.sidebar:
    st.subheader("Visual Controls")
    view_mode = st.radio(
        "View Mode",
        [
            "Combined Inspection Board",
            "Defect Evidence Cards",
            "CAD vs Real Side-by-Side",
            "Registered CAD-Edge Overlay",
            "Structural Difference Heatmap",
            "Registration Keypoint Matches",
        ],
    )
    show_present = st.checkbox("Show PRESENT (Green)", value=True)
    show_absent = st.checkbox("Show ABSENT (Red)", value=True)
    show_uncertain = st.checkbox("Show UNCERTAIN (Yellow)", value=True)
    show_not_obs = st.checkbox("Show NOT_OBSERVABLE (Gray)", value=False)

    comp_choices = ["None"] + [f"#{d.stencil_value} {d.name}" for d in res.detections]
    hl_choice = st.selectbox("Highlight Component", comp_choices)
    hl_id = None
    if hl_choice != "None":
        sv = int(hl_choice.split(" ")[0].lstrip("#"))
        hl_det = next((d for d in res.detections if d.stencil_value == sv), None)
        if hl_det:
            hl_id = hl_det.component_id

warped_real_vis = res.registration.warped_real_to_cad if res.registration.warped_real_to_cad is not None else res.real_prep.bgr
dynamic_real_ann = render_real_annotations(
    warped_real_vis,
    res.detections,
    res.deviations,
    show_present=show_present,
    show_absent=show_absent,
    show_uncertain=show_uncertain,
    show_not_observable=show_not_obs,
    highlight_component_id=hl_id,
)

if view_mode == "Combined Inspection Board":
    st.image(bgr_to_rgb(res.combined_view), use_container_width=True)
elif view_mode == "Defect Evidence Cards":
    st.image(bgr_to_rgb(res.defect_evidence_bgr), use_container_width=True)
elif view_mode == "CAD vs Real Side-by-Side":
    c1, c2 = st.columns(2)
    with c1:
        st.caption("CAD Component Map")
        st.image(bgr_to_rgb(res.cad_annotated), use_container_width=True)
    with c2:
        st.caption("Annotated Registered Real Assembly")
        st.image(bgr_to_rgb(dynamic_real_ann), use_container_width=True)
elif view_mode == "Registered CAD-Edge Overlay":
    st.image(bgr_to_rgb(res.registered_overlay), use_container_width=True)
elif view_mode == "Structural Difference Heatmap":
    st.caption(
        f"Mean normalized foreground gradient difference: `{res.mean_structural_diff:.4f}`. "
        "Note: visual differences may also arise from illumination, specular reflections, and surface texture."
    )
    st.image(bgr_to_rgb(res.heatmap_bgr), use_container_width=True)
elif view_mode == "Registration Keypoint Matches":
    if res.registration.diagnostic_image is not None:
        st.image(bgr_to_rgb(res.registration.diagnostic_image), use_container_width=True)

if hl_id is not None:
    det = next(d for d in res.detections if d.component_id == hl_id)
    st.subheader(f"Highlighted Component: #{det.stencil_value} {det.name}")
    st.json(
        {
            "status": det.status,
            "condition_status": det.condition_status,
            "heuristic_confidence": det.heuristic_confidence,
            "combined_score": det.combined_score,
            "scores": det.scores,
            "cad_bbox": det.cad_bbox,
            "observed_bbox": det.observed_bbox,
            "explanation": det.explanation,
            "recommended_action": det.recommended_action,
        }
    )
