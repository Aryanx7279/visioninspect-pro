"""VISIONINSPECT PRO — Page 6: Component Inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(page_title="Component Inspector | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Component Inspector",
    "Searchable component-level diagnostics, explainability rationales, and 2D image-space deviation metrics.",
)

results = st.session_state["inspection_results"]
if not results:
    st.info("No inspection results yet. Run an inspection in **Inspection Workspace** first.")
    st.stop()

ids = list(results.keys())
default_idx = ids.index(st.session_state["latest_assembly_id"]) if st.session_state["latest_assembly_id"] in ids else 0
sel_id = st.selectbox("Select Assembly", ids, index=default_idx)
res = results[sel_id]

col_f1, col_f2 = st.columns([2, 1])
with col_f1:
    query = st.text_input("Search Component Name", "")
with col_f2:
    status_filter = st.multiselect(
        "Filter Status",
        ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_OBSERVABLE"],
        default=["PRESENT", "ABSENT", "UNCERTAIN", "NOT_OBSERVABLE"],
    )

dev_map = {d.component_id: d for d in res.deviations}
filtered = [
    d for d in res.detections
    if d.status in status_filter and (not query or query.lower() in d.name.lower())
]

rows = [
    {
        "SV": d.stencil_value,
        "Name": d.name,
        "Type": d.component_type,
        "Presence": d.status,
        "Condition": d.condition_status,
        "Heuristic Conf": d.heuristic_confidence,
        "Match Score": d.combined_score,
        "Edge IoU": d.scores.get("edge_iou", 0.0),
        "Rim IoU": d.scores.get("washer_rim_iou", 0.0),
        "Interior": d.scores.get("fastener_interior", 0.0),
        "Observable": d.is_observable,
        "2D Shift (px)": round(dev_map[d.component_id].euclidean_shift_px, 1)
        if dev_map.get(d.component_id) and dev_map[d.component_id].euclidean_shift_px is not None
        else None,
    }
    for d in filtered
]
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if filtered:
    sel_comp_label = st.selectbox(
        "Inspect Component Details",
        [f"#{d.stencil_value} {d.name}" for d in filtered],
    )
    sv_sel = int(sel_comp_label.split(" ")[0].lstrip("#"))
    det = next(d for d in filtered if d.stencil_value == sv_sel)
    dev = dev_map.get(det.component_id)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Detection & Explainability")
        st.markdown(
            f"**Presence:** `{det.status}` &nbsp;|&nbsp; **Condition:** `{det.condition_status}` &nbsp;|&nbsp; "
            f"**Heuristic Conf:** `{det.heuristic_confidence:.2f}` &nbsp;|&nbsp; **Match Score:** `{det.combined_score:.3f}`"
        )
        st.info(f"{det.explanation}\n\n**Recommended Action:** {det.recommended_action}")
        st.json(
            {
                "expected_cad_bbox": det.cad_bbox,
                "expected_centroid": [round(det.expected_centroid[0], 1), round(det.expected_centroid[1], 1)],
                "search_region": det.search_region,
                "observed_bbox": det.observed_bbox,
                "observed_centroid": [round(det.observed_centroid[0], 1), round(det.observed_centroid[1], 1)] if det.observed_centroid else None,
                "individual_scores": det.scores,
                "local_sharpness": det.local_sharpness,
                "local_entropy": det.local_entropy,
                "visibility": det.visibility_note,
            }
        )
    with c2:
        st.subheader("Registration & 2D Deviation Diagnostics")
        st.json(
            {
                "registration_status": res.registration.status,
                "registration_method": res.registration.method_used,
                "inliers": res.registration.inlier_count,
                "ecc_gradient_cc": round(res.registration.ecc_correlation, 4),
                "2d_deviation": dev.to_dict() if dev else None,
            }
        )
