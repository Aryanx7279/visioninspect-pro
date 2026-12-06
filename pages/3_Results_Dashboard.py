"""VISIONINSPECT PRO — Page 4: Results Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(page_title="Results Dashboard | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Results Dashboard",
    "Assembly-level quality metrics, component status breakdown, and batch summary.",
)

results = st.session_state["inspection_results"]
if not results:
    st.info("No inspection results yet. Run an inspection in **Inspection Workspace** first.")
    st.stop()

ids = list(results.keys())
default_idx = ids.index(st.session_state["latest_assembly_id"]) if st.session_state["latest_assembly_id"] in ids else 0
sel_id = st.selectbox("Select Inspected Assembly", ids, index=default_idx)
res = results[sel_id]
s = res.summary

c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("Overall Verdict", s.overall_status)
c2.metric("Completeness", f"{s.completeness_pct:.1f}%")
c3.metric("Present", s.present_count)
c4.metric("Absent", s.absent_count)
c5.metric("Uncertain", s.uncertain_count)
c6.metric("Not Observable", s.not_observable_count)
c7.metric("Defaced", s.damaged_count)

st.caption(
    f"**Verdict Rationale:** {s.status_reason} | "
    f"**Registration:** {res.registration.status} ({res.registration.method_used}, "
    f"CC={res.registration.ecc_correlation:.3f}, residual={res.registration.mean_edge_residual_px:.2f} px) | "
    f"**Runtime:** {res.elapsed_sec:.2f}s"
)

col_a, col_b = st.columns(2)
with col_a:
    counts_df = pd.DataFrame(
        {
            "Status": ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_OBSERVABLE", "DAMAGED_OR_DEFACED"],
            "Count": [s.present_count, s.absent_count, s.uncertain_count, s.not_observable_count, s.damaged_count],
        }
    )
    fig_pie = px.pie(
        counts_df,
        names="Status",
        values="Count",
        color="Status",
        color_discrete_map={
            "PRESENT": "#34D399",
            "ABSENT": "#F87171",
            "UNCERTAIN": "#FBBF24",
            "NOT_OBSERVABLE": "#94A3B8",
            "DAMAGED_OR_DEFACED": "#38BDF8",
        },
        title="Component Classification Distribution",
        hole=0.45,
    )
    fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E2E8F0")
    st.plotly_chart(fig_pie, use_container_width=True)

with col_b:
    obs_dets = [d for d in res.detections if d.is_observable]
    if obs_dets:
        score_df = pd.DataFrame(
            [
                {
                    "Component": f"#{d.stencil_value} {d.name[:20]}",
                    "Combined Score": d.combined_score,
                    "Status": d.status,
                }
                for d in obs_dets
            ]
        )
        fig_bar = px.bar(
            score_df,
            x="Component",
            y="Combined Score",
            color="Status",
            color_discrete_map={"PRESENT": "#34D399", "ABSENT": "#F87171", "UNCERTAIN": "#FBBF24"},
            title="Observable Component Evidence Scores",
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
            xaxis_tickangle=-35,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

if st.session_state["batch_rows"]:
    st.subheader("Batch Inspection Comparison")
    st.dataframe(pd.DataFrame(st.session_state["batch_rows"]), use_container_width=True, hide_index=True)
