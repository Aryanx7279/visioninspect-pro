"""VISIONINSPECT PRO — Page 7: Algorithm Lab."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import compare_matching_methods, evaluate_against_ground_truth
from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(page_title="Algorithm Lab | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Algorithm Comparison Lab",
    "Empirical comparison of ORB, Template Matching, SSIM, Contour Matching, Edge IoU, and Combined Hybrid Fusion.",
)

results = st.session_state["inspection_results"]
if not results:
    st.info("No inspection results yet. Run an inspection in **Inspection Workspace** first.")
    st.stop()

ids = list(results.keys())
default_idx = ids.index(st.session_state["latest_assembly_id"]) if st.session_state["latest_assembly_id"] in ids else 0
sel_id = st.selectbox("Select Inspected Assembly", ids, index=default_idx)
res = results[sel_id]
cfg = st.session_state["inspection_config"]

comp_rows = compare_matching_methods(res.detections, cfg.detection)
df_alg = pd.DataFrame(comp_rows)
st.dataframe(df_alg, use_container_width=True, hide_index=True)

fig = px.bar(
    df_alg,
    x="method",
    y="mean_score",
    color="method",
    title="Mean Matching Score Across Observable Components",
)
fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#E2E8F0", showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Known-Defect 5-Scenario Validation Dashboard")
from src.known_defect_validator import run_known_defect_validation
val_summary = run_known_defect_validation()
if val_summary["rows"]:
    st.caption(
        "Targeted 5-scenario validation across 20 selected target observations "
        "(not a statistically representative benchmark across all 64 JSON entries). "
        "`UNCERTAIN` and `NOT_OBSERVABLE` components are excluded from TP/TN."
    )
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Evaluated / Decided", f"{val_summary['evaluated_observations']} / {val_summary['decided_observations']}")
    m2.metric("Unresolved (Uncertain)", val_summary["unresolved_observations"])
    m3.metric("Confirmed Missing", f"{val_summary['tp']}/{val_summary['expected_missing_total']}")
    m4.metric("Selective Recall", f"{val_summary['selective_recall']*100:.0f}%")
    m5.metric("Operational Recall", f"{val_summary['operational_absence_recall']*100:.0f}%")
    m6.metric("Obs. Coverage", f"{val_summary['observation_coverage']*100:.0f}%")
    st.dataframe(pd.DataFrame(val_summary["rows"]), use_container_width=True, hide_index=True)
else:
    gt_report = evaluate_against_ground_truth(res.detections, ground_truth=None)
    st.warning(gt_report["note"])
