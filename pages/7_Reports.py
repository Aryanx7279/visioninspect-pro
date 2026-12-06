"""VISIONINSPECT PRO — Page 8: Reports & Downloads."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.ui_theme import apply_industrial_theme, init_session_state, render_page_header

st.set_page_config(page_title="Reports | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Inspection Reports & Exports",
    "Download annotated visual evidence, structured JSON/CSV logs, and ReportLab PDF QA reports.",
)

results = st.session_state["inspection_results"]
if not results:
    st.info("No inspection results yet. Run an inspection in **Inspection Workspace** first.")
    st.stop()

ids = list(results.keys())
default_idx = ids.index(st.session_state["latest_assembly_id"]) if st.session_state["latest_assembly_id"] in ids else 0
sel_id = st.selectbox("Select Assembly Report", ids, index=default_idx)
res = results[sel_id]

st.subheader(f"Artifacts for `{res.assembly_id}` (`{res.inspection_id}`)")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Structured & PDF Reports**")
    for key, label, mime in [
        ("pdf", "Download PDF Quality Report", "application/pdf"),
        ("json", "Download Inspection JSON", "application/json"),
        ("csv", "Download Component CSV", "text/csv"),
    ]:
        p = res.output_paths.get(key)
        if p and Path(p).exists():
            with open(p, "rb") as f:
                st.download_button(label, data=f.read(), file_name=Path(p).name, mime=mime, use_container_width=True)

with col2:
    st.markdown("**High-Resolution Annotated Images**")
    for key, label in [
        ("combined", "Download Comparison Result Board (PNG)"),
        ("defect_evidence", "Download Defect Evidence Cards (PNG)"),
        ("cad_annotated", "Download CAD Component Map (PNG)"),
        ("real_annotated", "Download Annotated Real Assembly (PNG)"),
        ("heatmap", "Download Difference Heatmap (PNG)"),
    ]:
        p = res.output_paths.get(key)
        if p and Path(p).exists():
            with open(p, "rb") as f:
                st.download_button(label, data=f.read(), file_name=Path(p).name, mime="image/png", use_container_width=True)

if st.session_state["batch_paths"]:
    st.divider()
    st.subheader("Batch Summary Reports")
    b1, b2 = st.columns(2)
    bp = st.session_state["batch_paths"]
    if "csv" in bp and Path(bp["csv"]).exists():
        with open(bp["csv"], "rb") as f:
            b1.download_button("Download Batch CSV", data=f.read(), file_name="batch_summary.csv", mime="text/csv", use_container_width=True)
    if "json" in bp and Path(bp["json"]).exists():
        with open(bp["json"], "rb") as f:
            b2.download_button("Download Batch JSON", data=f.read(), file_name="batch_summary.json", mime="application/json", use_container_width=True)
