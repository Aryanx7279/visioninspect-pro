"""VISIONINSPECT PRO — Page 2: Dataset Explorer."""

from __future__ import annotations

import cv2
import pandas as pd
import streamlit as st

from src.data_loader import load_image_bgr, parse_part_mapping_json
from src.dataset_validator import validate_assembly_group
from src.mask_processor import extract_components_from_mask
from src.cad_extractor import render_annotated_cad
from src.ui_theme import apply_industrial_theme, bgr_to_rgb, init_session_state, render_page_header

st.set_page_config(page_title="Dataset Explorer | VISIONINSPECT PRO", layout="wide")
apply_industrial_theme()
init_session_state()

render_page_header(
    "Dataset Explorer",
    "Inspect matched CAD, Real, Mask, and JSON part-mapping groups prior to inspection.",
)

groups = st.session_state["dataset_groups"]
if not groups:
    st.warning("No assembly groups discovered in `dataset/`. Place assembly files in `dataset/` and rescan.")
    st.stop()

group_ids = [g.assembly_id for g in groups]
selected_id = st.selectbox("Select Assembly Group", group_ids)
group = next(g for g in groups if g.assembly_id == selected_id)
val = validate_assembly_group(group)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Validation", "VALID" if val.is_valid else "INVALID")
c2.metric("JSON Components", val.total_json_components)
c3.metric("Non-Zero Masks", val.nonzero_mask_components)
c4.metric("Mask Encoding", val.mask_encoding)

if val.warnings:
    for w in val.warnings:
        st.info(w)
if val.errors:
    for e in val.errors:
        st.error(e)

if not val.is_valid:
    st.stop()

assert group.cad_path and group.real_path and group.mask_path and group.json_path
cad_bgr = load_image_bgr(group.cad_path)
real_bgr = load_image_bgr(group.real_path)
mask_img = cv2.imread(str(group.mask_path), cv2.IMREAD_UNCHANGED)
entries, schema_info = parse_part_mapping_json(group.json_path, group.mask_path.name)
components, _ = extract_components_from_mask(mask_img, entries)
cad_ann, _ = render_annotated_cad(cad_bgr, components)

col1, col2, col3 = st.columns(3)
with col1:
    st.caption(f"CAD Reference (`{group.cad_path.name}`) — {cad_bgr.shape[1]}x{cad_bgr.shape[0]}")
    st.image(bgr_to_rgb(cv2.resize(cad_bgr, (800, 600))), use_container_width=True)
with col2:
    st.caption(f"Real Assembly (`{group.real_path.name}`) — {real_bgr.shape[1]}x{real_bgr.shape[0]}")
    st.image(bgr_to_rgb(cv2.resize(real_bgr, (800, 600))), use_container_width=True)
with col3:
    st.caption(f"Mask Overlay (`{group.mask_path.name}`) — {mask_img.shape[1]}x{mask_img.shape[0]}")
    st.image(bgr_to_rgb(cv2.resize(cad_ann, (800, 600))), use_container_width=True)

st.subheader("Component Inventory & JSON Mapping")
rows = [
    {
        "StencilValue": c.stencil_value,
        "Name": c.name,
        "Empty Mask": c.is_empty,
        "Pixel Area": c.pixel_area,
        "BBox (x,y,w,h)": str(c.bbox),
        "Aspect Ratio": round(c.aspect_ratio, 3),
        "Circularity": round(c.circularity, 3),
        "Filtered Specks (px)": c.filtered_noise_pixels,
    }
    for c in components
]
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
