"""Shared industrial UI styling and session-state helpers for VISIONINSPECT PRO."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from config.settings import DATASET_DIR, InspectionConfig
from src.data_loader import discover_dataset


def apply_industrial_theme() -> None:
    """Inject restrained industrial dark-navy styling and clean typography."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }
        .vip-header {
            background: linear-gradient(135deg, #111A2E 0%, #17233B 100%);
            border: 1px solid #24324D;
            border-left: 4px solid #38BDF8;
            border-radius: 8px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.2rem;
        }
        .vip-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #F8FAFC;
            margin: 0;
        }
        .vip-tagline {
            font-size: 0.88rem;
            color: #94A3B8;
            margin-top: 0.25rem;
        }
        .vip-card {
            background-color: #131C31;
            border: 1px solid #24324D;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.8rem;
        }
        .vip-kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
        }
        .vip-kpi-val {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F1F5F9;
            margin-top: 0.15rem;
        }
        .badge-pass { color: #34D399; font-weight: 700; }
        .badge-fail { color: #F87171; font-weight: 700; }
        .badge-review { color: #FBBF24; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render consistent top banner across all pages."""
    st.markdown(
        f"""
        <div class="vip-header">
            <div class="vip-title">{title}</div>
            <div class="vip-tagline">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize shared Streamlit session state keys."""
    if "dataset_groups" not in st.session_state:
        st.session_state["dataset_groups"] = discover_dataset(DATASET_DIR)
    if "inspection_config" not in st.session_state:
        st.session_state["inspection_config"] = InspectionConfig()
    if "inspection_results" not in st.session_state:
        st.session_state["inspection_results"] = {}
    if "latest_assembly_id" not in st.session_state:
        st.session_state["latest_assembly_id"] = None
    if "batch_rows" not in st.session_state:
        st.session_state["batch_rows"] = []
    if "batch_paths" not in st.session_state:
        st.session_state["batch_paths"] = {}


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV image to RGB for Streamlit display."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
