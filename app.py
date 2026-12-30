"""Premium AI SaaS Streamlit dashboard for Handwritten Indian PIN Code Recognition.

Reuses the existing ``prediction.py`` backend and pre-trained Keras CNN model
(``handwritten_digit_cnn.keras``) without retraining, modifying, or replacing
the model weights. Zero dummy predictions and zero deprecated Streamlit APIs.
"""

from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from prediction import (
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    POSTAL_ZONE_DETAILS,
    POSTAL_ZONE_STRUCTURE,
    SEGMENTATION_MODES,
    THRESHOLD_MODES,
    PinPredictionResult,
    get_model_info,
    load_digit_model,
    predict_pin_code,
    preprocess_image,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HANDWRITTEN PIN CODE RECOGNITION",
    page_icon="📮",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES: list[str] = [
    "📊  Dashboard Overview",
    "🔍  PIN Code Recognition",
    "🧠  Model Architecture",
    "📚  Dataset Information",
    "⚙️  Segmentation Settings",
    "🗺️  Indian PIN Zone Information",
    "🕒  Prediction History",
    "ℹ️  About Project",
]

# ---------------------------------------------------------------------------
# Modern Dark Navy & Electric Blue SaaS Theme CSS
# ---------------------------------------------------------------------------
THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background: #f1f5f9;
        color: #0f172a;
    }

    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.75rem;
        max-width: 1360px;
    }

    /* Hide default Streamlit footer clutter while preserving collapse control */
    footer { visibility: hidden; }

    /* ---------------- Sidebar (Dark Navy & Electric Blue) ---------------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #051024 0%, #091d3a 55%, #0b2447 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.22);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(56, 189, 248, 0.2);
        margin: 0.9rem 0;
    }

    .sb-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.65rem 0.75rem;
        border-radius: 14px;
        background: rgba(37, 99, 235, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.30);
        margin-bottom: 1rem;
    }
    .sb-brand-title {
        font-size: 0.92rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
        letter-spacing: 0.02em;
    }
    .sb-brand-sub {
        font-size: 0.72rem;
        color: #93c5fd;
        font-weight: 500;
        margin-top: 0.1rem;
    }
    .sb-nav-label {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #7dd3fc;
        margin: 0.35rem 0 0.45rem 0.25rem;
    }

    /* Radio styled as SaaS sidebar nav pills */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.28rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        padding: 0.56rem 0.78rem;
        border-radius: 10px;
        border: 1px solid transparent;
        background: transparent;
        cursor: pointer;
        transition: all 0.18s ease;
        margin: 0;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(56, 189, 248, 0.12);
        border-color: rgba(56, 189, 248, 0.24);
        transform: translateX(2px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"] > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 100%);
        border-color: rgba(125, 211, 252, 0.6);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.38);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] p {
        font-size: 0.87rem;
        font-weight: 500;
        color: #cbd5e1;
        margin: 0;
    }

    .sb-status-box {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 12px;
        padding: 0.72rem 0.82rem;
        font-size: 0.78rem;
        line-height: 1.5;
        color: #e2e8f0;
    }

    /* ---------------- Top SaaS Hero Header ---------------- */
    .hero-header {
        background: linear-gradient(135deg, #051024 0%, #0b2447 52%, #1d4ed8 100%);
        border-radius: 20px;
        padding: 1.5rem 1.85rem;
        color: #ffffff;
        box-shadow: 0 16px 38px rgba(5, 16, 36, 0.24);
        border: 1px solid rgba(56, 189, 248, 0.30);
        margin-bottom: 1.35rem;
        position: relative;
        overflow: hidden;
    }
    .hero-header::after {
        content: "";
        position: absolute;
        top: -40%;
        right: -8%;
        width: 340px;
        height: 340px;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.25) 0%, rgba(56, 189, 248, 0) 70%);
        pointer-events: none;
    }
    .hero-flex {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        position: relative;
        z-index: 1;
    }
    .hero-brand {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .hero-logo-wrap {
        width: 56px;
        height: 56px;
        border-radius: 16px;
        background: linear-gradient(135deg, #2563eb 0%, #38bdf8 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 10px 24px rgba(37, 99, 235, 0.45);
        flex-shrink: 0;
    }
    .hero-title {
        font-size: 1.72rem;
        font-weight: 900;
        letter-spacing: 0.015em;
        margin: 0;
        color: #ffffff;
        line-height: 1.15;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        font-weight: 500;
        color: #bae6fd;
        margin: 0.26rem 0 0 0;
    }
    .hero-badges {
        display: flex;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.36rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(186, 230, 253, 0.35);
        color: #ffffff;
        backdrop-filter: blur(8px);
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-ready {
        background: #34d399;
        box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7);
        animation: pulseReady 2s infinite;
    }
    .dot-error { background: #f87171; }
    @keyframes pulseReady {
        0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.65); }
        70% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
        100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }

    /* ---------------- Cards & Animations ---------------- */
    .saas-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        margin-bottom: 1rem;
    }
    .saas-card:hover {
        border-color: #bae6fd;
        box-shadow: 0 10px 26px rgba(11, 36, 71, 0.08);
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(180px, 1fr));
        gap: 1rem;
        margin-bottom: 1.25rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
        display: flex;
        align-items: center;
        gap: 0.95rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #38bdf8;
        box-shadow: 0 12px 28px rgba(37, 99, 235, 0.12);
    }
    .metric-icon {
        width: 48px;
        height: 48px;
        border-radius: 13px;
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        color: #1d4ed8;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        flex-shrink: 0;
        border: 1px solid #bfdbfe;
    }
    .metric-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
    }
    .metric-value {
        font-size: 1.36rem;
        font-weight: 800;
        color: #091d3a;
        margin-top: 0.15rem;
        font-variant-numeric: tabular-nums;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.1rem;
    }

    .page-heading {
        font-size: 1.26rem;
        font-weight: 800;
        color: #091d3a;
        margin: 0.1rem 0 0.2rem 0;
        letter-spacing: -0.01em;
    }
    .page-caption {
        font-size: 0.88rem;
        color: #475569;
        margin: 0 0 1rem 0;
    }

    /* Pipeline step cards */
    .flow-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(110px, 1fr));
        gap: 0.7rem;
        margin: 0.6rem 0 0.2rem 0;
    }
    .flow-step {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #2563eb;
        border-radius: 12px;
        padding: 0.85rem 0.75rem;
        text-align: center;
        transition: transform 0.18s ease, border-top-color 0.18s ease;
    }
    .flow-step:hover {
        transform: translateY(-2px);
        border-top-color: #0ea5e9;
    }
    .flow-num {
        font-size: 0.68rem;
        font-weight: 800;
        color: #2563eb;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .flow-title {
        font-size: 0.88rem;
        font-weight: 800;
        color: #091d3a;
        margin: 0.28rem 0 0.2rem 0;
    }
    .flow-desc {
        font-size: 0.74rem;
        color: #64748b;
        line-height: 1.35;
    }

    /* Architecture diagram blocks */
    .arch-flow {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        padding: 0.85rem 0.25rem;
        justify-content: center;
    }
    .arch-node {
        background: linear-gradient(180deg, #0b2447 0%, #173a6e 100%);
        color: #ffffff;
        border-radius: 12px;
        padding: 0.68rem 0.85rem;
        text-align: center;
        min-width: 108px;
        border: 1px solid #38bdf8;
        box-shadow: 0 6px 14px rgba(11, 36, 71, 0.16);
    }
    .arch-node-input {
        background: linear-gradient(180deg, #2563eb 0%, #0ea5e9 100%);
    }
    .arch-node-out {
        background: linear-gradient(180deg, #059669 0%, #10b981 100%);
        border-color: #6ee7b7;
    }
    .arch-type { font-size: 0.76rem; font-weight: 800; }
    .arch-shape { font-size: 0.68rem; color: #dbeafe; margin-top: 0.18rem; }
    .arch-arrow { font-size: 1.15rem; font-weight: 800; color: #2563eb; }

    /* PIN Result Hero Box */
    .pin-result-banner {
        background: linear-gradient(135deg, #051024 0%, #0b2447 60%, #1e40af 100%);
        border-radius: 20px;
        padding: 1.7rem 1.4rem 1.45rem 1.4rem;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 16px 32px rgba(5, 16, 36, 0.22);
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-bottom: 1.1rem;
    }
    .pin-banner-label {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin-bottom: 0.85rem;
    }
    .pin-slots-grid {
        display: grid;
        grid-template-columns: repeat(6, minmax(58px, 1fr));
        gap: 0.8rem;
        max-width: 740px;
        margin: 0 auto 1rem auto;
    }
    .pin-tile {
        background: #ffffff;
        border-radius: 14px;
        padding: 0.85rem 0.45rem 0.62rem 0.45rem;
        border: 3px solid #38bdf8;
        box-shadow: 0 8px 18px rgba(0, 0, 0, 0.2);
        transition: transform 0.18s ease;
    }
    .pin-tile:hover { transform: translateY(-3px); }
    .pin-tile.tier-high { border-color: #10b981; }
    .pin-tile.tier-mid  { border-color: #f59e0b; }
    .pin-tile.tier-low  { border-color: #ef4444; }
    .pin-tile-pos { font-size: 0.68rem; font-weight: 800; color: #64748b; letter-spacing: 0.08em; }
    .pin-tile-num { font-size: 2.65rem; font-weight: 900; color: #091d3a; line-height: 1.08; font-variant-numeric: tabular-nums; margin: 0.1rem 0 0.28rem 0; }
    .pin-tile-conf { font-size: 0.77rem; font-weight: 800; }

    .status-pill-inline {
        display: inline-block;
        padding: 0.28rem 0.9rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .pill-ok   { background: rgba(16, 185, 129, 0.22); color: #a7f3d0; border: 1px solid #34d399; }
    .pill-warn { background: rgba(245, 158, 11, 0.24); color: #fde68a; border: 1px solid #fbbf24; }

    /* Segmented Digit Cards */
    .digit-analysis-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.75rem 0.6rem;
        text-align: center;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .digit-analysis-card:hover {
        transform: translateY(-2px);
        border-color: #38bdf8;
    }
    .ind-badge {
        display: inline-block;
        padding: 0.16rem 0.54rem;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 700;
        color: #ffffff;
    }
    .ind-high { background: #059669; }
    .ind-mid  { background: #d97706; }
    .ind-low  { background: #dc2626; }
    .bar-track {
        width: 100%;
        height: 7px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.35rem 0 0.2rem 0;
    }
    .bar-fill { height: 100%; border-radius: 999px; }

    /* Metadata chips */
    .chip-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.65rem 0 0.85rem 0; }
    .info-chip {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
        border-radius: 999px;
        padding: 0.22rem 0.72rem;
        font-size: 0.77rem;
        font-weight: 600;
    }

    /* Empty placeholder */
    .drop-placeholder {
        background: #f8fafc;
        border: 2px dashed #93c5fd;
        border-radius: 16px;
        padding: 3.1rem 1.4rem;
        text-align: center;
        color: #0b2447;
    }

    /* Notice strip */
    .notice-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        color: #1e3a5f;
        font-size: 0.84rem;
        line-height: 1.48;
    }

    /* PIN structure diagram */
    .pin-struct-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(120px, 1fr));
        gap: 0.85rem;
        margin-top: 0.7rem;
    }
    .struct-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #2563eb;
        border-radius: 12px;
        padding: 0.9rem 0.85rem;
        text-align: center;
    }
    .struct-digits {
        font-size: 1.25rem;
        font-weight: 900;
        color: #1d4ed8;
        letter-spacing: 0.06em;
    }

    /* Buttons */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        font-weight: 800;
        font-size: 0.96rem;
        letter-spacing: 0.05em;
        padding: 0.76rem 1.15rem;
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.30);
        transition: all 0.18s ease;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #0284c7 100%);
        box-shadow: 0 10px 22px rgba(29, 78, 216, 0.38);
        transform: translateY(-1px);
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        background: #ffffff;
        color: #0b2447;
        border: 1.5px solid #cbd5e1;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.56rem 0.9rem;
        transition: all 0.16s ease;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover {
        background: #eff6ff;
        border-color: #2563eb;
        color: #1d4ed8;
    }

    /* Responsive breakpoints */
    @media (max-width: 980px) {
        .metric-grid { grid-template-columns: repeat(2, minmax(150px, 1fr)); }
        .flow-grid   { grid-template-columns: repeat(3, minmax(110px, 1fr)); }
        .pin-struct-grid { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
    }
    @media (max-width: 640px) {
        .metric-grid { grid-template-columns: 1fr; }
        .flow-grid   { grid-template-columns: 1fr; }
        .pin-slots-grid { grid-template-columns: repeat(3, minmax(56px, 1fr)); }
        .pin-struct-grid { grid-template-columns: 1fr; }
        .hero-title { font-size: 1.32rem; }
        .pin-tile-num { font-size: 2.1rem; }
    }
</style>
"""
st.html(THEME_CSS)

LOGO_SVG = """
<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="3" y="6" width="26" height="20" rx="4" stroke="#FFFFFF" stroke-width="2.2"/>
  <path d="M4.5 8.5L16 17.5L27.5 8.5" stroke="#E0F2FE" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="24" cy="21" r="4" fill="#34D399" stroke="#FFFFFF" stroke-width="1.5"/>
</svg>
"""


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    defaults = {
        "nav_page": NAV_PAGES[0],
        "uploader_key": 0,
        "uploaded_bytes": None,
        "uploaded_name": None,
        "uploaded_sig": None,
        "prediction_result": None,
        "prediction_error": None,
        "is_processing": False,
        "history": [],  # Session-only metadata; NEVER stores uploaded images permanently.
        "prediction_counter": 0,
        # Segmentation settings (connected directly to prediction.py)
        "seg_mode": SEGMENTATION_MODES[0],
        "seg_remove_box_lines": True,
        "seg_auto_deskew": True,
        "seg_threshold_mode": THRESHOLD_MODES[0],
        "seg_manual_threshold": 127,
        "seg_spacing_factor": 1.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _remove_uploaded_image() -> None:
    """Clear active uploaded image & its prediction while keeping history."""
    st.session_state.uploader_key += 1
    st.session_state.uploaded_bytes = None
    st.session_state.uploaded_name = None
    st.session_state.uploaded_sig = None
    st.session_state.prediction_result = None
    st.session_state.prediction_error = None
    st.session_state.is_processing = False


def _reset_workspace() -> None:
    """Clear uploaded image, prediction results, and errors (reset active session workspace)."""
    _remove_uploaded_image()


def _restore_default_settings() -> None:
    st.session_state.seg_mode = SEGMENTATION_MODES[0]
    st.session_state.seg_remove_box_lines = True
    st.session_state.seg_auto_deskew = True
    st.session_state.seg_threshold_mode = THRESHOLD_MODES[0]
    st.session_state.seg_manual_threshold = 127
    st.session_state.seg_spacing_factor = 1.0


_init_session_state()


# ---------------------------------------------------------------------------
# Cached CNN model loader (loaded once per app process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained CNN model (handwritten_digit_cnn.keras)...")
def get_cached_model() -> Tuple[object, dict]:
    loaded_model, resolved_path = load_digit_model()
    info = get_model_info(loaded_model, resolved_path)
    return loaded_model, info


model: Optional[object] = None
model_info: Optional[dict] = None
model_load_error: Optional[str] = None

try:
    model, model_info = get_cached_model()
except Exception as exc:
    model_load_error = str(exc)

model_ready = model is not None and model_info is not None


# ---------------------------------------------------------------------------
# Shared UI helper functions
# ---------------------------------------------------------------------------
def _confidence_style(confidence: float) -> Tuple[str, str, str, str]:
    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        return "tier-high", "ind-high", "High", "#059669"
    if confidence >= LOW_CONFIDENCE_THRESHOLD:
        return "tier-mid", "ind-mid", "Moderate", "#d97706"
    return "tier-low", "ind-low", "Low", "#dc2626"


def _upscale_nearest(arr_28: np.ndarray, scale: int = 5) -> Image.Image:
    return Image.fromarray(arr_28.astype(np.uint8), mode="L").resize(
        (28 * scale, 28 * scale), Image.NEAREST
    )


def _validate_upload_bytes(file_bytes: bytes, file_name: str) -> Tuple[Optional[Image.Image], Optional[str]]:
    if not file_bytes:
        return None, "The uploaded file is empty. Please choose a valid JPG, JPEG, or PNG image."
    try:
        img = Image.open(io.BytesIO(file_bytes))
        fmt = (img.format or "").upper()
        if fmt not in {"JPEG", "JPG", "PNG"}:
            return None, (
                f"Unsupported format '{fmt or file_name}'. Please upload a JPG, JPEG, or PNG image."
            )
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.width < 12 or img.height < 12:
            return None, f"Image dimensions ({img.width}×{img.height}) are too small."
        return img, None
    except (UnidentifiedImageError, OSError):
        return None, "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG."


def _render_copy_button(pin_text: str) -> None:
    """Render a working clipboard COPY PIN button using non-deprecated st.iframe."""
    safe_json_pin = json.dumps(str(pin_text))
    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html, body {{
  margin: 0; padding: 0; background: transparent;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}
.copy-btn {{
  width: 100%; height: 42px;
  border: 1.5px solid #2563eb; border-radius: 10px;
  background: #eff6ff; color: #0b2447;
  font-weight: 800; font-size: 0.86rem; letter-spacing: 0.04em;
  cursor: pointer; transition: all 0.16s ease;
}}
.copy-btn:hover {{ background: #dbeafe; border-color: #0b2447; }}
.copy-btn.copied {{ background: #059669; border-color: #059669; color: #ffffff; }}
</style></head><body>
<button id="cp" class="copy-btn" type="button">📋 COPY PIN</button>
<script>
const btn = document.getElementById("cp");
const val = {safe_json_pin};
btn.addEventListener("click", async () => {{
  let ok = false;
  try {{
    if (navigator.clipboard && window.isSecureContext) {{
      await navigator.clipboard.writeText(val);
      ok = true;
    }}
  }} catch (e) {{ ok = false; }}
  if (!ok) {{
    try {{
      const ta = document.createElement("textarea");
      ta.value = val;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.focus(); ta.select();
      ok = document.execCommand("copy");
      document.body.removeChild(ta);
    }} catch (e) {{ ok = false; }}
  }}
  if (ok) {{
    btn.classList.add("copied");
    btn.textContent = "✓ COPIED: " + val;
    setTimeout(() => {{ btn.classList.remove("copied"); btn.textContent = "📋 COPY PIN"; }}, 2200);
  }} else {{
    btn.textContent = "Copy manually: " + val;
  }}
}});
</script></body></html>"""
    encoded = base64.b64encode(html_doc.encode("utf-8")).decode("ascii")
    st.iframe(f"data:text/html;base64,{encoded}", width="stretch", height=46)


def _render_confidence_chart(result: PinPredictionResult) -> None:
    bars_html = []
    for idx, (digit, conf) in enumerate(
        zip(result.predicted_digits, result.confidence_scores), start=1
    ):
        _, _, tier, hex_color = _confidence_style(conf)
        pct = max(0.0, min(100.0, conf * 100.0))
        bar_h = max(3.0, pct)
        bars_html.append(
            f"""
            <div style="flex:1; display:flex; flex-direction:column; align-items:center; height:100%;"
                 title="Position {idx} (Digit {digit}) — {pct:.2f}% ({tier})">
                <div style="font-size:0.78rem; font-weight:800; color:#091d3a; margin-bottom:4px;">{pct:.1f}%</div>
                <div style="width:100%; max-width:54px; flex:1; background:#eff6ff;
                            border-radius:8px 8px 4px 4px; display:flex; align-items:flex-end;
                            overflow:hidden; border:1px solid #cbd5e1;">
                    <div style="width:100%; height:{bar_h:.1f}%; background:{hex_color};
                                border-radius:6px 6px 0 0;"></div>
                </div>
                <div style="font-size:0.78rem; font-weight:800; color:#091d3a; margin-top:6px;">D{idx}</div>
                <div style="font-size:0.70rem; font-weight:600; color:#64748b;">Pred: {digit}</div>
            </div>
            """
        )
    st.html(
        f"""
        <div class="saas-card" style="padding:1rem 1.15rem 0.9rem 1.15rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.75rem;">
                <span style="font-size:0.86rem; font-weight:800; color:#091d3a;">Per-Digit Softmax Confidence</span>
                <span style="font-size:0.72rem; font-weight:700; color:#475569; display:flex; gap:0.75rem;">
                    <span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#059669;margin-right:4px;"></i>High (&ge;85%)</span>
                    <span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#d97706;margin-right:4px;"></i>Moderate</span>
                    <span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#dc2626;margin-right:4px;"></i>Low (&lt;60%)</span>
                </span>
            </div>
            <div style="display:flex; align-items:stretch; gap:0.65rem; height:220px;">
                {''.join(bars_html)}
            </div>
        </div>
        """
    )


def _render_header() -> None:
    dot_cls = "dot-ready" if model_ready else "dot-error"
    m_status = "Loaded" if model_ready else "Error"
    s_status = "Ready" if model_ready else "Unavailable"
    st.html(
        f"""
        <div class="hero-header">
            <div class="hero-flex">
                <div class="hero-brand">
                    <div class="hero-logo-wrap">{LOGO_SVG}</div>
                    <div>
                        <h1 class="hero-title">HANDWRITTEN PIN CODE RECOGNITION</h1>
                        <p class="hero-subtitle">AI-Powered Indian Postal PIN Detection</p>
                    </div>
                </div>
                <div class="hero-badges">
                    <span class="status-chip"><span class="pulse-dot {dot_cls}"></span>CNN Model Status: {m_status}</span>
                    <span class="status-chip"><span class="pulse-dot {dot_cls}"></span>AI System Status: {s_status}</span>
                </div>
            </div>
        </div>
        """
    )
    if not model_ready:
        st.error(
            f"**Model failed to load:** {model_load_error}\n\n"
            "Verify that `handwritten_digit_cnn.keras` exists in the project folder."
        )


# ---------------------------------------------------------------------------
# Sidebar Navigation (8 Exact Pages)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.html(
        f"""
        <div class="sb-brand">
            <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#2563eb,#38bdf8);
                        display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                {LOGO_SVG}
            </div>
            <div>
                <div class="sb-brand-title">PIN Vision AI</div>
                <div class="sb-brand-sub">Indian Postal OCR Platform</div>
            </div>
        </div>
        <div class="sb-nav-label">Navigation</div>
        """
    )

    selected_page = st.radio(
        "Navigate",
        options=NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.html("<hr/>")
    if model_info is not None:
        st.html(
            f"""
            <div class="sb-status-box">
                <div style="font-weight:800;color:#7dd3fc;margin-bottom:0.25rem;">● Active CNN Model</div>
                <div><strong>File:</strong> {html.escape(model_info['file_name'])}</div>
                <div><strong>Params:</strong> {model_info['total_params']:,}</div>
                <div><strong>Input:</strong> {model_info['input_shape']}</div>
                <div><strong>Runtime:</strong> {html.escape(str(model_info.get('runtime_backend', 'TensorFlow / Keras')))}</div>
            </div>
            """
        )
    else:
        st.error("CNN model unavailable")

    st.caption(f"Session predictions: **{len(st.session_state.history)}**")


# Render common header across all pages
_render_header()


# ---------------------------------------------------------------------------
# Page 1: Dashboard Overview
# ---------------------------------------------------------------------------
def _page_overview() -> None:
    st.html(
        '<div class="page-heading">Dashboard Overview</div>'
        '<div class="page-caption">Executive snapshot of the connected CNN model, input specification, and live session activity.</div>'
    )

    params_display = f"{model_info['total_params']:,}" if model_info else "—"
    status_display = "Loaded" if model_ready else "Error"
    pred_count = str(len(st.session_state.history))

    st.html(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-icon">🧠</div>
                <div>
                    <div class="metric-label">CNN Model Status</div>
                    <div class="metric-value">{status_display}</div>
                    <div class="metric-sub">{html.escape(model_info['file_name']) if model_info else 'Missing model'}</div>
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">⚡</div>
                <div>
                    <div class="metric-label">Model Parameters</div>
                    <div class="metric-value">{params_display}</div>
                    <div class="metric-sub">Pre-trained weights preserved</div>
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">🔢</div>
                <div>
                    <div class="metric-label">Supported Digits</div>
                    <div class="metric-value">0–9</div>
                    <div class="metric-sub">10 softmax output classes</div>
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">📐</div>
                <div>
                    <div class="metric-label">Input Image Size</div>
                    <div class="metric-value">28 × 28</div>
                    <div class="metric-sub">Grayscale, normalized [0, 1]</div>
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">📮</div>
                <div>
                    <div class="metric-label">PIN Length</div>
                    <div class="metric-value">6 digits</div>
                    <div class="metric-sub">Leading zeroes preserved</div>
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">📈</div>
                <div>
                    <div class="metric-label">Prediction Count</div>
                    <div class="metric-value">{pred_count}</div>
                    <div class="metric-sub">Recorded in current session</div>
                </div>
            </div>
        </div>
        """
    )

    st.html(
        """
        <div class="saas-card">
            <div style="font-size:1rem;font-weight:800;color:#091d3a;margin-bottom:0.25rem;">End-to-End Recognition Pipeline</div>
            <div style="font-size:0.83rem;color:#64748b;margin-bottom:0.65rem;">Every uploaded PIN image passes through five deterministic stages before results are displayed.</div>
            <div class="flow-grid">
                <div class="flow-step"><div class="flow-num">Step 01</div><div class="flow-title">📤 Upload</div><div class="flow-desc">Validate JPG, JPEG, or PNG image and EXIF rotation.</div></div>
                <div class="flow-step"><div class="flow-num">Step 02</div><div class="flow-title">🧪 Preprocess</div><div class="flow-desc">Grayscale, blur, threshold, invert, grid removal &amp; deskew.</div></div>
                <div class="flow-step"><div class="flow-num">Step 03</div><div class="flow-title">✂️ Segment</div><div class="flow-desc">Isolate 6 digits left-to-right and center in 28×28 canvas.</div></div>
                <div class="flow-step"><div class="flow-num">Step 04</div><div class="flow-title">🧠 CNN Predict</div><div class="flow-desc">Run actual trained weights on batch shape (6, 28, 28, 1).</div></div>
                <div class="flow-step"><div class="flow-num">Step 05</div><div class="flow-title">✅ Output</div><div class="flow-desc">Display 6-digit PIN, per-digit confidence &amp; copy action.</div></div>
            </div>
        </div>
        """
    )

    qa_col1, qa_col2 = st.columns([1.2, 1.8], gap="large")
    with qa_col1:
        st.markdown("#### Quick Actions")
        if st.button("🔍 Open PIN Code Recognition", type="primary", width="stretch"):
            st.session_state.nav_page = NAV_PAGES[1]
            st.rerun()
        st.markdown("")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🧠 Model Info", width="stretch"):
                st.session_state.nav_page = NAV_PAGES[2]
                st.rerun()
        with c2:
            if st.button("⚙️ Settings", width="stretch"):
                st.session_state.nav_page = NAV_PAGES[4]
                st.rerun()

    with qa_col2:
        st.markdown("#### Recent Session Predictions")
        if st.session_state.history:
            st.dataframe(
                pd.DataFrame(st.session_state.history[:5]),
                hide_index=True,
                width="stretch",
            )
        else:
            st.html(
                '<div class="notice-box">No predictions run yet in this session. '
                'Open <strong>PIN Code Recognition</strong> to upload a 6-digit handwritten PIN image.</div>'
            )


# ---------------------------------------------------------------------------
# Page 2: PIN Code Recognition
# ---------------------------------------------------------------------------
def _page_recognition() -> None:
    st.html(
        '<div class="page-heading">PIN Code Recognition</div>'
        '<div class="page-caption">Upload a handwritten 6-digit Indian PIN code image, inspect preprocessing, and run inference with your trained CNN model.</div>'
    )

    # Compact active settings ribbon
    st.html(
        f"""
        <div class="chip-row" style="margin-top:0;">
            <span class="info-chip">Mode: {html.escape(st.session_state.seg_mode)}</span>
            <span class="info-chip">Grid Removal: {'On' if st.session_state.seg_remove_box_lines else 'Off'}</span>
            <span class="info-chip">Auto-Deskew: {'On' if st.session_state.seg_auto_deskew else 'Off'}</span>
            <span class="info-chip">Threshold: {html.escape(st.session_state.seg_threshold_mode)}{f' ({st.session_state.seg_manual_threshold})' if st.session_state.seg_threshold_mode == 'Manual' else ''}</span>
            <span class="info-chip">Spacing Factor: {st.session_state.seg_spacing_factor:.2f}</span>
        </div>
        """
    )

    col_left, col_right = st.columns([1.0, 1.25], gap="large")
    preview_image: Optional[Image.Image] = None
    upload_error: Optional[str] = None

    with col_left:
        st.markdown("#### 1. Upload Image")
        uploaded_file = st.file_uploader(
            "Upload JPG, JPEG, or PNG image",
            type=["jpg", "jpeg", "png"],
            key=f"pin_uploader_{st.session_state.uploader_key}",
            help="Supported formats: JPG, JPEG, PNG.",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            sig = (uploaded_file.name, len(raw_bytes))
            if st.session_state.uploaded_sig != sig:
                st.session_state.uploaded_sig = sig
                st.session_state.uploaded_bytes = raw_bytes
                st.session_state.uploaded_name = uploaded_file.name
                st.session_state.prediction_result = None
                st.session_state.prediction_error = None

        active_bytes = st.session_state.uploaded_bytes
        active_name = st.session_state.uploaded_name

        if active_bytes is not None and active_name is not None:
            preview_image, upload_error = _validate_upload_bytes(active_bytes, active_name)
            if upload_error:
                st.error(upload_error)
            elif preview_image is not None:
                size_kb = len(active_bytes) / 1024.0
                st.html(
                    f"""
                    <div class="chip-row">
                        <span class="info-chip">📄 {html.escape(active_name)}</span>
                        <span class="info-chip">📐 {preview_image.width} × {preview_image.height} px</span>
                        <span class="info-chip">🎨 {preview_image.mode}</span>
                        <span class="info-chip">💾 {size_kb:.1f} KB</span>
                    </div>
                    """
                )

        predict_clicked = st.button(
            "PREDICT PIN CODE",
            type="primary",
            width="stretch",
            disabled=(
                preview_image is None
                or upload_error is not None
                or not model_ready
                or st.session_state.is_processing
            ),
        )

        b1, b2 = st.columns(2)
        with b1:
            remove_clicked = st.button(
                "REMOVE IMAGE",
                type="secondary",
                width="stretch",
                disabled=(st.session_state.uploaded_bytes is None),
            )
        with b2:
            reset_clicked = st.button(
                "RESET",
                type="secondary",
                width="stretch",
            )

        if remove_clicked:
            _remove_uploaded_image()
            st.rerun()
        if reset_clicked:
            _reset_workspace()
            st.rerun()

        if (
            predict_clicked
            and st.session_state.uploaded_bytes is not None
            and preview_image is not None
            and model_ready
            and not st.session_state.is_processing
        ):
            st.session_state.is_processing = True
            st.session_state.prediction_error = None
            try:
                with st.spinner("Preprocessing image, segmenting 6 digits, and running CNN model..."):
                    res = predict_pin_code(
                        image=st.session_state.uploaded_bytes,
                        model=model,
                        model_path=model_info["file_path"] if model_info else None,
                        segmentation_mode=st.session_state.seg_mode,
                        remove_box_lines=st.session_state.seg_remove_box_lines,
                        auto_deskew=st.session_state.seg_auto_deskew,
                        strict_format=True,
                        threshold_mode=st.session_state.seg_threshold_mode,
                        manual_threshold=st.session_state.seg_manual_threshold,
                        spacing_factor=st.session_state.seg_spacing_factor,
                    )
                st.session_state.prediction_result = res
                if res.ok:
                    st.session_state.prediction_counter += 1
                    st.session_state.history.insert(
                        0,
                        {
                            "No.": st.session_state.prediction_counter,
                            "Predicted PIN": res.predicted_pin,
                            "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Avg Confidence": f"{res.average_confidence * 100:.2f}%",
                            "Status": (
                                "Completed"
                                if res.recognition_status == "success"
                                else "Low Confidence"
                            ),
                        },
                    )
                    st.session_state.history = st.session_state.history[:50]
                else:
                    st.session_state.prediction_error = res.error_message
            except Exception as exc:
                st.session_state.prediction_result = None
                st.session_state.prediction_error = f"Unexpected prediction error: {exc}"
            finally:
                st.session_state.is_processing = False

        if st.session_state.prediction_error:
            st.error(st.session_state.prediction_error)
        elif preview_image is not None and st.session_state.prediction_result is None:
            st.info("Image ready. Click **PREDICT PIN CODE** to execute the actual CNN model.")

    with col_right:
        st.markdown("#### 2. Preview & Preprocessing Results")
        res_obj: Optional[PinPredictionResult] = st.session_state.prediction_result

        if preview_image is None:
            st.html(
                """
                <div class="drop-placeholder">
                    <div style="font-size:2.6rem;margin-bottom:0.45rem;">🖼️</div>
                    <div style="font-size:1.05rem;font-weight:800;">Awaiting PIN Code Image</div>
                    <div style="font-size:0.86rem;color:#64748b;margin-top:0.25rem;">
                        Upload a clear JPG, JPEG, or PNG photo containing 6 separated handwritten digits.
                    </div>
                </div>
                """
            )
        elif res_obj is not None and res_obj.annotated_image is not None:
            tab_det, tab_mask, tab_orig = st.tabs(
                ["Detected Bounding Boxes", "Preprocessed Binary Mask", "Original Image"]
            )
            with tab_det:
                st.image(
                    res_obj.annotated_image,
                    caption=(
                        f"{res_obj.segmentation_method} | "
                        f"Raw contours: {res_obj.raw_contour_count} | "
                        f"Deskew: {res_obj.skew_angle_deg:.2f}°"
                    ),
                    width="stretch",
                )
            with tab_mask:
                if res_obj.binary_mask is not None:
                    st.image(
                        res_obj.binary_mask,
                        caption="White-digit-on-black-background binary mask fed to segmentation",
                        width="stretch",
                    )
            with tab_orig:
                st.image(preview_image, caption="Original Uploaded Image", width="stretch")
        else:
            # Show live uploaded image + instant preprocessing mask preview tab
            tab_orig, tab_mask = st.tabs(["Original Image", "Preprocessing Preview"])
            with tab_orig:
                st.image(preview_image, caption="Uploaded Image Preview", width="stretch")
            with tab_mask:
                try:
                    prep = preprocess_image(
                        st.session_state.uploaded_bytes,
                        remove_box_lines=st.session_state.seg_remove_box_lines,
                        auto_deskew=st.session_state.seg_auto_deskew,
                        strict_format=True,
                        threshold_mode=st.session_state.seg_threshold_mode,
                        manual_threshold=st.session_state.seg_manual_threshold,
                    )
                    st.image(
                        prep["binary"],
                        caption=f"Method: {prep['threshold_method']} | Deskew: {prep['skew_angle_deg']:.2f}°",
                        width="stretch",
                    )
                except Exception as exc:
                    st.warning(f"Preview unavailable: {exc}")

    # ---------------- Results Section ----------------
    result = st.session_state.prediction_result
    if result is not None and result.ok:
        st.html("<hr style='border:none;border-top:1px solid #cbd5e1;margin:1.5rem 0;'/>")
        st.html(
            '<div class="page-heading">3. Recognition Results</div>'
            '<div class="page-caption">Final 6-digit prediction from your trained CNN model with per-digit confidence diagnostics.</div>'
        )

        for w_msg in result.warnings:
            st.warning(w_msg)

        tiles_html = []
        for idx, (digit, conf) in enumerate(
            zip(result.predicted_digits, result.confidence_scores), start=1
        ):
            tier_cls, _, _, hex_color = _confidence_style(conf)
            tiles_html.append(
                f"""
                <div class="pin-tile {tier_cls}">
                    <div class="pin-tile-pos">D{idx}</div>
                    <div class="pin-tile-num">{digit}</div>
                    <div class="pin-tile-conf" style="color:{hex_color};">{conf * 100:.1f}%</div>
                </div>
                """
            )
        pill_cls = "pill-ok" if result.recognition_status == "success" else "pill-warn"
        pill_txt = (
            "● Recognition Status: Completed"
            if result.recognition_status == "success"
            else "▲ Recognition Status: Low Confidence Warning"
        )
        st.html(
            f"""
            <div class="pin-result-banner">
                <div class="pin-banner-label">Final Predicted Six-Digit PIN Code</div>
                <div class="pin-slots-grid">{''.join(tiles_html)}</div>
                <span class="status-pill-inline {pill_cls}">{pill_txt}</span>
            </div>
            """
        )

        cp_col, note_col = st.columns([1.0, 2.7], gap="medium")
        with cp_col:
            _render_copy_button(result.predicted_pin)
        with note_col:
            if result.predicted_pin[0] in POSTAL_ZONE_STRUCTURE:
                zone_text = POSTAL_ZONE_STRUCTURE[result.predicted_pin[0]]
                note_msg = (
                    f"<strong>Valid Prefix Structure:</strong> {html.escape(zone_text)}. "
                    "The CNN identifies digits only — it does <strong>not</strong> verify the complete postal address or an official India Post database."
                )
            else:
                note_msg = (
                    "<strong>Prefix Notice:</strong> Predicted PIN starts with <code>0</code>. "
                    "Standard Indian postal PIN codes start with digits 1–9."
                )
            st.html(
                f'<div class="notice-box">{note_msg} '
                'Confidence reflects model softmax probability, not guaranteed correctness.</div>'
            )

        st.markdown("")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Predicted PIN", result.predicted_pin)
        with m2:
            st.metric("Average Confidence", f"{result.average_confidence * 100:.2f}%")
        with m3:
            st.metric("Minimum Confidence", f"{result.min_confidence * 100:.2f}%")
        with m4:
            st.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")

        st.markdown("#### 4. Six Segmented Digit Images & Predictions")
        d_cols = st.columns(6, gap="small")
        for idx, (col, seg_img, digit, conf, probs) in enumerate(
            zip(
                d_cols,
                result.segmented_images,
                result.predicted_digits,
                result.confidence_scores,
                result.probabilities,
            ),
            start=1,
        ):
            _, ind_cls, ind_lbl, hex_color = _confidence_style(conf)
            pct = conf * 100.0
            top3 = np.argsort(probs)[::-1][:3]
            top3_str = " · ".join(f"{int(i)}:{probs[int(i)] * 100:.0f}%" for i in top3)
            with col:
                st.html(
                    f'<div class="digit-analysis-card">'
                    f'<div style="font-size:0.72rem;font-weight:800;color:#1d4ed8;letter-spacing:0.08em;">POSITION {idx}</div>'
                )
                st.image(_upscale_nearest(seg_img, scale=5), width="stretch")
                st.html(
                    f"""
                    <div style="font-size:1.6rem;font-weight:900;color:#091d3a;line-height:1.1;margin:0.15rem 0;">{digit}</div>
                    <span class="ind-badge {ind_cls}">{ind_lbl} &bull; {pct:.1f}%</span>
                    <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{hex_color};"></div></div>
                    <div style="font-size:0.70rem;color:#64748b;margin-top:0.2rem;">{top3_str}</div>
                    </div>
                    """
                )

        st.markdown("")
        c_left, c_right = st.columns([1.35, 1.0], gap="large")
        with c_left:
            _render_confidence_chart(result)
        with c_right:
            st.markdown("#### Per-Digit Summary")
            rows = []
            for idx, (digit, conf, probs) in enumerate(
                zip(result.predicted_digits, result.confidence_scores, result.probabilities),
                start=1,
            ):
                _, _, ind_lbl, _ = _confidence_style(conf)
                ru = int(np.argsort(probs)[::-1][1])
                rows.append(
                    {
                        "Slot": f"D{idx}",
                        "Digit": digit,
                        "Confidence": f"{conf * 100:.2f}%",
                        "Indicator": ind_lbl,
                        "Runner-Up": f"{ru} ({probs[ru] * 100:.1f}%)",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=252)

        with st.expander("View Full 10-Class Softmax Probability Matrix (%)"):
            p_rows = []
            for idx, (digit, probs) in enumerate(
                zip(result.predicted_digits, result.probabilities), start=1
            ):
                row = {"Slot": f"D{idx} (Pred: {digit})"}
                for cls_i, prob in enumerate(probs):
                    row[str(cls_i)] = round(prob * 100.0, 2)
                p_rows.append(row)
            st.dataframe(pd.DataFrame(p_rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page 3: Model Architecture
# ---------------------------------------------------------------------------
def _page_architecture() -> None:
    st.html(
        '<div class="page-heading">Model Architecture</div>'
        '<div class="page-caption">Live inspection of your actual pre-trained Keras CNN model. No fabricated accuracy or training metrics are displayed.</div>'
    )

    if model_info is None:
        st.error(f"Model could not be loaded: {model_load_error}")
        return

    st.html(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-icon">📁</div>
                <div><div class="metric-label">Model Filename</div><div class="metric-value" style="font-size:1rem;">{html.escape(model_info['file_name'])}</div><div class="metric-sub">{model_info['file_size_mb']:.2f} MB archive</div></div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">📥</div>
                <div><div class="metric-label">Input Shape</div><div class="metric-value">{html.escape(model_info['input_shape'])}</div><div class="metric-sub">Float32 grayscale [0, 1]</div></div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">📤</div>
                <div><div class="metric-label">Output Shape</div><div class="metric-value">{html.escape(model_info['output_shape'])}</div><div class="metric-sub">10 softmax classes (0–9)</div></div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">⚙️</div>
                <div><div class="metric-label">Total Parameters</div><div class="metric-value">{model_info['total_params']:,}</div><div class="metric-sub">Exact weights loaded</div></div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">🧱</div>
                <div><div class="metric-label">Total Layers</div><div class="metric-value">{model_info['num_layers']}</div><div class="metric-sub">Sequential CNN stack</div></div>
            </div>
            <div class="metric-card">
                <div class="metric-icon">🔧</div>
                <div><div class="metric-label">Saved Keras / Runtime</div><div class="metric-value" style="font-size:1.1rem;">v{html.escape(str(model_info['keras_version_saved']))}</div><div class="metric-sub">{html.escape(str(model_info.get('runtime_backend', 'TensorFlow / Keras')))}</div></div>
            </div>
        </div>
        """
    )

    # Visual CNN flow diagram built strictly from actual loaded layers
    nodes_html = []
    for i, layer in enumerate(model_info["layers"]):
        cls_extra = ""
        if layer["Type"] == "InputLayer":
            cls_extra = " arch-node-input"
        elif i == len(model_info["layers"]) - 1:
            cls_extra = " arch-node-out"
        nodes_html.append(
            f'<div class="arch-node{cls_extra}">'
            f'<div class="arch-type">{html.escape(layer["Type"])}</div>'
            f'<div class="arch-shape">{html.escape(layer["Output Shape"])}</div>'
            f'</div>'
        )
        if i < len(model_info["layers"]) - 1:
            nodes_html.append('<div class="arch-arrow">→</div>')

    st.html(
        f"""
        <div class="saas-card">
            <div style="font-size:0.98rem;font-weight:800;color:#091d3a;margin-bottom:0.4rem;">Visual Architecture Flow</div>
            <div class="arch-flow">{''.join(nodes_html)}</div>
        </div>
        """
    )

    st.markdown("#### Layer-by-Layer Specification")
    layer_df = pd.DataFrame(model_info["layers"])
    st.dataframe(layer_df, hide_index=True, width="stretch")

    st.html(
        '<div class="notice-box">'
        '<strong>Training Metrics Notice:</strong> Historical training/validation accuracy and loss curves '
        'are not stored inside the <code>.keras</code> file. Only verified architectural metadata and '
        'exact parameter counts inspected from the model file are displayed above.'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Page 4: Dataset Information
# ---------------------------------------------------------------------------
def _page_dataset() -> None:
    st.html(
        '<div class="page-heading">Dataset Information</div>'
        '<div class="page-caption">Specification of the MNIST handwritten digit dataset used to train your CNN model.</div>'
    )

    st.html(
        """
        <div class="metric-grid">
            <div class="metric-card"><div class="metric-icon">📚</div><div><div class="metric-label">Dataset Name</div><div class="metric-value">MNIST</div><div class="metric-sub">Modified NIST handwritten digits</div></div></div>
            <div class="metric-card"><div class="metric-icon">🔢</div><div><div class="metric-label">Digit Classes</div><div class="metric-value">10 Classes</div><div class="metric-sub">Digits 0 through 9</div></div></div>
            <div class="metric-card"><div class="metric-icon">🎨</div><div><div class="metric-label">Color Format</div><div class="metric-value">Grayscale</div><div class="metric-sub">1 channel (L)</div></div></div>
            <div class="metric-card"><div class="metric-icon">📐</div><div><div class="metric-label">Input Dimensions</div><div class="metric-value">28 × 28 px</div><div class="metric-sub">Shape: (N, 28, 28, 1)</div></div></div>
            <div class="metric-card"><div class="metric-icon">🎚️</div><div><div class="metric-label">Pixel Normalization</div><div class="metric-value">[0.0, 1.0]</div><div class="metric-sub">float32 divided by 255.0</div></div></div>
            <div class="metric-card"><div class="metric-icon">⬛</div><div><div class="metric-label">Polarity Convention</div><div class="metric-value">White on Black</div><div class="metric-sub">Digit ink=255, background=0</div></div></div>
        </div>
        """
    )

    st.html(
        """
        <div class="saas-card">
            <div style="font-size:1rem;font-weight:800;color:#091d3a;margin-bottom:0.45rem;">How Uploaded PIN Images Match MNIST Format</div>
            <div style="font-size:0.88rem;color:#334155;line-height:1.65;">
                1. <strong>Polarity Conversion:</strong> Paper photos (dark ink on white background) are automatically inverted so foreground digits are white on a black background.<br/>
                2. <strong>Aspect-Preserving Scaling:</strong> Each cropped digit is scaled so its longer side fits inside a <code>20 × 20</code> pixel box — preventing thin digits like <code>1</code> from stretching.<br/>
                3. <strong>Center-of-Mass Alignment:</strong> The scaled digit is placed onto a <code>28 × 28</code> black canvas and shifted to align its center of mass near the middle.<br/>
                4. <strong>Float32 Normalization:</strong> Pixel intensities are divided by <code>255.0</code> so every input tensor lies strictly in <code>[0.0, 1.0]</code> before entering the CNN.
            </div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Page 5: Segmentation Settings
# ---------------------------------------------------------------------------
def _page_settings() -> None:
    st.html(
        '<div class="page-heading">Segmentation Settings</div>'
        '<div class="page-caption">Fine-tune preprocessing and digit segmentation parameters. All settings connect directly to prediction.py.</div>'
    )

    s_col, p_col = st.columns([1.15, 1.0], gap="large")
    with s_col:
        st.markdown("#### Pipeline Controls")
        st.selectbox(
            "Segmentation Mode",
            options=SEGMENTATION_MODES,
            key="seg_mode",
            help="Auto detects contours, merges fragments, and splits touching digits. Choose '6 Equal Boxes' for evenly spaced postal box forms.",
        )
        t1, t2 = st.columns(2)
        with t1:
            st.checkbox(
                "Remove postal box / grid lines",
                key="seg_remove_box_lines",
                help="Suppresses long horizontal and vertical borders before contour extraction.",
            )
        with t2:
            st.checkbox(
                "Automatic handwriting deskewing",
                key="seg_auto_deskew",
                help="Corrects moderate line tilt (2°–18°) before segmenting digits.",
            )

        st.markdown("---")
        st.selectbox(
            "Image Threshold Mode",
            options=THRESHOLD_MODES,
            key="seg_threshold_mode",
            help="Use Auto for most images. Switch to Manual if faint pencil/ink strokes disappear or heavy shadows interfere.",
        )
        st.slider(
            "Manual Threshold Level (0–255)",
            min_value=10,
            max_value=245,
            key="seg_manual_threshold",
            disabled=(st.session_state.seg_threshold_mode != "Manual"),
            help="Higher values keep lighter strokes on bright backgrounds when Manual mode is enabled.",
        )
        st.slider(
            "Digit Spacing / Merge Sensitivity",
            min_value=0.5,
            max_value=1.8,
            step=0.1,
            key="seg_spacing_factor",
            help="Lower values keep closely spaced digits separate; higher values connect broken strokes inside a digit.",
        )

        b_reset, b_go = st.columns(2)
        with b_reset:
            if st.button("Restore Defaults", width="stretch", on_click=_restore_default_settings):
                st.success("Default settings restored.")
        with b_go:
            if st.button("Go to Recognition", type="primary", width="stretch"):
                st.session_state.nav_page = NAV_PAGES[1]
                st.rerun()

    with p_col:
        st.markdown("#### Live Preprocessing Preview")
        if st.session_state.uploaded_bytes is not None:
            try:
                prep = preprocess_image(
                    st.session_state.uploaded_bytes,
                    remove_box_lines=st.session_state.seg_remove_box_lines,
                    auto_deskew=st.session_state.seg_auto_deskew,
                    strict_format=True,
                    threshold_mode=st.session_state.seg_threshold_mode,
                    manual_threshold=st.session_state.seg_manual_threshold,
                )
                st.image(
                    prep["binary"],
                    caption=f"Threshold: {prep['threshold_method']} | Deskew: {prep['skew_angle_deg']:.2f}°",
                    width="stretch",
                )
                st.html(
                    '<div class="notice-box">Adjust the sliders on the left to inspect the live binary mask. '
                    'Click <strong>PREDICT PIN CODE</strong> on the Recognition page to run CNN inference.</div>'
                )
            except Exception as exc:
                st.error(f"Could not preview preprocessing: {exc}")
        else:
            st.html(
                '<div class="drop-placeholder">'
                '<div style="font-size:2.2rem;margin-bottom:0.4rem;">🎛️</div>'
                '<div style="font-weight:800;">No Image Loaded</div>'
                '<div style="font-size:0.84rem;color:#64748b;margin-top:0.25rem;">'
                'Upload an image in <strong>PIN Code Recognition</strong> to preview threshold and deskew adjustments live here.'
                '</div></div>'
            )


# ---------------------------------------------------------------------------
# Page 6: Indian PIN Zone Information
# ---------------------------------------------------------------------------
def _page_pin_zones() -> None:
    st.html(
        '<div class="page-heading">Indian PIN Zone Information</div>'
        '<div class="page-caption">Reference table for India Post\'s 6-digit Postal Index Number (PIN) structure.</div>'
    )

    # Highlight valid prefix ONLY when a valid session prediction exists
    active_res: Optional[PinPredictionResult] = st.session_state.prediction_result
    if active_res is not None and active_res.ok and active_res.predicted_pin[0] in POSTAL_ZONE_STRUCTURE:
        lead = active_res.predicted_pin[0]
        st.success(
            f"**Current Session PIN Prefix `{lead}`** (from `{active_res.predicted_pin}`): "
            f"{POSTAL_ZONE_STRUCTURE[lead]}"
        )

    st.html(
        """
        <div class="saas-card">
            <div style="font-size:1rem;font-weight:800;color:#091d3a;margin-bottom:0.25rem;">Structure of a Six-Digit Indian PIN Code</div>
            <div style="font-size:0.84rem;color:#64748b;">Example format: <strong>1 1 0 0 0 1</strong></div>
            <div class="pin-struct-grid">
                <div class="struct-card"><div class="struct-digits">1st Digit</div><div style="font-weight:700;color:#091d3a;margin-top:0.25rem;">Postal Zone</div><div style="font-size:0.76rem;color:#64748b;margin-top:0.15rem;">Major geographic zone (1–8) or APS (9)</div></div>
                <div class="struct-card"><div class="struct-digits">2nd Digit</div><div style="font-weight:700;color:#091d3a;margin-top:0.25rem;">Sub-Zone</div><div style="font-size:0.76rem;color:#64748b;margin-top:0.15rem;">Specific postal circle / sub-region</div></div>
                <div class="struct-card"><div class="struct-digits">3rd Digit</div><div style="font-weight:700;color:#091d3a;margin-top:0.25rem;">Sorting District</div><div style="font-size:0.76rem;color:#64748b;margin-top:0.15rem;">Sorting district within the sub-zone</div></div>
                <div class="struct-card"><div class="struct-digits">4th–6th</div><div style="font-weight:700;color:#091d3a;margin-top:0.25rem;">Post Office</div><div style="font-size:0.76rem;color:#64748b;margin-top:0.15rem;">Individual delivery post office code</div></div>
            </div>
        </div>
        """
    )

    st.markdown("#### Postal Zone Reference Table")
    st.dataframe(pd.DataFrame(POSTAL_ZONE_DETAILS), hide_index=True, width="stretch")

    st.html(
        '<div class="notice-box">'
        '<strong>Important Clarification:</strong> The CNN model recognizes individual handwritten digits (0–9) only. '
        'It does <strong>not</strong> identify a complete postal address, city, or post office name, and this dashboard '
        'does not query an official India Post database.'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Page 7: Prediction History
# ---------------------------------------------------------------------------
def _page_history() -> None:
    h_left, h_right = st.columns([3.2, 1.0])
    with h_left:
        st.html(
            '<div class="page-heading">Prediction History</div>'
            '<div class="page-caption">Session-based history of predictions run in this browser tab. Uploaded personal images are never saved permanently.</div>'
        )
    with h_right:
        if st.button(
            "Clear History",
            type="secondary",
            width="stretch",
            disabled=(len(st.session_state.history) == 0),
        ):
            st.session_state.history = []
            st.rerun()

    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(st.session_state.history),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Showing {len(st.session_state.history)} session prediction(s).")
    else:
        st.html(
            '<div class="drop-placeholder">'
            '<div style="font-size:2.3rem;margin-bottom:0.4rem;">🕒</div>'
            '<div style="font-weight:800;">No Predictions Yet</div>'
            '<div style="font-size:0.86rem;color:#64748b;margin-top:0.25rem;">'
            'Run a prediction in <strong>PIN Code Recognition</strong> to record it here for the current session.'
            '</div></div>'
        )


# ---------------------------------------------------------------------------
# Page 8: About Project
# ---------------------------------------------------------------------------
def _page_about() -> None:
    st.html(
        '<div class="page-heading">About Project</div>'
        '<div class="page-caption">Overview, architecture summary, privacy posture, and technical stack.</div>'
    )

    st.html(
        """
        <div class="saas-card">
            <div style="font-size:1.05rem;font-weight:800;color:#091d3a;margin-bottom:0.4rem;">Handwritten Indian PIN Code Recognition System</div>
            <p style="font-size:0.9rem;color:#334155;line-height:1.65;margin:0;">
                This application integrates an existing MNIST-trained Keras Convolutional Neural Network
                (<code>handwritten_digit_cnn.keras</code>) with an OpenCV computer-vision preprocessing and
                6-digit segmentation pipeline inside a modern Streamlit SaaS dashboard. Every prediction is
                computed directly from your real trained model weights — with no retraining, no hardcoded PINs,
                and no dummy results.
            </p>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.html(
            """
            <div class="saas-card">
                <div style="font-size:0.96rem;font-weight:800;color:#091d3a;margin-bottom:0.45rem;">Technology Stack</div>
                <div style="font-size:0.86rem;color:#334155;line-height:1.7;">
                    • <strong>Frontend:</strong> Streamlit (Dark Navy &amp; Electric Blue SaaS UI)<br/>
                    • <strong>Backend Engine:</strong> Python + <code>prediction.py</code><br/>
                    • <strong>ML Model:</strong> TensorFlow / Keras CNN (with exact HDF5/NumPy runtime fallback if TF DLLs are blocked by OS policy)<br/>
                    • <strong>Computer Vision:</strong> OpenCV, NumPy, Pillow<br/>
                    • <strong>Tables &amp; Charts:</strong> Pandas + dependency-free HTML/CSS visualizations
                </div>
            </div>
            """
        )
    with c2:
        st.html(
            """
            <div class="saas-card">
                <div style="font-size:0.96rem;font-weight:800;color:#091d3a;margin-bottom:0.45rem;">Privacy &amp; Limitations</div>
                <div style="font-size:0.86rem;color:#334155;line-height:1.7;">
                    • <strong>Zero Permanent Storage:</strong> Uploaded images remain in memory only during the session.<br/>
                    • <strong>No Guaranteed Accuracy:</strong> Softmax confidence scores are probabilities, not certainty.<br/>
                    • <strong>Domain Gap:</strong> Trained on centered MNIST single digits; noisy photos or heavily cursive digits may require adjusting Segmentation Settings.<br/>
                    • <strong>No Official Address Lookup:</strong> Displays postal zone structure for valid prefixes (1–9) only.
                </div>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Route active sidebar selection
# ---------------------------------------------------------------------------
if selected_page == NAV_PAGES[0]:
    _page_overview()
elif selected_page == NAV_PAGES[1]:
    _page_recognition()
elif selected_page == NAV_PAGES[2]:
    _page_architecture()
elif selected_page == NAV_PAGES[3]:
    _page_dataset()
elif selected_page == NAV_PAGES[4]:
    _page_settings()
elif selected_page == NAV_PAGES[5]:
    _page_pin_zones()
elif selected_page == NAV_PAGES[6]:
    _page_history()
else:
    _page_about()
