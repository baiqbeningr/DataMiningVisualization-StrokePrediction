"""
StrokeScope — Stroke Risk Analysis & Prediction
Interactive Streamlit Dashboard for Exploratory Data Analysis,
Imbalanced Machine Learning Prediction, and SHAP-Based Explainability.

Logical Structure:
1. Configuration & Constants
2. Styling, Theme & Reusable SVG / UI Components
3. Data & Artifact Loading (Cached, Graceful Missing-File Handling)
4. Metric, Column-Inspection & SHAP Computation Helpers
5. Header & Navigation
6. Page 1: Data at a Glance
7. Page 2: Exploring the Patterns
8. Page 3: Behind the Prediction
9. Page 4: Check Your Risk
10. Minimal Institutional Footer & Main Router
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import streamlit as st

try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except ImportError:
    HAS_OPTION_MENU = False


# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="StrokeScope | Stroke Risk Analysis & Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Visual Identity / GSM Palette (refined for high legibility & WCAG contrast)
PRIMARY_RED = "#AA1313"
DEEP_RED = "#7E0D0D"
GRADIENT_END = "#E0A0A0"
SOFT_RED = "#FFA9A9"
BLUSH_BG = "#FFF5F5"
BORDER_SOFT = "#F3C8C8"
CANVAS_BG = "#F8F9FB"
CARD_BG = "#FFFFFF"
TEXT_PRIMARY = "#2D1612"      # Darker readable alternative anchored to #722410
TEXT_ACCENT = "#722410"       # Warm brand heading accent
TEXT_SECONDARY = "#6B5A56"    # Muted warm brown-gray
SLATE_NEUTRAL = "#94A3B8"
SLATE_LIGHT = "#CBD5E1"

LOW_RISK = "#108981"
MOD_RISK = "#F59E0B"
HIGH_RISK = "#DC2626"

KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"

DATA_PATH = Path("data/stroke_clean.xlsx")
DATA_SHEET = "clean_data"
STAT_PATH = Path("data/statistika_deskriptif.xlsx")
ART_DIR = Path("artifacts")
ASSETS_DIR = Path("assets")

# Exact 10 raw features expected by the trained imblearn Pipeline in strict order
NUM_COLS = ["age", "avg_glucose_level", "bmi"]
CAT_COLS = [
    "gender",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "residence_type",
    "smoking_status",
]
RAW_FEATURES_ORDER = NUM_COLS + CAT_COLS

WORK_TYPE_OPTIONS = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
WORK_TYPE_LABELS = {
    "Private": "Private Sector",
    "Self-employed": "Self-Employed",
    "Govt_job": "Government Employee",
    "children": "Child / Student (Under Working Age)",
    "Never_worked": "Never Worked",
}

SMOKING_OPTIONS = ["never smoked", "formerly smoked", "smokes", "Unknown"]
SMOKING_LABELS = {
    "never smoked": "Never Smoked",
    "formerly smoked": "Formerly Smoked",
    "smokes": "Currently Smokes",
    "Unknown": "Not Sure / Unknown",
}

# Documented BMI imputation RMSE benchmark from preprocessing notebook
DOCUMENTED_BMI_RMSE = pd.DataFrame(
    {
        "Method": ["KNN (k=10)", "Iterative Imputation", "Median Imputation"],
        "RMSE": [7.323, 7.585, 8.273],
    }
)

# Plausible demonstration profiles (always evaluated dynamically by the saved model)
PATIENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Low Risk Profile": {
        "age": 29.0,
        "avg_glucose_level": 86.0,
        "bmi": 22.3,
        "bmi_unknown": False,
        "gender": "Female",
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "residence_type": "Urban",
        "smoking_status": "never smoked",
    },
    "Moderate Risk Profile": {
        "age": 57.0,
        "avg_glucose_level": 138.0,
        "bmi": 30.4,
        "bmi_unknown": False,
        "gender": "Male",
        "hypertension": 1,
        "heart_disease": 0,
        "ever_married": "Yes",
        "work_type": "Self-employed",
        "residence_type": "Urban",
        "smoking_status": "formerly smoked",
    },
    "High Risk Profile": {
        "age": 76.0,
        "avg_glucose_level": 232.0,
        "bmi": 34.1,
        "bmi_unknown": False,
        "gender": "Male",
        "hypertension": 1,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "residence_type": "Urban",
        "smoking_status": "smokes",
    },
}

NAV_ITEMS = [
    "Data at a Glance",
    "Exploring the Patterns",
    "Behind the Prediction",
    "Check Your Risk",
]


# ==============================================================================
# 2. STYLING, THEME & REUSABLE SVG / UI COMPONENTS
# ==============================================================================
def inject_global_styles() -> None:
    """Inject Google Fonts, GSM palette, full-width hero styling, animations, and accessible cursor."""
    # Lightweight 20x20 medical cross-accented pointer SVG cursor (falls back cleanly to default)
    cursor_svg = (
        "data:image/svg+xml;utf8,"
        "<svg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24'>"
        "<path d='M3 2 L3 17 L7.5 13 L11 20 L13.2 18.8 L9.8 12 L15.5 12 Z' "
        "fill='%23AA1313' stroke='%23FFFFFF' stroke-width='1.5' stroke-linejoin='round'/>"
        "<path d='M18 3 V9 M15 6 H21' stroke='%23AA1313' stroke-width='2.1' stroke-linecap='round'/>"
        "</svg>"
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {TEXT_PRIMARY};
        }}
        h1, h2, h3, h4, .section-heading {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: {TEXT_PRIMARY};
        }}
        .stApp {{
            background-color: {CANVAS_BG};
            background-image:
                radial-gradient(circle at 8% 12%, rgba(255, 169, 169, 0.16) 0%, transparent 34%),
                radial-gradient(circle at 92% 45%, rgba(170, 19, 19, 0.05) 0%, transparent 32%);
            cursor: url("{cursor_svg}") 3 2, auto;
            overflow-x: hidden;
        }}
        /* Keep standard accessible cursors on all interactive controls */
        a, button, input, select, textarea, label, [role="button"], [role="slider"], .js-plotly-plot {{
            cursor: pointer;
        }}
        input[type="text"], input[type="number"], textarea {{
            cursor: text !important;
        }}

        #MainMenu, footer, header[data-testid="stHeader"] {{
            visibility: hidden;
            height: 0px;
        }}
        .block-container {{
            padding-top: 0rem !important;
            padding-left: 2.4rem !important;
            padding-right: 2.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 100% !important;
        }}

        /* Subtle page entrance animation */
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes floatCross {{
            0%, 100% {{ transform: translateY(0px) rotate(0deg); opacity: 0.45; }}
            50% {{ transform: translateY(-7px) rotate(6deg); opacity: 0.85; }}
        }}
        @keyframes pulseNode {{
            0%, 100% {{ transform: scale(1); opacity: 0.9; }}
            50% {{ transform: scale(1.25); opacity: 0.45; }}
        }}
        .page-fade {{
            animation: fadeSlideUp 0.42s ease-out both;
        }}

        /* Full-width Edge-to-Edge Hero */
        .hero-fullwidth {{
            position: relative;
            margin: 0 -2.4rem 1.35rem -2.4rem;
            padding: 2.3rem 3.2rem 2.1rem 3.2rem;
            background: linear-gradient(120deg, {DEEP_RED} 0%, {PRIMARY_RED} 56%, #C95B5B 84%, {GRADIENT_END} 100%);
            color: #FFFFFF;
            overflow: hidden;
            box-shadow: 0 10px 28px rgba(170, 19, 19, 0.16);
        }}
        .hero-ambient {{
            position: absolute;
            width: 340px;
            height: 340px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255, 169, 169, 0.32) 0%, transparent 70%);
            top: -110px;
            right: 12%;
            pointer-events: none;
        }}
        .hero-grid {{
            position: relative;
            z-index: 2;
            max-width: 1320px;
            margin: 0 auto;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            flex-wrap: wrap;
        }}
        .hero-copy {{
            flex: 1 1 560px;
            min-width: 280px;
        }}
        .hero-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            backdrop-filter: blur(6px);
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.7px;
            text-transform: uppercase;
            color: #FFFFFF;
            margin-bottom: 0.85rem;
        }}
        .hero-title {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 2.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.12;
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
        }}
        .hero-subtitle {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.18rem;
            font-weight: 600;
            color: #FFE4E4;
            margin: 0 0 0.75rem 0;
        }}
        .hero-desc {{
            font-size: 0.96rem;
            line-height: 1.6;
            color: rgba(255, 255, 255, 0.92);
            max-width: 640px;
            margin: 0 0 1.25rem 0;
        }}
        .journey-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }}
        .journey-pill {{
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #FFFFFF;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
        }}
        .journey-arrow {{
            color: rgba(255, 255, 255, 0.65);
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .hero-visual {{
            flex: 0 0 280px;
            display: flex;
            justify-content: center;
            align-items: center;
            position: relative;
        }}
        .cross-float-1 {{ animation: floatCross 4.2s ease-in-out infinite; transform-origin: center; }}
        .cross-float-2 {{ animation: floatCross 5.1s ease-in-out infinite 1.1s; transform-origin: center; }}
        .cross-float-3 {{ animation: floatCross 4.6s ease-in-out infinite 0.5s; transform-origin: center; }}
        .node-pulse {{ animation: pulseNode 2.8s ease-in-out infinite; transform-origin: center; }}

        /* Constrained Content Wrapper Feel */
        .section-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.38rem;
            font-weight: 600;
            color: {TEXT_ACCENT};
            margin: 1.2rem 0 0.25rem 0;
        }}
        .section-subtitle {{
            font-size: 0.92rem;
            color: {TEXT_SECONDARY};
            margin: 0 0 1rem 0;
            line-height: 1.55;
        }}

        /* White Glass-Bordered Medical Cards */
        .med-card {{
            background: {CARD_BG};
            border: 1px solid {BORDER_SOFT};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 4px 16px rgba(114, 36, 16, 0.04);
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            margin-bottom: 1rem;
        }}
        .med-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(170, 19, 19, 0.08);
            border-color: {SOFT_RED};
        }}

        /* Page 1 Cloud / Medical Intro Banner */
        .cloud-banner {{
            position: relative;
            background: linear-gradient(135deg, #FFFFFF 0%, {BLUSH_BG} 62%, #FDE8E8 100%);
            border: 1px solid {BORDER_SOFT};
            border-radius: 16px;
            padding: 1.6rem 1.85rem;
            margin-bottom: 1.35rem;
            overflow: hidden;
            box-shadow: 0 6px 20px rgba(170, 19, 19, 0.05);
        }}
        .cloud-banner-grid {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            flex-wrap: wrap;
        }}
        .kaggle-btn {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: {PRIMARY_RED};
            color: #FFFFFF !important;
            text-decoration: none !important;
            padding: 0.52rem 1.05rem;
            border-radius: 10px;
            font-size: 0.85rem;
            font-weight: 600;
            transition: background-color 0.2s ease, transform 0.15s ease;
        }}
        .kaggle-btn:hover {{
            background: {DEEP_RED};
            transform: translateY(-1px);
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {CARD_BG};
            border: 1px solid {BORDER_SOFT};
            border-top: 4px solid {PRIMARY_RED};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 16px rgba(114, 36, 16, 0.045);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .kpi-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 10px 24px rgba(170, 19, 19, 0.10);
        }}
        .kpi-top {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.6rem;
        }}
        .kpi-icon-wrap {{
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: {BLUSH_BG};
            border: 1px solid {BORDER_SOFT};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .kpi-label {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {TEXT_SECONDARY};
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'Inter', sans-serif;
            font-size: 1.78rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.8rem;
            color: {PRIMARY_RED};
            font-weight: 500;
            margin-top: 0.45rem;
        }}

        /* Timeline Step Cards */
        .step-card {{
            background: {CARD_BG};
            border: 1px solid {BORDER_SOFT};
            border-radius: 14px;
            padding: 1.05rem 1.1rem;
            height: 100%;
            position: relative;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        .step-card-active {{
            background: linear-gradient(180deg, #FFFFFF 0%, {BLUSH_BG} 100%);
            border: 1.5px solid {PRIMARY_RED};
            box-shadow: 0 6px 18px rgba(170, 19, 19, 0.10);
        }}
        .step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 8px;
            background: {PRIMARY_RED};
            color: #FFFFFF;
            font-size: 0.8rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
        }}
        .step-num-muted {{
            background: {BLUSH_BG};
            color: {PRIMARY_RED};
            border: 1px solid {BORDER_SOFT};
        }}
        .step-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.94rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            margin-bottom: 0.3rem;
        }}
        .step-desc {{
            font-size: 0.82rem;
            color: {TEXT_SECONDARY};
            line-height: 1.48;
            margin: 0;
        }}

        /* Book-like Variable Dictionary Header */
        .dict-book-header {{
            background: linear-gradient(135deg, {BLUSH_BG} 0%, #FFFFFF 100%);
            border: 1px solid {BORDER_SOFT};
            border-left: 5px solid {PRIMARY_RED};
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.7rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }}

        /* Callouts, Split Badges & Disclaimers */
        .insight-callout {{
            background: {BLUSH_BG};
            border: 1px solid {BORDER_SOFT};
            border-left: 4px solid {PRIMARY_RED};
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            font-size: 0.9rem;
            line-height: 1.6;
            color: {TEXT_PRIMARY};
            margin: 0.65rem 0 1rem 0;
        }}
        .split-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.4px;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }}
        .split-cv {{ background: #FEF2F2; color: {PRIMARY_RED}; border: 1px solid {BORDER_SOFT}; }}
        .split-oof {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
        .split-test {{ background: #ECFDF5; color: #0F766E; border: 1px solid #A7F3D0; }}

        .disclaimer-card {{
            background: #FFFDF7;
            border: 1px solid #FDE68A;
            border-left: 4px solid {MOD_RISK};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            font-size: 0.87rem;
            line-height: 1.6;
            color: #5C4410;
            margin-top: 1rem;
        }}
        .risk-result-banner {{
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }}

        /* Streamlit Native Controls Polish */
        .stButton > button[kind="primary"] {{
            background-color: {PRIMARY_RED};
            border-color: {PRIMARY_RED};
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.25rem;
            transition: all 0.18s ease;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {DEEP_RED};
            border-color: {DEEP_RED};
            transform: translateY(-1px);
        }}
        .stButton > button[kind="secondary"] {{
            border-radius: 10px;
            border: 1px solid {BORDER_SOFT};
            color: {TEXT_PRIMARY};
            font-weight: 500;
            background: #FFFFFF;
        }}
        .stButton > button[kind="secondary"]:hover {{
            border-color: {PRIMARY_RED};
            color: {PRIMARY_RED};
            background: {BLUSH_BG};
        }}
        div[data-testid="stExpander"] {{
            background: #FFFFFF;
            border: 1px solid {BORDER_SOFT};
            border-radius: 12px;
            margin-bottom: 0.75rem;
        }}

        /* Footer */
        .site-footer {{
            margin-top: 2.5rem;
            padding: 1.4rem 1.6rem;
            background: #FFFFFF;
            border: 1px solid {BORDER_SOFT};
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        .footer-logos {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .footer-logos img {{
            height: 40px;
            width: auto;
            object-fit: contain;
        }}
        .footer-meta {{
            text-align: right;
            flex: 1 1 320px;
        }}
        .footer-course {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.9rem;
            font-weight: 600;
            color: {TEXT_ACCENT};
            margin-bottom: 0.2rem;
        }}
        .footer-names {{
            font-size: 0.84rem;
            color: {TEXT_SECONDARY};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_brain_hero_svg() -> str:
    """Bespoke neurological brain illustration with subtle animated medical crosses."""
    return """
    <svg width="268" height="205" viewBox="0 0 280 210" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Neurological brain illustration">
      <defs>
        <radialGradient id="brainGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#FFA9A9" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="brainStroke" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFFFFF"/>
          <stop offset="100%" stop-color="#FFD4D4"/>
        </linearGradient>
      </defs>
      <circle cx="140" cy="108" r="88" fill="url(#brainGlow)"/>
      <!-- Animated subtle medical crosses -->
      <g class="cross-float-1">
        <path d="M36 42 V58 M28 50 H44" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/>
      </g>
      <g class="cross-float-2">
        <path d="M242 36 V50 M235 43 H249" stroke="#FFD6D6" stroke-width="2.4" stroke-linecap="round"/>
      </g>
      <g class="cross-float-3">
        <path d="M248 152 V164 M242 158 H254" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/>
      </g>
      <!-- Left hemisphere silhouette -->
      <path d="M138 42 C116 36 92 44 82 62 C68 66 58 80 62 96 C54 108 58 128 74 138 C74 154 90 166 108 164 C118 172 132 170 138 162 Z"
            fill="rgba(255,255,255,0.12)" stroke="url(#brainStroke)" stroke-width="2.4" stroke-linejoin="round"/>
      <!-- Right hemisphere silhouette -->
      <path d="M142 42 C164 36 188 44 198 62 C212 66 222 80 218 96 C226 108 222 128 206 138 C206 154 190 166 172 164 C162 172 148 170 142 162 Z"
            fill="rgba(255,255,255,0.16)" stroke="url(#brainStroke)" stroke-width="2.4" stroke-linejoin="round"/>
      <!-- Brain folds (gyri) left -->
      <path d="M90 74 C104 72 114 80 112 92 C110 102 96 106 86 100" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.88"/>
      <path d="M84 124 C98 118 112 124 116 136 C118 144 110 152 100 152" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.82"/>
      <path d="M116 58 C124 66 126 78 122 88" stroke="#FFD6D6" stroke-width="1.8" stroke-linecap="round" opacity="0.85"/>
      <!-- Brain folds & vascular pathway right -->
      <path d="M190 74 C176 72 166 80 168 92 C170 102 184 106 194 100" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.88"/>
      <path d="M196 124 C182 118 168 124 164 136 C162 144 170 152 180 152" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.82"/>
      <path d="M164 58 C156 66 154 78 158 88" stroke="#FFD6D6" stroke-width="1.8" stroke-linecap="round" opacity="0.85"/>
      <!-- Brainstem & ECG vitality line -->
      <path d="M134 164 V184 M146 164 V184" stroke="#FFD6D6" stroke-width="2.4" stroke-linecap="round"/>
      <path d="M40 186 H102 L114 172 L126 196 L138 178 L148 186 H240"
            stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>
      <!-- Neural focus nodes -->
      <circle cx="112" cy="92" r="4" fill="#FFFFFF" class="node-pulse"/>
      <circle cx="168" cy="92" r="4.5" fill="#FFA9A9" class="node-pulse"/>
      <circle cx="180" cy="136" r="3.5" fill="#FFFFFF" class="node-pulse"/>
      <circle cx="100" cy="134" r="3.5" fill="#FFA9A9" class="node-pulse"/>
    </svg>
    """


def get_stethoscope_svg() -> str:
    """Clean healthcare stethoscope SVG illustration for Page 1 banner."""
    return f"""
    <svg width="136" height="122" viewBox="0 0 140 126" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Stethoscope illustration">
      <circle cx="72" cy="64" r="52" fill="{BLUSH_BG}" stroke="{BORDER_SOFT}" stroke-width="1.5"/>
      <path d="M44 26 V54 C44 70 56 80 70 80 C84 80 96 70 96 54 V26" stroke="{PRIMARY_RED}" stroke-width="4.2" stroke-linecap="round"/>
      <path d="M38 26 H50 M90 26 H102" stroke="{TEXT_ACCENT}" stroke-width="4.2" stroke-linecap="round"/>
      <path d="M70 80 V95 C70 106 80 112 92 112 C104 112 112 103 112 92 V78" stroke="{PRIMARY_RED}" stroke-width="4" stroke-linecap="round"/>
      <circle cx="112" cy="70" r="10.5" fill="#FFFFFF" stroke="{PRIMARY_RED}" stroke-width="3.8"/>
      <circle cx="112" cy="70" r="4" fill="{PRIMARY_RED}"/>
    </svg>
    """


def get_kpi_svg(icon_kind: str) -> str:
    """Return crisp bespoke SVG icons for the four Page 1 KPI cards (zero emojis)."""
    if icon_kind == "patients":
        return f"""
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="4" y="3" width="16" height="18" rx="3" stroke="{PRIMARY_RED}" stroke-width="2"/>
          <path d="M9 3 V6 H15 V3" stroke="{PRIMARY_RED}" stroke-width="2" stroke-linecap="round"/>
          <path d="M8 11 H16 M8 15 H13" stroke="{TEXT_ACCENT}" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
        """
    if icon_kind == "stroke":
        return f"""
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M12 4 C8.5 4 6 6.4 6 9.5 C4.8 10.3 4.5 12.2 5.4 13.5 C5.2 15.8 7 18 9.5 18 H11.5 V4.5 C11.7 4.2 11.8 4 12 4 Z"
                stroke="{HIGH_RISK}" stroke-width="1.8" fill="rgba(220,38,38,0.12)"/>
          <path d="M12 4 C15.5 4 18 6.4 18 9.5 C19.2 10.3 19.5 12.2 18.6 13.5 C18.8 15.8 17 18 14.5 18 H12.5 V4.5 C12.3 4.2 12.2 4 12 4 Z"
                stroke="{HIGH_RISK}" stroke-width="1.8" fill="rgba(220,38,38,0.18)"/>
          <path d="M12 18 V21" stroke="{HIGH_RISK}" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
        """
    if icon_kind == "healthy":
        return f"""
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M12 3 L19 6 V11.5 C19 16.2 16 19.8 12 21 C8 19.8 5 16.2 5 11.5 V6 L12 3 Z"
                stroke="{LOW_RISK}" stroke-width="1.9" fill="rgba(16,137,129,0.10)"/>
          <path d="M9 12.2 L11.2 14.4 L15.5 9.8" stroke="{LOW_RISK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        """
    # bmi
    return f"""
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="3" y="4" width="18" height="16" rx="3" stroke="{PRIMARY_RED}" stroke-width="1.9"/>
      <path d="M7.5 12.5 A4.5 4.5 0 0 1 16.5 12.5" stroke="{TEXT_ACCENT}" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M12 12.5 L14.8 9.2" stroke="{PRIMARY_RED}" stroke-width="2" stroke-linecap="round"/>
      <circle cx="12" cy="12.5" r="1.4" fill="{PRIMARY_RED}"/>
    </svg>
    """


def get_book_svg() -> str:
    return f"""
    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M4 5.5 C4 4.4 4.9 3.5 6 3.5 H11.5 C12.9 3.5 14 4.6 14 6 V19.5 C14 18.7 13.3 18 12.5 18 H4 V5.5 Z"
            stroke="{PRIMARY_RED}" stroke-width="1.8" fill="#FFFFFF"/>
      <path d="M20 5.5 C20 4.4 19.1 3.5 18 3.5 H12.5 C11.1 3.5 10 4.6 10 6 V19.5 C10 18.7 10.7 18 11.5 18 H20 V5.5 Z"
            stroke="{TEXT_ACCENT}" stroke-width="1.8" fill="rgba(255,169,169,0.18)"/>
    </svg>
    """


def render_kpi_card(col, label: str, value: str, sub: str, icon_kind: str, border_color: str = PRIMARY_RED) -> None:
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{border_color};">
            <div class="kpi-top">
                <div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                <div class="kpi-icon-wrap">{get_kpi_svg(icon_kind)}</div>
            </div>
            <div class="kpi-sub" style="color:{border_color};">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(col, label: str, value: str, sub: str, accent: str = PRIMARY_RED) -> None:
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{accent}; padding:0.95rem 1.05rem;">
            <div class="kpi-label" style="font-size:0.75rem;">{label}</div>
            <div class="kpi-value" style="font-size:1.45rem;">{value}</div>
            <div class="kpi-sub" style="font-size:0.76rem; color:{TEXT_SECONDARY};">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380, show_legend: bool = True) -> go.Figure:
    """Apply cohesive StrokeScope typography, palette, spacing, and responsiveness to Plotly charts."""
    fig.update_layout(
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
        title=dict(font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color=TEXT_PRIMARY)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        height=height,
        margin=dict(l=24, r=24, t=58, b=36),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=TEXT_SECONDARY),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER_SOFT, font=dict(color=TEXT_PRIMARY)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E5E7EB", tickfont=dict(color=TEXT_SECONDARY))
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False, tickfont=dict(color=TEXT_SECONDARY))
    return fig


def render_chart_interpretation(what: str, notice: str, why: str, title: str = "How to interpret this chart") -> None:
    """Standardized plain-English clickable interpretation panel for EDA charts."""
    with st.expander(title, expanded=False):
        st.markdown(f"**What does this chart show?**  \n{what}")
        st.markdown(f"**What should we notice?**  \n{notice}")
        st.markdown(f"**Why does this matter?**  \n{why}")


def encode_image_b64(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    suffix = path.suffix.lower().lstrip(".")
    mime = "svg+xml" if suffix == "svg" else ("jpeg" if suffix in ("jpg", "jpeg") else "png")
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{data}"


def find_logo_asset(stem_candidates: List[str]) -> Optional[Path]:
    for stem in stem_candidates:
        for ext in (".png", ".svg", ".webp", ".jpg", ".jpeg"):
            p = ASSETS_DIR / f"{stem}{ext}"
            if p.exists():
                return p
    return None


# ==============================================================================
# 3. DATA & MODEL ARTIFACT LOADING (CACHED & MODULAR)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_clean_dataset() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load the cleaned Stroke Prediction dataset from data/stroke_clean.xlsx (sheet: clean_data)."""
    if not DATA_PATH.exists():
        return None, f"Cleaned dataset not found at `{DATA_PATH}`."
    try:
        try:
            df = pd.read_excel(DATA_PATH, sheet_name=DATA_SHEET)
        except ValueError:
            df = pd.read_excel(DATA_PATH, sheet_name=0)
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "stroke" not in df.columns:
            return None, "Dataset is missing the required target column `stroke`."
        df["stroke"] = pd.to_numeric(df["stroke"], errors="coerce").fillna(0).astype(int)
        df["stroke_label"] = df["stroke"].map({0: "No Stroke", 1: "Stroke"})
        return df, None
    except Exception as exc:
        return None, f"Failed to load dataset `{DATA_PATH}`: {exc}"


@st.cache_data(show_spinner=False)
def load_imputation_rmse() -> pd.DataFrame:
    """Load BMI imputation RMSE comparison from statistika_deskriptif.xlsx or documented preprocessing results."""
    if STAT_PATH.exists():
        try:
            tbl = pd.read_excel(STAT_PATH, sheet_name="evaluasi_imputasi", index_col=0).reset_index()
            tbl.columns = ["Method", "RMSE"]
            label_map = {
                "knn": "KNN (k=10)",
                "iterative": "Iterative Imputation",
                "median": "Median Imputation",
            }
            tbl["Method"] = tbl["Method"].astype(str).str.lower().map(lambda x: label_map.get(x, x.title()))
            tbl["RMSE"] = pd.to_numeric(tbl["RMSE"], errors="coerce")
            return tbl.dropna().sort_values("RMSE").reset_index(drop=True)
        except Exception:
            pass
    return DOCUMENTED_BMI_RMSE.copy()


@st.cache_data(show_spinner=False)
def load_artifact_tables() -> Dict[str, Any]:
    """Load CSV and JSON modeling artifacts independently so missing files never break other sections."""
    artifacts: Dict[str, Any] = {"missing": [], "errors": {}}
    csv_files = {
        "cv_results": "cv_results.csv",
        "filter_selection": "filter_selection.csv",
        "oof_predictions": "oof_predictions.csv",
        "test_predictions": "test_predictions.csv",
        "thr_all_models": "thr_all_models.csv",
        "shap_background": "shap_background.csv",
    }
    for key, fname in csv_files.items():
        fpath = ART_DIR / fname
        if fpath.exists():
            try:
                artifacts[key] = pd.read_csv(fpath)
            except Exception as exc:
                artifacts["errors"][fname] = str(exc)
        else:
            if key != "shap_background":
                artifacts["missing"].append(fname)

    meta_path = ART_DIR / "model_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                artifacts["metadata"] = json.load(f)
        except Exception as exc:
            artifacts["errors"]["model_metadata.json"] = str(exc)
    else:
        artifacts["missing"].append("model_metadata.json")

    return artifacts


@st.cache_resource(show_spinner=False)
def load_trained_pipeline() -> Tuple[Optional[Any], Optional[str]]:
    """Load the saved trained imblearn/sklearn Pipeline from artifacts/best_model_pipeline.joblib."""
    model_path = ART_DIR / "best_model_pipeline.joblib"
    if not model_path.exists():
        return None, f"Saved model artifact not found at `{model_path}`."
    try:
        import sklearn.compose._column_transformer as _ct

        if not hasattr(_ct, "_RemainderColsList"):
            class _RemainderColsList(list):
                pass
            _ct._RemainderColsList = _RemainderColsList

        pipeline = joblib.load(model_path)
        return pipeline, None
    except Exception as exc:
        return None, (
            f"Unable to load `{model_path}`: {exc}. "
            "Check that `scikit-learn`, `imbalanced-learn`, and `xgboost` versions match the training environment."
        )

# ==============================================================================
# 4. METRIC, COLUMN-INSPECTION & SHAP COMPUTATION HELPERS
# ==============================================================================
def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Case-insensitive lookup of the first matching column in a DataFrame."""
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def inspect_prediction_df(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Inspect oof_predictions.csv or test_predictions.csv dynamically without assuming fixed names."""
    y_col = find_column(df, ["y_true", "actual", "target", "stroke", "label", "y"])
    p_col = find_column(df, ["y_prob", "prob", "proba", "y_pred_proba", "pred_prob", "probability", "score", "p"])
    pred_col = find_column(df, ["y_pred", "pred", "prediction", "predicted"])

    # Fallback heuristic: inspect numeric columns if standard names were changed
    if y_col is None or p_col is None:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in num_cols:
            vals = df[col].dropna()
            uniq = set(vals.unique().tolist())
            if y_col is None and uniq.issubset({0, 1, 0.0, 1.0}) and len(uniq) == 2:
                y_col = col
            elif p_col is None and len(vals) > 0 and vals.min() >= 0.0 and vals.max() <= 1.0 and vals.nunique() > 2:
                p_col = col

    return y_col, p_col, pred_col


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics at a given probability threshold."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    pred = (yp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    acc = (tp + tn) / len(yt) if len(yt) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    f2 = 5 * prec * sens / (4 * prec + sens) if (4 * prec + sens) else 0.0
    youden = sens + spec - 1.0
    roc_auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan
    pr_auc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan
    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "f2": f2,
        "youden_j": youden,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def extract_pipeline_feature_names(pipe: Any, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
    """Extract post-encoding (and post-selection) feature names cleanly from metadata or fitted pipeline."""
    if metadata and isinstance(metadata.get("feature_names_final"), list) and len(metadata["feature_names_final"]) > 0:
        return [str(x) for x in metadata["feature_names_final"]]

    steps = getattr(pipe, "named_steps", {})
    if "prep" in steps and "ohe" in steps:
        try:
            prep = steps["prep"]
            ohe = steps["ohe"]
            oe = prep.named_transformers_["cat"]
            enc = ohe.named_transformers_["cat"]
            drops = enc.drop_idx_ if enc.drop_idx_ is not None else [None] * len(CAT_COLS)
            names = list(NUM_COLS)
            for i, col in enumerate(CAT_COLS):
                for j, code_ in enumerate(enc.categories_[i]):
                    if drops[i] is not None and j == drops[i]:
                        continue
                    names.append(f"{col}_{oe.categories_[i][int(code_)]}")
            sel = steps.get("select", "passthrough")
            if not isinstance(sel, str) and hasattr(sel, "support_"):
                names = [n for n, keep in zip(names, sel.support_) if keep]
            return names
        except Exception:
            pass
    return list(RAW_FEATURES_ORDER)


def transform_features_for_estimator(pipe: Any, x_raw: pd.DataFrame) -> Tuple[np.ndarray, Any]:
    """Run every transformation step before the final estimator (skipping any training-only sampler)."""
    steps = getattr(pipe, "named_steps", {})
    if not steps:
        raise ValueError("Loaded model object does not expose `named_steps`.")

    x_cur = x_raw[RAW_FEATURES_ORDER].copy()
    step_items = list(steps.items())
    estimator = step_items[-1][1]

    for name, transformer in step_items[:-1]:
        if transformer is None or isinstance(transformer, str) or transformer == "passthrough":
            continue
        # Skip imblearn samplers (SMOTE / SMOTENC) during inference
        if hasattr(transformer, "fit_resample") and not hasattr(transformer, "transform"):
            continue
        x_cur = transformer.transform(x_cur)

    return np.asarray(x_cur, dtype=float), estimator


def map_feature_to_variable(feat_name: str) -> str:
    for col in sorted(RAW_FEATURES_ORDER, key=len, reverse=True):
        if feat_name == col or feat_name.startswith(f"{col}_"):
            return col
    return feat_name


def prettify_feature_name(feat_name: str) -> str:
    pretty_map = {
        "age": "Age",
        "avg_glucose_level": "Average Glucose Level",
        "bmi": "BMI",
        "gender_Male": "Gender: Male",
        "gender_Female": "Gender: Female",
        "hypertension_1": "Hypertension: Yes",
        "heart_disease_1": "Heart Disease: Yes",
        "ever_married_Yes": "Ever Married: Yes",
        "residence_type_Urban": "Residence: Urban",
        "work_type_Private": "Work Type: Private",
        "work_type_Self-employed": "Work Type: Self-Employed",
        "work_type_Govt_job": "Work Type: Government",
        "work_type_children": "Work Type: Child / Student",
        "work_type_Never_worked": "Work Type: Never Worked",
        "smoking_status_never smoked": "Smoking: Never Smoked",
        "smoking_status_formerly smoked": "Smoking: Formerly Smoked",
        "smoking_status_smokes": "Smoking: Currently Smokes",
        "smoking_status_Unknown": "Smoking: Unknown",
    }
    if feat_name in pretty_map:
        return pretty_map[feat_name]
    return feat_name.replace("_", " ").title()


def prepare_background_data(
    artifacts: Dict[str, Any],
    df_clean: Optional[pd.DataFrame],
    max_rows: int = 250,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Get background reference rows for SHAP computation (preferring saved shap_background.csv)."""
    if "shap_background" in artifacts:
        bg = artifacts["shap_background"]
        if all(c in bg.columns for c in RAW_FEATURES_ORDER):
            return bg[RAW_FEATURES_ORDER].copy(), "artifacts/shap_background.csv"

    if df_clean is not None and all(c in df_clean.columns for c in RAW_FEATURES_ORDER):
        bg_src = df_clean.copy()
        if "bmi_imputed_flag" in bg_src.columns:
            bg_src.loc[bg_src["bmi_imputed_flag"] == 1, "bmi"] = np.nan
        bg = bg_src[RAW_FEATURES_ORDER].sample(n=min(max_rows, len(bg_src)), random_state=42).reset_index(drop=True)
        return bg, "stratified sample of cleaned dataset"

    return None, ""


def compute_shap_values(
    pipe: Any,
    x_bg_raw: pd.DataFrame,
    x_eval_raw: pd.DataFrame,
    feat_names: List[str],
    explainer_type: str = "auto",
) -> Tuple[Optional[np.ndarray], Optional[float], str, Optional[str]]:
    """
    Compute model-compatible SHAP values (LinearExplainer for linear models, TreeExplainer for tree models).
    Returns: (shap_matrix, base_value, unit_label, error_message)
    """
    try:
        x_bg_t, estimator = transform_features_for_estimator(pipe, x_bg_raw)
        x_ev_t, _ = transform_features_for_estimator(pipe, x_eval_raw)
    except Exception as exc:
        return None, None, "", f"Could not transform inputs for SHAP: {exc}"

    is_linear = explainer_type.lower() == "linear" or hasattr(estimator, "coef_")
    unit = "log-odds" if (is_linear or "xgb" in type(estimator).__name__.lower()) else "probability"

    try:
        import shap

        if is_linear:
            masker = shap.maskers.Independent(x_bg_t, max_samples=len(x_bg_t))
            explainer = shap.LinearExplainer(estimator, masker)
        else:
            explainer = shap.TreeExplainer(estimator)

        sv = explainer.shap_values(x_ev_t)
        base = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 1]
        base_val = float(np.atleast_1d(base)[-1])
        return sv_arr, base_val, unit, None
    except Exception as shap_exc:
        # Exact analytical linear SHAP under feature independence (identical to LinearExplainer)
        if is_linear and hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
            coefs = np.asarray(estimator.coef_, dtype=float).ravel()
            if len(coefs) == x_ev_t.shape[1]:
                bg_mean = x_bg_t.mean(axis=0)
                sv_arr = (x_ev_t - bg_mean) * coefs
                base_val = float(np.atleast_1d(estimator.intercept_)[0] + np.dot(bg_mean, coefs))
                return sv_arr, base_val, "log-odds", None
        return None, None, "", f"SHAP computation unavailable for this model configuration: {shap_exc}"


@st.cache_data(show_spinner=False)
def compute_global_shap_summary(
    _pipe: Any,
    x_bg_raw: pd.DataFrame,
    x_eval_raw: pd.DataFrame,
    feat_names: List[str],
    explainer_type: str,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str, Optional[str]]:
    """Cached global SHAP feature-level and variable-level summaries computed from actual saved model."""
    sv, _, unit, err = compute_shap_values(_pipe, x_bg_raw, x_eval_raw, feat_names, explainer_type)
    if err or sv is None:
        return None, None, unit, err

    mean_abs = np.abs(sv).mean(axis=0)
    feat_df = pd.DataFrame({"Feature": feat_names, "MeanAbsSHAP": mean_abs})
    feat_df["Variable"] = feat_df["Feature"].map(map_feature_to_variable)
    feat_df["Label"] = feat_df["Feature"].map(prettify_feature_name)
    feat_df = feat_df.sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)

    var_df = (
        feat_df.groupby("Variable", as_index=False)["MeanAbsSHAP"]
        .sum()
        .sort_values("MeanAbsSHAP", ascending=False)
        .reset_index(drop=True)
    )
    total_shap = var_df["MeanAbsSHAP"].sum()
    var_df["SharePct"] = (var_df["MeanAbsSHAP"] / total_shap * 100.0) if total_shap > 0 else 0.0
    var_df["Label"] = var_df["Variable"].map(prettify_feature_name)
    return feat_df, var_df, unit, None


def get_threshold_values(metadata: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Read active, F2, and Youden thresholds from model_metadata.json without inventing defaults."""
    if not metadata:
        return None, None, None, ""
    thr_f2 = metadata.get("threshold_f2")
    thr_youden = metadata.get("threshold_youden")
    thr_active = metadata.get("threshold_active")
    criterion = str(metadata.get("threshold_criterion", "f2")).upper()

    thr_f2_f = float(thr_f2) if thr_f2 is not None else None
    thr_y_f = float(thr_youden) if thr_youden is not None else None
    if thr_active is not None:
        thr_act_f = float(thr_active)
    elif thr_f2_f is not None:
        thr_act_f = thr_f2_f
    elif thr_y_f is not None:
        thr_act_f = thr_y_f
    else:
        thr_act_f = None
    return thr_act_f, thr_f2_f, thr_y_f, criterion


# ==============================================================================
# 5. HERO SECTION & TOP NAVIGATION
# ==============================================================================
def render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero-fullwidth">
            <div class="hero-ambient"></div>
            <div class="hero-grid">
                <div class="hero-copy">
                    <div class="hero-eyebrow">Clinical Data Analytics &amp; Explainable AI</div>
                    <h1 class="hero-title">StrokeScope</h1>
                    <div class="hero-subtitle">Stroke Risk Analysis &amp; Prediction</div>
                    <p class="hero-desc">
                        An Interactive Dashboard for Exploratory Data Analysis, Machine Learning Prediction,
                        and SHAP-Based Explainability.
                    </p>
                    <div class="journey-pills">
                        <span class="journey-pill">01 Get to Know the Data</span>
                        <span class="journey-arrow">&rarr;</span>
                        <span class="journey-pill">02 Explore Stroke Patterns</span>
                        <span class="journey-arrow">&rarr;</span>
                        <span class="journey-pill">03 Understand the Prediction</span>
                        <span class="journey-arrow">&rarr;</span>
                        <span class="journey-pill">04 Check Your Risk</span>
                    </div>
                </div>
                <div class="hero-visual">
                    {get_brain_hero_svg()}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_navigation() -> str:
    """Horizontal top navigation using streamlit-option-menu with fallback to native tabs/radio."""
    if HAS_OPTION_MENU:
        return option_menu(
            menu_title=None,
            options=NAV_ITEMS,
            icons=["clipboard2-pulse", "graph-up-arrow", "cpu", "heart-pulse"],
            orientation="horizontal",
            key="main_navigation",
            styles={
                "container": {
                    "padding": "6px 8px",
                    "background-color": "#FFFFFF",
                    "border": f"1px solid {BORDER_SOFT}",
                    "border-radius": "14px",
                    "margin-bottom": "1.35rem",
                    "box-shadow": "0 4px 14px rgba(114, 36, 16, 0.04)",
                },
                "icon": {"color": PRIMARY_RED, "font-size": "16px"},
                "nav-link": {
                    "font-family": "Plus Jakarta Sans, sans-serif",
                    "font-size": "0.92rem",
                    "font-weight": "600",
                    "color": TEXT_PRIMARY,
                    "border-radius": "10px",
                    "margin": "0 4px",
                    "padding": "10px 14px",
                    "transition": "all 0.2s ease",
                },
                "nav-link-selected": {
                    "background-color": PRIMARY_RED,
                    "color": "#FFFFFF",
                    "icon-color": "#FFFFFF",
                    "font-weight": "700",
                },
            },
        )
    return ""


# ==============================================================================
# 6. PAGE 1: DATA AT A GLANCE
# ==============================================================================
def render_page_data_overview(df: Optional[pd.DataFrame], data_err: Optional[str]) -> None:
    st.markdown('<div class="page-fade">', unsafe_allow_html=True)

    if df is None:
        st.warning(
            f"{data_err} Place the cleaned dataset at `data/stroke_clean.xlsx` (sheet `clean_data`) "
            "to enable the dataset overview and exploratory charts."
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_non_stroke = n_total - n_stroke
    pct_stroke = (n_stroke / n_total * 100.0) if n_total else 0.0
    pct_non_stroke = (n_non_stroke / n_total * 100.0) if n_total else 0.0
    n_missing_bmi = int(df["bmi_imputed_flag"].sum()) if "bmi_imputed_flag" in df.columns else 0
    remaining_missing = int(df["bmi"].isna().sum()) if "bmi" in df.columns else 0

    # A. Healthcare-themed Page Intro Banner (Cloud-like soft medical background + Stethoscope)
    st.markdown(
        f"""
        <div class="cloud-banner">
            <div class="cloud-banner-grid">
                <div style="flex:1 1 560px;">
                    <div style="font-size:0.78rem; font-weight:700; color:{PRIMARY_RED}; letter-spacing:0.6px; text-transform:uppercase; margin-bottom:0.35rem;">
                        Clinical Dataset Introduction
                    </div>
                    <h2 style="margin:0 0 0.5rem 0; font-size:1.55rem; color:{TEXT_PRIMARY};">
                        Why Early Stroke Risk Awareness Matters
                    </h2>
                    <p style="margin:0 0 0.65rem 0; font-size:0.93rem; line-height:1.62; color:{TEXT_SECONDARY};">
                        Stroke is a sudden interruption of blood flow to the brain and remains one of the leading
                        causes of long-term disability and mortality worldwide. Identifying elevated risk patterns
                        from everyday health records&mdash;such as age, blood glucose, blood pressure, and heart history&mdash;helps
                        guide timely preventive screening before an acute event occurs.
                    </p>
                    <p style="margin:0 0 1rem 0; font-size:0.89rem; line-height:1.55; color:{TEXT_PRIMARY};">
                        <b>Dataset History:</b> Sourced from the public Kaggle <i>Stroke Prediction Dataset</i> (fedesoriano),
                        originally containing <b>5,110 patient records</b>. After removing 1 anomalous <code>Other</code> gender
                        record and imputing missing BMI measurements, the final analytical dataset contains
                        <b>{n_total:,} clean observations</b> across 10 clinical and demographic predictors.
                    </p>
                    <a class="kaggle-btn" href="{KAGGLE_URL}" target="_blank" rel="noopener noreferrer">
                        View Original Dataset on Kaggle &rarr;
                    </a>
                </div>
                <div style="flex:0 0 150px; display:flex; justify-content:center;">
                    {get_stethoscope_svg()}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Four Custom KPI Cards (Dynamic)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    render_kpi_card(
        k1,
        "Total Patients",
        f"{n_total:,}",
        "Cleaned from 5,110 original records",
        "patients",
        PRIMARY_RED,
    )
    render_kpi_card(
        k2,
        "Stroke Cases",
        f"{pct_stroke:.2f}%",
        f"{n_stroke:,} recorded stroke events (minority class)",
        "stroke",
        HIGH_RISK,
    )
    render_kpi_card(
        k3,
        "Non-Stroke Cases",
        f"{pct_non_stroke:.2f}%",
        f"{n_non_stroke:,} patients without stroke history",
        "healthy",
        LOW_RISK,
    )
    render_kpi_card(
        k4,
        "Missing BMI Handled",
        f"{n_missing_bmi:,} &rarr; {remaining_missing}",
        "Imputed via KNN (k=10) without target leakage",
        "bmi",
        TEXT_ACCENT,
    )

    st.markdown("<div style='height:1.4rem;'></div>", unsafe_allow_html=True)

    # C. Dataset Cleaning Story (Timeline + BMI Imputation RMSE Comparison)
    st.markdown('<div class="section-title">Dataset Cleaning Story</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">How raw clinical records were audited, standardized, and prepared before exploratory analysis and modeling.</div>',
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4, gap="small")
    cleaning_steps = [
        ("01", "Initial Dataset", "5,110 patient observations across 12 columns, including 201 missing BMI values ('N/A') and 1 'Other' gender entry."),
        ("02", "Data Cleaning", "Standardized column names, trimmed whitespace, verified 0 duplicate IDs, removed 1 'Other' record, and retained valid clinical outliers & 'Unknown' smoking."),
        ("03", "Missing BMI Handling", "Benchmarked Median, Iterative Regression, and KNN (k=10) imputation on a 10% holdout of known BMI without using the stroke target."),
        ("04", "Final Cleaned Dataset", f"{n_total:,} complete observations with 0 missing values and an explicit imputation flag (`bmi_imputed_flag`) for transparency."),
    ]
    for col, (num, title, desc) in zip([s1, s2, s3, s4], cleaning_steps):
        col.markdown(
            f"""
            <div class="step-card">
                <div class="step-num">{num}</div>
                <div class="step-title">{title}</div>
                <p class="step-desc">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    rmse_df = load_imputation_rmse()
    best_method = rmse_df.iloc[0]["Method"]
    best_rmse = float(rmse_df.iloc[0]["RMSE"])

    c_chart, c_note = st.columns([1.45, 1], gap="large")
    with c_chart:
        bar_colors = [PRIMARY_RED if i == 0 else "#E8BABA" for i in range(len(rmse_df))]
        fig_rmse = go.Figure(
            go.Bar(
                x=rmse_df["Method"],
                y=rmse_df["RMSE"],
                marker_color=bar_colors,
                marker_line_width=0,
                text=[f"{v:.3f}" + (" (Best)" if i == 0 else "") for i, v in enumerate(rmse_df["RMSE"])],
                textposition="outside",
                textfont=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
                hovertemplate="<b>%{x}</b><br>Holdout RMSE: %{y:.3f} kg/m&sup2;<extra></extra>",
            )
        )
        fig_rmse.update_layout(
            title="BMI Imputation Method Comparison (10% Holdout RMSE)",
            xaxis_title="Imputation Method",
            yaxis_title="Root Mean Squared Error (RMSE)",
            yaxis_range=[0, float(rmse_df["RMSE"].max()) * 1.22],
        )
        st.plotly_chart(style_plotly(fig_rmse, height=340, show_legend=False), use_container_width=True)

    with c_note:
        st.markdown(
            f"""
            <div class="med-card" style="height:100%;">
                <h4 style="margin-top:0; color:{TEXT_ACCENT};">Why KNN (k=10) Was Selected</h4>
                <p style="font-size:0.9rem; line-height:1.65; color:{TEXT_PRIMARY};">
                    <b>Root Mean Squared Error (RMSE)</b> measures the average prediction error between
                    imputed BMI values and true hidden BMI values. A <b>lower RMSE</b> means the estimated
                    BMI stays closer to real patient measurements.
                </p>
                <div class="insight-callout" style="margin-bottom:0;">
                    <b>{best_method}</b> achieved the lowest error (<b>RMSE = {best_rmse:.3f}</b>),
                    outperforming Iterative Imputation (7.585) and simple Median Imputation (8.273) by
                    leveraging patients with similar age, glucose, and cardiovascular profiles.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # D. Two-Column Variable Dictionary & Searchable Dataset Preview
    st.markdown('<div class="section-title">Clinical Reference &amp; Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Inspect the meaning of each clinical attribute or search individual patient records in the cleaned dataset.</div>',
        unsafe_allow_html=True,
    )

    col_dict, col_prev = st.columns([1, 1.15], gap="large")
    with col_dict:
        st.markdown(
            f"""
            <div class="dict-book-header">
                {get_book_svg()}
                <div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif; font-weight:600; font-size:1rem; color:{TEXT_PRIMARY};">
                        Clinical Variable Dictionary
                    </div>
                    <div style="font-size:0.82rem; color:{TEXT_SECONDARY};">
                        Plain-English guide to all 12 clinical, demographic, and data-quality columns
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Open Clinical Variable Dictionary", expanded=True):
            dict_df = pd.DataFrame(
                [
                    ("age", "Numeric", "Patient's age in years (0.08 to 82.0). Advancing age is a major neurological risk marker."),
                    ("avg_glucose_level", "Numeric", "Average blood sugar level (mg/dL). Persistently elevated levels are linked with vascular stress."),
                    ("bmi", "Numeric", "Body Mass Index (kg/m^2), a weight-to-height indicator of overall body mass."),
                    ("gender", "Categorical", "Recorded patient gender (Female or Male in the cleaned dataset)."),
                    ("hypertension", "Binary (0 / 1)", "Indicates whether the patient has high blood pressure (1 = Yes, 0 = No)."),
                    ("heart_disease", "Binary (0 / 1)", "Indicates whether the patient has a recorded heart condition (1 = Yes, 0 = No)."),
                    ("ever_married", "Categorical", "Whether the patient has ever been married (Yes or No)."),
                    ("work_type", "Categorical", "Employment category: Private, Self-employed, Govt_job, children, or Never_worked."),
                    ("residence_type", "Categorical", "Living environment: Urban or Rural area."),
                    ("smoking_status", "Categorical", "Smoking history: never smoked, formerly smoked, smokes, or Unknown."),
                    ("stroke", "Target (0 / 1)", "Outcome variable: 1 if the patient had a stroke, 0 otherwise."),
                    ("bmi_imputed_flag", "Binary (0 / 1)", "Quality flag: 1 if BMI was originally missing and filled via KNN imputation; 0 if observed."),
                ],
                columns=["Variable Name", "Data Type", "Medical / Practical Description"],
            )
            st.dataframe(dict_df, use_container_width=True, hide_index=True, height=340)

    with col_prev:
        st.markdown(
            f"""
            <div class="dict-book-header" style="border-left-color:{TEXT_ACCENT};">
                {get_kpi_svg("patients")}
                <div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif; font-weight:600; font-size:1rem; color:{TEXT_PRIMARY};">
                        Cleaned Dataset Preview
                    </div>
                    <div style="font-size:0.82rem; color:{TEXT_SECONDARY};">
                        Search across patient profiles and browse the cleaned tabular records
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Open Cleaned Dataset Preview", expanded=True):
            search_query = st.text_input(
                "Search records",
                placeholder="Type a keyword or number (e.g. Self-employed, Urban, smokes, 67)...",
                label_visibility="collapsed",
                key="preview_search",
            )
            preview_df = df.drop(columns=["stroke_label"], errors="ignore")
            if search_query.strip():
                q = search_query.strip().lower()
                mask = preview_df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
                preview_df = preview_df[mask]
                st.caption(f"Showing {len(preview_df):,} matching records out of {len(df):,} total patients.")
            else:
                st.caption(f"Displaying top 200 of {len(preview_df):,} cleaned patient records (scroll horizontally for all columns).")
                preview_df = preview_df.head(200)
            st.dataframe(preview_df, use_container_width=True, hide_index=True, height=285)

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 7. PAGE 2: EXPLORING THE PATTERNS (INTERACTIVE EDA)
# ==============================================================================
def reset_eda_filters(smoke_defaults: List[str], work_defaults: List[str]) -> None:
    st.session_state["eda_age"] = (0, 82)
    st.session_state["eda_gender"] = ["Female", "Male"]
    st.session_state["eda_hyp"] = "All"
    st.session_state["eda_heart"] = "All"
    st.session_state["eda_smoke"] = smoke_defaults
    st.session_state["eda_work"] = work_defaults


def render_page_eda(df: Optional[pd.DataFrame], data_err: Optional[str]) -> None:
    st.markdown('<div class="page-fade">', unsafe_allow_html=True)

    if df is None:
        st.warning(f"{data_err} Exploratory charts require `data/stroke_clean.xlsx`.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    all_smoke = sorted(df["smoking_status"].dropna().unique().tolist())
    all_work = sorted(df["work_type"].dropna().unique().tolist())

    # Initialize session_state defaults cleanly once
    st.session_state.setdefault("eda_age", (0, 82))
    st.session_state.setdefault("eda_gender", ["Female", "Male"])
    st.session_state.setdefault("eda_hyp", "All")
    st.session_state.setdefault("eda_heart", "All")
    st.session_state.setdefault("eda_smoke", all_smoke)
    st.session_state.setdefault("eda_work", all_work)

    st.markdown('<div class="section-title" style="margin-top:0.2rem;">Interactive Cohort Filter Panel</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Slice the patient population by demographics, clinical history, or lifestyle factors. Every chart and key takeaway below updates dynamically.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        g1, g2, g3 = st.columns([1.15, 1, 1.3], gap="large")
        with g1:
            st.markdown(f"<div style='font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.4rem;'>Demographics</div>", unsafe_allow_html=True)
            age_range = st.slider("Age Range (Years)", 0, 82, key="eda_age")
            sel_gender = st.multiselect("Gender", ["Female", "Male"], key="eda_gender")
        with g2:
            st.markdown(f"<div style='font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.4rem;'>Clinical History</div>", unsafe_allow_html=True)
            sel_hyp = st.selectbox("Hypertension", ["All", "Yes (1)", "No (0)"], key="eda_hyp")
            sel_heart = st.selectbox("Heart Disease", ["All", "Yes (1)", "No (0)"], key="eda_heart")
        with g3:
            st.markdown(f"<div style='font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.4rem;'>Lifestyle &amp; Employment</div>", unsafe_allow_html=True)
            sel_smoke = st.multiselect("Smoking Status", all_smoke, key="eda_smoke")
            sel_work = st.multiselect("Work Type", all_work, key="eda_work")

        act_l, act_r = st.columns([3.5, 1])
        dff = df[
            df["age"].between(age_range[0], age_range[1])
            & df["gender"].isin(sel_gender)
            & df["smoking_status"].isin(sel_smoke)
            & df["work_type"].isin(sel_work)
        ].copy()
        if sel_hyp == "Yes (1)":
            dff = dff[dff["hypertension"] == 1]
        elif sel_hyp == "No (0)":
            dff = dff[dff["hypertension"] == 0]
        if sel_heart == "Yes (1)":
            dff = dff[dff["heart_disease"] == 1]
        elif sel_heart == "No (0)":
            dff = dff[dff["heart_disease"] == 0]

        with act_l:
            if not dff.empty:
                st.caption(
                    f"Active cohort: **{len(dff):,} patients** ({len(dff)/len(df)*100:.1f}% of dataset) | "
                    f"**{int(dff['stroke'].sum()):,} stroke cases** (prevalence: **{dff['stroke'].mean()*100:.2f}%**)."
                )
        with act_r:
            st.button(
                "Reset All Filters",
                type="secondary",
                use_container_width=True,
                on_click=reset_eda_filters,
                args=(all_smoke, all_work),
            )

    if dff.empty:
        st.warning("No patients match the current filter combination. Adjust one or more filters or click Reset All Filters.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # --- ROW 1: Class Imbalance & BMI Imputation Distribution Integrity ---
    st.markdown('<div class="section-title">1. Outcome Balance &amp; Imputation Integrity</div>', unsafe_allow_html=True)
    r1_l, r1_r = st.columns(2, gap="large")

    with r1_l:
        cls_counts = dff["stroke_label"].value_counts().reset_index()
        cls_counts.columns = ["Outcome", "Patients"]
        fig_donut = px.pie(
            cls_counts,
            names="Outcome",
            values="Patients",
            hole=0.60,
            color="Outcome",
            color_discrete_map={"No Stroke": SLATE_LIGHT, "Stroke": PRIMARY_RED},
            title="Stroke vs. Non-Stroke Distribution in Selected Cohort",
        )
        fig_donut.update_traces(
            textinfo="percent+label",
            textfont=dict(size=12, family="Inter, sans-serif"),
            hovertemplate="<b>%{label}</b><br>Patients: %{value:,} (%{percent})<extra></extra>",
        )
        fig_donut.add_annotation(
            text=f"<b>{dff['stroke'].mean()*100:.2f}%</b><br><span style='font-size:11px'>Stroke Rate</span>",
            x=0.5,
            y=0.5,
            font=dict(size=16, color=TEXT_PRIMARY),
            showarrow=False,
        )
        st.plotly_chart(style_plotly(fig_donut, height=360), use_container_width=True)
        render_chart_interpretation(
            what="Compares the share of patients who experienced a stroke against those who did not within the active filter selection.",
            notice=f"Stroke accounts for {dff['stroke'].mean()*100:.2f}% of the selected cohort ({int(dff['stroke'].sum()):,} out of {len(dff):,} patients), illustrating severe class imbalance.",
            why="Because stroke cases are rare, a naive model that predicts 'No Stroke' for everyone can look ~95% accurate while missing every actual stroke patient.",
        )

    with r1_r:
        if "bmi_imputed_flag" in dff.columns and (dff["bmi_imputed_flag"] == 0).sum() > 5 and len(dff) > 5:
            bmi_obs = dff.loc[dff["bmi_imputed_flag"] == 0, "bmi"].dropna()
            bmi_all = dff["bmi"].dropna()
            x_min = max(10.0, float(bmi_all.min()) - 2)
            x_max = min(68.0, float(bmi_all.max()) + 2)
            x_grid = np.linspace(x_min, x_max, 240)
            kde_obs = stats.gaussian_kde(bmi_obs)(x_grid)
            kde_all = stats.gaussian_kde(bmi_all)(x_grid)

            fig_kde = go.Figure()
            fig_kde.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=kde_obs,
                    mode="lines",
                    name=f"Observed BMI Only (n={len(bmi_obs):,})",
                    line=dict(color=SLATE_NEUTRAL, width=2.4),
                )
            )
            fig_kde.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=kde_all,
                    mode="lines",
                    name=f"After KNN Imputation (n={len(bmi_all):,})",
                    line=dict(color=PRIMARY_RED, width=2.5, dash="dash"),
                )
            )
            fig_kde.update_layout(
                title="BMI Density Before vs. After KNN Imputation",
                xaxis_title="BMI (kg/m^2)",
                yaxis_title="Probability Density",
            )
            st.plotly_chart(style_plotly(fig_kde, height=360), use_container_width=True)
            render_chart_interpretation(
                what="Overlays the smooth BMI distribution of originally observed records against the full cohort after KNN imputation.",
                notice="Both curves align almost identically across the entire BMI range, confirming that imputation did not distort the clinical shape of the data.",
                why="Preserving the natural BMI distribution prevents artificial spikes (common with median imputation) from biasing downstream models.",
            )
        else:
            st.info("Not enough observed BMI samples under the current filter to compute a smooth density curve.")

    # --- ROW 2: Age Distribution & Stroke Rate Across Age Groups ---
    st.markdown('<div class="section-title">2. Age Patterns &amp; Stroke Prevalence</div>', unsafe_allow_html=True)
    r2_l, r2_r = st.columns([1.15, 1], gap="large")

    with r2_l:
        fig_age = px.histogram(
            dff,
            x="age",
            color="stroke_label",
            barmode="overlay",
            histnorm="probability density",
            nbins=32,
            color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
            opacity=0.68,
            title="Age Density Distribution: Stroke vs. Non-Stroke",
            labels={"age": "Age (Years)", "stroke_label": "Outcome"},
        )
        fig_age.update_yaxes(title_text="Probability Density")
        st.plotly_chart(style_plotly(fig_age, height=360), use_container_width=True)

    with r2_r:
        bins = [0, 30, 45, 60, 75, 120]
        labels = ["< 30", "30 - 44", "45 - 59", "60 - 74", "75+"]
        age_grp = pd.cut(dff["age"], bins=bins, labels=labels, right=False)
        age_rate = (
            dff.assign(age_group=age_grp)
            .groupby("age_group", observed=False)["stroke"]
            .agg(["mean", "count"])
            .reset_index()
        )
        age_rate["rate_pct"] = age_rate["mean"].fillna(0) * 100.0
        fig_ag = px.bar(
            age_rate,
            x="age_group",
            y="rate_pct",
            text=age_rate.apply(lambda r: f"{r['rate_pct']:.1f}%<br>(n={int(r['count'])})", axis=1),
            title="Observed Stroke Rate by Age Group",
            labels={"age_group": "Age Group (Years)", "rate_pct": "Stroke Rate (%)"},
        )
        fig_ag.update_traces(marker_color=PRIMARY_RED, textposition="outside")
        fig_ag.update_yaxes(range=[0, max(float(age_rate["rate_pct"].max()) * 1.32, 5.0)])
        st.plotly_chart(style_plotly(fig_ag, height=360, show_legend=False), use_container_width=True)

    med_age_1 = dff.loc[dff["stroke"] == 1, "age"].median() if (dff["stroke"] == 1).any() else np.nan
    med_age_0 = dff.loc[dff["stroke"] == 0, "age"].median() if (dff["stroke"] == 0).any() else np.nan
    render_chart_interpretation(
        what="Shows how patient age is distributed across both outcomes (left) and how observed stroke frequency rises across life stages (right).",
        notice=(
            f"Stroke cases concentrate heavily in older brackets: the median age is {med_age_1:.1f} years for stroke patients "
            f"compared to {med_age_0:.1f} years for non-stroke patients."
            if pd.notna(med_age_1) and pd.notna(med_age_0)
            else "Only one outcome class is present under the current filter."
        ),
        why="Age is the strongest observable discriminator in the dataset, meaning any clinical screening model must anchor closely on age alongside modifiable health factors.",
    )

    # --- ROW 3: Metabolic Indicators (Average Glucose Level & BMI) ---
    st.markdown('<div class="section-title">3. Metabolic Indicators: Blood Glucose &amp; BMI</div>', unsafe_allow_html=True)
    met_choice = st.radio(
        "Select metabolic indicator to inspect:",
        ["Average Glucose Level (mg/dL)", "Body Mass Index — BMI (kg/m^2)"],
        horizontal=True,
        key="eda_metabolic_radio",
    )
    met_col = "avg_glucose_level" if "Glucose" in met_choice else "bmi"

    r3_l, r3_r = st.columns([1.25, 1], gap="large")
    with r3_l:
        fig_mh = px.histogram(
            dff,
            x=met_col,
            color="stroke_label",
            barmode="overlay",
            histnorm="probability density",
            nbins=34,
            color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
            opacity=0.66,
            title=f"{met_choice} Distribution by Outcome",
            labels={met_col: met_choice, "stroke_label": "Outcome"},
        )
        st.plotly_chart(style_plotly(fig_mh, height=350), use_container_width=True)
    with r3_r:
        fig_mb = px.box(
            dff,
            x="stroke_label",
            y=met_col,
            color="stroke_label",
            color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
            title=f"{met_choice} Spread & Outliers",
            labels={"stroke_label": "", met_col: met_choice},
        )
        st.plotly_chart(style_plotly(fig_mb, height=350, show_legend=False), use_container_width=True)

    m1 = dff.loc[dff["stroke"] == 1, met_col].median() if (dff["stroke"] == 1).any() else np.nan
    m0 = dff.loc[dff["stroke"] == 0, met_col].median() if (dff["stroke"] == 0).any() else np.nan
    render_chart_interpretation(
        what=f"Compares the density shape and quartile spread of {met_choice} between stroke and non-stroke records.",
        notice=(
            f"Stroke patients exhibit a higher median ({m1:.2f} vs. {m0:.2f}), with a pronounced right-skewed tail in elevated values."
            if pd.notna(m1) and pd.notna(m0)
            else "Adjust filters to compare both outcome groups."
        ),
        why="Elevated blood glucose shows a secondary peak around diabetic ranges (>180 mg/dL) where stroke frequency clusters; BMI differences are subtler and overlap heavily across both groups.",
    )

    # --- ROW 4: Clinical Comorbidities & Lifestyle / Demographic Factors ---
    st.markdown('<div class="section-title">4. Clinical Comorbidities &amp; Lifestyle Associations</div>', unsafe_allow_html=True)
    r4_l, r4_r = st.columns(2, gap="large")

    with r4_l:
        comorb = np.select(
            [
                (dff["hypertension"] == 1) & (dff["heart_disease"] == 1),
                (dff["hypertension"] == 1) & (dff["heart_disease"] == 0),
                (dff["hypertension"] == 0) & (dff["heart_disease"] == 1),
            ],
            ["Both Conditions", "Hypertension Only", "Heart Disease Only"],
            default="Neither Condition",
        )
        comorb_df = (
            dff.assign(profile=comorb)
            .groupby("profile")["stroke"]
            .agg(["mean", "count"])
            .reset_index()
        )
        comorb_df["rate_pct"] = comorb_df["mean"] * 100.0
        comorb_df = comorb_df.sort_values("rate_pct", ascending=True)
        fig_comorb = px.bar(
            comorb_df,
            x="rate_pct",
            y="profile",
            orientation="h",
            text=comorb_df.apply(lambda r: f"{r['rate_pct']:.1f}% (n={int(r['count'])})", axis=1),
            title="Observed Stroke Rate by Cardiovascular History",
            labels={"rate_pct": "Stroke Rate (%)", "profile": ""},
        )
        fig_comorb.update_traces(marker_color=PRIMARY_RED, textposition="outside")
        fig_comorb.update_xaxes(range=[0, max(float(comorb_df["rate_pct"].max()) * 1.35, 8.0)])
        st.plotly_chart(style_plotly(fig_comorb, height=370, show_legend=False), use_container_width=True)
        render_chart_interpretation(
            what="Breaks down observed stroke prevalence across four cardiovascular history combinations: neither condition, hypertension alone, heart disease alone, or both.",
            notice="Patients with hypertension or heart disease show substantially higher observed stroke rates than those with neither condition.",
            why="Cardiovascular comorbidities compound vascular vulnerability, though small subgroup counts (especially when both coexist) should be read carefully alongside age.",
        )

    with r4_r:
        cat_label_map = {
            "Smoking Status": "smoking_status",
            "Work Type": "work_type",
            "Marital History (Ever Married)": "ever_married",
            "Residence Type": "residence_type",
            "Gender": "gender",
        }
        chosen_cat_name = st.selectbox("Compare stroke rate across subgroup:", list(cat_label_map.keys()), key="eda_cat_select")
        cat_col = cat_label_map[chosen_cat_name]
        cat_df = dff.groupby(cat_col)["stroke"].agg(["mean", "count"]).reset_index()
        cat_df["rate_pct"] = cat_df["mean"] * 100.0
        cat_df[cat_col] = cat_df[cat_col].astype(str)
        cat_df = cat_df.sort_values("rate_pct", ascending=True)

        fig_cat = px.bar(
            cat_df,
            x="rate_pct",
            y=cat_col,
            orientation="h",
            text=cat_df.apply(lambda r: f"{r['rate_pct']:.2f}% (n={int(r['count'])})", axis=1),
            title=f"Observed Stroke Rate by {chosen_cat_name}",
            labels={"rate_pct": "Stroke Rate (%)", cat_col: ""},
        )
        fig_cat.update_traces(marker_color=TEXT_ACCENT, textposition="outside")
        fig_cat.update_xaxes(range=[0, max(float(cat_df["rate_pct"].max()) * 1.35, 5.0)])
        st.plotly_chart(style_plotly(fig_cat, height=318, show_legend=False), use_container_width=True)
        render_chart_interpretation(
            what=f"Displays the percentage of recorded strokes within each category of {chosen_cat_name}, alongside group sample sizes.",
            notice="Categories such as 'Self-employed', 'formerly smoked', and 'ever married' appear higher in raw rates, while Gender and Residence Type show minimal separation.",
            why="Raw subgroup differences reflect observational association, not direct causation—for example, 'ever married' and 'Self-employed' populations skew significantly older.",
        )

    # --- ROW 5: Spearman Rank Correlation Matrix ---
    st.markdown('<div class="section-title">5. Monotonic Associations Among Clinical Features</div>', unsafe_allow_html=True)
    corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
    corr_labels = ["Age", "Avg Glucose", "BMI", "Hypertension", "Heart Disease", "Stroke"]
    corr_mat = dff[corr_cols].corr(method="spearman").round(2)
    corr_mat.index = corr_labels
    corr_mat.columns = corr_labels

    fig_corr = px.imshow(
        corr_mat,
        text_auto=True,
        color_continuous_scale=["#3B82F6", "#FFFFFF", PRIMARY_RED],
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Spearman Rank Correlation Matrix (Selected Cohort)",
    )
    fig_corr.update_coloraxes(colorbar_title="Spearman rho")
    st.plotly_chart(style_plotly(fig_corr, height=400, show_legend=False), use_container_width=True)
    render_chart_interpretation(
        what="Summarizes pairwise monotonic (Spearman) relationships among numerical and binary clinical indicators.",
        notice="Age correlates positively with BMI, hypertension, heart disease, and stroke, while direct linear correlation with binary stroke appears modest due to extreme class imbalance.",
        why="Because clinical risk factors co-occur with age (collinearity), multivariate modeling and explainable AI are essential to isolate each variable's contribution.",
    )

    # --- D. Dynamic Key Takeaways ---
    st.markdown('<div class="section-title">Key Takeaways</div>', unsafe_allow_html=True)
    rate_all = dff["stroke"].mean() * 100.0
    hyp_rate = dff.loc[dff["hypertension"] == 1, "stroke"].mean() * 100.0 if (dff["hypertension"] == 1).any() else np.nan
    no_hyp_rate = dff.loc[dff["hypertension"] == 0, "stroke"].mean() * 100.0 if (dff["hypertension"] == 0).any() else np.nan
    hd_rate = dff.loc[dff["heart_disease"] == 1, "stroke"].mean() * 100.0 if (dff["heart_disease"] == 1).any() else np.nan
    gluc_1 = dff.loc[dff["stroke"] == 1, "avg_glucose_level"].median() if (dff["stroke"] == 1).any() else np.nan
    gluc_0 = dff.loc[dff["stroke"] == 0, "avg_glucose_level"].median() if (dff["stroke"] == 0).any() else np.nan

    tk_lines = [
        f"<b>Imbalanced Population:</b> Within the filtered cohort of <b>{len(dff):,} patients</b>, stroke occurs in <b>{rate_all:.2f}%</b> ({int(dff['stroke'].sum()):,} cases), making Recall/Sensitivity and PR-AUC far more informative than plain accuracy.",
    ]
    if pd.notna(med_age_1) and pd.notna(med_age_0):
        tk_lines.append(
            f"<b>Dominant Age Signal:</b> Patients with stroke have a median age of <b>{med_age_1:.1f} years</b> versus <b>{med_age_0:.1f} years</b> in non-stroke patients (a {med_age_1 - med_age_0:+.1f}-year gap)."
        )
    if pd.notna(hyp_rate) and pd.notna(no_hyp_rate):
        tk_lines.append(
            f"<b>Elevated Cardiovascular Comorbidity Rates:</b> Observed stroke prevalence reaches <b>{hyp_rate:.1f}%</b> among patients with hypertension (vs. {no_hyp_rate:.1f}% without)"
            + (f" and <b>{hd_rate:.1f}%</b> among patients with heart disease." if pd.notna(hd_rate) else ".")
        )
    if pd.notna(gluc_1) and pd.notna(gluc_0):
        tk_lines.append(
            f"<b>Metabolic Separation:</b> Median blood glucose is notably higher in stroke cases (<b>{gluc_1:.1f} mg/dL</b> vs. <b>{gluc_0:.1f} mg/dL</b>), whereas Gender and Residence Type show minimal observed disparity."
        )

    bullets_html = "".join(f"<li style='margin-bottom:0.45rem;'>{line}</li>" for line in tk_lines)
    st.markdown(
        f"""
        <div class="med-card" style="border-left:5px solid {PRIMARY_RED};">
            <ul style="margin:0; padding-left:1.25rem; line-height:1.65; font-size:0.92rem;">
                {bullets_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 8. PAGE 3: BEHIND THE PREDICTION (MODEL INSIGHTS & EXPLAINABLE AI)
# ==============================================================================
def render_page_model_insights(
    df_clean: Optional[pd.DataFrame],
    artifacts: Dict[str, Any],
    pipe: Optional[Any],
    pipe_err: Optional[str],
) -> None:
    st.markdown('<div class="page-fade">', unsafe_allow_html=True)

    metadata = artifacts.get("metadata")
    cv_df = artifacts.get("cv_results")
    filter_df = artifacts.get("filter_selection")
    oof_df = artifacts.get("oof_predictions")
    test_df = artifacts.get("test_predictions")
    thr_all_df = artifacts.get("thr_all_models")

    if artifacts.get("missing"):
        missing_list = ", ".join(f"`artifacts/{m}`" for m in artifacts["missing"])
        st.warning(
            f"Some modeling artifacts are currently missing ({missing_list}). "
            "Sections that depend on missing files are disabled safely while available sections remain active."
        )

    # --------------------------------------------------------------------------
    # A. Model Selection Journey (Visible Connected Workflow + Stage Progress)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-title" style="margin-top:0.2rem;">A. Model Selection &amp; Validation Journey</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Click any stage below to inspect how the leakage-free pipeline prepares clinical data, handles class imbalance, selects a cutoff, and explains decisions.</div>',
        unsafe_allow_html=True,
    )

    journey_stages = [
        (
            "1. Data Preparation",
            "Stratified 80:20 train-test split performed first. RobustScaler, KNN Imputer (k=10), and One-Hot Encoding are fit strictly inside training folds.",
            "Every preprocessing transformation learns only from training folds inside an imblearn Pipeline—never touching the 20% holdout test set—so evaluation metrics remain unbiased.",
        ),
        (
            "2. Imbalance Handling",
            "Compares Baseline (no adjustment), Cost-Sensitive Class Weighting, and SMOTENC inside each CV fold.",
            "Because stroke represents ~4.87% of observations, training without imbalance handling yields 0% Recall at default 0.50 cutoff. Resampling and weighting are benchmarked inside CV folds only.",
        ),
        (
            "3. Model Comparison",
            "Benchmarks Logistic Regression, Random Forest, and XGBoost across 3 imbalance scenarios via Stratified 10-Fold CV.",
            "Models are ranked primarily by Precision-Recall AUC (PR-AUC)—the most informative metric under severe class imbalance—with ROC-AUC as secondary tie-breaker.",
        ),
        (
            "4. Threshold Selection",
            "Optimizes probability cutoffs using Out-of-Fold training predictions (F2-Score and Youden's J) before touching test data.",
            "Moving the classification cutoff away from 0.50 lets clinicians balance catching true stroke cases (Sensitivity) against limiting false alarms (Specificity).",
        ),
        (
            "5. Final Model & SHAP",
            "Refits the winning pipeline once on 80% training data, evaluates once on the unseen 20% test set, and extracts SHAP explanations.",
            "Keeping the test set untouched until final evaluation gives an honest performance estimate, while SHAP quantifies how each clinical factor drives predictions.",
        ),
    ]

    st.session_state.setdefault("journey_stage_idx", 2)
    btn_cols = st.columns(5, gap="small")
    for idx, (stage_name, _, _) in enumerate(journey_stages):
        is_active = st.session_state["journey_stage_idx"] == idx
        if btn_cols[idx].button(
            stage_name,
            type="primary" if is_active else "secondary",
            use_container_width=True,
            key=f"journey_btn_{idx}",
        ):
            st.session_state["journey_stage_idx"] = idx
            st.rerun()

    active_idx = st.session_state["journey_stage_idx"]
    st.progress((active_idx + 1) / len(journey_stages))

    step_cols = st.columns(5, gap="small")
    for idx, (stage_name, short_desc, _) in enumerate(journey_stages):
        is_active = idx == active_idx
        card_cls = "step-card step-card-active" if is_active else "step-card"
        num_cls = "step-num" if is_active else "step-num step-num-muted"
        step_cols[idx].markdown(
            f"""
            <div class="{card_cls}">
                <div class="{num_cls}">0{idx + 1}</div>
                <div class="step-title">{stage_name.split('. ', 1)[1]}</div>
                <p class="step-desc">{short_desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="insight-callout">
            <b>Stage Focus &mdash; {journey_stages[active_idx][0]}:</b> {journey_stages[active_idx][2]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # B. Model Comparison & Feature Screening (Cross-Validation Split)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-title">B. Feature Screening &amp; Cross-Validation Model Comparison</div>', unsafe_allow_html=True)
    st.markdown('<span class="split-badge split-cv">Data Split: Training Set &mdash; Stratified 10-Fold Cross-Validation</span>', unsafe_allow_html=True)

    if filter_df is not None:
        with st.expander("Feature Screening Evidence (Statistical Filter & Mutual Information on Training Data)", expanded=False):
            var_col = find_column(filter_df, ["variabel", "variable", "feature", "fitur"])
            padj_col = find_column(filter_df, ["p_adj_bh", "p_adj", "p_value"])
            mi_col = find_column(filter_df, ["mutual_info", "mi"])
            if var_col and padj_col and mi_col:
                fp_df = filter_df.copy()
                fp_df["neg_log_p"] = -np.log10(pd.to_numeric(fp_df[padj_col], errors="coerce").clip(lower=1e-300))
                fp_df["sig_label"] = np.where(pd.to_numeric(fp_df[padj_col], errors="coerce") < 0.05, "Significant (p-adj < 0.05)", "Not Significant")
                fc1, fc2 = st.columns(2, gap="large")
                with fc1:
                    s_df = fp_df.sort_values("neg_log_p", ascending=True)
                    fig_f1 = px.bar(
                        s_df,
                        x="neg_log_p",
                        y=var_col,
                        orientation="h",
                        color="sig_label",
                        color_discrete_map={"Significant (p-adj < 0.05)": PRIMARY_RED, "Not Significant": SLATE_LIGHT},
                        title="Univariate Significance (-log10 BH-Adjusted p-value)",
                        labels={"neg_log_p": "-log10(p-adj BH)", var_col: "", "sig_label": ""},
                    )
                    fig_f1.add_vline(x=-np.log10(0.05), line_dash="dash", line_color=TEXT_PRIMARY)
                    st.plotly_chart(style_plotly(fig_f1, height=340), use_container_width=True)
                with fc2:
                    m_df = fp_df.sort_values(mi_col, ascending=True)
                    fig_f2 = px.bar(
                        m_df,
                        x=mi_col,
                        y=var_col,
                        orientation="h",
                        title="Mutual Information with Stroke (Training Set)",
                        labels={mi_col: "Mutual Information", var_col: ""},
                    )
                    fig_f2.update_traces(marker_color=TEXT_ACCENT)
                    st.plotly_chart(style_plotly(fig_f2, height=340, show_legend=False), use_container_width=True)
            st.dataframe(filter_df, use_container_width=True, hide_index=True)
    else:
        st.info("`artifacts/filter_selection.csv` not found. Feature screening details are currently hidden.")

    if cv_df is not None:
        model_col = find_column(cv_df, ["model", "algorithm"])
        scen_col = find_column(cv_df, ["skenario", "scenario", "imbalance"])
        pr_col = find_column(cv_df, ["pr_auc", "average_precision"])
        roc_col = find_column(cv_df, ["roc_auc", "auc"])

        best_m_name = metadata.get("best_model") if metadata else None
        best_s_name = metadata.get("best_scenario") if metadata else None
        feat_mode = metadata.get("feature_mode", "all") if metadata else "all"

        if best_m_name and best_s_name:
            best_row = cv_df[(cv_df[model_col] == best_m_name) & (cv_df[scen_col] == best_s_name)] if (model_col and scen_col) else pd.DataFrame()
            pr_txt = f"{float(best_row[pr_col].iloc[0]):.3f}" if (not best_row.empty and pr_col) else "N/A"
            roc_txt = f"{float(best_row[roc_col].iloc[0]):.3f}" if (not best_row.empty and roc_col) else "N/A"
            st.markdown(
                f"""
                <div class="insight-callout">
                    <b>Selected Final Model:</b> <b>{best_m_name}</b> with <b>{best_s_name}</b> imbalance handling
                    (Feature set: <code>{feat_mode}</code>) &mdash; 10-Fold CV <b>PR-AUC = {pr_txt}</b>, <b>ROC-AUC = {roc_txt}</b>.<br>
                    Notice that unadjusted <i>baseline</i> models show ~95% accuracy at the default 0.50 cutoff while recording
                    <b>0.0% Sensitivity</b> (missing every stroke case), proving why imbalance-aware modeling and threshold selection are essential.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if model_col and scen_col and pr_col and roc_col:
            c_hm1, c_hm2 = st.columns(2, gap="large")
            for col_slot, m_col, ttl in [
                (c_hm1, pr_col, "Mean PR-AUC Across 10 CV Folds (Primary Selection Metric)"),
                (c_hm2, roc_col, "Mean ROC-AUC Across 10 CV Folds"),
            ]:
                piv = cv_df.pivot(index=model_col, columns=scen_col, values=m_col)
                fig_hm = px.imshow(
                    piv,
                    text_auto=".3f",
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    aspect="auto",
                    title=ttl,
                    labels=dict(x="Imbalance Strategy", y="Algorithm", color=m_col.upper()),
                )
                col_slot.plotly_chart(style_plotly(fig_hm, height=320, show_legend=False), use_container_width=True)

            # Grouped comparison bar chart across available metrics
            avail_metrics = [c for c in ["pr_auc", "roc_auc", "sensitivity", "specificity", "precision", "f1", "accuracy"] if c in cv_df.columns]
            if avail_metrics:
                chosen_metric = st.selectbox(
                    "Compare all 9 model-scenario combinations by CV metric:",
                    avail_metrics,
                    index=0,
                    format_func=lambda m: m.upper().replace("_", "-"),
                    key="cv_metric_pick",
                )
                plot_cv = cv_df.copy()
                plot_cv["Combination"] = plot_cv[model_col].astype(str) + " | " + plot_cv[scen_col].astype(str)
                plot_cv = plot_cv.sort_values(chosen_metric, ascending=True)
                highlight_key = f"{best_m_name} | {best_s_name}" if (best_m_name and best_s_name) else ""
                bar_cols = [PRIMARY_RED if lbl == highlight_key else "#DDA5A5" for lbl in plot_cv["Combination"]]
                fig_cvbar = go.Figure(
                    go.Bar(
                        x=plot_cv[chosen_metric],
                        y=plot_cv["Combination"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=[f"{v:.3f}" for v in plot_cv[chosen_metric]],
                        textposition="outside",
                    )
                )
                fig_cvbar.update_layout(
                    title=f"Stratified 10-Fold CV Comparison: {chosen_metric.upper().replace('_', '-')} (Final Model Highlighted)",
                    xaxis_title=chosen_metric.upper().replace("_", "-"),
                    yaxis_title="",
                    xaxis_range=[0, min(1.15, max(float(plot_cv[chosen_metric].max()) * 1.18, 0.25))],
                )
                st.plotly_chart(style_plotly(fig_cvbar, height=360, show_legend=False), use_container_width=True)

        st.dataframe(cv_df.round(4), use_container_width=True, hide_index=True)

        with st.expander("Plain-English Guide to Classification Metrics", expanded=False):
            st.markdown(
                """
                - **Recall (Sensitivity):** Out of all patients who actually had a stroke, what percentage did the model successfully flag? Higher Recall means fewer missed stroke cases (*False Negatives*).
                - **Specificity:** Out of all patients who did not have a stroke, what percentage were correctly cleared? Higher Specificity means fewer unnecessary false alarms.
                - **Precision:** Among patients flagged as high risk, what percentage actually experienced a stroke? Under ~5% prevalence, Precision naturally remains low for screening models.
                - **F1-Score & F2-Score:** Harmonic balances of Precision and Recall. **F2-Score** places 4x greater emphasis on Recall, reflecting the clinical priority of not missing true stroke cases.
                - **ROC-AUC:** Measures overall ranking separation between stroke and non-stroke cases across all thresholds (0.50 = random, 1.00 = perfect).
                - **PR-AUC (Average Precision):** Measures precision-recall trade-off across all thresholds. Unlike ROC-AUC, PR-AUC is highly sensitive to rare positive classes (random baseline equals stroke prevalence, ~0.049).
                """
            )
    else:
        st.warning("`artifacts/cv_results.csv` is missing. Cross-validation model comparisons are currently unavailable.")

    # --------------------------------------------------------------------------
    # C. Threshold Selection (thr_all_models.csv & oof_predictions.csv)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-title">C. Classification Threshold Selection</div>', unsafe_allow_html=True)
    st.markdown('<span class="split-badge split-oof">Data Split: Training Out-of-Fold (OOF) Predictions</span>', unsafe_allow_html=True)

    thr_active, thr_f2, thr_youden, thr_crit = get_threshold_values(metadata)
    st.markdown(
        """
        <div class="med-card">
            <h4 style="margin-top:0; color:#722410;">Probability Scores vs. Binary Classification Decisions</h4>
            <p style="font-size:0.9rem; line-height:1.6; margin-bottom:0;">
                The machine learning model outputs a continuous <b>estimated probability</b> between 0% and 100%.
                Turning that probability into a binary screening flag (<i>Flagged for Follow-Up</i> vs. <i>Below Threshold</i>)
                requires choosing a <b>decision threshold</b>. Lowering the threshold catches more true stroke cases
                (higher Sensitivity) at the cost of more false alarms (lower Specificity).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if thr_active is not None:
        tc1, tc2, tc3 = st.columns(3, gap="medium")
        render_metric_card(tc1, "Active Selected Threshold", f"{thr_active:.2f}", f"Criterion: {thr_crit or 'Selected'}")
        render_metric_card(tc2, "Optimal F2 Threshold", f"{thr_f2:.2f}" if thr_f2 is not None else "N/A", "Prioritizes Recall (minimizes missed cases)", HIGH_RISK)
        render_metric_card(tc3, "Youden's J Threshold", f"{thr_youden:.2f}" if thr_youden is not None else "N/A", "Maximizes Sensitivity + Specificity - 1", TEXT_ACCENT)
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Compare threshold selection across all evaluated models from thr_all_models.csv
    if thr_all_df is not None:
        st.markdown("#### Threshold Comparison Across All Evaluated Models")
        tm_col = find_column(thr_all_df, ["model", "algorithm"])
        ts_col = find_column(thr_all_df, ["skenario", "scenario", "imbalance"])
        s50_col = find_column(thr_all_df, ["sens@0.50", "sensitivity@0.50", "recall@0.50"])
        sopt_col = find_column(thr_all_df, ["sens@opt", "sensitivity@opt", "recall@opt"])
        f2opt_col = find_column(thr_all_df, ["f2@opt", "f2_opt"])
        thropt_col = find_column(thr_all_df, ["thr_f2_opt", "thr_opt", "optimal_threshold", "threshold"])

        if tm_col and ts_col and s50_col and sopt_col:
            tplot = thr_all_df.copy()
            tplot["ModelScenario"] = tplot[tm_col].astype(str) + " | " + tplot[ts_col].astype(str)
            fig_tcmp = go.Figure()
            fig_tcmp.add_trace(
                go.Bar(
                    name="Sensitivity at Default 0.50",
                    x=tplot["ModelScenario"],
                    y=tplot[s50_col],
                    marker_color=SLATE_LIGHT,
                    text=[f"{v:.2f}" for v in tplot[s50_col]],
                    textposition="outside",
                )
            )
            fig_tcmp.add_trace(
                go.Bar(
                    name="Sensitivity at Optimal F2 Threshold",
                    x=tplot["ModelScenario"],
                    y=tplot[sopt_col],
                    marker_color=PRIMARY_RED,
                    text=[
                        f"{v:.2f}" + (f" (t={t:.2f})" if thropt_col else "")
                        for v, t in zip(tplot[sopt_col], tplot[thropt_col] if thropt_col else [0] * len(tplot))
                    ],
                    textposition="outside",
                )
            )
            fig_tcmp.update_layout(
                barmode="group",
                title="Impact of Out-of-Fold Threshold Optimization Across All Models",
                xaxis_title="",
                yaxis_title="Sensitivity (Recall)",
                yaxis_range=[0, 1.12],
            )
            fig_tcmp.update_xaxes(tickangle=-25)
            st.plotly_chart(style_plotly(fig_tcmp, height=380), use_container_width=True)
        elif tm_col and ts_col and f2opt_col:
            st.caption("Showing threshold optimization summary from `artifacts/thr_all_models.csv`.")

        st.dataframe(thr_all_df.round(3), use_container_width=True, hide_index=True)
    else:
        st.info("`artifacts/thr_all_models.csv` not found. Cross-model threshold comparison is disabled.")

    # Interactive OOF threshold simulation
    if oof_df is not None:
        y_oof_col, p_oof_col, _ = inspect_prediction_df(oof_df)
        if y_oof_col and p_oof_col:
            st.markdown("#### Interactive Out-of-Fold Threshold Simulator")
            default_slider = thr_active if (thr_active is not None and 0.05 <= thr_active <= 0.90) else 0.50
            sim_thr = st.slider(
                "Explore OOF Decision Threshold (Training Out-of-Fold predictions only; test set remains independent):",
                min_value=0.05,
                max_value=0.90,
                value=float(round(default_slider, 2)),
                step=0.01,
                key="oof_thr_slider",
            )
            om = compute_binary_metrics(oof_df[y_oof_col].values, oof_df[p_oof_col].values, sim_thr)

            m1, m2, m3, m4, m5 = st.columns(5, gap="small")
            render_metric_card(m1, "OOF Sensitivity", f"{om['sensitivity']*100:.1f}%", f"TP={om['tp']} | FN={om['fn']}", PRIMARY_RED)
            render_metric_card(m2, "OOF Specificity", f"{om['specificity']*100:.1f}%", f"TN={om['tn']} | FP={om['fp']}", LOW_RISK)
            render_metric_card(m3, "OOF F2-Score", f"{om['f2']:.3f}", f"Youden J = {om['youden_j']:.3f}", TEXT_ACCENT)
            render_metric_card(m4, "OOF Precision", f"{om['precision']*100:.1f}%", f"F1 = {om['f1']:.3f}", MOD_RISK)
            render_metric_card(m5, "OOF Accuracy", f"{om['accuracy']*100:.1f}%", f"Cutoff = {sim_thr:.2f}", SLATE_NEUTRAL)

            # Threshold trade-off curve on OOF
            grid_t = np.round(np.arange(0.05, 0.91, 0.02), 2)
            sweep_rows = [{"thr": t, **compute_binary_metrics(oof_df[y_oof_col].values, oof_df[p_oof_col].values, t)} for t in grid_t]
            sweep_df = pd.DataFrame(sweep_rows)

            oc1, oc2 = st.columns([1.45, 1], gap="large")
            with oc1:
                fig_sw = go.Figure()
                fig_sw.add_trace(go.Scatter(x=sweep_df["thr"], y=sweep_df["sensitivity"], mode="lines", name="Sensitivity (Recall)", line=dict(color=PRIMARY_RED, width=2.5)))
                fig_sw.add_trace(go.Scatter(x=sweep_df["thr"], y=sweep_df["specificity"], mode="lines", name="Specificity", line=dict(color=LOW_RISK, width=2.5)))
                fig_sw.add_trace(go.Scatter(x=sweep_df["thr"], y=sweep_df["f2"], mode="lines", name="F2-Score", line=dict(color=MOD_RISK, width=2.2, dash="dot")))
                fig_sw.add_vline(x=sim_thr, line_dash="dash", line_color=TEXT_PRIMARY, annotation_text=f"Selected: {sim_thr:.2f}")
                fig_sw.update_layout(
                    title="OOF Sensitivity, Specificity & F2 Trade-off Curve",
                    xaxis_title="Decision Threshold",
                    yaxis_title="Metric Value",
                    yaxis_range=[0, 1.05],
                )
                st.plotly_chart(style_plotly(fig_sw, height=340), use_container_width=True)

            with oc2:
                cm_oof = np.array([[om["tn"], om["fp"]], [om["fn"], om["tp"]]])
                fig_cmo = px.imshow(
                    cm_oof,
                    text_auto=True,
                    x=["Predicted: No Stroke", "Predicted: Stroke"],
                    y=["Actual: No Stroke", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=f"OOF Confusion Matrix (Threshold = {sim_thr:.2f})",
                )
                st.plotly_chart(style_plotly(fig_cmo, height=340, show_legend=False), use_container_width=True)
        else:
            st.warning("Could not identify ground-truth and probability columns in `artifacts/oof_predictions.csv`.")
    else:
        st.info("`artifacts/oof_predictions.csv` not found. Interactive OOF threshold simulation is disabled.")

    # --------------------------------------------------------------------------
    # D. Independent Test-Set Evaluation (test_predictions.csv)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-title">D. Independent Holdout Test-Set Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<span class="split-badge split-test">Data Split: Unseen 20% Holdout Test Set</span>', unsafe_allow_html=True)

    if test_df is not None:
        y_te_col, p_te_col, _ = inspect_prediction_df(test_df)
        if y_te_col and p_te_col:
            yt_test = test_df[y_te_col].values
            yp_test = test_df[p_te_col].values
            eval_thr = thr_active if thr_active is not None else 0.50

            tm_def = compute_binary_metrics(yt_test, yp_test, 0.50)
            tm_opt = compute_binary_metrics(yt_test, yp_test, eval_thr)

            tk1, tk2, tk3, tk4, tk5 = st.columns(5, gap="small")
            render_metric_card(tk1, "Test ROC-AUC", f"{tm_opt['roc_auc']:.3f}", f"n = {len(yt_test):,} ({int(yt_test.sum())} strokes)", PRIMARY_RED)
            render_metric_card(tk2, "Test PR-AUC", f"{tm_opt['pr_auc']:.3f}", f"Random baseline: {yt_test.mean():.3f}", TEXT_ACCENT)
            render_metric_card(tk3, f"Test Sensitivity (@{eval_thr:.2f})", f"{tm_opt['sensitivity']*100:.1f}%", f"{tm_opt['tp']} of {tm_opt['tp']+tm_opt['fn']} strokes caught", HIGH_RISK)
            render_metric_card(tk4, f"Test Specificity (@{eval_thr:.2f})", f"{tm_opt['specificity']*100:.1f}%", f"TN={tm_opt['tn']} | FP={tm_opt['fp']}", LOW_RISK)
            render_metric_card(tk5, f"Test Precision (@{eval_thr:.2f})", f"{tm_opt['precision']*100:.1f}%", f"F1={tm_opt['f1']:.3f} | F2={tm_opt['f2']:.3f}", MOD_RISK)

            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

            # Confusion Matrices: Default 0.50 vs Selected Threshold
            cm_c1, cm_c2 = st.columns(2, gap="large")
            for slot, metrics_obj, label_txt in [
                (cm_c1, tm_def, "Holdout Test Confusion Matrix — Default Threshold (0.50)"),
                (cm_c2, tm_opt, f"Holdout Test Confusion Matrix — Selected Threshold ({eval_thr:.2f})"),
            ]:
                cm_arr = np.array([[metrics_obj["tn"], metrics_obj["fp"]], [metrics_obj["fn"], metrics_obj["tp"]]])
                fig_cm = px.imshow(
                    cm_arr,
                    text_auto=True,
                    x=["Predicted: No Stroke", "Predicted: Stroke"],
                    y=["Actual: No Stroke", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=label_txt,
                )
                slot.plotly_chart(style_plotly(fig_cm, height=330, show_legend=False), use_container_width=True)

            # ROC Curve & Precision-Recall Curve on Independent Test Set
            rc_c1, rc_c2 = st.columns(2, gap="large")
            with rc_c1:
                fpr, tpr, _ = roc_curve(yt_test, yp_test)
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"Final Model (ROC-AUC = {tm_opt['roc_auc']:.3f})",
                        line=dict(color=PRIMARY_RED, width=2.8),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[1 - tm_def["specificity"]],
                        y=[tm_def["sensitivity"]],
                        mode="markers",
                        name="Default (0.50)",
                        marker=dict(color=SLATE_NEUTRAL, size=10, line=dict(color="#FFFFFF", width=1.5)),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[1 - tm_opt["specificity"]],
                        y=[tm_opt["sensitivity"]],
                        mode="markers",
                        name=f"Selected ({eval_thr:.2f})",
                        marker=dict(color=TEXT_PRIMARY, size=11, symbol="diamond"),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Classifier", line=dict(color=SLATE_LIGHT, dash="dash"))
                )
                fig_roc.update_layout(
                    title="ROC Curve — Independent Test Set",
                    xaxis_title="False Positive Rate (1 - Specificity)",
                    yaxis_title="True Positive Rate (Sensitivity)",
                )
                st.plotly_chart(style_plotly(fig_roc, height=360), use_container_width=True)

            with rc_c2:
                prec_c, rec_c, _ = precision_recall_curve(yt_test, yp_test)
                fig_pr = go.Figure()
                fig_pr.add_trace(
                    go.Scatter(
                        x=rec_c,
                        y=prec_c,
                        mode="lines",
                        name=f"Final Model (PR-AUC = {tm_opt['pr_auc']:.3f})",
                        line=dict(color=TEXT_ACCENT, width=2.8),
                    )
                )
                fig_pr.add_trace(
                    go.Scatter(
                        x=[tm_def["sensitivity"]],
                        y=[tm_def["precision"]],
                        mode="markers",
                        name="Default (0.50)",
                        marker=dict(color=SLATE_NEUTRAL, size=10, line=dict(color="#FFFFFF", width=1.5)),
                    )
                )
                fig_pr.add_trace(
                    go.Scatter(
                        x=[tm_opt["sensitivity"]],
                        y=[tm_opt["precision"]],
                        mode="markers",
                        name=f"Selected ({eval_thr:.2f})",
                        marker=dict(color=PRIMARY_RED, size=11, symbol="diamond"),
                    )
                )
                fig_pr.add_hline(
                    y=float(yt_test.mean()),
                    line_dash="dash",
                    line_color=SLATE_LIGHT,
                    annotation_text=f"Prevalence baseline ({yt_test.mean():.3f})",
                )
                fig_pr.update_layout(
                    title="Precision-Recall Curve — Independent Test Set",
                    xaxis_title="Recall (Sensitivity)",
                    yaxis_title="Precision",
                )
                st.plotly_chart(style_plotly(fig_pr, height=360), use_container_width=True)

            st.markdown(
                f"""
                <div class="insight-callout">
                    <b>Clinical Screening Interpretation:</b> On the unseen test set (<b>{len(yt_test):,} patients</b>,
                    <b>{int(yt_test.sum())} stroke cases</b>), the model identifies <b>{tm_opt['sensitivity']*100:.1f}%</b>
                    of true stroke events at threshold <b>{eval_thr:.2f}</b> with a Precision of <b>{tm_opt['precision']*100:.1f}%</b>
                    (roughly 1 confirmed stroke case among every {max(1, round(1 / tm_opt['precision'])) if tm_opt['precision'] > 0 else '-'} flagged patients).
                    This profile is appropriate for <b>early risk screening</b> rather than definitive medical diagnosis.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Could not detect ground-truth and predicted probability columns inside `artifacts/test_predictions.csv`.")
    else:
        st.warning("`artifacts/test_predictions.csv` is missing. Independent test-set evaluation charts are currently disabled.")

    # --------------------------------------------------------------------------
    # E. Explainable AI — SHAP (Prominent Dedicated Section)
    # --------------------------------------------------------------------------
    st.markdown('<div class="section-title">E. Explainable AI &mdash; Understanding Predictions with SHAP</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="med-card">
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:1.25rem;">
                <div>
                    <h4 style="margin:0 0 0.35rem 0; color:#AA1313;">What is SHAP?</h4>
                    <p style="font-size:0.88rem; line-height:1.58; color:#6B5A56; margin:0;">
                        <b>SHAP (SHapley Additive exPlanations)</b> borrows a fair-allocation concept from game theory to measure
                        exactly how much each clinical attribute pushes an individual prediction up or down from the population baseline.
                    </p>
                </div>
                <div>
                    <h4 style="margin:0 0 0.35rem 0; color:#AA1313;">Why Explainability Matters</h4>
                    <p style="font-size:0.88rem; line-height:1.58; color:#6B5A56; margin:0;">
                        In healthcare, a probability score alone is rarely actionable. Clinicians and patients need transparency into
                        <i>why</i> a risk score is elevated—and whether drivers are non-modifiable (age) or modifiable (blood glucose, smoking).
                    </p>
                </div>
                <div>
                    <h4 style="margin:0 0 0.35rem 0; color:#AA1313;">How to Read SHAP Values</h4>
                    <p style="font-size:0.88rem; line-height:1.58; color:#6B5A56; margin:0;">
                        <b style="color:#DC2626;">Positive SHAP (&gt; 0)</b> pushes the model's prediction toward higher stroke risk.
                        <b style="color:#108981;">Negative SHAP (&lt; 0)</b> pulls the prediction toward lower stroke risk.
                        Larger magnitudes indicate stronger influence.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pipe is None:
        st.warning(f"Global SHAP calculation requires the saved pipeline. {pipe_err}")
    else:
        bg_df, bg_source = prepare_background_data(artifacts, df_clean, max_rows=300)
        if bg_df is None:
            st.warning("Unable to compute global SHAP values because neither `artifacts/shap_background.csv` nor `data/stroke_clean.xlsx` is available.")
        else:
            explainer_type = str(metadata.get("explainer_type", "auto")) if metadata else "auto"
            feat_names = extract_pipeline_feature_names(pipe, metadata)

            # Evaluate global SHAP on a deterministic representative sample (or clean dataset sample)
            eval_sample = bg_df.copy()
            if df_clean is not None and all(c in df_clean.columns for c in RAW_FEATURES_ORDER):
                ev_src = df_clean.copy()
                if "bmi_imputed_flag" in ev_src.columns:
                    ev_src.loc[ev_src["bmi_imputed_flag"] == 1, "bmi"] = np.nan
                eval_sample = ev_src[RAW_FEATURES_ORDER].sample(n=min(600, len(ev_src)), random_state=42).reset_index(drop=True)

            feat_imp, var_imp, shap_unit, shap_err = compute_global_shap_summary(
                pipe, bg_df, eval_sample, feat_names, explainer_type
            )

            if shap_err or feat_imp is None or var_imp is None:
                st.warning(shap_err or "SHAP global importance could not be computed for the saved model.")
            else:
                sh1, sh2 = st.columns(2, gap="large")
                with sh1:
                    v_plot = var_imp.sort_values("SharePct", ascending=True)
                    fig_v = px.bar(
                        v_plot,
                        x="SharePct",
                        y="Label",
                        orientation="h",
                        text=v_plot["SharePct"].map(lambda x: f"{x:.1f}%"),
                        title="Global Feature Importance by Clinical Variable (Aggregated |SHAP|)",
                        labels={"SharePct": "Share of Total Model Impact (%)", "Label": ""},
                    )
                    fig_v.update_traces(marker_color=PRIMARY_RED, textposition="outside")
                    fig_v.update_xaxes(range=[0, min(100, float(v_plot["SharePct"].max()) * 1.25)])
                    st.plotly_chart(style_plotly(fig_v, height=400, show_legend=False), use_container_width=True)

                with sh2:
                    top_f = feat_imp.head(12).sort_values("MeanAbsSHAP", ascending=True)
                    fig_f = px.bar(
                        top_f,
                        x="MeanAbsSHAP",
                        y="Label",
                        orientation="h",
                        text=top_f["MeanAbsSHAP"].map(lambda x: f"{x:.3f}"),
                        title=f"Top 12 Encoded Features by Mean |SHAP| ({shap_unit})",
                        labels={"MeanAbsSHAP": f"Mean |SHAP value| ({shap_unit})", "Label": ""},
                    )
                    fig_f.update_traces(marker_color=TEXT_ACCENT, textposition="outside")
                    fig_f.update_xaxes(range=[0, float(top_f["MeanAbsSHAP"].max()) * 1.25])
                    st.plotly_chart(style_plotly(fig_f, height=400, show_legend=False), use_container_width=True)

                top_vars = var_imp.head(4)["Label"].tolist()
                st.caption(
                    f"Computed directly from `best_model_pipeline.joblib` (explainer: `{explainer_type}`, units: `{shap_unit}`, "
                    f"background reference: {bg_source})."
                )
                st.markdown(
                    f"""
                    <div class="insight-callout">
                        <b>Key SHAP Insight:</b> Across the evaluated patient profiles, the top drivers of model predictions are
                        <b>{', '.join(top_vars)}</b>. Important caveat: SHAP explains how the <i>trained model</i> combines correlated
                        variables, not medical causation—categorical attributes like Work Type or Smoking Status partly mirror underlying age differences.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 9. PAGE 4: CHECK YOUR RISK (CLINICAL RISK ASSESSMENT)
# ==============================================================================
def apply_patient_preset(preset_name: str) -> None:
    preset = PATIENT_PRESETS[preset_name]
    st.session_state["risk_age"] = float(preset["age"])
    st.session_state["risk_glucose"] = float(preset["avg_glucose_level"])
    st.session_state["risk_bmi"] = float(preset["bmi"])
    st.session_state["risk_bmi_unknown"] = bool(preset["bmi_unknown"])
    st.session_state["risk_gender"] = preset["gender"]
    st.session_state["risk_hyp"] = int(preset["hypertension"])
    st.session_state["risk_heart"] = int(preset["heart_disease"])
    st.session_state["risk_married"] = preset["ever_married"]
    st.session_state["risk_work"] = preset["work_type"]
    st.session_state["risk_res"] = preset["residence_type"]
    st.session_state["risk_smoke"] = preset["smoking_status"]
    st.session_state["active_preset_label"] = preset_name


def render_page_risk_check(
    df_clean: Optional[pd.DataFrame],
    artifacts: Dict[str, Any],
    pipe: Optional[Any],
    pipe_err: Optional[str],
) -> None:
    st.markdown('<div class="page-fade">', unsafe_allow_html=True)

    metadata = artifacts.get("metadata")
    thr_active, thr_f2, thr_youden, thr_crit = get_threshold_values(metadata)

    # A. Friendly Introduction & Educational Disclaimer
    st.markdown(
        f"""
        <div class="med-card" style="border-left:5px solid {PRIMARY_RED};">
            <h2 style="margin:0 0 0.45rem 0; font-size:1.45rem; color:{TEXT_PRIMARY};">Personal Stroke Risk Check</h2>
            <p style="font-size:0.93rem; line-height:1.62; color:{TEXT_SECONDARY}; margin:0 0 0.7rem 0;">
                Enter basic demographic and clinical health measurements below to generate a model-based stroke risk estimate
                along with a transparent breakdown of which factors influenced your result the most.
            </p>
            <div style="font-size:0.84rem; color:#78350F; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; padding:0.6rem 0.9rem;">
                <b>Educational Tool Notice:</b> This assessment is built for academic demonstration and early risk awareness only.
                It is <b>not a medical diagnosis</b> and cannot replace evaluation by a licensed physician.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pipe is None:
        st.error(
            f"Risk prediction is currently unavailable because the saved model could not be loaded. {pipe_err}"
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if thr_active is None:
        st.warning(
            "`artifacts/model_metadata.json` is missing threshold metadata. "
            "Predictions will display continuous probabilities only, using a reference cutoff of 0.50 until metadata is provided."
        )
        effective_thr = 0.50
        thr_source_note = "Reference cutoff (0.50 — metadata file not found)"
    else:
        effective_thr = thr_active
        thr_source_note = f"Selected model threshold ({thr_crit or 'F2'}: {effective_thr*100:.0f}%)"

    # Initialize form state once with Moderate Risk Profile defaults
    if "risk_age" not in st.session_state:
        apply_patient_preset("Moderate Risk Profile")

    # B. Three Demo Patient Presets
    st.markdown('<div class="section-title">Quick Demonstration Profiles</div>', unsafe_allow_html=True)
    st.caption("Select an example patient profile to populate the form, then click Estimate Stroke Risk to run live inference with the saved model.")

    p1, p2, p3 = st.columns(3, gap="medium")
    p1.button(
        "Low Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("Low Risk Profile",),
    )
    p2.button(
        "Moderate Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("Moderate Risk Profile",),
    )
    p3.button(
        "High Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("High Risk Profile",),
    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # C & D. Clean Two-Column Clinical Input Form with Safe "Not Sure" Handling
    bmi_unknown = st.checkbox(
        "I am not sure about my BMI (let the pipeline's built-in KNN Imputer estimate BMI from age and glucose)",
        key="risk_bmi_unknown",
    )

    with st.form("clinical_risk_form", border=True):
        st.markdown(f"<h4 style='margin:0 0 0.75rem 0; color:{TEXT_ACCENT};'>Clinical &amp; Personal Health Information</h4>", unsafe_allow_html=True)
        col_l, col_r = st.columns(2, gap="large")

        with col_l:
            st.markdown(f"<div style='font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.4rem;'>Demographics &amp; Lifestyle</div>", unsafe_allow_html=True)
            age_val = st.number_input("Age (years)", min_value=1.0, max_value=100.0, step=1.0, key="risk_age")
            gender_val = st.selectbox("Gender", ["Female", "Male"], key="risk_gender")
            married_val = st.selectbox("Ever Married", ["Yes", "No"], key="risk_married")
            work_val = st.selectbox(
                "Work Type",
                WORK_TYPE_OPTIONS,
                format_func=lambda x: WORK_TYPE_LABELS.get(x, x),
                key="risk_work",
            )
            res_val = st.selectbox("Residence Type", ["Urban", "Rural"], key="risk_res")

        with col_r:
            st.markdown(f"<div style='font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.4rem;'>Clinical Measurements &amp; History</div>", unsafe_allow_html=True)
            gluc_val = st.number_input(
                "Average Glucose Level (mg/dL)",
                min_value=50.0,
                max_value=300.0,
                step=1.0,
                key="risk_glucose",
                help="Typical fasting blood glucose is 70-99 mg/dL; elevated average readings exceed 140 mg/dL.",
            )
            bmi_val = st.number_input(
                "Body Mass Index — BMI (kg/m^2)",
                min_value=10.0,
                max_value=70.0,
                step=0.1,
                key="risk_bmi",
                disabled=bmi_unknown,
                help="Check the box above the form if you do not know your BMI.",
            )
            hyp_val = st.selectbox(
                "Hypertension (High Blood Pressure)",
                [0, 1],
                format_func=lambda x: "Yes — Diagnosed with Hypertension" if x == 1 else "No",
                key="risk_hyp",
            )
            heart_val = st.selectbox(
                "Heart Disease History",
                [0, 1],
                format_func=lambda x: "Yes — History of Heart Disease" if x == 1 else "No",
                key="risk_heart",
            )
            smoke_val = st.selectbox(
                "Smoking Status",
                SMOKING_OPTIONS,
                format_func=lambda x: SMOKING_LABELS.get(x, x),
                key="risk_smoke",
                help="Select 'Not Sure / Unknown' if smoking history is unavailable (natively supported by the model).",
            )

        st.caption(
            "Handling uncertain entries: Smoking Status natively supports 'Not Sure / Unknown', and unknown BMI is handled "
            "by the trained pipeline's KNN Imputer (k=10). All other clinical fields require valid entries because the trained "
            "model was fit without an unknown category for those variables."
        )

        submitted = st.form_submit_button("Estimate Stroke Risk", type="primary", use_container_width=True)

    if submitted:
        # Build DataFrame strictly matching the 10 raw features in exact expected order
        user_record = {
            "age": float(age_val),
            "avg_glucose_level": float(gluc_val),
            "bmi": np.nan if bmi_unknown else float(bmi_val),
            "gender": str(gender_val),
            "hypertension": int(hyp_val),
            "heart_disease": int(heart_val),
            "ever_married": str(married_val),
            "work_type": str(work_val),
            "residence_type": str(res_val),
            "smoking_status": str(smoke_val),
        }
        x_input = pd.DataFrame([user_record], columns=RAW_FEATURES_ORDER)

        # H. Lightweight real inference loading indicator (no fake sleep)
        try:
            with st.status("Running trained model inference and SHAP attribution...", expanded=False) as status:
                prob_stroke = float(pipe.predict_proba(x_input)[0, 1])
                pred_binary = int(prob_stroke >= effective_thr)

                bg_df, bg_source = prepare_background_data(artifacts, df_clean, max_rows=250)
                feat_names = extract_pipeline_feature_names(pipe, metadata)
                explainer_type = str(metadata.get("explainer_type", "auto")) if metadata else "auto"

                local_shap_df = None
                shap_base = None
                shap_unit = "log-odds"
                shap_err = None
                if bg_df is not None:
                    sv_arr, shap_base, shap_unit, shap_err = compute_shap_values(
                        pipe, bg_df, x_input, feat_names, explainer_type
                    )
                    if sv_arr is not None:
                        local_shap_df = pd.DataFrame({"Feature": feat_names, "SHAP": sv_arr[0]})
                        local_shap_df["Label"] = local_shap_df["Feature"].map(prettify_feature_name)

                status.update(label="Risk estimate completed.", state="complete")

            st.session_state["last_prediction_result"] = {
                "x_input": x_input,
                "bmi_unknown": bmi_unknown,
                "smoke_unknown": smoke_val == "Unknown",
                "prob": prob_stroke,
                "pred_binary": pred_binary,
                "threshold": effective_thr,
                "thr_note": thr_source_note,
                "local_shap_df": local_shap_df,
                "shap_base": shap_base,
                "shap_unit": shap_unit,
                "shap_err": shap_err,
            }
        except Exception as exc:
            st.error(f"Model inference failed for the submitted input: {exc}")

    # E & F. Display Prediction Result & Local SHAP Explanation
    if "last_prediction_result" in st.session_state:
        res = st.session_state["last_prediction_result"]
        prob = res["prob"]
        thr_used = res["threshold"]
        is_flagged = res["pred_binary"] == 1

        # Strictly distinguish binary classification decision from visual proximity zone
        caution_lower = max(0.0, thr_used - 0.12)
        if is_flagged:
            decision_title = "Binary Screening Decision: Above Screening Threshold (Flagged)"
            semantic_color = HIGH_RISK
            banner_bg = "#FEF2F2"
            zone_note = (
                f"Estimated probability ({prob*100:.1f}%) meets or exceeds the model's screening cutoff ({thr_used*100:.0f}%). "
                "Consider discussing cardiovascular and metabolic risk factors with a healthcare professional."
            )
        elif prob >= caution_lower:
            decision_title = "Binary Screening Decision: Below Screening Threshold (Near Cutoff — Caution)"
            semantic_color = MOD_RISK
            banner_bg = "#FFFBEB"
            zone_note = (
                f"Estimated probability ({prob*100:.1f}%) is below the binary screening cutoff ({thr_used*100:.0f}%), "
                "but sits close to the decision boundary. Regular monitoring of modifiable factors is advisable."
            )
        else:
            decision_title = "Binary Screening Decision: Below Screening Threshold"
            semantic_color = LOW_RISK
            banner_bg = "#ECFDF5"
            zone_note = (
                f"Estimated probability ({prob*100:.1f}%) falls well below the model's binary screening cutoff ({thr_used*100:.0f}%)."
            )

        st.markdown(
            f"""
            <div class="risk-result-banner" style="background:{banner_bg}; border:1px solid {semantic_color}33; border-left:5px solid {semantic_color};">
                <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1.08rem; font-weight:700; color:{semantic_color}; margin-bottom:0.3rem;">
                    {decision_title}
                </div>
                <div style="font-size:0.9rem; color:{TEXT_PRIMARY}; line-height:1.55;">
                    {zone_note}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res["bmi_unknown"] or res["smoke_unknown"]:
            notes = []
            if res["bmi_unknown"]:
                notes.append("BMI was estimated internally using the pipeline's KNN Imputer (k=10)")
            if res["smoke_unknown"]:
                notes.append("Smoking Status was recorded as 'Unknown'")
            st.info(
                "Input certainty note: " + "; ".join(notes) + ". Missing or uncertain inputs can reduce prediction precision."
            )

        res_l, res_r = st.columns([1, 1.3], gap="large")
        with res_l:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100.0,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": semantic_color, "family": "Inter"}},
                    title={
                        "text": f"<b>Model-Estimated Probability</b><br><span style='font-size:12px;color:{TEXT_SECONDARY}'>{res['thr_note']}</span>",
                        "font": {"family": "Plus Jakarta Sans", "size": 15, "color": TEXT_PRIMARY},
                    },
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": semantic_color},
                        "bgcolor": "#FFFFFF",
                        "borderwidth": 1,
                        "bordercolor": BORDER_SOFT,
                        "steps": [
                            {"range": [0, caution_lower * 100], "color": "#ECFDF5"},
                            {"range": [caution_lower * 100, thr_used * 100], "color": "#FFFBEB"},
                            {"range": [thr_used * 100, 100], "color": "#FEF2F2"},
                        ],
                        "threshold": {
                            "line": {"color": TEXT_PRIMARY, "width": 3},
                            "thickness": 0.8,
                            "value": thr_used * 100.0,
                        },
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, height=340, show_legend=False), use_container_width=True)
            st.caption(
                "Note: The black marker line marks the model's binary classification threshold. Color zones visualize distance from this threshold rather than formal clinical staging."
            )

        with res_r:
            local_df = res["local_shap_df"]
            if local_df is not None:
                local_df = local_df.copy()
                local_df["Abs"] = local_df["SHAP"].abs()
                top_local = local_df.sort_values("Abs", ascending=False).head(8).sort_values("SHAP")
                top_local["Direction"] = np.where(top_local["SHAP"] >= 0, "Pushes Risk Higher", "Pushes Risk Lower")

                fig_wf = px.bar(
                    top_local,
                    x="SHAP",
                    y="Label",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={"Pushes Risk Higher": HIGH_RISK, "Pushes Risk Lower": LOW_RISK},
                    text=top_local["SHAP"].map(lambda v: f"{v:+.2f}"),
                    title=f"Individual Prediction Breakdown — Top 8 SHAP Drivers ({res['shap_unit']})",
                    labels={"SHAP": f"SHAP Contribution ({res['shap_unit']})", "Label": "", "Direction": ""},
                )
                fig_wf.update_traces(textposition="outside")
                fig_wf.add_vline(x=0, line_color=TEXT_SECONDARY, line_width=1.2)
                max_abs = max(float(top_local["Abs"].max()), 0.2)
                fig_wf.update_xaxes(range=[-max_abs * 1.28, max_abs * 1.28])
                st.plotly_chart(style_plotly(fig_wf, height=340), use_container_width=True)

                pos_top = local_df[local_df["SHAP"] > 0].sort_values("SHAP", ascending=False).head(2)["Label"].tolist()
                neg_top = local_df[local_df["SHAP"] < 0].sort_values("SHAP", ascending=True).head(2)["Label"].tolist()
                exp_parts = []
                if pos_top:
                    exp_parts.append(f"Factors pushing this estimate <b>higher</b>: <b>{', '.join(pos_top)}</b>.")
                if neg_top:
                    exp_parts.append(f"Factors pulling this estimate <b>lower</b>: <b>{', '.join(neg_top)}</b>.")
                if res["shap_base"] is not None:
                    exp_parts.append(f"Population baseline score: <code>{res['shap_base']:.2f}</code> ({res['shap_unit']}).")
                st.markdown(f"<div class='insight-callout' style='margin-top:0.2rem;'>{' '.join(exp_parts)}</div>", unsafe_allow_html=True)
            else:
                st.info(res["shap_err"] or "Individual SHAP explanation is not available for this model.")

    # G. Accuracy & Reliability Notes
    st.markdown(
        """
        <div class="disclaimer-card">
            <div style="font-family:'Plus Jakarta Sans',sans-serif; font-weight:700; margin-bottom:0.35rem; color:#78350F;">
                Accuracy &amp; Reliability Notes
            </div>
            <ul style="margin:0; padding-left:1.2rem; line-height:1.6;">
                <li>Predictions are generated strictly from the historical Kaggle Stroke Prediction dataset and the saved trained machine learning pipeline.</li>
                <li>Outputs represent statistical screening estimates, <b>not clinical diagnoses</b> or personalized treatment recommendations.</li>
                <li>Missing or uncertain inputs (such as an imputed BMI or 'Unknown' smoking status) introduce additional uncertainty into the estimate.</li>
                <li>Because the dataset is imbalanced and lacks advanced clinical markers (such as blood pressure readings, cholesterol, or family history), model results may not generalize to every individual or clinical population.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 10. FOOTER & MAIN ROUTER
# ==============================================================================
def render_footer() -> None:
    """Minimal institutional footer; uses authentic logo files from assets/ if present (never fake logos)."""
    its_logo_path = find_logo_asset(["logo_its", "its_logo", "its"])
    stat_logo_path = find_logo_asset(["logo_statistika_its", "statistika_its", "logo_statistika", "statistika"])

    logo_imgs = []
    if its_logo_path:
        b64 = encode_image_b64(its_logo_path)
        if b64:
            logo_imgs.append(f'<img src="{b64}" alt="Institut Teknologi Sepuluh Nopember (ITS) Logo"/>')
    if stat_logo_path:
        b64 = encode_image_b64(stat_logo_path)
        if b64:
            logo_imgs.append(f'<img src="{b64}" alt="Department of Statistics ITS Logo"/>')

    if logo_imgs:
        left_block = f'<div class="footer-logos">{"".join(logo_imgs)}</div>'
    else:
        left_block = (
            f'<div style="font-size:0.82rem; font-weight:600; color:{TEXT_SECONDARY};">'
            "Department of Statistics &bull; Institut Teknologi Sepuluh Nopember (ITS)"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="site-footer">
            {left_block}
            <div class="footer-meta">
                <div class="footer-course">Data Mining and Visualization K</div>
                <div class="footer-names">Bening Rahmadiani &bull; Fitriana Puji Setyowati &bull; Zahwa Erinda Putri</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_global_styles()
    render_hero()

    df_clean, data_err = load_clean_dataset()
    artifacts = load_artifact_tables()
    pipe, pipe_err = load_trained_pipeline()

    if HAS_OPTION_MENU:
        active_page = render_navigation()
        if active_page == NAV_ITEMS[0]:
            render_page_data_overview(df_clean, data_err)
        elif active_page == NAV_ITEMS[1]:
            render_page_eda(df_clean, data_err)
        elif active_page == NAV_ITEMS[2]:
            render_page_model_insights(df_clean, artifacts, pipe, pipe_err)
        elif active_page == NAV_ITEMS[3]:
            render_page_risk_check(df_clean, artifacts, pipe, pipe_err)
    else:
        tab1, tab2, tab3, tab4 = st.tabs(NAV_ITEMS)
        with tab1:
            render_page_data_overview(df_clean, data_err)
        with tab2:
            render_page_eda(df_clean, data_err)
        with tab3:
            render_page_model_insights(df_clean, artifacts, pipe, pipe_err)
        with tab4:
            render_page_risk_check(df_clean, artifacts, pipe, pipe_err)

    render_footer()


if __name__ == "__main__":
    main()
