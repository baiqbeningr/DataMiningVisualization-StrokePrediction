"""
StrokeScope  -  Stroke Risk Analysis & Prediction
Interactive Streamlit Dashboard for Exploratory Data Analysis,
Imbalanced Machine Learning Prediction, and SHAP-Based Explainability.

Quick Tip for Editing Text:
All main titles, descriptions, cleaning steps, model journey stages, and
medical notices are centralized in the `CONTENT` dictionary right below.
You can edit any text there without touching layout or chart code.
"""

from __future__ import annotations

import base64
import html as html_lib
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
# 1. CONFIGURATION, PALETTE & EASY-TO-EDIT CONTENT DICTIONARY
# ==============================================================================
st.set_page_config(
    page_title="StrokeScope | Stroke Risk Analysis & Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Brand Palette (GSM: #AA1313 -> #E0A0A0 -> #AA1313)
PRIMARY_RED = "#AA1313"
DEEP_RED = "#7E0D0D"
ROSE_MID = "#E0A0A0"
SOFT_RED = "#FFA9A9"
BLUSH_BG = "#FFF5F5"
BORDER_SOFT = "#F3C8C8"
CANVAS_BG = "#F8F9FB"
CARD_BG = "#FFFFFF"
TEXT_PRIMARY = "#2D1612"
TEXT_ACCENT = "#722410"
TEXT_SECONDARY = "#6B5A56"
SLATE_NEUTRAL = "#94A3B8"
SLATE_LIGHT = "#CBD5E1"

LOW_RISK = "#108981"
MOD_RISK = "#F59E0B"
HIGH_RISK = "#DC2626"

KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"
YOUTUBE_URL = "https://youtu.be/-NJm4TJ2it0"

DATA_PATH = Path("data/stroke_clean.xlsx")
DATA_SHEET = "clean_data"
STAT_PATH = Path("data/statistika_deskriptif.xlsx")
ART_DIR = Path("artifacts")
ASSETS_DIR = Path("assets")

# Centralized Editable Dashboard Copy (edit freely!)
CONTENT: Dict[str, Any] = {
    "hero_badge": "CLINICAL DATA ANALYTICS & EXPLAINABLE AI",
    "hero_title": "StrokeScope",
    "hero_subtitle": "Stroke Risk Analysis & Prediction",
    "hero_desc": "Explore real patient patterns, see how machine learning screens rare stroke events, and check individual risk drivers with SHAP.",
    # Page 1  -  Data at a Glance
    "p1_awareness_eyebrow": "EARLY AWARENESS MATTERS",
    "p1_awareness_title": "Why Early Stroke Risk Awareness Matters",
    "p1_awareness_body": (
        "Every minute counts during a stroke, yet many warning signs build quietly over years. "
        "Looking closely at routine health records - age, blood sugar, blood pressure, and heart history - helps "
        "spot elevated risk early, long before an emergency happens."
    ),
    "p1_awareness_video_caption": "Watch: How stroke happens and why recognizing risk early saves lives.",
    "p1_dataset_context": (
        "This dataset is used to predict whether a patient is likely to get stroke based on the input "
        "parameters like gender, age, various diseases, and smoking status. Each row in the data provides "
        "relevant information about the patient."
    ),
    "p1_cleaning_title": "Dataset Cleaning Story",
    "p1_cleaning_sub": "Slide through the four steps that turned raw clinical records into a clean, ready-to-model table.",
    "p1_cleaning_steps": [
        {
            "step": "01",
            "title": "Initial Raw Dataset",
            "highlight": "5,110 raw patient records across 12 columns",
            "detail": "Contained 201 missing BMI entries ('N/A') and 1 rare 'Other' gender record.",
        },
        {
            "step": "02",
            "title": "Data Audit & Cleaning",
            "highlight": "5,109 clean rows • 0 duplicate IDs",
            "detail": "Standardized labels, dropped the single 'Other' entry (0.02%), and kept valid extreme glucose/BMI values plus 'Unknown' smoking status.",
        },
        {
            "step": "03",
            "title": "Missing BMI Imputation",
            "highlight": "201 missing BMI values filled via KNN (k=10)",
            "detail": "Benchmarked Median, Iterative, and KNN on a 10% holdout of known BMI without touching the stroke target (zero leakage).",
        },
        {
            "step": "04",
            "title": "Modeling-Ready Table",
            "highlight": "100% complete • Imputation flag preserved",
            "detail": "Tracked every filled BMI row using `bmi_imputed_flag` for full transparency across EDA and modeling.",
        },
    ],
    "p1_knn_title": "Why KNN (k=10) Was Selected",
    "p1_knn_summary": (
        "Lower RMSE means imputed BMI stays closer to real measurements. "
        "KNN (k=10) scored the lowest error (7.323) by estimating BMI from clinically similar patients rather than a flat average."
    ),
    # Page 3  -  Behind the Prediction Stages
    "p3_stages": [
        {
            "short": "01 Prep",
            "title": "Data Preparation (Zero Leakage)",
            "tag": "Stratified 80:20 Split First",
            "summary": "The 20% test set is locked away before any preprocessing begins. RobustScaler, KNN Imputer (k=10), and One-Hot Encoding fit strictly on training folds.",
            "bullet_1": "Train split: 4,087 patients (199 strokes) | Holdout test: 1,022 patients (50 strokes).",
            "bullet_2": "Prevents test-set statistics from leaking into scaling, imputation, or feature selection.",
        },
        {
            "short": "02 Imbalance",
            "title": "Imbalance Handling Inside CV",
            "tag": "95.1% Non-Stroke vs. 4.9% Stroke",
            "summary": "Because stroke is rare, default classifiers predict 'No Stroke' for almost everyone. Three strategies are tested strictly inside an imblearn Pipeline.",
            "bullet_1": "Compared Baseline (unadjusted), Cost-Sensitive Weighting, and SMOTENC (ratio 0.5).",
            "bullet_2": "Validation folds and the test set are never resampled.",
        },
        {
            "short": "03 Models",
            "title": "Model Comparison (10-Fold CV)",
            "tag": "3 Algorithms x 3 Strategies",
            "summary": "Logistic Regression, Random Forest, and XGBoost are evaluated across 10 stratified folds and ranked primarily by PR-AUC.",
            "bullet_1": "PR-AUC focuses on catching rare positive cases instead of inflated overall accuracy.",
            "bullet_2": "All 17 encoded clinical features are retained after outperforming pruned RFE subsets on PR-AUC.",
        },
        {
            "short": "04 Threshold",
            "title": "Threshold Selection (OOF)",
            "tag": "F2-Score & Youden's J",
            "summary": "Probability cutoffs are tuned on Out-of-Fold training predictions to maximize stroke detection (Recall) while keeping false alarms manageable.",
            "bullet_1": "F2-Score weighs Recall 4x higher than Precision to minimize missed stroke cases.",
            "bullet_2": "The cutoff is locked before ever looking at the holdout test set.",
        },
        {
            "short": "05 Final & SHAP",
            "title": "Final Model & SHAP Explainability",
            "tag": "Unseen Test Set + Transparent Drivers",
            "summary": "The winning pipeline is refit on all 80% training data, evaluated once on the unseen 20% test set, and unpacked with SHAP attributions.",
            "bullet_1": "Delivers an honest test-set screening benchmark without optimistic bias.",
            "bullet_2": "SHAP shows which clinical attributes push each prediction higher or lower.",
        },
    ],
    # Page 4  -  Check Your Risk (Concise, to the point)
    "p4_title": "Check Your Stroke Risk",
    "p4_intro": "Enter basic health details - or try a preset profile - to get a live model estimate and see which factors mattered most.",
    "p4_medical_alert": (
        "Medical Notice: This tool is for educational screening awareness only - not a medical diagnosis. "
        "Uncertain inputs (imputed BMI or Unknown smoking) reduce estimate precision. Always consult a licensed doctor for medical advice."
    ),
    # Footer
    "footer_course": "Data Mining and Visualization K 2026",
    "footer_members": "Baiq Bening Rahmadiani • Fitriana Puji Setyowati • Zahwa Erinda Putri",
}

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
    "Govt_job": "Government",
    "children": "Child / Student",
    "Never_worked": "Never Worked",
}

SMOKING_OPTIONS = ["never smoked", "formerly smoked", "smokes", "Unknown"]
SMOKING_LABELS = {
    "never smoked": "Never Smoked",
    "formerly smoked": "Formerly Smoked",
    "smokes": "Currently Smokes",
    "Unknown": "Not Sure / Unknown",
}

DOCUMENTED_BMI_RMSE = pd.DataFrame(
    {
        "Method": ["KNN (k=10)", "Iterative", "Median"],
        "RMSE": [7.323, 7.585, 8.273],
    }
)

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
# 2. SAFE HTML RENDERER, GLOBAL CSS, ANIMATIONS & CUSTOM UI COMPONENTS
# ==============================================================================
def render_html(markup: str, target: Any = None) -> None:
    """
    Strip leading indentation and empty lines from HTML before passing to st.markdown.
    Guarantees CommonMark never mistakes indented HTML/SVG tags for code blocks (no stray </div>).
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(cleaned, unsafe_allow_html=True)


def inject_global_styles() -> None:
    """Inject brand gradients, shimmer/shine title animations, card & table styling, and medical cursor."""
    cursor_svg = (
        "data:image/svg+xml;utf8,"
        "<svg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24'>"
        "<path d='M3 2 L3 17 L7.5 13 L11 20 L13.2 18.8 L9.8 12 L15.5 12 Z' "
        "fill='%23AA1313' stroke='%23FFFFFF' stroke-width='1.5' stroke-linejoin='round'/>"
        "<path d='M18 3 V9 M15 6 H21' stroke='%23AA1313' stroke-width='2.1' stroke-linecap='round'/>"
        "</svg>"
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {TEXT_PRIMARY};
    }}
    h1, h2, h3, h4 {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: {TEXT_PRIMARY};
    }}
    .stApp {{
        background-color: {CANVAS_BG};
        background-image:
            radial-gradient(circle at 6% 14%, rgba(255, 169, 169, 0.20) 0%, transparent 32%),
            radial-gradient(circle at 94% 52%, rgba(170, 19, 19, 0.06) 0%, transparent 30%);
        cursor: url("{cursor_svg}") 3 2, auto;
        overflow-x: hidden;
    }}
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
        padding-bottom: 0rem !important;
        max-width: 100% !important;
    }}

    /* === KEYFRAME ANIMATIONS === */
    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(14px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes scalePop {{
        from {{ opacity: 0; transform: scale(0.96); }}
        to {{ opacity: 1; transform: scale(1); }}
    }}
    @keyframes shineSweep {{
        0% {{ background-position: -220% center; }}
        100% {{ background-position: 220% center; }}
    }}
    @keyframes ambientShift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    @keyframes floatCross {{
        0%, 100% {{ transform: translateY(0px) rotate(0deg); opacity: 0.45; }}
        50% {{ transform: translateY(-8px) rotate(8deg); opacity: 0.92; }}
    }}
    @keyframes pulseNode {{
        0%, 100% {{ transform: scale(1); opacity: 0.95; }}
        50% {{ transform: scale(1.35); opacity: 0.4; }}
    }}
    @keyframes softFloat {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-5px); }}
    }}
    @keyframes sheenCard {{
        0% {{ transform: translateX(-140%) skewX(-22deg); }}
        100% {{ transform: translateX(260%) skewX(-22deg); }}
    }}

    .page-fade {{ animation: fadeSlideUp 0.48s cubic-bezier(0.22, 1, 0.36, 1) both; }}
    .anim-d1 {{ animation: fadeSlideUp 0.5s ease-out 0.06s both; }}
    .anim-d2 {{ animation: fadeSlideUp 0.5s ease-out 0.14s both; }}
    .anim-d3 {{ animation: fadeSlideUp 0.5s ease-out 0.22s both; }}
    .anim-d4 {{ animation: fadeSlideUp 0.5s ease-out 0.30s both; }}

    /* === FULL-WIDTH HERO (#aa1313 -> #e0a0a0 -> #aa1313) === */
    .hero-fullwidth {{
        position: relative;
        margin: 0 -2.4rem 1.3rem -2.4rem;
        padding: 2.35rem 3.2rem 2.25rem 3.2rem;
        background:
            radial-gradient(circle at 76% 18%, rgba(224, 160, 160, 0.58) 0%, rgba(170, 19, 19, 0.0) 54%),
            linear-gradient(125deg, #AA1313 0%, #C75D5D 46%, #E0A0A0 56%, #AA1313 100%);
        background-size: 180% 180%;
        animation: ambientShift 14s ease infinite;
        color: #FFFFFF;
        overflow: hidden;
        box-shadow: 0 12px 30px rgba(170, 19, 19, 0.22);
    }}
    .hero-scrim {{
        position: absolute;
        inset: 0;
        background: linear-gradient(90deg, rgba(112, 10, 10, 0.45) 0%, rgba(112, 10, 10, 0.14) 65%, rgba(112, 10, 10, 0.28) 100%);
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
        flex: 1 1 540px;
        min-width: 280px;
    }}
    .hero-eyebrow {{
        display: inline-flex;
        align-items: center;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.30);
        backdrop-filter: blur(8px);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.9px;
        text-transform: uppercase;
        color: #FFFFFF;
        margin-bottom: 0.85rem;
    }}
    /* Shining / metallic sweep animation on StrokeScope title */
    .hero-title-shine {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 3.1rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.08;
        margin: 0 0 0.4rem 0;
        background: linear-gradient(105deg, #FFFFFF 0%, #FFFFFF 36%, #FFE3E3 47%, #FFFFFF 54%, #FFD0D0 68%, #FFFFFF 100%);
        background-size: 240% auto;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        animation: shineSweep 4.2s linear infinite;
        filter: drop-shadow(0 4px 16px rgba(80, 5, 5, 0.28));
    }}
    .hero-subtitle-glow {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.28rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        color: #FFF2F2;
        margin: 0 0 0.65rem 0;
        text-shadow: 0 2px 12px rgba(90, 8, 8, 0.28);
    }}
    .hero-desc {{
        font-size: 0.97rem;
        line-height: 1.58;
        color: rgba(255, 255, 255, 0.93);
        max-width: 600px;
        margin: 0;
    }}
    .hero-visual {{
        flex: 0 0 270px;
        display: flex;
        justify-content: center;
        align-items: center;
        animation: softFloat 5.5s ease-in-out infinite;
    }}
    .cross-float-1 {{ animation: floatCross 4.0s ease-in-out infinite; transform-origin: center; }}
    .cross-float-2 {{ animation: floatCross 4.9s ease-in-out infinite 0.9s; transform-origin: center; }}
    .cross-float-3 {{ animation: floatCross 4.4s ease-in-out infinite 0.4s; transform-origin: center; }}
    .node-pulse {{ animation: pulseNode 2.6s ease-in-out infinite; transform-origin: center; }}

    /* === PROMINENT GRADIENT SECTION HEADINGS === */
    .section-heading-wrap {{
        margin: 1.35rem 0 0.9rem 0;
        animation: fadeSlideUp 0.45s ease-out both;
    }}
    .section-eyebrow {{
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.85px;
        text-transform: uppercase;
        color: {PRIMARY_RED};
        margin-bottom: 0.2rem;
    }}
    .section-title-grad {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.015em;
        line-height: 1.22;
        margin: 0 0 0.25rem 0;
        background: linear-gradient(100deg, #7E0D0D 0%, #AA1313 42%, #D46A6A 56%, #AA1313 78%, #7E0D0D 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        animation: shineSweep 7s linear infinite;
    }}
    .section-sub {{
        font-size: 0.92rem;
        color: {TEXT_SECONDARY};
        margin: 0;
        line-height: 1.5;
    }}

    /* === CARDS & BANNERS === */
    .med-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER_SOFT};
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 6px 20px rgba(170, 19, 19, 0.05);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        margin-bottom: 1rem;
        animation: scalePop 0.42s ease-out both;
    }}
    .med-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(170, 19, 19, 0.10);
        border-color: {SOFT_RED};
    }}
    .awareness-box {{
        background: linear-gradient(135deg, #FFFFFF 0%, {BLUSH_BG} 65%, #FCE6E6 100%);
        border: 1px solid {BORDER_SOFT};
        border-left: 5px solid {PRIMARY_RED};
        border-radius: 16px;
        padding: 1.45rem 1.65rem;
        box-shadow: 0 8px 22px rgba(170, 19, 19, 0.06);
        height: 100%;
    }}

    /* === RED HIGHLIGHT KPI CARDS (Page 1  -  White Text & Larger Icons) === */
    .kpi-red-card {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, #AA1313 0%, #8E0E0E 55%, #B93535 100%);
        border: 1px solid rgba(255, 169, 169, 0.35);
        border-radius: 16px;
        padding: 1.25rem 1.3rem;
        color: #FFFFFF;
        box-shadow: 0 10px 24px rgba(170, 19, 19, 0.22);
        transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.24s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-red-card::after {{
        content: "";
        position: absolute;
        top: 0; left: 0;
        width: 42%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.16), transparent);
        transform: translateX(-160%) skewX(-22deg);
        transition: none;
        pointer-events: none;
    }}
    .kpi-red-card:hover {{
        transform: translateY(-4px) scale(1.015);
        box-shadow: 0 16px 32px rgba(170, 19, 19, 0.32);
    }}
    .kpi-red-card:hover::after {{
        animation: sheenCard 0.9s ease forwards;
    }}
    .kpi-red-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }}
    .kpi-red-icon {{
        width: 56px;
        height: 56px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .kpi-red-label {{
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: rgba(255, 232, 232, 0.92);
        margin-bottom: 0.3rem;
    }}
    .kpi-red-value {{
        font-family: 'Inter', sans-serif;
        font-size: 2.05rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
    }}
    .kpi-red-sub {{
        font-size: 0.8rem;
        color: rgba(255, 240, 240, 0.88);
        font-weight: 500;
        margin-top: 0.65rem;
    }}

    /* === WHITE METRIC / TAKEAWAY KPI CARDS (Page 2 & Page 3) === */
    .kpi-white-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_SOFT};
        border-top: 4px solid {PRIMARY_RED};
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 5px 16px rgba(170, 19, 19, 0.05);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        height: 100%;
    }}
    .kpi-white-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 10px 24px rgba(170, 19, 19, 0.11);
    }}
    .takeaway-card {{
        background: linear-gradient(135deg, #FFFFFF 0%, {BLUSH_BG} 100%);
        border: 1px solid {BORDER_SOFT};
        border-left: 5px solid {PRIMARY_RED};
        border-radius: 15px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 6px 18px rgba(170, 19, 19, 0.06);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        height: 100%;
        margin-bottom: 0.85rem;
    }}
    .takeaway-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 12px 26px rgba(170, 19, 19, 0.12);
    }}
    .takeaway-icon {{
        width: 50px;
        height: 50px;
        border-radius: 13px;
        background: linear-gradient(135deg, #AA1313 0%, #C84B4B 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 6px 14px rgba(170, 19, 19, 0.22);
    }}
    .takeaway-stat {{
        font-family: 'Inter', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        color: {PRIMARY_RED};
        line-height: 1.15;
    }}
    .takeaway-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.94rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        margin: 0.15rem 0 0.2rem 0;
    }}
    .takeaway-desc {{
        font-size: 0.84rem;
        color: {TEXT_SECONDARY};
        line-height: 1.45;
        margin: 0;
    }}

    /* === CLICKABLE KAGGLE LINK BUTTON === */
    .kaggle-btn {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(120deg, #AA1313 0%, #8E0E0E 100%);
        color: #FFFFFF !important;
        text-decoration: none !important;
        padding: 0.5rem 1.05rem;
        border-radius: 10px;
        font-size: 0.84rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(170, 19, 19, 0.20);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }}
    .kaggle-btn:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(170, 19, 19, 0.30);
    }}

    /* === INTERACTIVE CLEANING SLIDER & SINGLE STAGE FOCUS CARD === */
    .stage-spotlight {{
        background: linear-gradient(135deg, #FFFFFF 0%, {BLUSH_BG} 100%);
        border: 1.5px solid {PRIMARY_RED};
        border-radius: 16px;
        padding: 1.35rem 1.55rem;
        box-shadow: 0 8px 24px rgba(170, 19, 19, 0.09);
        animation: fadeSlideUp 0.35s ease-out both;
        margin: 0.65rem 0 1.15rem 0;
    }}
    .stage-pill {{
        display: inline-block;
        background: {PRIMARY_RED};
        color: #FFFFFF;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }}

    /* === CUSTOM CLEAN THEMED HTML TABLES === */
    .ss-table-wrap {{
        background: #FFFFFF;
        border: 1px solid {BORDER_SOFT};
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 4px 16px rgba(170, 19, 19, 0.045);
        margin: 0.5rem 0 1rem 0;
        animation: fadeSlideUp 0.42s ease-out both;
    }}
    .ss-table-scroll {{
        overflow-x: auto;
        overflow-y: auto;
    }}
    table.ss-table {{
        width: 100%;
        border-collapse: collapse;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        color: {TEXT_PRIMARY};
    }}
    table.ss-table thead th {{
        position: sticky;
        top: 0;
        z-index: 2;
        background: linear-gradient(90deg, #AA1313 0%, #8E0E0E 100%);
        color: #FFFFFF;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.45px;
        text-align: left;
        padding: 0.78rem 0.95rem;
        white-space: nowrap;
        border-bottom: 2px solid #7E0D0D;
    }}
    table.ss-table tbody td {{
        padding: 0.68rem 0.95rem;
        border-bottom: 1px solid #F6E2E2;
        vertical-align: middle;
        line-height: 1.45;
    }}
    table.ss-table tbody tr:last-child td {{
        border-bottom: none;
    }}
    table.ss-table tbody tr:nth-child(even) {{
        background-color: #FFFBFB;
    }}
    table.ss-table tbody tr {{
        transition: background-color 0.16s ease;
    }}
    table.ss-table tbody tr:hover {{
        background-color: #FFF0F0;
    }}
    table.ss-table tbody tr.ss-highlight {{
        background-color: #FFEAEA !important;
        font-weight: 600;
    }}
    table.ss-table tbody tr.ss-highlight td:first-child {{
        border-left: 4px solid {PRIMARY_RED};
    }}
    .ss-badge {{
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .ss-badge-red {{ background: #FDE8E8; color: #AA1313; }}
    .ss-badge-green {{ background: #D1FAE5; color: #065F46; }}
    .ss-badge-amber {{ background: #FEF3C7; color: #92400E; }}
    .ss-badge-slate {{ background: #F1F5F9; color: #475569; }}

    /* === CALLOUTS & RED MEDICAL ALERT === */
    .insight-callout {{
        background: {BLUSH_BG};
        border: 1px solid {BORDER_SOFT};
        border-left: 4px solid {PRIMARY_RED};
        border-radius: 12px;
        padding: 0.9rem 1.15rem;
        font-size: 0.9rem;
        line-height: 1.55;
        color: {TEXT_PRIMARY};
        margin: 0.65rem 0 1rem 0;
        animation: fadeSlideUp 0.4s ease-out both;
    }}
    .medical-alert-red {{
        background: linear-gradient(135deg, #FFF5F5 0%, #FEE2E2 100%);
        border: 1.5px solid #DC2626;
        border-left: 6px solid #AA1313;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        font-size: 0.87rem;
        line-height: 1.55;
        color: #7F1D1D;
        margin: 0.85rem 0;
    }}
    .split-badge {{
        display: inline-block;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.45px;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }}
    .split-cv {{ background: #FEF2F2; color: {PRIMARY_RED}; border: 1px solid {BORDER_SOFT}; }}
    .split-oof {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
    .split-test {{ background: #ECFDF5; color: #0F766E; border: 1px solid #A7F3D0; }}
    .risk-result-banner {{
        border-radius: 14px;
        padding: 1.05rem 1.3rem;
        margin-bottom: 0.95rem;
        animation: scalePop 0.38s ease-out both;
    }}

    /* === BUTTONS & EXPANDERS === */
    .stButton > button[kind="primary"] {{
        background: linear-gradient(120deg, #AA1313 0%, #8C0F0F 100%);
        border: 1px solid #AA1313;
        color: #FFFFFF;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.52rem 1.15rem;
        transition: all 0.2s ease;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(120deg, #8C0F0F 0%, #6D0A0A 100%);
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(170, 19, 19, 0.25);
    }}
    .stButton > button[kind="secondary"] {{
        border-radius: 10px;
        border: 1px solid {BORDER_SOFT};
        color: {TEXT_PRIMARY};
        font-weight: 600;
        background: #FFFFFF;
        transition: all 0.18s ease;
    }}
    .stButton > button[kind="secondary"]:hover {{
        border-color: {PRIMARY_RED};
        color: {PRIMARY_RED};
        background: {BLUSH_BG};
        transform: translateY(-1px);
    }}
    div[data-testid="stExpander"] {{
        background: #FFFFFF;
        border: 1px solid {BORDER_SOFT};
        border-radius: 12px;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease;
    }}
    div[data-testid="stExpander"]:hover {{
        border-color: {PRIMARY_RED};
    }}

    /* === FULL-WIDTH EDGE-TO-EDGE RED FOOTER === */
    .site-footer-full {{
        position: relative;
        margin: 2.6rem -2.4rem 0 -2.4rem;
        padding: 1.65rem 3.2rem;
        background:
            radial-gradient(circle at 20% 20%, rgba(224, 160, 160, 0.45) 0%, rgba(170, 19, 19, 0.0) 52%),
            linear-gradient(125deg, #AA1313 0%, #C25353 50%, #E0A0A0 62%, #AA1313 100%);
        color: #FFFFFF;
        box-shadow: 0 -6px 24px rgba(170, 19, 19, 0.15);
    }}
    .footer-inner {{
        max-width: 1320px;
        margin: 0 auto;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1.2rem;
    }}
    .footer-logo-pill {{
        background: rgba(255, 255, 255, 0.96);
        padding: 8px 16px;
        border-radius: 12px;
        display: inline-flex;
        align-items: center;
        box-shadow: 0 4px 14px rgba(70, 6, 6, 0.18);
    }}
    .footer-logo-pill img {{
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
        font-size: 1rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.25rem;
        letter-spacing: 0.01em;
    }}
    .footer-names {{
        font-size: 0.88rem;
        color: rgba(255, 240, 240, 0.92);
        font-weight: 500;
    }}
    </style>
    """
    render_html(css)


def get_brain_hero_svg() -> str:
    """Single-line minified brain illustration with subtle animated crosses (zero indentation risk)."""
    return (
        '<svg width="260" height="196" viewBox="0 0 280 210" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Neurological brain illustration">'
        '<defs>'
        '<radialGradient id="bGlow" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.30"/><stop offset="100%" stop-color="#FFA9A9" stop-opacity="0"/></radialGradient>'
        '<linearGradient id="bLine" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#FFFFFF"/><stop offset="100%" stop-color="#FFD4D4"/></linearGradient>'
        '</defs>'
        '<circle cx="140" cy="108" r="88" fill="url(#bGlow)"/>'
        '<g class="cross-float-1"><path d="M34 40 V56 M26 48 H42" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round"/></g>'
        '<g class="cross-float-2"><path d="M244 34 V48 M237 41 H251" stroke="#FFE0E0" stroke-width="2.4" stroke-linecap="round"/></g>'
        '<g class="cross-float-3"><path d="M248 150 V162 M242 156 H254" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/></g>'
        '<path d="M138 42 C116 36 92 44 82 62 C68 66 58 80 62 96 C54 108 58 128 74 138 C74 154 90 166 108 164 C118 172 132 170 138 162 Z" fill="rgba(255,255,255,0.14)" stroke="url(#bLine)" stroke-width="2.4" stroke-linejoin="round"/>'
        '<path d="M142 42 C164 36 188 44 198 62 C212 66 222 80 218 96 C226 108 222 128 206 138 C206 154 190 166 172 164 C162 172 148 170 142 162 Z" fill="rgba(255,255,255,0.18)" stroke="url(#bLine)" stroke-width="2.4" stroke-linejoin="round"/>'
        '<path d="M90 74 C104 72 114 80 112 92 C110 102 96 106 86 100" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.9"/>'
        '<path d="M84 124 C98 118 112 124 116 136 C118 144 110 152 100 152" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.85"/>'
        '<path d="M190 74 C176 72 166 80 168 92 C170 102 184 106 194 100" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.9"/>'
        '<path d="M196 124 C182 118 168 124 164 136 C162 144 170 152 180 152" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" opacity="0.85"/>'
        '<path d="M134 164 V184 M146 164 V184" stroke="#FFD6D6" stroke-width="2.4" stroke-linecap="round"/>'
        '<path d="M40 186 H102 L114 172 L126 196 L138 178 L148 186 H240" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>'
        '<circle cx="112" cy="92" r="4.2" fill="#FFFFFF" class="node-pulse"/>'
        '<circle cx="168" cy="92" r="4.5" fill="#FFA9A9" class="node-pulse"/>'
        '<circle cx="180" cy="136" r="3.6" fill="#FFFFFF" class="node-pulse"/>'
        '<circle cx="100" cy="134" r="3.6" fill="#FFA9A9" class="node-pulse"/>'
        '</svg>'
    )


def get_white_icon_svg(kind: str, size: int = 30) -> str:
    """Crisp larger white medical SVG icons for red KPI cards & takeaway badges (zero emojis)."""
    if kind == "patients":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<rect x="4" y="3" width="16" height="18" rx="3" stroke="#FFFFFF" stroke-width="2"/>'
            '<path d="M9 3 V6 H15 V3" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
            '<path d="M8 11 H16 M8 15 H13" stroke="#FFE0E0" stroke-width="2" stroke-linecap="round"/>'
            '</svg>'
        )
    if kind == "stroke":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M12 4 C8.5 4 6 6.4 6 9.5 C4.8 10.3 4.5 12.2 5.4 13.5 C5.2 15.8 7 18 9.5 18 H11.5 V4.5 C11.7 4.2 11.8 4 12 4 Z" stroke="#FFFFFF" stroke-width="1.9" fill="rgba(255,255,255,0.16)"/>'
            '<path d="M12 4 C15.5 4 18 6.4 18 9.5 C19.2 10.3 19.5 12.2 18.6 13.5 C18.8 15.8 17 18 14.5 18 H12.5 V4.5 C12.3 4.2 12.2 4 12 4 Z" stroke="#FFFFFF" stroke-width="1.9" fill="rgba(255,255,255,0.24)"/>'
            '<path d="M12 18 V21" stroke="#FFE0E0" stroke-width="2" stroke-linecap="round"/>'
            '</svg>'
        )
    if kind == "healthy":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M12 3 L19 6 V11.5 C19 16.2 16 19.8 12 21 C8 19.8 5 16.2 5 11.5 V6 L12 3 Z" stroke="#FFFFFF" stroke-width="2" fill="rgba(255,255,255,0.16)"/>'
            '<path d="M8.8 12.2 L11.1 14.5 L15.6 9.7" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "bmi":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<rect x="3" y="4" width="18" height="16" rx="3" stroke="#FFFFFF" stroke-width="2"/>'
            '<path d="M7.5 13 A4.5 4.5 0 0 1 16.5 13" stroke="#FFE0E0" stroke-width="2" stroke-linecap="round"/>'
            '<path d="M12 13 L15 9.2" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/>'
            '<circle cx="12" cy="13" r="1.5" fill="#FFFFFF"/>'
            '</svg>'
        )
    if kind == "age":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<circle cx="12" cy="12" r="9" stroke="#FFFFFF" stroke-width="2"/>'
            '<path d="M12 7 V12 L15.5 14" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "heart":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M12 20 C12 20 4 14.8 4 9.2 C4 6.5 6.1 4.5 8.6 4.5 C10.2 4.5 11.4 5.3 12 6.5 C12.6 5.3 13.8 4.5 15.4 4.5 C17.9 4.5 20 6.5 20 9.2 C20 14.8 12 20 12 20 Z" stroke="#FFFFFF" stroke-width="2" fill="rgba(255,255,255,0.16)"/>'
            '<path d="M7.5 11.5 H10 L11.2 9.2 L12.8 13.8 L14 11.5 H16.5" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "glucose":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M12 3 C12 3 6 10 6 14.2 C6 17.6 8.7 20.3 12 20.3 C15.3 20.3 18 17.6 18 14.2 C18 10 12 3 12 3 Z" stroke="#FFFFFF" stroke-width="2" fill="rgba(255,255,255,0.16)"/>'
            '<path d="M12 11 V17 M9 14 H15" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>'
            '</svg>'
        )
    # imbalance / pulse
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M3 12 H7 L9.5 6 L13.5 18 L16.5 12 H21" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


def render_section_heading(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    eyebrow_html = f'<div class="section-eyebrow">{html_lib.escape(eyebrow)}</div>' if eyebrow else ""
    sub_html = f'<p class="section-sub">{html_lib.escape(subtitle)}</p>' if subtitle else ""
    render_html(
        f'<div class="section-heading-wrap">{eyebrow_html}<div class="section-title-grad">{html_lib.escape(title)}</div>{sub_html}</div>'
    )


def render_red_kpi_card(col, label: str, value: str, sub: str, icon_kind: str, delay_cls: str = "anim-d1") -> None:
    svg_icon = get_white_icon_svg(icon_kind, size=32)
    render_html(
        f'<div class="kpi-red-card {delay_cls}">'
        f'<div class="kpi-red-top">'
        f'<div><div class="kpi-red-label">{html_lib.escape(label)}</div><div class="kpi-red-value">{value}</div></div>'
        f'<div class="kpi-red-icon">{svg_icon}</div>'
        f'</div>'
        f'<div class="kpi-red-sub">{html_lib.escape(sub)}</div>'
        f'</div>',
        target=col,
    )


def render_white_metric_card(col, label: str, value: str, sub: str, accent: str = PRIMARY_RED) -> None:
    render_html(
        f'<div class="kpi-white-card" style="border-top-color:{accent};">'
        f'<div style="font-size:0.74rem;font-weight:700;color:{TEXT_SECONDARY};text-transform:uppercase;letter-spacing:0.45px;margin-bottom:0.25rem;">{html_lib.escape(label)}</div>'
        f'<div style="font-family:Inter,sans-serif;font-size:1.48rem;font-weight:700;color:{TEXT_PRIMARY};line-height:1.15;">{html_lib.escape(value)}</div>'
        f'<div style="font-size:0.76rem;color:{TEXT_SECONDARY};margin-top:0.32rem;">{html_lib.escape(sub)}</div>'
        f'</div>',
        target=col,
    )


def render_styled_table(
    df: pd.DataFrame,
    highlight_rows: Optional[List[int]] = None,
    badge_cols: Optional[List[str]] = None,
    max_height: int = 340,
    float_decimals: int = 3,
) -> None:
    """Render a sleek StrokeScope-themed HTML table with sticky red header, hover states, and clean pills."""
    highlight_set = set(highlight_rows or [])
    badge_set = set(badge_cols or [])

    ths = "".join(f"<th>{html_lib.escape(str(col).replace('_', ' '))}</th>" for col in df.columns)
    rows_html: List[str] = []

    for r_idx, (_, row) in enumerate(df.iterrows()):
        tr_cls = ' class="ss-highlight"' if r_idx in highlight_set else ""
        tds: List[str] = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                cell_str = "-"
            elif isinstance(val, (bool, np.bool_)):
                cell_str = "Yes" if val else "No"
            elif isinstance(val, (float, np.floating)):
                if abs(val) > 0 and abs(val) < 0.001:
                    cell_str = f"{val:.2e}"
                else:
                    cell_str = f"{val:.{float_decimals}f}"
            else:
                cell_str = str(val)

            esc = html_lib.escape(cell_str)
            if col in badge_set:
                low = cell_str.lower()
                if any(k in low for k in ["target", "stroke", "high", "yes", "true", "class_weight"]):
                    b_cls = "ss-badge-red"
                elif any(k in low for k in ["numeric", "low", "knn"]):
                    b_cls = "ss-badge-green"
                elif any(k in low for k in ["binary", "flag", "smotenc"]):
                    b_cls = "ss-badge-amber"
                else:
                    b_cls = "ss-badge-slate"
                tds.append(f'<td><span class="ss-badge {b_cls}">{esc}</span></td>')
            else:
                tds.append(f"<td>{esc}</td>")
        rows_html.append(f"<tr{tr_cls}>{''.join(tds)}</tr>")

    table_html = (
        f'<div class="ss-table-wrap">'
        f'<div class="ss-table-scroll" style="max-height:{max_height}px;">'
        f'<table class="ss-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>'
        f'</div></div>'
    )
    render_html(table_html)


def style_plotly(fig: go.Figure, height: int = 370, show_legend: bool = True) -> go.Figure:
    """Consistent StrokeScope Plotly theme with smooth chart transition animations."""
    fig.update_layout(
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
        title=dict(font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color=TEXT_PRIMARY), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        height=height,
        margin=dict(l=24, r=24, t=58, b=38),
        showlegend=show_legend,
        transition=dict(duration=550, easing="cubic-in-out"),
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


def render_short_interpretation(takeaway: str, detail: str, label: str = "Quick Chart Takeaway") -> None:
    """Concise, 2-line plain-English chart interpretation."""
    with st.expander(label, expanded=False):
        st.markdown(f"**Key pattern:** {takeaway}")
        st.markdown(f"**Why it matters:** {detail}")


def encode_image_b64(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    suffix = path.suffix.lower().lstrip(".")
    mime = "svg+xml" if suffix == "svg" else ("jpeg" if suffix in ("jpg", "jpeg") else "png")
    return f"data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode('utf-8')}"


def find_logo_asset(stem_candidates: List[str]) -> Optional[Path]:
    for stem in stem_candidates:
        for ext in (".png", ".svg", ".webp", ".jpg", ".jpeg"):
            p = ASSETS_DIR / f"{stem}{ext}"
            if p.exists():
                return p
    return None


# ==============================================================================
# 3. DATA & MODEL ARTIFACT LOADING (CACHED + CROSS-VERSION SAFE)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_clean_dataset() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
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
        return None, f"Failed to load `{DATA_PATH}`: {exc}"


@st.cache_data(show_spinner=False)
def load_imputation_rmse() -> pd.DataFrame:
    if STAT_PATH.exists():
        try:
            tbl = pd.read_excel(STAT_PATH, sheet_name="evaluasi_imputasi", index_col=0).reset_index()
            tbl.columns = ["Method", "RMSE"]
            label_map = {"knn": "KNN (k=10)", "iterative": "Iterative", "median": "Median"}
            tbl["Method"] = tbl["Method"].astype(str).str.lower().map(lambda x: label_map.get(x, x.title()))
            tbl["RMSE"] = pd.to_numeric(tbl["RMSE"], errors="coerce")
            return tbl.dropna().sort_values("RMSE").reset_index(drop=True)
        except Exception:
            pass
    return DOCUMENTED_BMI_RMSE.copy()


@st.cache_data(show_spinner=False)
def load_artifact_tables() -> Dict[str, Any]:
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
        elif key != "shap_background":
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
    """Load saved pipeline with cross-version sklearn ColumnTransformer compatibility patch."""
    model_path = ART_DIR / "best_model_pipeline.joblib"
    if not model_path.exists():
        return None, f"Saved model not found at `{model_path}`."
    try:
        import sklearn.compose._column_transformer as _ct

        # Compatibility shim for loading scikit-learn 1.6.x pickles on newer sklearn (e.g., 1.7+/Python 3.14)
        if not hasattr(_ct, "_RemainderColsList"):
            class _RemainderColsList(list):
                pass
            _ct._RemainderColsList = _RemainderColsList

        pipeline = joblib.load(model_path)
        return pipeline, None
    except Exception as exc:
        return None, f"Unable to load `{model_path}`: {exc}."


# ==============================================================================
# 4. METRIC, COLUMN-INSPECTION & SHAP HELPERS
# ==============================================================================
def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def inspect_prediction_df(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    y_col = find_column(df, ["y_true", "actual", "target", "stroke", "label", "y"])
    p_col = find_column(df, ["y_prob", "prob", "proba", "y_pred_proba", "pred_prob", "probability", "score", "p"])
    pred_col = find_column(df, ["y_pred", "pred", "prediction", "predicted"])

    if y_col is None or p_col is None:
        for col in df.select_dtypes(include=[np.number]).columns:
            vals = df[col].dropna()
            uniq = set(vals.unique().tolist())
            if y_col is None and uniq.issubset({0, 1, 0.0, 1.0}) and len(uniq) == 2:
                y_col = col
            elif p_col is None and len(vals) > 0 and vals.min() >= 0.0 and vals.max() <= 1.0 and vals.nunique() > 2:
                p_col = col
    return y_col, p_col, pred_col


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict[str, Any]:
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
    if metadata and isinstance(metadata.get("feature_names_final"), list) and metadata["feature_names_final"]:
        return [str(x) for x in metadata["feature_names_final"]]
    steps = getattr(pipe, "named_steps", {})
    if "prep" in steps and "ohe" in steps:
        try:
            prep, ohe = steps["prep"], steps["ohe"]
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
    steps = getattr(pipe, "named_steps", {})
    if not steps:
        raise ValueError("Loaded model has no `named_steps`.")
    x_cur = x_raw[RAW_FEATURES_ORDER].copy()
    items = list(steps.items())
    estimator = items[-1][1]
    for _, transformer in items[:-1]:
        if transformer is None or isinstance(transformer, str) or transformer == "passthrough":
            continue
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
        "avg_glucose_level": "Average Glucose",
        "bmi": "BMI",
        "gender_Male": "Gender: Male",
        "gender_Female": "Gender: Female",
        "hypertension_1": "Hypertension: Yes",
        "heart_disease_1": "Heart Disease: Yes",
        "ever_married_Yes": "Ever Married: Yes",
        "residence_type_Urban": "Residence: Urban",
        "work_type_Private": "Work: Private",
        "work_type_Self-employed": "Work: Self-Employed",
        "work_type_Govt_job": "Work: Government",
        "work_type_children": "Work: Child / Student",
        "work_type_Never_worked": "Work: Never Worked",
        "smoking_status_never smoked": "Smoking: Never",
        "smoking_status_formerly smoked": "Smoking: Former",
        "smoking_status_smokes": "Smoking: Current",
        "smoking_status_Unknown": "Smoking: Unknown",
    }
    return pretty_map.get(feat_name, feat_name.replace("_", " ").title())


def prepare_background_data(
    artifacts: Dict[str, Any], df_clean: Optional[pd.DataFrame], max_rows: int = 250
) -> Optional[pd.DataFrame]:
    if "shap_background" in artifacts:
        bg = artifacts["shap_background"]
        if all(c in bg.columns for c in RAW_FEATURES_ORDER):
            return bg[RAW_FEATURES_ORDER].copy()
    if df_clean is not None and all(c in df_clean.columns for c in RAW_FEATURES_ORDER):
        src = df_clean.copy()
        if "bmi_imputed_flag" in src.columns:
            src.loc[src["bmi_imputed_flag"] == 1, "bmi"] = np.nan
        return src[RAW_FEATURES_ORDER].sample(n=min(max_rows, len(src)), random_state=42).reset_index(drop=True)
    return None


def compute_shap_values(
    pipe: Any, x_bg_raw: pd.DataFrame, x_eval_raw: pd.DataFrame, explainer_type: str = "auto"
) -> Tuple[Optional[np.ndarray], Optional[float], str, Optional[str]]:
    try:
        x_bg_t, estimator = transform_features_for_estimator(pipe, x_bg_raw)
        x_ev_t, _ = transform_features_for_estimator(pipe, x_eval_raw)
    except Exception as exc:
        return None, None, "", f"Feature transformation for SHAP failed: {exc}"

    is_linear = explainer_type.lower() == "linear" or hasattr(estimator, "coef_")
    unit = "log-odds" if (is_linear or "xgb" in type(estimator).__name__.lower()) else "probability"

    try:
        import shap

        if is_linear:
            explainer = shap.LinearExplainer(estimator, shap.maskers.Independent(x_bg_t, max_samples=len(x_bg_t)))
        else:
            explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(x_ev_t)
        base = explainer.expected_value
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            sv_arr = sv_arr[:, :, 1]
        return sv_arr, float(np.atleast_1d(base)[-1]), unit, None
    except Exception as exc:
        if is_linear and hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
            coefs = np.asarray(estimator.coef_, dtype=float).ravel()
            if len(coefs) == x_ev_t.shape[1]:
                bg_mean = x_bg_t.mean(axis=0)
                sv_arr = (x_ev_t - bg_mean) * coefs
                base_val = float(np.atleast_1d(estimator.intercept_)[0] + np.dot(bg_mean, coefs))
                return sv_arr, base_val, "log-odds", None
        return None, None, "", f"SHAP explanation unavailable: {exc}"


@st.cache_data(show_spinner=False)
def compute_global_shap_summary(
    _pipe: Any, x_bg_raw: pd.DataFrame, x_eval_raw: pd.DataFrame, feat_names: List[str], explainer_type: str
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str, Optional[str]]:
    sv, _, unit, err = compute_shap_values(_pipe, x_bg_raw, x_eval_raw, explainer_type)
    if err or sv is None:
        return None, None, unit, err
    mean_abs = np.abs(sv).mean(axis=0)
    feat_df = pd.DataFrame({"Feature": feat_names, "MeanAbsSHAP": mean_abs})
    feat_df["Variable"] = feat_df["Feature"].map(map_feature_to_variable)
    feat_df["Label"] = feat_df["Feature"].map(prettify_feature_name)
    feat_df = feat_df.sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)

    var_df = feat_df.groupby("Variable", as_index=False)["MeanAbsSHAP"].sum().sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
    tot = var_df["MeanAbsSHAP"].sum()
    var_df["SharePct"] = (var_df["MeanAbsSHAP"] / tot * 100.0) if tot > 0 else 0.0
    var_df["Label"] = var_df["Variable"].map(prettify_feature_name)
    return feat_df, var_df, unit, None


def get_threshold_values(metadata: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    if not metadata:
        return None, None, None, ""
    thr_f2 = float(metadata["threshold_f2"]) if metadata.get("threshold_f2") is not None else None
    thr_y = float(metadata["threshold_youden"]) if metadata.get("threshold_youden") is not None else None
    thr_act = float(metadata["threshold_active"]) if metadata.get("threshold_active") is not None else (thr_f2 or thr_y)
    crit = str(metadata.get("threshold_criterion", "f2")).upper()
    return thr_act, thr_f2, thr_y, crit


# ==============================================================================
# 5. HERO SECTION & TOP NAVIGATION
# ==============================================================================
def render_hero() -> None:
    render_html(
        f'<div class="hero-fullwidth">'
        f'<div class="hero-scrim"></div>'
        f'<div class="hero-grid">'
        f'<div class="hero-copy">'
        f'<div class="hero-eyebrow">{html_lib.escape(CONTENT["hero_badge"])}</div>'
        f'<h1 class="hero-title-shine">{html_lib.escape(CONTENT["hero_title"])}</h1>'
        f'<div class="hero-subtitle-glow">{html_lib.escape(CONTENT["hero_subtitle"])}</div>'
        f'<p class="hero-desc">{html_lib.escape(CONTENT["hero_desc"])}</p>'
        f'</div>'
        f'<div class="hero-visual">{get_brain_hero_svg()}</div>'
        f'</div>'
        f'</div>'
    )


def render_navigation() -> str:
    """Horizontal navigation with color:inherit on icon so selected icons stay crisp white (never hidden)."""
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
                    "box-shadow": "0 4px 16px rgba(170, 19, 19, 0.05)",
                },
                "icon": {
                    "color": "inherit",
                    "font-size": "16px",
                },
                "nav-link": {
                    "font-family": "Plus Jakarta Sans, sans-serif",
                    "font-size": "0.92rem",
                    "font-weight": "600",
                    "color": TEXT_ACCENT,
                    "border-radius": "10px",
                    "margin": "0 4px",
                    "padding": "10px 14px",
                    "transition": "all 0.22s ease",
                },
                "nav-link-selected": {
                    "background-color": PRIMARY_RED,
                    "color": "#FFFFFF",
                    "font-weight": "700",
                },
            },
        )
    return ""


# ==============================================================================
# 6. PAGE 1: DATA AT A GLANCE
# Exact requested layout:
#   Row 1: (1) Why Early Stroke Risk Awareness Matters + YouTube video
#   Row 2: (4) Four Red KPI Cards (white text, larger icons)
#   Row 3: (2) Dataset Preview + Kaggle context | (3) Clinical Reference Table
#   Row 4: (5) Dataset Cleaning Story (interactive swipe/slider)
#   Row 5: (6) Why KNN (k=10) Was Selected (clean RMSE chart + concise note)
# ==============================================================================
def render_page_data_overview(df: Optional[pd.DataFrame], data_err: Optional[str]) -> None:
    render_html('<div class="page-fade">')

    if df is None:
        st.warning(f"{data_err} Place the cleaned dataset at `data/stroke_clean.xlsx` (sheet `clean_data`).")
        render_html("</div>")
        return

    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_non_stroke = n_total - n_stroke
    pct_stroke = (n_stroke / n_total * 100.0) if n_total else 0.0
    pct_non_stroke = (n_non_stroke / n_total * 100.0) if n_total else 0.0
    n_missing_bmi = int(df["bmi_imputed_flag"].sum()) if "bmi_imputed_flag" in df.columns else 0
    rem_missing = int(df["bmi"].isna().sum()) if "bmi" in df.columns else 0

    # --- (1) Why Early Stroke Risk Awareness Matters + Embedded YouTube Video ---
    aw_l, aw_r = st.columns([1.15, 1], gap="large")
    with aw_l:
        render_html(
            f'<div class="awareness-box anim-d1">'
            f'<div class="section-eyebrow">{html_lib.escape(CONTENT["p1_awareness_eyebrow"])}</div>'
            f'<div class="section-title-grad" style="font-size:1.6rem;margin-bottom:0.55rem;">{html_lib.escape(CONTENT["p1_awareness_title"])}</div>'
            f'<p style="font-size:0.95rem;line-height:1.68;color:{TEXT_PRIMARY};margin:0 0 1rem 0;">{html_lib.escape(CONTENT["p1_awareness_body"])}</p>'
            f'<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">'
            f'<span class="ss-badge ss-badge-red">5,109 Clean Records</span>'
            f'<span class="ss-badge ss-badge-amber">10 Clinical Predictors</span>'
            f'<span class="ss-badge ss-badge-green">SHAP Explainable</span>'
            f'</div>'
            f'</div>'
        )
    with aw_r:
        st.video(YOUTUBE_URL)
        st.caption(CONTENT["p1_awareness_video_caption"])

    st.markdown("<div style='height:1.15rem;'></div>", unsafe_allow_html=True)

    # --- (4) Four Red KPI Cards (White Text + Larger Icons) ---
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    render_red_kpi_card(k1, "Total Patients", f"{n_total:,}", "Cleaned from 5,110 raw records", "patients", "anim-d1")
    render_red_kpi_card(k2, "Stroke Cases", f"{pct_stroke:.2f}%", f"{n_stroke:,} recorded events (minority class)", "stroke", "anim-d2")
    render_red_kpi_card(k3, "Non-Stroke Cases", f"{pct_non_stroke:.2f}%", f"{n_non_stroke:,} patients without stroke", "healthy", "anim-d3")
    render_red_kpi_card(k4, "Missing BMI Handled", f"{n_missing_bmi:,} &rarr; {rem_missing}", "Filled via KNN (k=10), zero leakage", "bmi", "anim-d4")

    st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)

    # --- (2) Dataset Preview + Kaggle Link | (3) Clinical Reference ---
    col_data, col_ref = st.columns([1.15, 1], gap="large")

    with col_data:
        render_section_heading("Dataset Overview & Preview", eyebrow="SOURCE & RECORDS")
        render_html(
            f'<div class="med-card" style="padding:1.05rem 1.25rem;margin-bottom:0.75rem;">'
            f'<p style="font-size:0.89rem;line-height:1.58;color:{TEXT_PRIMARY};margin:0 0 0.85rem 0;">'
            f'{html_lib.escape(CONTENT["p1_dataset_context"])}'
            f'</p>'
            f'<a class="kaggle-btn" href="{KAGGLE_URL}" target="_blank" rel="noopener noreferrer">'
            f'Open Original Dataset on Kaggle &rarr;</a>'
            f'</div>'
        )
        search_q = st.text_input(
            "Search cleaned dataset",
            placeholder="Filter preview (e.g. Self-employed, smokes, Urban, 67)...",
            label_visibility="collapsed",
            key="p1_dataset_search",
        )
        prev_df = df.drop(columns=["stroke_label"], errors="ignore")
        if search_q.strip():
            q = search_q.strip().lower()
            mask = prev_df.astype(str).apply(lambda s: s.str.lower().str.contains(q, regex=False)).any(axis=1)
            prev_df = prev_df[mask]
            st.caption(f"Matched {len(prev_df):,} of {len(df):,} records (displaying first 50).")
        else:
            st.caption(f"Showing first 50 of {len(prev_df):,} cleaned patient rows.")
        render_styled_table(prev_df.head(50), badge_cols=["stroke"], max_height=340, float_decimals=1)

    with col_ref:
        render_section_heading("Clinical Reference", eyebrow="VARIABLE DICTIONARY")
        st.caption("Plain-English descriptions of all attributes in the cleaned dataset.")
        dict_df = pd.DataFrame(
            [
                ("age", "Numeric", "Patient age in years (0.08 to 82.0)."),
                ("avg_glucose_level", "Numeric", "Average blood glucose level (mg/dL)."),
                ("bmi", "Numeric", "Body Mass Index (kg/m^2)."),
                ("gender", "Categorical", "Female or Male (1 'Other' removed)."),
                ("hypertension", "Binary", "High blood pressure history (1 = Yes, 0 = No)."),
                ("heart_disease", "Binary", "Recorded heart condition (1 = Yes, 0 = No)."),
                ("ever_married", "Categorical", "Marital history (Yes / No)."),
                ("work_type", "Categorical", "Private, Self-employed, Govt_job, children, Never_worked."),
                ("residence_type", "Categorical", "Urban or Rural living environment."),
                ("smoking_status", "Categorical", "never smoked, formerly smoked, smokes, or Unknown."),
                ("stroke", "Target", "Outcome: 1 = Stroke occurred, 0 = No Stroke."),
                ("bmi_imputed_flag", "Flag", "1 if BMI was originally missing & KNN-imputed."),
            ],
            columns=["Variable", "Type", "Description"],
        )
        render_styled_table(dict_df, badge_cols=["Type"], max_height=468)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # --- (5) Dataset Cleaning Story (Interactive Swipe / Slider) ---
    render_section_heading(CONTENT["p1_cleaning_title"], CONTENT["p1_cleaning_sub"], eyebrow="DATA QUALITY PIPELINE")
    steps = CONTENT["p1_cleaning_steps"]
    st.session_state.setdefault("cleaning_step_idx", 0)
    st.session_state.setdefault("clean_slider_widget", st.session_state["cleaning_step_idx"])

    def _step_cleaning(delta: int) -> None:
        nxt = min(len(steps) - 1, max(0, st.session_state["cleaning_step_idx"] + delta))
        st.session_state["cleaning_step_idx"] = nxt
        st.session_state["clean_slider_widget"] = nxt

    def _sync_slider() -> None:
        st.session_state["cleaning_step_idx"] = int(st.session_state["clean_slider_widget"])

    step_labels = [f"{s['step']}  -  {s['title']}" for s in steps]
    nav_l, nav_mid, nav_r = st.columns([1, 4, 1], gap="small")
    with nav_l:
        st.button(
            "Previous Step",
            type="secondary",
            use_container_width=True,
            disabled=st.session_state["cleaning_step_idx"] <= 0,
            on_click=_step_cleaning,
            args=(-1,),
            key="clean_prev",
        )
    with nav_mid:
        st.select_slider(
            "Slide to explore cleaning steps",
            options=list(range(len(steps))),
            format_func=lambda i: step_labels[i],
            label_visibility="collapsed",
            on_change=_sync_slider,
            key="clean_slider_widget",
        )
    with nav_r:
        st.button(
            "Next Step",
            type="primary",
            use_container_width=True,
            disabled=st.session_state["cleaning_step_idx"] >= len(steps) - 1,
            on_click=_step_cleaning,
            args=(1,),
            key="clean_next",
        )

    cur_idx = int(st.session_state["cleaning_step_idx"])
    cur = steps[cur_idx]
    st.progress((cur_idx + 1) / len(steps))
    render_html(
        f'<div class="stage-spotlight">'
        f'<span class="stage-pill">Step {cur["step"]} of 0{len(steps)}</span>'
        f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.22rem;font-weight:700;color:{TEXT_PRIMARY};margin-bottom:0.25rem;">'
        f'{html_lib.escape(cur["title"])}  -  <span style="color:{PRIMARY_RED};">{html_lib.escape(cur["highlight"])}</span>'
        f'</div>'
        f'<p style="font-size:0.92rem;color:{TEXT_SECONDARY};margin:0;line-height:1.55;">{html_lib.escape(cur["detail"])}</p>'
        f'</div>'
    )

    # --- (6) Why KNN (k=10) Was Selected (Clean Chart + Concise Note) ---
    render_section_heading(CONTENT["p1_knn_title"], eyebrow="IMPUTATION BENCHMARK")
    rmse_df = load_imputation_rmse()
    c_bar, c_txt = st.columns([1.45, 1], gap="large")
    with c_bar:
        plot_rmse = rmse_df.sort_values("RMSE", ascending=False).reset_index(drop=True)
        min_rmse = float(plot_rmse["RMSE"].min())
        colors = [PRIMARY_RED if abs(v - min_rmse) < 1e-6 else "#E8BABA" for v in plot_rmse["RMSE"]]
        labels_txt = [f"{v:.3f}  (Lowest Error)" if abs(v - min_rmse) < 1e-6 else f"{v:.3f}" for v in plot_rmse["RMSE"]]
        fig_rmse = go.Figure(
            go.Bar(
                y=plot_rmse["Method"],
                x=plot_rmse["RMSE"],
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=labels_txt,
                textposition="outside",
                textfont=dict(size=12, color=TEXT_PRIMARY, family="Inter"),
                hovertemplate="<b>%{y}</b><br>Holdout RMSE: %{x:.3f} kg/m&sup2;<extra></extra>",
            )
        )
        fig_rmse.update_layout(
            title="BMI Imputation Error (10% Holdout RMSE)",
            xaxis_title="RMSE (kg/m^2  -  Lower Is Better)",
            yaxis_title="",
            xaxis_range=[0, float(plot_rmse["RMSE"].max()) * 1.38],
        )
        fig_rmse.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
        fig_rmse.update_yaxes(showgrid=False)
        st.plotly_chart(style_plotly(fig_rmse, height=280, show_legend=False), use_container_width=True)

    with c_txt:
        render_html(
            f'<div class="med-card" style="height:100%;display:flex;flex-direction:column;justify-content:center;">'
            f'<div style="font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;letter-spacing:0.6px;margin-bottom:0.35rem;">Takeaway</div>'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.15rem;font-weight:700;color:{TEXT_PRIMARY};margin-bottom:0.45rem;">'
            f'KNN (k=10) Wins with RMSE {min_rmse:.3f}</div>'
            f'<p style="font-size:0.9rem;line-height:1.6;color:{TEXT_SECONDARY};margin:0;">{html_lib.escape(CONTENT["p1_knn_summary"])}</p>'
            f'</div>'
        )

    render_html("</div>")


# ==============================================================================
# 7. PAGE 2: EXPLORING THE PATTERNS (ANIMATED, CURATED EDA + 2x2 TAKEAWAYS)
# ==============================================================================
def reset_eda_filters(smoke_defaults: List[str], work_defaults: List[str]) -> None:
    st.session_state["eda_age"] = (0, 82)
    st.session_state["eda_gender"] = ["Female", "Male"]
    st.session_state["eda_hyp"] = "All"
    st.session_state["eda_heart"] = "All"
    st.session_state["eda_smoke"] = smoke_defaults
    st.session_state["eda_work"] = work_defaults


def build_animated_age_progression_fig(dff: pd.DataFrame) -> go.Figure:
    """Interactive animated Plotly bar chart showing stroke risk climbing step-by-step across age brackets."""
    bins = [0, 30, 45, 60, 75, 120]
    labels = ["< 30", "30-44", "45-59", "60-74", "75+"]
    age_grp = pd.cut(dff["age"], bins=bins, labels=labels, right=False)
    ar = dff.assign(age_group=age_grp).groupby("age_group", observed=False)["stroke"].agg(["mean", "count"]).reset_index()
    ar["rate_pct"] = ar["mean"].fillna(0.0) * 100.0
    ymax = max(float(ar["rate_pct"].max()) * 1.32, 6.0)

    # Full chart visible immediately, plus Play animation that reveals age risk rising progressively
    bar_colors = ["#E8BABA", "#D98A8A", "#C85A5A", "#B93232", PRIMARY_RED]
    frames = []
    for k in range(1, len(labels) + 1):
        y_step = [float(ar["rate_pct"].iloc[i]) if i < k else 0.0 for i in range(len(labels))]
        t_step = [f"{ar['rate_pct'].iloc[i]:.1f}%<br>(n={int(ar['count'].iloc[i])})" if i < k else "" for i in range(len(labels))]
        frames.append(go.Frame(data=[go.Bar(x=labels, y=y_step, text=t_step, marker_color=bar_colors)], name=labels[k - 1]))

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=ar["rate_pct"],
                marker_color=bar_colors,
                text=[f"{r:.1f}%<br>(n={int(c)})" for r, c in zip(ar["rate_pct"], ar["count"])],
                textposition="outside",
                hovertemplate="<b>Age %{x}</b><br>Stroke Rate: %{y:.2f}%<extra></extra>",
            )
        ],
        frames=frames,
    )
    fig.update_layout(
        title="Stroke Rate Escalation Across Age Groups",
        xaxis_title="Age Bracket (Years)",
        yaxis_title="Observed Stroke Rate (%)",
        yaxis_range=[0, ymax],
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.99,
                y=1.18,
                xanchor="right",
                showactive=False,
                bgcolor="#FFF5F5",
                bordercolor=BORDER_SOFT,
                font=dict(size=11, color=PRIMARY_RED),
                buttons=[
                    dict(
                        label="Animate Progression",
                        method="animate",
                        args=[None, {"frame": {"duration": 420, "redraw": True}, "fromcurrent": False, "transition": {"duration": 260}}],
                    )
                ],
            )
        ],
    )
    return style_plotly(fig, height=370, show_legend=False)


def render_page_eda(df: Optional[pd.DataFrame], data_err: Optional[str]) -> None:
    render_html('<div class="page-fade">')

    if df is None:
        st.warning(f"{data_err} Exploratory visuals require `data/stroke_clean.xlsx`.")
        render_html("</div>")
        return

    all_smoke = sorted(df["smoking_status"].dropna().unique().tolist())
    all_work = sorted(df["work_type"].dropna().unique().tolist())

    st.session_state.setdefault("eda_age", (0, 82))
    st.session_state.setdefault("eda_gender", ["Female", "Male"])
    st.session_state.setdefault("eda_hyp", "All")
    st.session_state.setdefault("eda_heart", "All")
    st.session_state.setdefault("eda_smoke", all_smoke)
    st.session_state.setdefault("eda_work", all_work)

    render_section_heading(
        "Interactive Cohort Filter Panel",
        "Slice the population below - every visualization and key takeaway card updates immediately.",
        eyebrow="EXPLORE THE DATA",
    )

    with st.container(border=True):
        g1, g2, g3 = st.columns([1.15, 1, 1.3], gap="large")
        with g1:
            render_html(f'<div style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Demographics</div>')
            age_range = st.slider("Age Range (Years)", 0, 82, key="eda_age")
            sel_gender = st.multiselect("Gender", ["Female", "Male"], key="eda_gender")
        with g2:
            render_html(f'<div style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Clinical History</div>')
            sel_hyp = st.selectbox("Hypertension", ["All", "Yes (1)", "No (0)"], key="eda_hyp")
            sel_heart = st.selectbox("Heart Disease", ["All", "Yes (1)", "No (0)"], key="eda_heart")
        with g3:
            render_html(f'<div style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Lifestyle & Employment</div>')
            sel_smoke = st.multiselect("Smoking Status", all_smoke, key="eda_smoke")
            sel_work = st.multiselect("Work Type", all_work, key="eda_work")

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

        act_l, act_r = st.columns([3.5, 1])
        with act_l:
            if not dff.empty:
                st.caption(
                    f"Active cohort: **{len(dff):,} patients** ({len(dff)/len(df)*100:.1f}%) | "
                    f"**{int(dff['stroke'].sum()):,} strokes** (**{dff['stroke'].mean()*100:.2f}%** prevalence)."
                )
        with act_r:
            st.button("Reset All Filters", type="secondary", use_container_width=True, on_click=reset_eda_filters, args=(all_smoke, all_work))

    if dff.empty:
        st.warning("No patients match the current filters. Adjust filters or click Reset All Filters.")
        render_html("</div>")
        return

    # --- SECTION 1: Outcome Balance & Animated Age Progression ---
    render_section_heading("Outcome Imbalance & Age Progression", eyebrow="CORE SIGNALS")
    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        cls_counts = dff["stroke_label"].value_counts().reset_index()
        cls_counts.columns = ["Outcome", "Patients"]
        fig_donut = px.pie(
            cls_counts,
            names="Outcome",
            values="Patients",
            hole=0.62,
            color="Outcome",
            color_discrete_map={"No Stroke": SLATE_LIGHT, "Stroke": PRIMARY_RED},
            title="Stroke vs. Non-Stroke Split",
        )
        fig_donut.update_traces(textinfo="percent+label", hovertemplate="<b>%{label}</b><br>%{value:,} patients (%{percent})<extra></extra>")
        fig_donut.add_annotation(
            text=f"<b>{dff['stroke'].mean()*100:.2f}%</b><br><span style='font-size:11px'>Stroke</span>",
            x=0.5,
            y=0.5,
            font=dict(size=17, color=PRIMARY_RED),
            showarrow=False,
        )
        st.plotly_chart(style_plotly(fig_donut, height=370), use_container_width=True)
        render_short_interpretation(
            f"Only {dff['stroke'].mean()*100:.2f}% ({int(dff['stroke'].sum()):,}) of patients in this slice experienced a stroke.",
            "Severe imbalance makes raw accuracy misleading - Recall and PR-AUC are essential.",
        )

    with c2:
        st.plotly_chart(build_animated_age_progression_fig(dff), use_container_width=True)
        med_a1 = dff.loc[dff["stroke"] == 1, "age"].median() if (dff["stroke"] == 1).any() else np.nan
        med_a0 = dff.loc[dff["stroke"] == 0, "age"].median() if (dff["stroke"] == 0).any() else np.nan
        render_short_interpretation(
            (
                f"Stroke incidence rises sharply past age 60 (median {med_a1:.0f} yrs vs. {med_a0:.0f} yrs for non-stroke)."
                if pd.notna(med_a1) and pd.notna(med_a0)
                else "Click 'Animate Progression' to watch stroke prevalence climb across age groups."
            ),
            "Age is the strongest single separator in this dataset.",
        )

    # --- SECTION 2: Curated Interactive Deep-Dive Tabs (keeps page clean & engaging!) ---
    render_section_heading(
        "Focused Clinical Comparisons",
        "Switch views to explore metabolic markers, cardiovascular history, lifestyle subgroups, and feature correlations without endless scrolling.",
        eyebrow="INTERACTIVE DEEP DIVE",
    )

    tab_met, tab_cardio, tab_life, tab_corr = st.tabs(
        ["Glucose & BMI", "Cardiovascular History", "Lifestyle & Demographics", "Correlation & Imputation"]
    )

    with tab_met:
        met_pick = st.radio(
            "Select measurement:",
            ["Average Glucose Level (mg/dL)", "Body Mass Index  -  BMI (kg/m^2)"],
            horizontal=True,
            key="eda_met_pick",
        )
        mcol = "avg_glucose_level" if "Glucose" in met_pick else "bmi"
        ml, mr = st.columns([1.25, 1], gap="large")
        with ml:
            fig_h = px.histogram(
                dff,
                x=mcol,
                color="stroke_label",
                barmode="overlay",
                histnorm="probability density",
                nbins=32,
                color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
                opacity=0.68,
                title=f"{met_pick} Density by Outcome",
                labels={mcol: met_pick, "stroke_label": ""},
            )
            st.plotly_chart(style_plotly(fig_h, height=345), use_container_width=True)
        with mr:
            fig_v = px.violin(
                dff,
                x="stroke_label",
                y=mcol,
                color="stroke_label",
                box=True,
                color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
                title=f"{met_pick} Spread (Violin + Box)",
                labels={"stroke_label": "", mcol: met_pick},
            )
            st.plotly_chart(style_plotly(fig_v, height=345, show_legend=False), use_container_width=True)

        m1 = dff.loc[dff["stroke"] == 1, mcol].median() if (dff["stroke"] == 1).any() else np.nan
        m0 = dff.loc[dff["stroke"] == 0, mcol].median() if (dff["stroke"] == 0).any() else np.nan
        render_short_interpretation(
            f"Stroke median is {m1:.1f} vs. {m0:.1f} in non-stroke patients." if pd.notna(m1) and pd.notna(m0) else "One outcome group present.",
            "High blood glucose (>180 mg/dL) shows a clear stroke cluster; BMI overlaps much more heavily.",
        )

    with tab_cardio:
        comorb = np.select(
            [
                (dff["hypertension"] == 1) & (dff["heart_disease"] == 1),
                (dff["hypertension"] == 1) & (dff["heart_disease"] == 0),
                (dff["hypertension"] == 0) & (dff["heart_disease"] == 1),
            ],
            ["Both Conditions", "Hypertension Only", "Heart Disease Only"],
            default="Neither Condition",
        )
        cdf = dff.assign(profile=comorb).groupby("profile")["stroke"].agg(["mean", "count"]).reset_index()
        cdf["rate_pct"] = cdf["mean"] * 100.0
        cdf = cdf.sort_values("rate_pct", ascending=True)
        fig_cm = px.bar(
            cdf,
            x="rate_pct",
            y="profile",
            orientation="h",
            text=cdf.apply(lambda r: f"{r['rate_pct']:.1f}%  (n={int(r['count'])})", axis=1),
            title="Observed Stroke Rate by Cardiovascular Comorbidities",
            labels={"rate_pct": "Stroke Rate (%)", "profile": ""},
        )
        fig_cm.update_traces(marker_color=PRIMARY_RED, textposition="outside")
        fig_cm.update_xaxes(range=[0, max(float(cdf["rate_pct"].max()) * 1.32, 8.0)])
        st.plotly_chart(style_plotly(fig_cm, height=350, show_legend=False), use_container_width=True)
        render_short_interpretation(
            "Hypertension and heart disease each triple to quadruple observed stroke rates compared to having neither.",
            "These comorbidities strongly flag elevated risk, though they also co-occur with older age.",
        )

    with tab_life:
        cat_map = {
            "Smoking Status": "smoking_status",
            "Work Type": "work_type",
            "Marital History": "ever_married",
            "Residence Type": "residence_type",
            "Gender": "gender",
        }
        chosen = st.selectbox("Group by:", list(cat_map.keys()), key="eda_cat_pick")
        ccol = cat_map[chosen]
        cat_df = dff.groupby(ccol)["stroke"].agg(["mean", "count"]).reset_index()
        cat_df["rate_pct"] = cat_df["mean"] * 100.0
        cat_df[ccol] = cat_df[ccol].astype(str)
        cat_df = cat_df.sort_values("rate_pct", ascending=True)
        fig_cat = px.bar(
            cat_df,
            x="rate_pct",
            y=ccol,
            orientation="h",
            text=cat_df.apply(lambda r: f"{r['rate_pct']:.2f}%  (n={int(r['count'])})", axis=1),
            title=f"Observed Stroke Rate by {chosen}",
            labels={"rate_pct": "Stroke Rate (%)", ccol: ""},
        )
        fig_cat.update_traces(marker_color=TEXT_ACCENT, textposition="outside")
        fig_cat.update_xaxes(range=[0, max(float(cat_df["rate_pct"].max()) * 1.32, 5.0)])
        st.plotly_chart(style_plotly(fig_cat, height=340, show_legend=False), use_container_width=True)
        render_short_interpretation(
            "Self-employed, ever-married, and former smokers show higher raw rates; Gender and Residence differ little.",
            "Observed associations reflect age confounding (e.g., married/self-employed cohorts are older), not direct causation.",
        )

    with tab_corr:
        cl, cr = st.columns(2, gap="large")
        with cl:
            ccols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
            clabs = ["Age", "Glucose", "BMI", "Hypertension", "Heart Dis.", "Stroke"]
            cmat = dff[ccols].corr(method="spearman").round(2)
            cmat.index, cmat.columns = clabs, clabs
            fig_cr = px.imshow(
                cmat,
                text_auto=True,
                color_continuous_scale=["#3B82F6", "#FFFFFF", PRIMARY_RED],
                zmin=-1,
                zmax=1,
                aspect="auto",
                title="Spearman Rank Correlation Matrix",
            )
            st.plotly_chart(style_plotly(fig_cr, height=360, show_legend=False), use_container_width=True)
        with cr:
            if "bmi_imputed_flag" in dff.columns and (dff["bmi_imputed_flag"] == 0).sum() > 5 and len(dff) > 5:
                b_obs = dff.loc[dff["bmi_imputed_flag"] == 0, "bmi"].dropna()
                b_all = dff["bmi"].dropna()
                xg = np.linspace(max(10.0, float(b_all.min()) - 2), min(68.0, float(b_all.max()) + 2), 220)
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(x=xg, y=stats.gaussian_kde(b_obs)(xg), mode="lines", name="Observed BMI", line=dict(color=SLATE_NEUTRAL, width=2.4)))
                fig_k.add_trace(go.Scatter(x=xg, y=stats.gaussian_kde(b_all)(xg), mode="lines", name="After KNN Imputation", line=dict(color=PRIMARY_RED, width=2.5, dash="dash")))
                fig_k.update_layout(title="BMI Distribution Before vs. After Imputation", xaxis_title="BMI (kg/m^2)", yaxis_title="Density")
                st.plotly_chart(style_plotly(fig_k, height=360), use_container_width=True)
            else:
                st.info("Not enough observed BMI rows in this slice to plot density.")
        render_short_interpretation(
            "Age correlates positively with most risk factors, and KNN imputation preserved the natural BMI curve.",
            "Collinearity with age explains why multivariate modeling and SHAP are needed beyond single-variable charts.",
        )

    # --- SECTION 3: KEY TAKEAWAYS IN 2x2 KPI CARD GRID WITH ILLUSTRATIONS ---
    render_section_heading("Key Takeaways", "Four clinical highlights dynamically computed from your active cohort filter.", eyebrow="SUMMARY")

    rate_all = dff["stroke"].mean() * 100.0
    hyp_r = dff.loc[dff["hypertension"] == 1, "stroke"].mean() * 100.0 if (dff["hypertension"] == 1).any() else np.nan
    hd_r = dff.loc[dff["heart_disease"] == 1, "stroke"].mean() * 100.0 if (dff["heart_disease"] == 1).any() else np.nan
    g1_med = dff.loc[dff["stroke"] == 1, "avg_glucose_level"].median() if (dff["stroke"] == 1).any() else np.nan
    g0_med = dff.loc[dff["stroke"] == 0, "avg_glucose_level"].median() if (dff["stroke"] == 0).any() else np.nan

    takeaways = [
        (
            "imbalance",
            f"{rate_all:.2f}% Stroke Rate",
            "Severe Class Imbalance",
            f"{int(dff['stroke'].sum()):,} stroke cases out of {len(dff):,} filtered patients - Recall & PR-AUC beat accuracy.",
        ),
        (
            "age",
            f"{med_a1:.0f} vs {med_a0:.0f} yrs" if pd.notna(med_a1) and pd.notna(med_a0) else "Age Signal",
            "Age Leads Every Pattern",
            "Median age jumps sharply among stroke cases, making age the primary baseline driver.",
        ),
        (
            "heart",
            f"{hd_r:.1f}% | {hyp_r:.1f}%" if pd.notna(hd_r) and pd.notna(hyp_r) else "Comorbidities",
            "Heart Disease & Hypertension",
            "Stroke rates spike sharply when cardiovascular conditions are present (Heart Dis. | Hypertension).",
        ),
        (
            "glucose",
            f"{g1_med:.1f} vs {g0_med:.1f} mg/dL" if pd.notna(g1_med) and pd.notna(g0_med) else "Glucose Shift",
            "Elevated Glucose Tail",
            "Stroke patients show higher median blood sugar, while Gender & Residence show minimal gaps.",
        ),
    ]

    row_top = st.columns(2, gap="medium")
    row_bot = st.columns(2, gap="medium")
    slots = [row_top[0], row_top[1], row_bot[0], row_bot[1]]
    for slot, (icon_k, stat_v, t_title, t_desc) in zip(slots, takeaways):
        render_html(
            f'<div class="takeaway-card">'
            f'<div class="takeaway-icon">{get_white_icon_svg(icon_k, size=26)}</div>'
            f'<div>'
            f'<div class="takeaway-stat">{html_lib.escape(stat_v)}</div>'
            f'<div class="takeaway-title">{html_lib.escape(t_title)}</div>'
            f'<p class="takeaway-desc">{html_lib.escape(t_desc)}</p>'
            f'</div>'
            f'</div>',
            target=slot,
        )

    render_html("</div>")


# ==============================================================================
# 8. PAGE 3: BEHIND THE PREDICTION (CLEAN STORYTELLING, NO A/B/C REPORT HEADERS)
# ==============================================================================
def render_page_model_insights(
    df_clean: Optional[pd.DataFrame],
    artifacts: Dict[str, Any],
    pipe: Optional[Any],
    pipe_err: Optional[str],
) -> None:
    render_html('<div class="page-fade">')

    metadata = artifacts.get("metadata")
    cv_df = artifacts.get("cv_results")
    filter_df = artifacts.get("filter_selection")
    oof_df = artifacts.get("oof_predictions")
    test_df = artifacts.get("test_predictions")
    thr_all_df = artifacts.get("thr_all_models")

    if artifacts.get("missing"):
        miss = ", ".join(f"`artifacts/{m}`" for m in artifacts["missing"])
        st.warning(f"Missing modeling artifacts ({miss}). Dependent sections are disabled safely.")

    # --- 1. Interactive Single-Stage Model Journey (Shows ONLY clicked stage!) ---
    render_section_heading(
        "How the Model Was Built",
        "Click any step in the pipeline to inspect what happens at that stage.",
        eyebrow="VALIDATION WORKFLOW",
    )

    stages = CONTENT["p3_stages"]
    st.session_state.setdefault("journey_stage_idx", 2)

    btn_cols = st.columns(len(stages), gap="small")
    for idx, stg in enumerate(stages):
        is_active = st.session_state["journey_stage_idx"] == idx
        if btn_cols[idx].button(
            stg["short"],
            type="primary" if is_active else "secondary",
            use_container_width=True,
            key=f"journey_btn_{idx}",
        ):
            st.session_state["journey_stage_idx"] = idx
            st.rerun()

    cur_i = st.session_state["journey_stage_idx"]
    cur_s = stages[cur_i]
    st.progress((cur_i + 1) / len(stages))

    # ONLY render the active selected stage card below the progress line
    render_html(
        f'<div class="stage-spotlight">'
        f'<span class="stage-pill">Stage 0{cur_i + 1} &bull; {html_lib.escape(cur_s["tag"])}</span>'
        f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.25rem;font-weight:700;color:{TEXT_PRIMARY};margin-bottom:0.35rem;">'
        f'{html_lib.escape(cur_s["title"])}</div>'
        f'<p style="font-size:0.93rem;color:{TEXT_PRIMARY};line-height:1.58;margin:0 0 0.65rem 0;">{html_lib.escape(cur_s["summary"])}</p>'
        f'<ul style="margin:0;padding-left:1.2rem;font-size:0.87rem;color:{TEXT_SECONDARY};line-height:1.55;">'
        f'<li>{html_lib.escape(cur_s["bullet_1"])}</li>'
        f'<li>{html_lib.escape(cur_s["bullet_2"])}</li>'
        f'</ul>'
        f'</div>'
    )

    # --- 2. Model Comparison & Feature Screening (Cross-Validation Split) ---
    render_section_heading(
        "Comparing Models & Imbalance Strategies",
        "Every algorithm was benchmarked across three imbalance strategies on 10 stratified folds.",
        eyebrow="MODEL BENCHMARK",
    )
    render_html('<span class="split-badge split-cv">Training Split  -  Stratified 10-Fold Cross-Validation</span>')

    if filter_df is not None:
        with st.expander("View Feature Screening Results (Filter Tests & Mutual Information)", expanded=False):
            var_col = find_column(filter_df, ["variabel", "variable", "feature", "fitur"])
            padj_col = find_column(filter_df, ["p_adj_bh", "p_adj", "p_value"])
            mi_col = find_column(filter_df, ["mutual_info", "mi"])
            if var_col and padj_col and mi_col:
                fp_df = filter_df.copy()
                fp_df["neg_log_p"] = -np.log10(pd.to_numeric(fp_df[padj_col], errors="coerce").clip(lower=1e-300))
                fp_df["Sig"] = np.where(pd.to_numeric(fp_df[padj_col], errors="coerce") < 0.05, "Significant", "Not Significant")
                fc1, fc2 = st.columns(2, gap="large")
                with fc1:
                    s_df = fp_df.sort_values("neg_log_p", ascending=True)
                    fig_f1 = px.bar(
                        s_df,
                        x="neg_log_p",
                        y=var_col,
                        orientation="h",
                        color="Sig",
                        color_discrete_map={"Significant": PRIMARY_RED, "Not Significant": SLATE_LIGHT},
                        title="Univariate Significance (-log10 BH p-value)",
                        labels={"neg_log_p": "-log10(p-adj)", var_col: "", "Sig": ""},
                    )
                    fig_f1.add_vline(x=-np.log10(0.05), line_dash="dash", line_color=TEXT_PRIMARY)
                    st.plotly_chart(style_plotly(fig_f1, height=330), use_container_width=True)
                with fc2:
                    m_df = fp_df.sort_values(mi_col, ascending=True)
                    fig_f2 = px.bar(
                        m_df,
                        x=mi_col,
                        y=var_col,
                        orientation="h",
                        title="Mutual Information with Stroke",
                        labels={mi_col: "Mutual Information", var_col: ""},
                    )
                    fig_f2.update_traces(marker_color=TEXT_ACCENT)
                    st.plotly_chart(style_plotly(fig_f2, height=330, show_legend=False), use_container_width=True)
            sig_c = find_column(filter_df, ["signifikan_(adj<0.05)", "signifikan", "significant"])
            render_styled_table(filter_df, badge_cols=[sig_c] if sig_c else [], max_height=310, float_decimals=4)

    if cv_df is not None:
        m_col = find_column(cv_df, ["model", "algorithm"])
        s_col = find_column(cv_df, ["skenario", "scenario", "imbalance"])
        pr_col = find_column(cv_df, ["pr_auc", "average_precision"])
        roc_col = find_column(cv_df, ["roc_auc", "auc"])

        best_m = metadata.get("best_model") if metadata else None
        best_s = metadata.get("best_scenario") if metadata else None

        # Clear visual highlight of the winning model & accuracy trap
        if best_m and best_s and m_col and s_col:
            b_rows = cv_df[(cv_df[m_col] == best_m) & (cv_df[s_col] == best_s)]
            pr_v = f"{float(b_rows[pr_col].iloc[0]):.3f}" if (not b_rows.empty and pr_col) else "N/A"
            roc_v = f"{float(b_rows[roc_col].iloc[0]):.3f}" if (not b_rows.empty and roc_col) else "N/A"
            h1, h2 = st.columns([1.2, 1], gap="medium")
            render_html(
                f'<div class="kpi-red-card" style="padding:1.1rem 1.3rem;">'
                f'<div class="kpi-red-label">WINNING PIPELINE (10-FOLD CV)</div>'
                f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.35rem;font-weight:800;color:#FFFFFF;margin-bottom:0.3rem;">'
                f'{html_lib.escape(str(best_m))} + {html_lib.escape(str(best_s))}</div>'
                f'<div style="font-size:0.88rem;color:#FFE4E4;">PR-AUC: <b>{pr_v}</b> &nbsp;|&nbsp; ROC-AUC: <b>{roc_v}</b> &nbsp;|&nbsp; Outperformed SMOTENC across all algorithms</div>'
                f'</div>',
                target=h1,
            )
            render_html(
                f'<div class="med-card" style="height:100%;border-left:5px solid {MOD_RISK};margin-bottom:0;">'
                f'<div style="font-size:0.76rem;font-weight:700;color:#B45309;text-transform:uppercase;margin-bottom:0.25rem;">Why Accuracy Alone Is a Trap</div>'
                f'<p style="font-size:0.88rem;line-height:1.55;color:{TEXT_PRIMARY};margin:0;">Unadjusted baseline models show <b>~95% accuracy</b> at the default 0.50 cutoff while recording <b>0.0% Sensitivity</b> - missing every single stroke case.</p>'
                f'</div>',
                target=h2,
            )
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        if m_col and s_col and pr_col and roc_col:
            c_hm1, c_hm2 = st.columns(2, gap="large")
            for slot, metric_c, ttl in [
                (c_hm1, pr_col, "PR-AUC Heatmap (Primary Selection Metric)"),
                (c_hm2, roc_col, "ROC-AUC Heatmap (Ranking Separation)"),
            ]:
                piv = cv_df.pivot(index=m_col, columns=s_col, values=metric_c)
                fig_hm = px.imshow(
                    piv,
                    text_auto=".3f",
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    aspect="auto",
                    title=ttl,
                    labels=dict(x="Strategy", y="Model", color=metric_c.upper()),
                )
                slot.plotly_chart(style_plotly(fig_hm, height=300, show_legend=False), use_container_width=True)

        # Styled CV Comparison Table with winner row highlighted
        win_idxs = (
            [i for i, r in cv_df.iterrows() if str(r[m_col]) == str(best_m) and str(r[s_col]) == str(best_s)]
            if (best_m and best_s and m_col and s_col)
            else []
        )
        render_styled_table(cv_df, highlight_rows=win_idxs, badge_cols=[s_col] if s_col else [], max_height=340, float_decimals=4)

        with st.expander("Metric Guide in Plain English", expanded=False):
            st.markdown(
                "- **Recall (Sensitivity):** Share of actual stroke cases caught (minimizes missed patients).\n"
                "- **Specificity:** Share of healthy patients correctly cleared (limits false alarms).\n"
                "- **Precision:** Share of flagged patients who truly had a stroke.\n"
                "- **F2-Score:** Emphasizes Recall 4x over Precision - ideal for medical screening.\n"
                "- **PR-AUC vs. ROC-AUC:** PR-AUC focuses on rare stroke cases (random baseline = 0.049), while ROC-AUC measures overall ranking separation."
            )
    else:
        st.warning("`artifacts/cv_results.csv` is missing.")

    # --- 3. Choosing the Screening Cutoff (thr_all_models.csv & oof_predictions.csv) ---
    render_section_heading(
        "Choosing the Screening Cutoff",
        "Tuning the probability threshold shifts the balance between catching strokes and limiting false alarms.",
        eyebrow="THRESHOLD SELECTION",
    )
    render_html('<span class="split-badge split-oof">Training Out-of-Fold (OOF) Predictions</span>')

    thr_active, thr_f2, thr_youden, thr_crit = get_threshold_values(metadata)
    if thr_active is not None:
        tc1, tc2, tc3 = st.columns(3, gap="medium")
        render_white_metric_card(tc1, "Active Screening Threshold", f"{thr_active:.2f}", f"Criterion: {thr_crit or 'F2'}", PRIMARY_RED)
        render_white_metric_card(tc2, "Optimal F2 Threshold", f"{thr_f2:.2f}" if thr_f2 is not None else "N/A", "Prioritizes catching stroke cases", HIGH_RISK)
        render_white_metric_card(tc3, "Youden's J Threshold", f"{thr_youden:.2f}" if thr_youden is not None else "N/A", "Balances Sensitivity & Specificity", LOW_RISK)
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    if thr_all_df is not None:
        tm_col = find_column(thr_all_df, ["model", "algorithm"])
        ts_col = find_column(thr_all_df, ["skenario", "scenario", "imbalance"])
        s50_col = find_column(thr_all_df, ["sens@0.50", "sensitivity@0.50", "recall@0.50"])
        sopt_col = find_column(thr_all_df, ["sens@opt", "sensitivity@opt", "recall@opt"])
        thropt_col = find_column(thr_all_df, ["thr_f2_opt", "thr_opt", "optimal_threshold", "threshold"])

        if tm_col and ts_col and s50_col and sopt_col:
            tp_df = thr_all_df.copy()
            tp_df["Label"] = tp_df[tm_col].astype(str) + " | " + tp_df[ts_col].astype(str)
            fig_t = go.Figure()
            fig_t.add_trace(go.Bar(name="Default 0.50", x=tp_df["Label"], y=tp_df[s50_col], marker_color=SLATE_LIGHT, text=[f"{v:.2f}" for v in tp_df[s50_col]], textposition="outside"))
            fig_t.add_trace(
                go.Bar(
                    name="Optimal F2 Cutoff",
                    x=tp_df["Label"],
                    y=tp_df[sopt_col],
                    marker_color=PRIMARY_RED,
                    text=[f"{v:.2f}" + (f" (t={t:.2f})" if thropt_col else "") for v, t in zip(tp_df[sopt_col], tp_df[thropt_col] if thropt_col else [0] * len(tp_df))],
                    textposition="outside",
                )
            )
            fig_t.update_layout(barmode="group", title="Sensitivity Gain After Threshold Optimization (All Models)", yaxis_title="Sensitivity (Recall)", yaxis_range=[0, 1.15])
            fig_t.update_xaxes(tickangle=-22)
            st.plotly_chart(style_plotly(fig_t, height=350), use_container_width=True)

        with st.expander("View Full Threshold Table Across All Models", expanded=False):
            render_styled_table(thr_all_df, badge_cols=[ts_col] if ts_col else [], max_height=310, float_decimals=3)

    if oof_df is not None:
        yo_col, po_col, _ = inspect_prediction_df(oof_df)
        if yo_col and po_col:
            def_sl = thr_active if (thr_active is not None and 0.05 <= thr_active <= 0.90) else 0.50
            sim_thr = st.slider(
                "Interactive OOF Cutoff Simulator (move to see Sensitivity vs. Specificity trade-off):",
                0.05,
                0.90,
                float(round(def_sl, 2)),
                0.01,
                key="oof_thr_slider",
            )
            om = compute_binary_metrics(oof_df[yo_col].values, oof_df[po_col].values, sim_thr)
            m1, m2, m3, m4 = st.columns(4, gap="small")
            render_white_metric_card(m1, "OOF Sensitivity", f"{om['sensitivity']*100:.1f}%", f"TP={om['tp']} | FN={om['fn']}", PRIMARY_RED)
            render_white_metric_card(m2, "OOF Specificity", f"{om['specificity']*100:.1f}%", f"TN={om['tn']} | FP={om['fp']}", LOW_RISK)
            render_white_metric_card(m3, "OOF F2-Score", f"{om['f2']:.3f}", f"Youden J = {om['youden_j']:.3f}", TEXT_ACCENT)
            render_white_metric_card(m4, "OOF Precision", f"{om['precision']*100:.1f}%", f"Cutoff = {sim_thr:.2f}", MOD_RISK)

            grid_t = np.round(np.arange(0.05, 0.91, 0.02), 2)
            sw_df = pd.DataFrame([{"thr": t, **compute_binary_metrics(oof_df[yo_col].values, oof_df[po_col].values, t)} for t in grid_t])
            oc1, oc2 = st.columns([1.4, 1], gap="large")
            with oc1:
                fig_sw = go.Figure()
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["sensitivity"], mode="lines", name="Sensitivity", line=dict(color=PRIMARY_RED, width=2.6)))
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["specificity"], mode="lines", name="Specificity", line=dict(color=LOW_RISK, width=2.6)))
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["f2"], mode="lines", name="F2-Score", line=dict(color=MOD_RISK, width=2.2, dash="dot")))
                fig_sw.add_vline(x=sim_thr, line_dash="dash", line_color=TEXT_PRIMARY)
                fig_sw.update_layout(title="OOF Trade-Off Across Thresholds", xaxis_title="Threshold", yaxis_title="Score", yaxis_range=[0, 1.05])
                st.plotly_chart(style_plotly(fig_sw, height=320), use_container_width=True)
            with oc2:
                cmo = np.array([[om["tn"], om["fp"]], [om["fn"], om["tp"]]])
                fig_cmo = px.imshow(
                    cmo,
                    text_auto=True,
                    x=["Pred: No", "Pred: Stroke"],
                    y=["Actual: No", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=f"OOF Confusion Matrix (t={sim_thr:.2f})",
                )
                st.plotly_chart(style_plotly(fig_cmo, height=320, show_legend=False), use_container_width=True)

    # --- 4. Performance on Unseen Test Patients (test_predictions.csv) ---
    render_section_heading(
        "Performance on Unseen Test Patients",
        "Final unbiased check on the 20% holdout patients never touched during training or cutoff tuning.",
        eyebrow="INDEPENDENT TEST EVALUATION",
    )
    render_html('<span class="split-badge split-test">Unseen 20% Holdout Test Set</span>')

    if test_df is not None:
        yt_c, pt_c, _ = inspect_prediction_df(test_df)
        if yt_c and pt_c:
            yt_te, yp_te = test_df[yt_c].values, test_df[pt_c].values
            eval_thr = thr_active if thr_active is not None else 0.50
            tm_def = compute_binary_metrics(yt_te, yp_te, 0.50)
            tm_opt = compute_binary_metrics(yt_te, yp_te, eval_thr)

            tk1, tk2, tk3, tk4, tk5 = st.columns(5, gap="small")
            render_white_metric_card(tk1, "Test ROC-AUC", f"{tm_opt['roc_auc']:.3f}", f"n={len(yt_te):,} ({int(yt_te.sum())} strokes)", PRIMARY_RED)
            render_white_metric_card(tk2, "Test PR-AUC", f"{tm_opt['pr_auc']:.3f}", f"Random = {yt_te.mean():.3f}", TEXT_ACCENT)
            render_white_metric_card(tk3, f"Sensitivity (@{eval_thr:.2f})", f"{tm_opt['sensitivity']*100:.1f}%", f"{tm_opt['tp']}/{tm_opt['tp']+tm_opt['fn']} caught", HIGH_RISK)
            render_white_metric_card(tk4, f"Specificity (@{eval_thr:.2f})", f"{tm_opt['specificity']*100:.1f}%", f"TN={tm_opt['tn']} | FP={tm_opt['fp']}", LOW_RISK)
            render_white_metric_card(tk5, f"Precision (@{eval_thr:.2f})", f"{tm_opt['precision']*100:.1f}%", f"F2={tm_opt['f2']:.3f}", MOD_RISK)

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            t_c1, t_c2, t_c3 = st.columns(3, gap="medium")
            with t_c1:
                cm_t = np.array([[tm_opt["tn"], tm_opt["fp"]], [tm_opt["fn"], tm_opt["tp"]]])
                fig_cmt = px.imshow(
                    cm_t,
                    text_auto=True,
                    x=["Pred: No", "Pred: Stroke"],
                    y=["Actual: No", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=f"Test Confusion Matrix (t={eval_thr:.2f})",
                )
                st.plotly_chart(style_plotly(fig_cmt, height=330, show_legend=False), use_container_width=True)
            with t_c2:
                fpr, tpr, _ = roc_curve(yt_te, yp_te)
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={tm_opt['roc_auc']:.3f}", line=dict(color=PRIMARY_RED, width=2.6)))
                fig_roc.add_trace(go.Scatter(x=[1 - tm_opt["specificity"]], y=[tm_opt["sensitivity"]], mode="markers", name=f"t={eval_thr:.2f}", marker=dict(color=TEXT_PRIMARY, size=10, symbol="diamond")))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=SLATE_LIGHT, dash="dash")))
                fig_roc.update_layout(title="Test ROC Curve", xaxis_title="1 - Specificity", yaxis_title="Sensitivity")
                st.plotly_chart(style_plotly(fig_roc, height=330), use_container_width=True)
            with t_c3:
                pc, rc, _ = precision_recall_curve(yt_te, yp_te)
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(x=rc, y=pc, mode="lines", name=f"AP={tm_opt['pr_auc']:.3f}", line=dict(color=TEXT_ACCENT, width=2.6)))
                fig_pr.add_trace(go.Scatter(x=[tm_opt["sensitivity"]], y=[tm_opt["precision"]], mode="markers", name=f"t={eval_thr:.2f}", marker=dict(color=PRIMARY_RED, size=10, symbol="diamond")))
                fig_pr.add_hline(y=float(yt_te.mean()), line_dash="dash", line_color=SLATE_LIGHT)
                fig_pr.update_layout(title="Test Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
                st.plotly_chart(style_plotly(fig_pr, height=330), use_container_width=True)

            render_html(
                f'<div class="insight-callout">'
                f'<b>Screening Bottom Line:</b> The model catches <b>{tm_opt["sensitivity"]*100:.1f}%</b> of unseen stroke patients '
                f'({tm_opt["tp"]} of {tm_opt["tp"]+tm_opt["fn"]}) with <b>{tm_opt["specificity"]*100:.1f}%</b> Specificity - built for '
                f'<b>early screening follow-up</b> rather than standalone diagnosis.'
                f'</div>'
            )
    else:
        st.warning("`artifacts/test_predictions.csv` is missing.")

    # --- 5. Explainable AI  -  SHAP ---
    render_section_heading(
        "How SHAP Explains the Model",
        "Turning black-box predictions into clear, factor-by-factor clinical attributions.",
        eyebrow="EXPLAINABLE AI",
    )

    e1, e2, e3 = st.columns(3, gap="medium")
    render_html(f'<div class="med-card" style="height:100%;"><h4 style="margin:0 0 0.3rem 0;color:{PRIMARY_RED};">What Is SHAP?</h4><p style="font-size:0.86rem;color:{TEXT_SECONDARY};margin:0;line-height:1.55;">Measures how much each health variable shifts a prediction away from the baseline average.</p></div>', target=e1)
    render_html(f'<div class="med-card" style="height:100%;"><h4 style="margin:0 0 0.3rem 0;color:{PRIMARY_RED};">Why It Matters</h4><p style="font-size:0.86rem;color:{TEXT_SECONDARY};margin:0;line-height:1.55;">Shows clinicians and patients <i>why</i> a score is high - separating age from modifiable factors like glucose.</p></div>', target=e2)
    render_html(f'<div class="med-card" style="height:100%;"><h4 style="margin:0 0 0.3rem 0;color:{PRIMARY_RED};">Reading Direction</h4><p style="font-size:0.86rem;color:{TEXT_SECONDARY};margin:0;line-height:1.55;"><b style="color:{HIGH_RISK};">Red (+SHAP)</b> pushes risk higher. <b style="color:{LOW_RISK};">Green (-SHAP)</b> pulls risk lower.</p></div>', target=e3)

    if pipe is None:
        st.warning(f"Global SHAP requires the saved model pipeline. {pipe_err}")
    else:
        bg_df = prepare_background_data(artifacts, df_clean, max_rows=300)
        if bg_df is None:
            st.warning("Background data unavailable for global SHAP computation.")
        else:
            exp_type = str(metadata.get("explainer_type", "auto")) if metadata else "auto"
            f_names = extract_pipeline_feature_names(pipe, metadata)
            eval_s = bg_df.copy()
            if df_clean is not None and all(c in df_clean.columns for c in RAW_FEATURES_ORDER):
                ev = df_clean.copy()
                if "bmi_imputed_flag" in ev.columns:
                    ev.loc[ev["bmi_imputed_flag"] == 1, "bmi"] = np.nan
                eval_s = ev[RAW_FEATURES_ORDER].sample(n=min(600, len(ev)), random_state=42).reset_index(drop=True)

            feat_imp, var_imp, shap_unit, shap_err = compute_global_shap_summary(pipe, bg_df, eval_s, f_names, exp_type)
            if shap_err or feat_imp is None or var_imp is None:
                st.warning(shap_err or "Unable to compute global SHAP.")
            else:
                sh1, sh2 = st.columns(2, gap="large")
                with sh1:
                    vp = var_imp.sort_values("SharePct", ascending=True)
                    fig_v = px.bar(
                        vp,
                        x="SharePct",
                        y="Label",
                        orientation="h",
                        text=vp["SharePct"].map(lambda x: f"{x:.1f}%"),
                        title="Global Impact Share by Clinical Variable",
                        labels={"SharePct": "Share of Model Impact (%)", "Label": ""},
                    )
                    fig_v.update_traces(marker_color=PRIMARY_RED, textposition="outside")
                    fig_v.update_xaxes(range=[0, min(100, float(vp["SharePct"].max()) * 1.25)])
                    st.plotly_chart(style_plotly(fig_v, height=380, show_legend=False), use_container_width=True)
                with sh2:
                    tf = feat_imp.head(10).sort_values("MeanAbsSHAP", ascending=True)
                    fig_f = px.bar(
                        tf,
                        x="MeanAbsSHAP",
                        y="Label",
                        orientation="h",
                        text=tf["MeanAbsSHAP"].map(lambda x: f"{x:.3f}"),
                        title=f"Top 10 Encoded Features (Mean |SHAP|, {shap_unit})",
                        labels={"MeanAbsSHAP": f"Mean |SHAP| ({shap_unit})", "Label": ""},
                    )
                    fig_f.update_traces(marker_color=TEXT_ACCENT, textposition="outside")
                    fig_f.update_xaxes(range=[0, float(tf["MeanAbsSHAP"].max()) * 1.25])
                    st.plotly_chart(style_plotly(fig_f, height=380, show_legend=False), use_container_width=True)

                top_v = ", ".join(var_imp.head(4)["Label"].tolist())
                render_html(
                    f'<div class="insight-callout">'
                    f'<b>Main Model Drivers:</b> <b>{html_lib.escape(top_v)}</b> account for the largest share of predictions. '
                    f'Note: SHAP reflects how the model combines correlated attributes, not direct medical causation.'
                    f'</div>'
                )

    render_html("</div>")


# ==============================================================================
# 9. PAGE 4: CHECK YOUR RISK (CONCISE, TO THE POINT, RED MEDICAL ALERT)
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


def render_page_risk_check(
    df_clean: Optional[pd.DataFrame],
    artifacts: Dict[str, Any],
    pipe: Optional[Any],
    pipe_err: Optional[str],
) -> None:
    render_html('<div class="page-fade">')

    metadata = artifacts.get("metadata")
    thr_active, _, _, thr_crit = get_threshold_values(metadata)

    render_section_heading(CONTENT["p4_title"], CONTENT["p4_intro"], eyebrow="LIVE SCREENING ESTIMATE")

    if pipe is None:
        st.error(f"Prediction unavailable because the saved model could not be loaded. {pipe_err}")
        render_html("</div>")
        return

    effective_thr = thr_active if thr_active is not None else 0.50
    thr_note = f"Cutoff ({thr_crit or 'F2'}): {effective_thr*100:.0f}%" if thr_active is not None else "Reference cutoff: 50%"

    if "risk_age" not in st.session_state:
        apply_patient_preset("Moderate Risk Profile")

    # Quick Preset Buttons
    p1, p2, p3 = st.columns(3, gap="medium")
    p1.button("Low Risk Profile", type="secondary", use_container_width=True, on_click=apply_patient_preset, args=("Low Risk Profile",))
    p2.button("Moderate Risk Profile", type="secondary", use_container_width=True, on_click=apply_patient_preset, args=("Moderate Risk Profile",))
    p3.button("High Risk Profile", type="secondary", use_container_width=True, on_click=apply_patient_preset, args=("High Risk Profile",))

    bmi_unknown = st.checkbox("Not sure about BMI (auto-estimate via pipeline KNN Imputer)", key="risk_bmi_unknown")

    with st.form("clinical_risk_form", border=True):
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            age_val = st.number_input("Age (years)", min_value=1.0, max_value=100.0, step=1.0, key="risk_age")
            gender_val = st.selectbox("Gender", ["Female", "Male"], key="risk_gender")
            married_val = st.selectbox("Ever Married", ["Yes", "No"], key="risk_married")
            work_val = st.selectbox("Work Type", WORK_TYPE_OPTIONS, format_func=lambda x: WORK_TYPE_LABELS.get(x, x), key="risk_work")
            res_val = st.selectbox("Residence Type", ["Urban", "Rural"], key="risk_res")
        with col_r:
            gluc_val = st.number_input("Average Glucose (mg/dL)", min_value=50.0, max_value=300.0, step=1.0, key="risk_glucose")
            bmi_val = st.number_input("BMI (kg/m^2)", min_value=10.0, max_value=70.0, step=0.1, key="risk_bmi", disabled=bmi_unknown)
            hyp_val = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", key="risk_hyp")
            heart_val = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", key="risk_heart")
            smoke_val = st.selectbox("Smoking Status", SMOKING_OPTIONS, format_func=lambda x: SMOKING_LABELS.get(x, x), key="risk_smoke")

        submitted = st.form_submit_button("Estimate Stroke Risk", type="primary", use_container_width=True)

    if submitted:
        x_in = pd.DataFrame(
            [
                {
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
            ],
            columns=RAW_FEATURES_ORDER,
        )
        try:
            with st.status("Running model prediction and SHAP breakdown...", expanded=False) as status:
                prob_stroke = float(pipe.predict_proba(x_in)[0, 1])
                pred_bin = int(prob_stroke >= effective_thr)
                bg_df = prepare_background_data(artifacts, df_clean, max_rows=250)
                f_names = extract_pipeline_feature_names(pipe, metadata)
                exp_type = str(metadata.get("explainer_type", "auto")) if metadata else "auto"
                local_df, shap_base, shap_unit, shap_err = None, None, "log-odds", None
                if bg_df is not None:
                    sv_arr, shap_base, shap_unit, shap_err = compute_shap_values(pipe, bg_df, x_in, exp_type)
                    if sv_arr is not None:
                        local_df = pd.DataFrame({"Feature": f_names, "SHAP": sv_arr[0]})
                        local_df["Label"] = local_df["Feature"].map(prettify_feature_name)
                status.update(label="Done.", state="complete")

            st.session_state["last_prediction_result"] = {
                "bmi_unknown": bmi_unknown,
                "smoke_unknown": smoke_val == "Unknown",
                "prob": prob_stroke,
                "pred_binary": pred_bin,
                "threshold": effective_thr,
                "thr_note": thr_note,
                "local_shap_df": local_df,
                "shap_unit": shap_unit,
                "shap_err": shap_err,
            }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    if "last_prediction_result" in st.session_state:
        res = st.session_state["last_prediction_result"]
        prob = res["prob"]
        thr_used = res["threshold"]
        caution_lo = max(0.0, thr_used - 0.12)

        if res["pred_binary"] == 1:
            d_title = "Flagged  -  Above Screening Threshold"
            s_col, b_bg = HIGH_RISK, "#FEF2F2"
            d_msg = f"Probability ({prob*100:.1f}%) exceeds the {thr_used*100:.0f}% screening cutoff. Follow-up with a doctor is recommended."
        elif prob >= caution_lo:
            d_title = "Near Threshold  -  Caution"
            s_col, b_bg = MOD_RISK, "#FFFBEB"
            d_msg = f"Probability ({prob*100:.1f}%) is below the {thr_used*100:.0f}% cutoff, but close enough to warrant regular monitoring."
        else:
            d_title = "Below Screening Threshold"
            s_col, b_bg = LOW_RISK, "#ECFDF5"
            d_msg = f"Probability ({prob*100:.1f}%) sits well below the {thr_used*100:.0f}% screening cutoff."

        render_html(
            f'<div class="risk-result-banner" style="background:{b_bg};border:1px solid {s_col}44;border-left:5px solid {s_col};">'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.08rem;font-weight:700;color:{s_col};">{d_title}</div>'
            f'<div style="font-size:0.9rem;color:{TEXT_PRIMARY};margin-top:0.2rem;">{d_msg}</div>'
            f'</div>'
        )

        if res["bmi_unknown"] or res["smoke_unknown"]:
            st.caption("Reliability note: Imputed BMI or 'Unknown' smoking status adds extra uncertainty to this estimate.")

        rl, rr = st.columns([1, 1.3], gap="large")
        with rl:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100.0,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": s_col, "family": "Inter"}},
                    title={"text": f"<b>Estimated Probability</b><br><span style='font-size:12px;color:{TEXT_SECONDARY}'>{res['thr_note']}</span>"},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": s_col},
                        "bgcolor": "#FFFFFF",
                        "borderwidth": 1,
                        "bordercolor": BORDER_SOFT,
                        "steps": [
                            {"range": [0, caution_lo * 100], "color": "#ECFDF5"},
                            {"range": [caution_lo * 100, thr_used * 100], "color": "#FFFBEB"},
                            {"range": [thr_used * 100, 100], "color": "#FEF2F2"},
                        ],
                        "threshold": {"line": {"color": TEXT_PRIMARY, "width": 3}, "thickness": 0.8, "value": thr_used * 100.0},
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_g, height=320, show_legend=False), use_container_width=True)

        with rr:
            ldf = res["local_shap_df"]
            if ldf is not None:
                ldf = ldf.copy()
                ldf["Abs"] = ldf["SHAP"].abs()
                top_l = ldf.sort_values("Abs", ascending=False).head(7).sort_values("SHAP")
                top_l["Direction"] = np.where(top_l["SHAP"] >= 0, "Higher Risk", "Lower Risk")
                fig_wf = px.bar(
                    top_l,
                    x="SHAP",
                    y="Label",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={"Higher Risk": HIGH_RISK, "Lower Risk": LOW_RISK},
                    text=top_l["SHAP"].map(lambda v: f"{v:+.2f}"),
                    title=f"Top Individual Drivers (SHAP, {res['shap_unit']})",
                    labels={"SHAP": f"Contribution ({res['shap_unit']})", "Label": "", "Direction": ""},
                )
                fig_wf.update_traces(textposition="outside")
                fig_wf.add_vline(x=0, line_color=TEXT_SECONDARY, line_width=1.1)
                mabs = max(float(top_l["Abs"].max()), 0.2)
                fig_wf.update_xaxes(range=[-mabs * 1.3, mabs * 1.3])
                st.plotly_chart(style_plotly(fig_wf, height=320), use_container_width=True)
            else:
                st.info(res["shap_err"] or "SHAP breakdown unavailable.")

    # Red-highlighted concise Medical Notice
    render_html(
        f'<div class="medical-alert-red">'
        f'<b>{html_lib.escape(CONTENT["p4_medical_alert"])}</b>'
        f'</div>'
    )

    render_html("</div>")


# ==============================================================================
# 10. FULL-WIDTH RED FOOTER (DEPARTMENT OF STATISTICS LOGO ONLY) & MAIN ROUTER
# ==============================================================================
def render_footer() -> None:
    """Full-width red footer with only the official Department of Statistics ITS logo."""
    stat_logo_path = find_logo_asset(["logo_statistika_its", "statistika_its", "logo_statistika", "statistika"])
    logo_html = ""
    if stat_logo_path:
        b64 = encode_image_b64(stat_logo_path)
        if b64:
            logo_html = f'<div class="footer-logo-pill"><img src="{b64}" alt="Department of Statistics ITS"/></div>'

    if not logo_html:
        logo_html = (
            '<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:0.88rem;font-weight:700;color:#FFFFFF;">'
            'Department of Statistics &bull; Institut Teknologi Sepuluh Nopember'
            '</div>'
        )

    render_html(
        f'<div class="site-footer-full">'
        f'<div class="footer-inner">'
        f'{logo_html}'
        f'<div class="footer-meta">'
        f'<div class="footer-course">{html_lib.escape(CONTENT["footer_course"])}</div>'
        f'<div class="footer-names">{html_lib.escape(CONTENT["footer_members"])}</div>'
        f'</div>'
        f'</div>'
        f'</div>'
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
        t1, t2, t3, t4 = st.tabs(NAV_ITEMS)
        with t1:
            render_page_data_overview(df_clean, data_err)
        with t2:
            render_page_eda(df_clean, data_err)
        with t3:
            render_page_model_insights(df_clean, artifacts, pipe, pipe_err)
        with t4:
            render_page_risk_check(df_clean, artifacts, pipe, pipe_err)

    render_footer()


if __name__ == "__main__":
    main()
