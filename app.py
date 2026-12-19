"""
StrokeScope - Stroke Risk Analysis & Prediction
Interactive Streamlit Dashboard for Exploratory Data Analysis,
Imbalanced Machine Learning Prediction, and SHAP-Based Explainability.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import re
import textwrap
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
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
import streamlit.components.v1 as components

try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except ImportError:
    HAS_OPTION_MENU = False


# ==============================================================================
# 1. CONFIGURATION, PALETTE & EDITABLE CONTENT
# ==============================================================================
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


def build_brain_page_icon() -> Image.Image:
    """Render a crisp 64x64 brain icon image for Streamlit page_icon (zero emojis)."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([3, 3, 61, 61], fill="#AA1313", outline="#FFFFFF", width=2)
    # Left & right brain lobes
    draw.ellipse([13, 16, 33, 44], fill="#FFE2E2", outline="#FFFFFF", width=2)
    draw.ellipse([31, 16, 51, 44], fill="#FFD0D0", outline="#FFFFFF", width=2)
    # Center division & stem
    draw.line([32, 15, 32, 52], fill="#AA1313", width=2)
    draw.line([28, 44, 28, 53], fill="#FFFFFF", width=2)
    draw.line([36, 44, 36, 53], fill="#FFFFFF", width=2)
    return img


st.set_page_config(
    page_title="StrokeScope | Stroke Risk Analysis & Prediction",
    page_icon=build_brain_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

CONTENT: Dict[str, Any] = {
    "hero_badge": "CLINICAL DATA ANALYTICS & EXPLAINABLE AI",
    "hero_title": "StrokeScope",
    "hero_subtitle": "Stroke Risk Analysis & Prediction",
    "hero_desc": "Spot stroke risk signals in patient records, see how imbalanced models behave, and inspect individual drivers with SHAP.",
    # Page 1 - Data at a Glance
    "p1_awareness_eyebrow": "EARLY AWARENESS MATTERS",
    "p1_awareness_title": "Why Early Stroke Risk Awareness Matters",
    "p1_awareness_body": (
        "Risk factors like high blood pressure, elevated glucose, and age often build up quietly long before symptoms show. "
        "Checking these everyday clinical patterns early makes prevention and timely checkups much easier."
    ),
    "p1_awareness_video_caption": "Watch: How stroke happens and why catching early risk signs matters.",
    "p1_dataset_context": (
        "This dataset is used to predict whether a patient is likely to get stroke based on the input "
        "parameters like gender, age, various diseases, and smoking status. Each row in the data provides "
        "relevant information about the patient."
    ),
    "p1_cleaning_title": "Dataset Cleaning Story",
    "p1_cleaning_sub": "Step through how raw clinical rows became a clean modeling dataset.",
    "p1_cleaning_steps": [
        {
            "step": "01",
            "title": "Initial Raw Dataset",
            "highlight": "5,110 raw rows across 12 columns",
            "detail": "Started with 201 missing BMI values ('N/A') and 1 row with gender recorded as 'Other'.",
        },
        {
            "step": "02",
            "title": "Data Audit & Cleaning",
            "highlight": "5,109 clean rows, 0 duplicate IDs",
            "detail": "Cleaned column names and text spacing, dropped the single 'Other' row (0.02%), and kept valid extreme glucose/BMI readings plus 'Unknown' smoking status.",
        },
        {
            "step": "03",
            "title": "Missing BMI Imputation",
            "highlight": "201 missing BMI rows filled with KNN (k=10)",
            "detail": "Tested Median, Iterative, and KNN on a 10% holdout of known BMI without touching the stroke target.",
        },
        {
            "step": "04",
            "title": "Modeling-Ready Table",
            "highlight": "0 missing values, imputation flag kept",
            "detail": "Saved `bmi_imputed_flag` so filled rows remain traceable throughout analysis.",
        },
    ],
    "p1_knn_title": "Why KNN (k=10) Was Selected",
    "p1_knn_summary": (
        "Lower RMSE means estimates sit closer to actual BMI values. "
        "KNN (k=10) reached the lowest error (7.323) by matching patients with similar age, glucose, and heart profiles."
    ),
    # Page 3 - Behind the Prediction Stages
    "p3_stages": [
        {
            "short": "01 Prep",
            "title": "Data Preparation (Zero Leakage)",
            "tag": "Stratified 80:20 Split First",
            "summary": "We split 80% train and 20% test first. Scalers, KNN imputation (k=10), and encoding fit only inside training folds.",
            "bullet_1": "Train: 4,087 rows (199 strokes) | Test: 1,022 rows (50 strokes).",
            "bullet_2": "Test data stays untouched until final evaluation.",
        },
        {
            "short": "02 Imbalance",
            "title": "Imbalance Handling Inside CV",
            "tag": "95.1% Non-Stroke vs. 4.9% Stroke",
            "summary": "With under 5% stroke cases, unadjusted models predict 'No Stroke' almost every time. Strategies run inside an imblearn Pipeline.",
            "bullet_1": "Tested Baseline, Cost-Sensitive Weighting, and SMOTENC (ratio 0.5) inside CV folds.",
            "bullet_2": "Validation folds and test data are never oversampled.",
        },
        {
            "short": "03 Models",
            "title": "Model Comparison (10-Fold CV)",
            "tag": "3 Algorithms x 3 Strategies",
            "summary": "Logistic Regression, Random Forest, and XGBoost are compared across 10 stratified folds using PR-AUC first.",
            "bullet_1": "PR-AUC tracks rare positive detection better than raw accuracy.",
            "bullet_2": "All 17 encoded features stay in the model after beating pruned RFE subsets on PR-AUC.",
        },
        {
            "short": "04 Threshold",
            "title": "Threshold Selection (OOF)",
            "tag": "F2-Score & Youden's J",
            "summary": "Probability cutoffs are tuned on Out-of-Fold training scores to catch more stroke cases without flooding false alerts.",
            "bullet_1": "F2-Score gives 4x weight to Recall so fewer stroke cases slip through.",
            "bullet_2": "The cutoff is chosen before evaluating the holdout test set.",
        },
        {
            "short": "05 Final & SHAP",
            "title": "Final Model & SHAP Explainability",
            "tag": "Holdout Test + Driver Breakdown",
            "summary": "The top pipeline trains on the full 80% training set, runs once on the 20% test set, and explains drivers via SHAP.",
            "bullet_1": "Gives an honest read on unseen patient data.",
            "bullet_2": "Shows which clinical inputs push predictions up or down.",
        },
    ],
    # Page 4 - Check Your Risk
    "p4_title": "Check Your Stroke Risk",
    "p4_intro": "Pick a preset or enter health details below to see a live model estimate and top SHAP drivers.",
    "p4_medical_alert": (
        "Screening tool, not a medical diagnosis. "
        "This estimate is for educational screening awareness only. Uncertain inputs (imputed BMI or Unknown smoking) add extra uncertainty, and results do not replace a doctor's clinical evaluation."
    ),
    # Footer
    "footer_course": "Data Mining and Visualization K 2026",
    "footer_members": "Baiq Bening Rahmadiani • Fitriana Puji Setyowati • Zahwa Erinda Putri",
}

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
        "age": 29,
        "avg_glucose_level": 86.0,
        "weight_kg": 56.0,
        "height_cm": 158.0,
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
        "age": 57,
        "avg_glucose_level": 138.0,
        "weight_kg": 78.0,
        "height_cm": 160.0,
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
        "age": 76,
        "avg_glucose_level": 232.0,
        "weight_kg": 92.0,
        "height_cm": 164.0,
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
# 2. SAFE HTML RENDERER, SMOOTH CURSOR GRADIENT, TEXT ANIMATIONS & SVG ICONS
# ==============================================================================
def render_html(markup: str, target: Any = None) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(cleaned, unsafe_allow_html=True)


def attach_cursor_gradient_tracker() -> None:
    """Smooth 60fps cursor glow + real count-up / rolling number animation on open & tab switch."""
    components.html(
        """
        <script>
        (function() {
            try {
                const win = window.parent;
                const doc = win.document;
                if (!doc) return;

                // 1) Smooth 60fps interpolated cursor background glow
                if (doc.body.dataset.cursorGradBound !== "1") {
                    doc.body.dataset.cursorGradBound = "1";
                    let targetX = win.innerWidth * 0.5 || 600;
                    let targetY = win.innerHeight * 0.25 || 220;
                    let curX = targetX;
                    let curY = targetY;

                    doc.documentElement.style.setProperty("--mx", curX.toFixed(1) + "px");
                    doc.documentElement.style.setProperty("--my", curY.toFixed(1) + "px");

                    doc.addEventListener("pointermove", function(e) {
                        targetX = e.clientX;
                        targetY = e.clientY;
                    }, { passive: true });

                    function stepGlow() {
                        const ease = 0.085;
                        curX += (targetX - curX) * ease;
                        curY += (targetY - curY) * ease;
                        doc.documentElement.style.setProperty("--mx", curX.toFixed(1) + "px");
                        doc.documentElement.style.setProperty("--my", curY.toFixed(1) + "px");
                        win.requestAnimationFrame(stepGlow);
                    }
                    win.requestAnimationFrame(stepGlow);
                }

                // 2) Real rolling count-up animation for all .count-up-num elements
                function formatNumber(val, dec, useComma, suffix) {
                    let s;
                    if (useComma && dec === 0) {
                        s = Math.round(val).toLocaleString("en-US");
                    } else if (useComma) {
                        s = val.toLocaleString("en-US", {
                            minimumFractionDigits: dec,
                            maximumFractionDigits: dec
                        });
                    } else {
                        s = val.toFixed(dec);
                    }
                    return s + suffix;
                }

                function animateEl(el) {
                    const targetVal = parseFloat(el.dataset.val);
                    if (isNaN(targetVal)) return;
                    const dec = parseInt(el.dataset.dec || "0", 10);
                    const useComma = el.dataset.comma === "1";
                    const suffix = el.dataset.suffix || "";
                    const key = el.dataset.val + "|" + dec + "|" + suffix;
                    if (el.dataset.animatedKey === key) return;
                    el.dataset.animatedKey = key;

                    if (targetVal === 0) {
                        el.textContent = formatNumber(0, dec, useComma, suffix);
                        return;
                    }

                    const duration = 950;
                    const startTime = performance.now();
                    function tick(now) {
                        const t = Math.min(1, (now - startTime) / duration);
                        const eased = t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
                        const cur = targetVal * eased;
                        el.textContent = formatNumber(cur, dec, useComma, suffix);
                        if (t < 1) {
                            win.requestAnimationFrame(tick);
                        } else {
                            el.textContent = formatNumber(targetVal, dec, useComma, suffix);
                        }
                    }
                    el.textContent = formatNumber(0, dec, useComma, suffix);
                    win.requestAnimationFrame(tick);
                }

                function scanNumbers() {
                    const nodes = doc.querySelectorAll(".count-up-num");
                    nodes.forEach(animateEl);
                }

                win.__strokeScopeScanNumbers = scanNumbers;

                if (doc.body.dataset.countUpBound !== "1") {
                    doc.body.dataset.countUpBound = "1";
                    const obs = new MutationObserver(function() {
                        scanNumbers();
                    });
                    obs.observe(doc.body, { childList: true, subtree: true });
                }

                scanNumbers();
                setTimeout(scanNumbers, 120);
                setTimeout(scanNumbers, 360);
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def inject_global_styles() -> None:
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
            radial-gradient(680px circle at var(--mx, 50%) var(--my, 22%), rgba(170, 19, 19, 0.085) 0%, rgba(224, 160, 160, 0.09) 38%, rgba(248, 249, 251, 0) 75%),
            radial-gradient(circle at 8% 14%, rgba(255, 169, 169, 0.18) 0%, transparent 34%),
            radial-gradient(circle at 92% 55%, rgba(170, 19, 19, 0.06) 0%, transparent 32%);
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

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(14px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes textRevealWave {{
        0% {{ opacity: 0; transform: translateY(10px); letter-spacing: 0.03em; }}
        100% {{ opacity: 1; transform: translateY(0); letter-spacing: inherit; }}
    }}
    @keyframes scalePop {{
        from {{ opacity: 0; transform: scale(0.97); }}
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
    @keyframes rollNumberIn {{
        0% {{ opacity: 0; transform: translateY(125%) rotateX(-38deg); filter: blur(2px); }}
        65% {{ opacity: 1; transform: translateY(-6%) rotateX(0deg); filter: blur(0px); }}
        100% {{ opacity: 1; transform: translateY(0%) rotateX(0deg); filter: blur(0px); }}
    }}
    @keyframes chartSlideWipe {{
        0% {{ opacity: 0; transform: translateX(-28px); clip-path: inset(0 100% 0 0); }}
        100% {{ opacity: 1; transform: translateX(0); clip-path: inset(0 0 0 0); }}
    }}

    .page-fade {{ animation: fadeSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both; }}
    .anim-d1 {{ animation: fadeSlideUp 0.48s ease-out 0.05s both; }}
    .anim-d2 {{ animation: fadeSlideUp 0.48s ease-out 0.12s both; }}
    .anim-d3 {{ animation: fadeSlideUp 0.48s ease-out 0.19s both; }}
    .anim-d4 {{ animation: fadeSlideUp 0.48s ease-out 0.26s both; }}

    .text-anim {{
        display: inline-block;
        animation: textRevealWave 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .text-shimmer-inline {{
        background: linear-gradient(100deg, #7E0D0D 0%, #AA1313 42%, #D46A6A 56%, #AA1313 78%, #7E0D0D 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        animation: shineSweep 6.5s linear infinite;
    }}

    .roll-num {{
        display: inline-block;
        animation: rollNumberIn 0.72s cubic-bezier(0.16, 1, 0.3, 1) both;
        transform-origin: bottom center;
    }}
    div[data-testid="stPlotlyChart"] {{
        background: {CARD_BG};
        border: 1px solid {BORDER_SOFT};
        border-radius: 16px;
        padding: 0.65rem 0.85rem 0.4rem 0.85rem;
        box-shadow: 0 6px 20px rgba(170, 19, 19, 0.05);
        margin-bottom: 0.55rem;
        animation: chartSlideWipe 0.68s cubic-bezier(0.22, 1, 0.36, 1) both;
        transition: box-shadow 0.22s ease, border-color 0.22s ease;
    }}
    div[data-testid="stPlotlyChart"]:hover {{
        box-shadow: 0 12px 26px rgba(170, 19, 19, 0.09);
        border-color: {SOFT_RED};
    }}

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
        animation: textRevealWave 0.5s ease-out both;
    }}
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
        animation: textRevealWave 0.62s ease-out both;
    }}
    .hero-desc {{
        font-size: 0.97rem;
        line-height: 1.58;
        color: rgba(255, 255, 255, 0.93);
        max-width: 600px;
        margin: 0;
        animation: textRevealWave 0.74s ease-out both;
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

    .section-heading-wrap {{
        margin: 1.35rem 0 0.85rem 0;
        animation: fadeSlideUp 0.45s ease-out both;
    }}
    .section-title-row {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.22rem;
    }}
    .section-icon-badge {{
        width: 36px;
        height: 36px;
        border-radius: 11px;
        background: {BLUSH_BG};
        border: 1px solid {BORDER_SOFT};
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .section-eyebrow {{
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.85px;
        text-transform: uppercase;
        color: {PRIMARY_RED};
        margin-bottom: 0.15rem;
        animation: textRevealWave 0.45s ease-out both;
    }}
    .section-title-grad {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.015em;
        line-height: 1.22;
        margin: 0;
        background: linear-gradient(100deg, #7E0D0D 0%, #AA1313 42%, #D46A6A 56%, #AA1313 78%, #7E0D0D 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        animation: shineSweep 7s linear infinite;
    }}
    .section-sub {{
        font-size: 0.91rem;
        color: {TEXT_SECONDARY};
        margin: 0;
        line-height: 1.5;
        animation: textRevealWave 0.6s ease-out both;
    }}

    /* Prominent Inline Red Takeaway Strip directly beneath every chart */
    .chart-takeaway-inline {{
        background: linear-gradient(90deg, #FFF0F0 0%, #FFE0E0 100%);
        border: 1.5px solid #EAA6A6;
        border-left: 5px solid {PRIMARY_RED};
        border-radius: 12px;
        padding: 0.85rem 1.15rem;
        margin: 0.35rem 0 0.55rem 0;
        font-size: 1.0rem;
        font-weight: 600;
        line-height: 1.52;
        color: #3D120D;
        box-shadow: 0 4px 14px rgba(170, 19, 19, 0.08);
        animation: textRevealWave 0.5s ease-out both;
    }}
    .chart-takeaway-label {{
        display: inline-block;
        background: {PRIMARY_RED};
        color: #FFFFFF;
        font-weight: 800;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.6px;
        padding: 3px 10px;
        border-radius: 999px;
        margin-right: 0.55rem;
        vertical-align: middle;
    }}

    .med-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER_SOFT};
        border-radius: 16px;
        padding: 1.3rem 1.45rem;
        box-shadow: 0 6px 20px rgba(170, 19, 19, 0.05);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        margin-bottom: 1rem;
        animation: scalePop 0.42s ease-out both;
    }}
    .med-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(170, 19, 19, 0.09);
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
        overflow: hidden;
    }}
    .kpi-red-sub {{
        font-size: 0.8rem;
        color: rgba(255, 240, 240, 0.88);
        font-weight: 500;
        margin-top: 0.65rem;
    }}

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
        font-size: 1.52rem;
        font-weight: 700;
        color: {PRIMARY_RED};
        line-height: 1.15;
        overflow: hidden;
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

    /* Field micro-label with inline SVG icon (Page 4) - clean spacing, zero clipping */
    .field-icon-label {{
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 0.87rem;
        font-weight: 600;
        line-height: 1.35;
        color: {TEXT_PRIMARY};
        margin-top: 0.42rem;
        margin-bottom: 0.15rem;
        padding-bottom: 2px;
        animation: textRevealWave 0.45s ease-out both;
    }}

    /* Preset buttons via Streamlit native .st-key-* classes (Low=light red, Mod=red, High=dark red) */
    .st-key-preset_low_btn button {{
        background: linear-gradient(135deg, #FFE4E4 0%, #FFBDBD 100%) !important;
        border: 1.5px solid #E58C8C !important;
        color: #7E0D0D !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.64rem 1rem !important;
        box-shadow: 0 4px 12px rgba(170, 19, 19, 0.10) !important;
    }}
    .st-key-preset_low_btn button:hover {{
        background: linear-gradient(135deg, #FFD2D2 0%, #FFA3A3 100%) !important;
        border-color: #AA1313 !important;
        transform: translateY(-2px) !important;
    }}
    .st-key-preset_mod_btn button {{
        background: linear-gradient(135deg, #CC2222 0%, #AA1313 100%) !important;
        border: 1.5px solid #AA1313 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.64rem 1rem !important;
        box-shadow: 0 6px 16px rgba(170, 19, 19, 0.24) !important;
    }}
    .st-key-preset_mod_btn button:hover {{
        background: linear-gradient(135deg, #B51818 0%, #8E0E0E 100%) !important;
        transform: translateY(-2px) !important;
    }}
    .st-key-preset_high_btn button {{
        background: linear-gradient(135deg, #740A0A 0%, #4A0404 100%) !important;
        border: 1.5px solid #4A0404 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.64rem 1rem !important;
        box-shadow: 0 6px 18px rgba(74, 4, 4, 0.34) !important;
    }}
    .st-key-preset_high_btn button:hover {{
        background: linear-gradient(135deg, #5C0707 0%, #330202 100%) !important;
        transform: translateY(-2px) !important;
    }}

    /* Eye-catching primary Estimate Stroke Risk button */
    div[data-testid="stFormSubmitButton"] button {{
        background: linear-gradient(110deg, #6E0A0A 0%, #AA1313 38%, #DC3535 55%, #AA1313 75%, #6E0A0A 100%) !important;
        background-size: 240% auto !important;
        animation: shineSweep 3.8s linear infinite !important;
        border: 2px solid #7E0D0D !important;
        color: #FFFFFF !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 1.08rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.03em !important;
        text-transform: uppercase !important;
        padding: 0.85rem 1.6rem !important;
        border-radius: 14px !important;
        box-shadow: 0 12px 28px rgba(170, 19, 19, 0.34) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }}
    div[data-testid="stFormSubmitButton"] button:hover {{
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 16px 34px rgba(170, 19, 19, 0.45) !important;
    }}

    /* Redesigned All-in-One Health Result Card */
    .health-result-shell {{
        background: #FFFFFF;
        border-radius: 22px;
        overflow: hidden;
        margin: 0.9rem 0 1rem 0;
        box-shadow: 0 16px 40px rgba(45, 22, 18, 0.12);
        animation: scalePop 0.44s ease-out both;
    }}
    .health-result-header {{
        padding: 1.55rem 1.85rem;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.4rem;
        flex-wrap: wrap;
    }}
    .health-status-pill {{
        display: inline-block;
        background: rgba(255, 255, 255, 0.20);
        border: 1px solid rgba(255, 255, 255, 0.38);
        color: #FFFFFF;
        padding: 4px 13px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 0.45rem;
    }}
    .health-score-line {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.12;
        color: #FFFFFF;
        margin: 0;
    }}
    .health-sub-line {{
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.92);
        margin-top: 0.3rem;
        font-weight: 500;
    }}
    .health-visual-pair {{
        display: flex;
        align-items: center;
        gap: 1.1rem;
    }}
    .health-card-body {{
        padding: 1.45rem 1.85rem 1.6rem 1.85rem;
    }}
    .health-drivers-heading {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.08rem;
        font-weight: 800;
        letter-spacing: 0.2px;
        margin: 0 0 0.85rem 0;
    }}
    .health-drivers-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
        gap: 0.9rem;
    }}
    .top-driver-tile {{
        background: #FFFFFF;
        border-radius: 15px;
        padding: 1.05rem 1.15rem;
        display: flex;
        align-items: center;
        gap: 0.95rem;
        box-shadow: 0 5px 16px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .top-driver-tile:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(0, 0, 0, 0.08);
    }}
    .top-driver-icon-badge {{
        width: 56px;
        height: 56px;
        border-radius: 15px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .top-driver-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.08rem;
        font-weight: 800;
        color: {TEXT_PRIMARY};
        line-height: 1.24;
    }}
    .top-driver-sub {{
        font-size: 0.82rem;
        color: {TEXT_SECONDARY};
        margin-top: 0.16rem;
        font-weight: 500;
    }}
    .health-other-note {{
        font-size: 0.92rem;
        color: {TEXT_SECONDARY};
        background: #F8FAFC;
        border: 1px dashed #CBD5E1;
        border-radius: 10px;
        padding: 0.68rem 1rem;
        margin-top: 0.95rem;
        font-style: italic;
    }}
    .health-card-warning {{
        margin-top: 1rem;
        background: linear-gradient(135deg, #FFE4E4 0%, #FECACA 100%);
        border: 2.5px solid #991B1B;
        border-left: 10px solid #7E0D0D;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        color: #5C0707;
        display: flex;
        align-items: center;
        gap: 1.05rem;
    }}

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
    .medical-warning-box {{
        background: linear-gradient(135deg, #FFE4E4 0%, #FECACA 100%);
        border: 2.5px solid #991B1B;
        border-left: 10px solid #7E0D0D;
        border-radius: 16px;
        padding: 1.25rem 1.45rem;
        color: #5C0707;
        margin: 1.1rem 0 0.6rem 0;
        box-shadow: 0 10px 24px rgba(153, 27, 27, 0.22);
        display: flex;
        align-items: center;
        gap: 1.1rem;
        animation: scalePop 0.38s ease-out both;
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


def get_brain_badge_svg(size: int = 20, stroke_color: str = "#AA1313", fill_color: str = "rgba(170,19,19,0.14)") -> str:
    """Compact brain icon matching the hero brain motif (zero emojis)."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 28 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M13.5 4 C10.5 3.3 7.3 4.3 6 6.7 C4.2 7.2 3 9 3.5 11.1 C2.5 12.7 3 15.2 5 16.5 C5 18.6 7 20.1 9.4 19.9 C10.7 20.9 12.6 20.7 13.5 19.6 Z" fill="{fill_color}" stroke="{stroke_color}" stroke-width="1.8" stroke-linejoin="round"/>'
        f'<path d="M14.5 4 C17.5 3.3 20.7 4.3 22 6.7 C23.8 7.2 25 9 24.5 11.1 C25.5 12.7 25 15.2 23 16.5 C23 18.6 21 20.1 18.6 19.9 C17.3 20.9 15.4 20.7 14.5 19.6 Z" fill="{fill_color}" stroke="{stroke_color}" stroke-width="1.8" stroke-linejoin="round"/>'
        f'<path d="M8.5 9.5 C10 9.2 11.2 10.2 11 11.8 M19.5 9.5 C18 9.2 16.8 10.2 17 11.8 M14 4 V21" stroke="{stroke_color}" stroke-width="1.5" stroke-linecap="round"/>'
        '</svg>'
    )


def get_mood_brain_svg(mood: str, size: int = 58) -> str:
    """Brain character face expressing High (worried/sad), Moderate (alert/neutral), or Low (wide smile)."""
    if mood == "high":
        # Worried / sad brain face
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M31 11 C22 9 13 12 10 18 C5.5 19.5 3 24 4.5 29 C2 33 3.5 39 8 42 C8 47 13 51 19 50.5 C22 53 27 52.5 31 50 Z" fill="#FEE2E2" stroke="#991B1B" stroke-width="2.4" stroke-linejoin="round"/>'
            '<path d="M33 11 C42 9 51 12 54 18 C58.5 19.5 61 24 59.5 29 C62 33 60.5 39 56 42 C56 47 51 51 45 50.5 C42 53 37 52.5 33 50 Z" fill="#FECACA" stroke="#991B1B" stroke-width="2.4" stroke-linejoin="round"/>'
            '<line x1="32" y1="11" x2="32" y2="57" stroke="#991B1B" stroke-width="2.2"/>'
            '<circle cx="24" cy="29" r="2.6" fill="#7F1D1D"/><circle cx="40" cy="29" r="2.6" fill="#7F1D1D"/>'
            '<path d="M20 24 L26 26 M44 24 L38 26" stroke="#7F1D1D" stroke-width="2" stroke-linecap="round"/>'
            '<path d="M26 39 Q32 34 38 39" stroke="#7F1D1D" stroke-width="2.4" stroke-linecap="round" fill="none"/>'
            '</svg>'
        )
    if mood == "moderate":
        # Alert / cautious brain face
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M31 11 C22 9 13 12 10 18 C5.5 19.5 3 24 4.5 29 C2 33 3.5 39 8 42 C8 47 13 51 19 50.5 C22 53 27 52.5 31 50 Z" fill="#FEF3C7" stroke="#B45309" stroke-width="2.4" stroke-linejoin="round"/>'
            '<path d="M33 11 C42 9 51 12 54 18 C58.5 19.5 61 24 59.5 29 C62 33 60.5 39 56 42 C56 47 51 51 45 50.5 C42 53 37 52.5 33 50 Z" fill="#FDE68A" stroke="#B45309" stroke-width="2.4" stroke-linejoin="round"/>'
            '<line x1="32" y1="11" x2="32" y2="57" stroke="#B45309" stroke-width="2.2"/>'
            '<circle cx="24" cy="29" r="2.5" fill="#92400E"/><circle cx="40" cy="29" r="2.5" fill="#92400E"/>'
            '<line x1="26" y1="37" x2="38" y2="37" stroke="#92400E" stroke-width="2.4" stroke-linecap="round"/>'
            '</svg>'
        )
    # Low risk: wide cheerful smile
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M31 11 C22 9 13 12 10 18 C5.5 19.5 3 24 4.5 29 C2 33 3.5 39 8 42 C8 47 13 51 19 50.5 C22 53 27 52.5 31 50 Z" fill="#D1FAE5" stroke="#047857" stroke-width="2.4" stroke-linejoin="round"/>'
        '<path d="M33 11 C42 9 51 12 54 18 C58.5 19.5 61 24 59.5 29 C62 33 60.5 39 56 42 C56 47 51 51 45 50.5 C42 53 37 52.5 33 50 Z" fill="#A7F3D0" stroke="#047857" stroke-width="2.4" stroke-linejoin="round"/>'
        '<line x1="32" y1="11" x2="32" y2="57" stroke="#047857" stroke-width="2.2"/>'
        '<circle cx="24" cy="28" r="2.5" fill="#065F46"/><circle cx="40" cy="28" r="2.5" fill="#065F46"/>'
        '<path d="M23 35 Q32 44 41 35 Z" fill="#065F46"/>'
        '</svg>'
    )


def get_subheading_icon_svg(kind: str) -> str:
    """Varied clinical & analytical line SVG icons for section subheadings (not all brain!)."""
    if kind == "filter":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M3 5 H21 L14 13 V19 L10 21 V13 L3 5 Z" stroke="#AA1313" stroke-width="2" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "summary":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<rect x="3" y="4" width="8" height="7" rx="1.5" stroke="#AA1313" stroke-width="2"/>'
            '<rect x="13" y="4" width="8" height="7" rx="1.5" stroke="#722410" stroke-width="2"/>'
            '<rect x="3" y="13" width="8" height="7" rx="1.5" stroke="#722410" stroke-width="2"/>'
            '<rect x="13" y="13" width="8" height="7" rx="1.5" stroke="#AA1313" stroke-width="2"/>'
            '</svg>'
        )
    if kind == "signals":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M3 13 H6.5 L9 7 L13 17 L15.5 11 H21" stroke="#AA1313" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "journey":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<circle cx="5" cy="12" r="2.5" stroke="#AA1313" stroke-width="2"/>'
            '<circle cx="12" cy="12" r="2.5" stroke="#722410" stroke-width="2"/>'
            '<circle cx="19" cy="12" r="2.5" stroke="#AA1313" stroke-width="2"/>'
            '<path d="M7.5 12 H9.5 M14.5 12 H16.5" stroke="#AA1313" stroke-width="2" stroke-linecap="round"/>'
            '</svg>'
        )
    if kind == "benchmark":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<rect x="4" y="4" width="16" height="16" rx="2.5" stroke="#AA1313" stroke-width="2"/>'
            '<path d="M4 10 H20 M10 10 V20" stroke="#722410" stroke-width="1.8"/>'
            '</svg>'
        )
    if kind == "dictionary":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M4 5.5 C4 4.4 4.9 3.5 6 3.5 H11.5 C12.9 3.5 14 4.6 14 6 V19.5 C14 18.7 13.3 18 12.5 18 H4 V5.5 Z" stroke="#AA1313" stroke-width="1.9"/>'
            '<path d="M20 5.5 C20 4.4 19.1 3.5 18 3.5 H12.5 C11.1 3.5 10 4.6 10 6 V19.5 C10 18.7 10.7 18 11.5 18 H20 V5.5 Z" stroke="#722410" stroke-width="1.9"/>'
            '</svg>'
        )
    if kind == "threshold":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M4 16 H20 M12 4 V20 M8 8 L12 4 L16 8" stroke="#AA1313" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "test":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M9 3 H15 M10 3 V8.5 L5.5 16.5 C4.9 17.6 5.7 19 7 19 H17 C18.3 19 19.1 17.6 18.5 16.5 L14 8.5 V3" stroke="#AA1313" stroke-width="2" stroke-linejoin="round"/>'
            '</svg>'
        )
    if kind == "shap":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<circle cx="11" cy="11" r="6.5" stroke="#AA1313" stroke-width="2"/>'
            '<path d="M16 16 L21 21" stroke="#722410" stroke-width="2.2" stroke-linecap="round"/>'
            '</svg>'
        )
    if kind == "risk":
        return (
            '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
            '<path d="M12 20 C12 20 4 14.8 4 9.2 C4 6.5 6.1 4.5 8.6 4.5 C10.2 4.5 11.4 5.3 12 6.5 C12.6 5.3 13.8 4.5 15.4 4.5 C17.9 4.5 20 6.5 20 9.2 C20 14.8 12 20 12 20 Z" stroke="#AA1313" stroke-width="2"/>'
            '<path d="M8 11.5 H10.2 L11.3 9.2 L12.7 13.8 L13.8 11.5 H16" stroke="#722410" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    return (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none">'
        '<path d="M5 19 V12 M12 19 V6 M19 19 V10" stroke="#AA1313" stroke-width="2.4" stroke-linecap="round"/>'
        '</svg>'
    )


def get_factor_icon_svg(var_name: str, size: int = 24, stroke_color: str = "#AA1313") -> str:
    """Dedicated crisp SVG icon for every clinical field & SHAP driver (reused in Form & Result Card)."""
    if var_name == "age":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<circle cx="12" cy="12" r="9" stroke="{stroke_color}" stroke-width="2"/>'
            f'<path d="M12 7 V12 L15.5 14" stroke="{stroke_color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if var_name == "gender":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<circle cx="9" cy="11" r="4" stroke="{stroke_color}" stroke-width="1.9"/>'
            f'<path d="M9 15 V21 M6.5 18.5 H11.5" stroke="{stroke_color}" stroke-width="1.9" stroke-linecap="round"/>'
            f'<circle cx="15.5" cy="12.5" r="3.8" stroke="#722410" stroke-width="1.9"/>'
            f'<path d="M18.2 9.8 L21 7 M18 7 H21 V10" stroke="#722410" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if var_name == "ever_married":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<circle cx="9.2" cy="14" r="5" stroke="{stroke_color}" stroke-width="1.9"/>'
            f'<circle cx="15.2" cy="14" r="5" stroke="#722410" stroke-width="1.9"/>'
            f'<polygon points="15.2,5.5 17.6,7.6 15.2,9.4 12.8,7.6" fill="#FFE4E4" stroke="{stroke_color}" stroke-width="1.5" stroke-linejoin="round"/>'
            '</svg>'
        )
    if var_name == "work_type":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<circle cx="15" cy="8.5" r="3.2" stroke="{stroke_color}" stroke-width="1.8"/>'
            f'<path d="M15 3.8 V5.2 M15 11.8 V13.2 M10.3 8.5 H11.7 M18.3 8.5 H19.7 M11.7 5.2 L12.7 6.2 M17.3 10.8 L18.3 11.8 M18.3 5.2 L17.3 6.2 M12.7 10.8 L11.7 11.8" stroke="{stroke_color}" stroke-width="1.5" stroke-linecap="round"/>'
            f'<path d="M3 16.5 H10.5 L13.5 18 H19.5 C20.4 18 21 18.7 20.6 19.5 C20.3 20.1 19.7 20.5 19 20.5 H10.5 L6.5 19 H3 V16.5 Z" stroke="#722410" stroke-width="1.8" stroke-linejoin="round"/>'
            '</svg>'
        )
    if var_name == "residence_type":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<path d="M3.5 11.5 L12 4.5 L20.5 11.5" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="M6 10.5 V19.5 H18 V10.5" stroke="{stroke_color}" stroke-width="2" stroke-linejoin="round"/>'
            f'<rect x="10" y="14" width="4" height="5.5" stroke="#722410" stroke-width="1.8"/>'
            '</svg>'
        )
    if var_name == "avg_glucose_level":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<path d="M12 3 C12 3 6 10 6 14.2 C6 17.6 8.7 20.3 12 20.3 C15.3 20.3 18 17.6 18 14.2 C18 10 12 3 12 3 Z" stroke="{stroke_color}" stroke-width="2"/>'
            f'<path d="M12 11 V17 M9 14 H15" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round"/>'
            '</svg>'
        )
    if var_name in ("weight", "bmi"):
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<rect x="3.5" y="4" width="17" height="16.5" rx="3" stroke="{stroke_color}" stroke-width="2"/>'
            f'<path d="M8 11.5 A4 4 0 0 1 16 11.5" stroke="#722410" stroke-width="1.9" stroke-linecap="round"/>'
            f'<path d="M12 11.5 L14.5 8.2" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="12" cy="11.5" r="1.2" fill="{stroke_color}"/>'
            f'<path d="M7.5 16.5 H16.5" stroke="#722410" stroke-width="1.7" stroke-linecap="round"/>'
            '</svg>'
        )
    if var_name == "height":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<rect x="8" y="3" width="8" height="18" rx="1.8" stroke="{stroke_color}" stroke-width="2"/>'
            f'<path d="M8 7 H12 M8 10.5 H10.8 M8 14 H12 M8 17.5 H10.8" stroke="#722410" stroke-width="1.8" stroke-linecap="round"/>'
            '</svg>'
        )
    if var_name == "hypertension":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<path d="M12 20 C12 20 4 14.8 4 9.2 C4 6.5 6.1 4.5 8.6 4.5 C10.2 4.5 11.4 5.3 12 6.5 C12.6 5.3 13.8 4.5 15.4 4.5 C17.9 4.5 20 6.5 20 9.2 C20 14.8 12 20 12 20 Z" stroke="{stroke_color}" stroke-width="2" fill="rgba(170,19,19,0.08)"/>'
            f'<path d="M7 11.5 H9.8 L11 8.8 L12.8 14 L14.2 11.5 H17" stroke="{stroke_color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>'
        )
    if var_name == "heart_disease":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<path d="M12 20 C12 20 4 14.8 4 9.2 C4 6.5 6.1 4.5 8.6 4.5 C10.2 4.5 11.4 5.3 12 6.5 C12.6 5.3 13.8 4.5 15.4 4.5 C17.9 4.5 20 6.5 20 9.2 C20 14.8 12 20 12 20 Z" stroke="{stroke_color}" stroke-width="2"/>'
            '</svg>'
        )
    if var_name == "smoking_status":
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none">'
            f'<rect x="3" y="14" width="14" height="4" rx="1" stroke="{stroke_color}" stroke-width="1.9"/>'
            f'<path d="M7 14 V18 M19 14 V18 M17 10 C17 8 19 8 19 6 C19 4.5 20.5 4.5 20.5 3" stroke="#722410" stroke-width="1.8" stroke-linecap="round"/>'
            '</svg>'
        )
    return get_brain_badge_svg(size=size, stroke_color=stroke_color)


def get_radial_gauge_svg(prob: float, thr_used: float, main_color: str, size: int = 110) -> str:
    """Crisp circular progress ring SVG embedded directly inside the Result Card."""
    pct = max(0.0, min(100.0, prob * 100.0))
    r = 42.0
    circ = 2.0 * 3.14159265 * r
    offset = circ * (1.0 - pct / 100.0)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 108 108" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Risk percentage ring">'
        f'<circle cx="54" cy="54" r="{r}" fill="rgba(255,255,255,0.12)" stroke="rgba(255,255,255,0.28)" stroke-width="9"/>'
        f'<circle cx="54" cy="54" r="{r}" fill="none" stroke="#FFFFFF" stroke-width="9" stroke-linecap="round" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" transform="rotate(-90 54 54)"/>'
        f'<text x="54" y="51" text-anchor="middle" fill="#FFFFFF" font-family="Inter,sans-serif" font-size="21" font-weight="800">{pct:.1f}%</text>'
        f'<text x="54" y="68" text-anchor="middle" fill="rgba(255,255,255,0.88)" font-family="Inter,sans-serif" font-size="9.5" font-weight="600">CUTOFF {thr_used*100:.0f}%</text>'
        '</svg>'
    )


def get_warning_sign_svg(size: int = 52) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Warning sign">'
        '<path d="M12 2.4 L22.2 20.4 C22.6 21.1 22.1 22 21.3 22 H2.7 C1.9 22 1.4 21.1 1.8 20.4 L12 2.4 Z" fill="#DC2626" stroke="#7E0D0D" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path d="M12 8.2 V14.2" stroke="#FFFFFF" stroke-width="2.7" stroke-linecap="round"/>'
        '<circle cx="12" cy="17.8" r="1.5" fill="#FFFFFF"/>'
        '</svg>'
    )


def get_white_icon_svg(kind: str, size: int = 30) -> str:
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
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M3 12 H7 L9.5 6 L13.5 18 L16.5 12 H21" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


def render_section_heading(title: str, subtitle: str = "", eyebrow: str = "", icon_kind: str = "dive") -> None:
    eyebrow_html = f'<div class="section-eyebrow">{html_lib.escape(eyebrow)}</div>' if eyebrow else ""
    sub_html = f'<p class="section-sub">{html_lib.escape(subtitle)}</p>' if subtitle else ""
    icon_svg = get_subheading_icon_svg(icon_kind)
    render_html(
        f'<div class="section-heading-wrap">'
        f'{eyebrow_html}'
        f'<div class="section-title-row">'
        f'<span class="section-icon-badge">{icon_svg}</span>'
        f'<div class="section-title-grad">{html_lib.escape(title)}</div>'
        f'</div>'
        f'{sub_html}</div>'
    )


def render_field_icon_label(text: str, icon_kind: str) -> None:
    render_html(
        f'<div class="field-icon-label">'
        f'{get_factor_icon_svg(icon_kind, size=18)}'
        f'<span>{html_lib.escape(text)}</span>'
        f'</div>'
    )


_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(%?)")


def wrap_countup_numbers(raw_text: str) -> str:
    """Escape text and wrap numeric tokens in count-up spans for smooth rolling animations."""
    escaped = html_lib.escape(raw_text).replace("-&gt;", "&rarr;")

    def _repl(m: re.Match) -> str:
        num_str = m.group(1)
        suffix = m.group(2) or ""
        use_comma = "1" if "," in num_str else "0"
        clean_num = num_str.replace(",", "")
        dec = len(clean_num.split(".")[1]) if "." in clean_num else 0
        return (
            f'<span class="roll-num count-up-num" '
            f'data-val="{clean_num}" data-dec="{dec}" data-comma="{use_comma}" data-suffix="{suffix}">'
            f'{num_str}{suffix}</span>'
        )

    return _NUM_TOKEN_RE.sub(_repl, escaped)


def render_red_kpi_card(col, label: str, value: str, sub: str, icon_kind: str, delay_cls: str = "anim-d1") -> None:
    svg_icon = get_white_icon_svg(icon_kind, size=32)
    val_html = wrap_countup_numbers(value)
    render_html(
        f'<div class="kpi-red-card {delay_cls}">'
        f'<div class="kpi-red-top">'
        f'<div><div class="kpi-red-label">{html_lib.escape(label)}</div><div class="kpi-red-value">{val_html}</div></div>'
        f'<div class="kpi-red-icon">{svg_icon}</div>'
        f'</div>'
        f'<div class="kpi-red-sub">{html_lib.escape(sub)}</div>'
        f'</div>',
        target=col,
    )


def render_white_metric_card(col, label: str, value: str, sub: str, accent: str = PRIMARY_RED) -> None:
    val_html = wrap_countup_numbers(value)
    render_html(
        f'<div class="kpi-white-card" style="border-top-color:{accent};">'
        f'<div style="font-size:0.74rem;font-weight:700;color:{TEXT_SECONDARY};text-transform:uppercase;letter-spacing:0.45px;margin-bottom:0.25rem;">{html_lib.escape(label)}</div>'
        f'<div style="font-family:Inter,sans-serif;font-size:1.48rem;font-weight:700;color:{TEXT_PRIMARY};line-height:1.15;overflow:hidden;">{val_html}</div>'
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
    highlight_set = set(highlight_rows or [])
    badge_set = set(badge_cols or [])

    col_en_map = {
        "variabel": "Variable",
        "uji": "Statistical Test",
        "statistik": "Test Statistic",
        "p_value": "p-value",
        "effect_size": "Effect Size",
        "p_adj_bh": "BH-Adjusted p-value",
        "p_adj": "Adjusted p-value",
        "signifikan_(adj<0.05)": "Significant (adj < 0.05)",
        "signifikan": "Significant",
        "mutual_info": "Mutual Information",
        "skenario": "Imbalance Strategy",
        "fitur": "Feature",
        "metode": "Method",
        "korelasi": "Correlation",
    }
    def _clean_header(c: Any) -> str:
        raw = str(c).strip()
        return col_en_map.get(raw.lower(), raw.replace("_", " "))

    ths = "".join(f"<th>{html_lib.escape(_clean_header(col))}</th>" for col in df.columns)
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


def render_chart_card(fig: go.Figure, target: Any = None, height: int = 370, show_legend: bool = True) -> None:
    fig.update_layout(
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
        title=dict(font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color=TEXT_PRIMARY), x=0.01, xanchor="left"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=22, r=22, t=54, b=34),
        showlegend=show_legend,
        transition=dict(duration=600, easing="cubic-in-out"),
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

    dest = st if (target is None or target is st) else target
    dest.plotly_chart(fig, use_container_width=True)


def render_chart_note_and_guide(
    short_note: str,
    how_to_read: str,
    detailed_insight: str,
    guide_label: str = "How to Read This Chart & Detailed Notes",
) -> None:
    """Always display a prominent red takeaway directly under the chart, plus an expandable reading guide."""
    render_html(
        f'<div class="chart-takeaway-inline">'
        f'<span class="chart-takeaway-label">Takeaway</span>'
        f'<span class="text-anim">{html_lib.escape(short_note)}</span>'
        f'</div>'
    )
    with st.expander(guide_label, expanded=False):
        st.markdown(f"**How to read this chart:** {how_to_read}")
        st.markdown(f"**Detailed finding:** {detailed_insight}")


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
    model_path = ART_DIR / "best_model_pipeline.joblib"
    if not model_path.exists():
        return None, f"Saved model not found at `{model_path}`."
    try:
        import sklearn.compose._column_transformer as _ct

        if not hasattr(_ct, "_RemainderColsList"):
            class _RemainderColsList(list):
                pass
            _ct._RemainderColsList = _RemainderColsList

        pipeline = joblib.load(model_path)
        return pipeline, None
    except Exception as exc:
        return None, f"Unable to load `{model_path}`: {exc}."


# ==============================================================================
# 4. METRIC, COLUMN-INSPECTION, SHAP & PNG RESULT CARD HELPERS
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


def format_driver_display(feat_name: str, shap_val: float, x_in: pd.DataFrame) -> Tuple[str, str]:
    """Build concise label + value string for top SHAP driver tiles and PNG card."""
    var = map_feature_to_variable(feat_name)
    sign = "+" if shap_val >= 0 else ""
    if feat_name == "age":
        val_txt = f"Age {int(round(float(x_in['age'].iloc[0])))} ({sign}{shap_val:.2f})"
    elif feat_name == "avg_glucose_level":
        val_txt = f"Glucose {float(x_in['avg_glucose_level'].iloc[0]):.1f} ({sign}{shap_val:.2f})"
    elif feat_name == "bmi":
        bmi_v = x_in["bmi"].iloc[0]
        b_str = "Auto" if pd.isna(bmi_v) else f"{float(bmi_v):.1f}"
        val_txt = f"BMI {b_str} ({sign}{shap_val:.2f})"
    elif var == "hypertension":
        val_txt = f"Hypertension ({sign}{shap_val:.2f})"
    elif var == "heart_disease":
        val_txt = f"Heart Disease ({sign}{shap_val:.2f})"
    else:
        val_txt = f"{prettify_feature_name(feat_name)} ({sign}{shap_val:.2f})"
    return var, val_txt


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


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp TrueType font on Linux/Windows/macOS with safe Pillow fallback."""
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_pil_factor_icon(draw: ImageDraw.ImageDraw, var_code: str, cx: int, cy: int, color: str) -> None:
    """Draw clean vector-style clinical icons directly on the Pillow PNG card."""
    if var_code == "age":
        draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline=color, width=4)
        draw.line([cx, cy - 11, cx, cy], fill=color, width=4)
        draw.line([cx, cy, cx + 9, cy + 6], fill=color, width=4)
    elif var_code == "avg_glucose_level":
        draw.polygon([(cx, cy - 21), (cx - 14, cy + 2), (cx + 14, cy + 2)], fill=color)
        draw.ellipse([cx - 14, cy - 5, cx + 14, cy + 21], fill=color)
        draw.line([cx, cy + 1, cx, cy + 14], fill="#FFFFFF", width=3)
        draw.line([cx - 6, cy + 7, cx + 6, cy + 7], fill="#FFFFFF", width=3)
    elif var_code in ("hypertension", "heart_disease"):
        draw.ellipse([cx - 18, cy - 15, cx + 2, cy + 5], fill=color)
        draw.ellipse([cx - 2, cy - 15, cx + 18, cy + 5], fill=color)
        draw.polygon([(cx - 17, cy - 2), (cx + 17, cy - 2), (cx, cy + 20)], fill=color)
        if var_code == "hypertension":
            draw.line([(cx - 11, cy), (cx - 4, cy), (cx - 1, cy - 7), (cx + 3, cy + 7), (cx + 6, cy), (cx + 11, cy)], fill="#FFFFFF", width=3)
    elif var_code == "ever_married":
        draw.ellipse([cx - 19, cy - 8, cx + 3, cy + 14], outline=color, width=4)
        draw.ellipse([cx - 3, cy - 8, cx + 19, cy + 14], outline=color, width=4)
        draw.polygon([(cx + 8, cy - 18), (cx + 14, cy - 12), (cx + 8, cy - 6), (cx + 2, cy - 12)], fill=color)
    elif var_code == "residence_type":
        draw.polygon([(cx, cy - 19), (cx - 20, cy - 1), (cx + 20, cy - 1)], outline=color, fill=color)
        draw.rectangle([cx - 13, cy - 1, cx + 13, cy + 18], outline=color, width=4)
        draw.rectangle([cx - 4, cy + 6, cx + 4, cy + 18], fill=color)
    elif var_code == "smoking_status":
        draw.rectangle([cx - 20, cy + 4, cx + 10, cy + 14], outline=color, width=4)
        draw.line([cx + 15, cy + 4, cx + 15, cy + 14], fill=color, width=4)
        draw.arc([cx + 4, cy - 16, cx + 18, cy], start=270, end=90, fill=color, width=3)
    elif var_code == "work_type":
        draw.rounded_rectangle([cx - 18, cy - 8, cx + 18, cy + 16], radius=5, outline=color, width=4)
        draw.rectangle([cx - 7, cy - 16, cx + 7, cy - 8], outline=color, width=4)
        draw.line([cx - 18, cy + 2, cx + 18, cy + 2], fill=color, width=3)
    elif var_code in ("bmi", "weight"):
        draw.rounded_rectangle([cx - 18, cy - 18, cx + 18, cy + 18], radius=6, outline=color, width=4)
        draw.arc([cx - 11, cy - 10, cx + 11, cy + 10], start=180, end=360, fill=color, width=3)
        draw.line([cx, cy + 1, cx + 7, cy - 7], fill=color, width=3)
    else:
        draw.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], outline=color, width=4)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=color)


def generate_result_card_png(
    prob: float,
    thr_used: float,
    risk_tier: str,
    tier_label: str,
    top_3_items: List[Tuple[str, str]],
    other_note_text: str,
    warning_text: str,
) -> bytes:
    """Render a polished health-status card PNG using pure Pillow (no extra dependencies)."""
    theme_map = {
        "high": ("#881313", "#DC2626", "#FEF2F2", "#FCA5A5"),
        "moderate": ("#B45309", "#F59E0B", "#FFFBEB", "#FCD34D"),
        "low": ("#047857", "#108981", "#ECFDF5", "#6EE7B7"),
    }
    dark_c, main_c, soft_c, border_c = theme_map.get(risk_tier, theme_map["moderate"])

    W, H = 1600, 1020
    img = Image.new("RGB", (W, H), "#F4F6F9")
    draw = ImageDraw.Draw(img)

    f_pill = _load_pil_font(22, bold=True)
    f_score = _load_pil_font(52, bold=True)
    f_sub = _load_pil_font(26, bold=False)
    f_sec = _load_pil_font(30, bold=True)
    f_tile = _load_pil_font(28, bold=True)
    f_note = _load_pil_font(23, bold=False)
    f_warn_t = _load_pil_font(26, bold=True)
    f_warn_b = _load_pil_font(21, bold=False)
    f_ring = _load_pil_font(34, bold=True)
    f_ring_s = _load_pil_font(16, bold=True)
    f_bang = _load_pil_font(48, bold=True)

    # Outer card
    draw.rounded_rectangle([36, 32, W - 36, H - 32], radius=36, fill="#FFFFFF", outline=border_c, width=5)

    # Header band
    draw.rounded_rectangle([36, 32, W - 36, 290], radius=36, fill=dark_c)
    draw.rectangle([36, 240, W - 36, 290], fill=dark_c)

    # "YOUR STATUS" pill
    draw.rounded_rectangle([88, 66, 315, 108], radius=21, fill=main_c)
    draw.text((114, 74), "YOUR STATUS", font=f_pill, fill="#FFFFFF")

    draw.text((88, 126), f"Risk score {prob:.2f}", font=f_score, fill="#FFFFFF")
    draw.text((88, 198), f"{tier_label}", font=f_sub, fill="#FFF5F5")
    draw.text((88, 236), f"StrokeScope Clinical Risk Summary  |  Cutoff: {thr_used:.2f}", font=_load_pil_font(20), fill="#FFE4E4")

    # Circular percentage ring on header right-center
    rx, ry, rr = W - 330, 162, 76
    draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline="#FFFFFF", width=3)
    draw.arc([rx - rr + 8, ry - rr + 8, rx + rr - 8, ry + rr - 8], start=0, end=360, fill="#FFFFFF", width=12)
    sweep_deg = max(8, int(round(prob * 360)))
    draw.arc([rx - rr + 8, ry - rr + 8, rx + rr - 8, ry + rr - 8], start=-90, end=-90 + sweep_deg, fill=soft_c, width=14)
    pct_str = f"{prob * 100:.1f}%"
    draw.text((rx - 52, ry - 26), pct_str, font=f_ring, fill="#FFFFFF")
    draw.text((rx - 44, ry + 18), "RISK SCORE", font=f_ring_s, fill="#FFE4E4")

    # Expressive brain emblem on far right of header
    cx, cy = W - 142, 162
    draw.ellipse([cx - 72, cy - 72, cx + 72, cy + 72], fill=soft_c, outline="#FFFFFF", width=5)
    draw.ellipse([cx - 50, cy - 40, cx + 2, cy + 36], fill="#FFFFFF", outline=dark_c, width=4)
    draw.ellipse([cx - 2, cy - 40, cx + 50, cy + 36], fill="#FFFFFF", outline=dark_c, width=4)
    draw.line([cx, cy - 40, cx, cy + 44], fill=dark_c, width=4)
    draw.ellipse([cx - 26, cy - 13, cx - 15, cy - 2], fill=dark_c)
    draw.ellipse([cx + 15, cy - 13, cx + 26, cy - 2], fill=dark_c)
    if risk_tier == "high":
        draw.line([cx - 32, cy - 22, cx - 13, cy - 15], fill=dark_c, width=4)
        draw.line([cx + 32, cy - 22, cx + 13, cy - 15], fill=dark_c, width=4)
        draw.arc([cx - 20, cy + 8, cx + 20, cy + 30], start=200, end=340, fill=dark_c, width=5)
    elif risk_tier == "moderate":
        draw.line([cx - 20, cy + 16, cx + 20, cy + 16], fill=dark_c, width=5)
    else:
        draw.arc([cx - 22, cy - 2, cx + 22, cy + 28], start=15, end=165, fill=dark_c, width=5)

    # Top 3 SHAP Drivers section
    draw.text((88, 324), "Top 3 SHAP Drivers for This Patient", font=f_sec, fill=dark_c)

    y_cur = 382
    for v_code, label_txt in top_3_items[:3]:
        draw.rounded_rectangle([88, y_cur, W - 88, y_cur + 96], radius=20, fill=soft_c, outline=border_c, width=3)
        draw.rounded_rectangle([110, y_cur + 14, 178, y_cur + 82], radius=16, fill="#FFFFFF", outline=border_c, width=2)
        _draw_pil_factor_icon(draw, v_code, 144, y_cur + 48, dark_c)
        draw.text((206, y_cur + 30), label_txt, font=f_tile, fill="#1F2937")
        y_cur += 114

    # Other factors note
    draw.rounded_rectangle([88, y_cur + 4, W - 88, y_cur + 56], radius=12, fill="#F8FAFC", outline="#CBD5E1", width=2)
    draw.text((112, y_cur + 17), other_note_text[:115], font=f_note, fill="#475569")

    # Huge Prominent Warning Banner at bottom
    wy0, wy1 = H - 210, H - 62
    draw.rounded_rectangle([88, wy0, W - 88, wy1], radius=22, fill="#FEE2E2", outline="#991B1B", width=5)
    tx, ty = 162, (wy0 + wy1) // 2
    draw.polygon([(tx, ty - 48), (tx - 50, ty + 40), (tx + 50, ty + 40)], fill="#DC2626", outline="#7F1D1D")
    draw.text((tx - 10, ty - 20), "!", font=f_bang, fill="#FFFFFF")

    draw.text((240, wy0 + 22), "WARNING: SCREENING TOOL, NOT A MEDICAL DIAGNOSIS", font=f_warn_t, fill="#7F1D1D")
    wrapped = textwrap.wrap(warning_text, width=88)[:2]
    for i, line in enumerate(wrapped):
        draw.text((240, wy0 + 62 + i * 30), line, font=f_warn_b, fill="#7F1D1D")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return buf.getvalue()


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

    aw_l, aw_r = st.columns([1.15, 1], gap="large")
    with aw_l:
        render_html(
            f'<div class="awareness-box anim-d1">'
            f'<div class="section-eyebrow">{html_lib.escape(CONTENT["p1_awareness_eyebrow"])}</div>'
            f'<div class="section-title-grad" style="font-size:1.6rem;margin-bottom:0.55rem;">{html_lib.escape(CONTENT["p1_awareness_title"])}</div>'
            f'<p class="text-anim" style="font-size:0.95rem;line-height:1.68;color:{TEXT_PRIMARY};margin:0 0 1rem 0;">{html_lib.escape(CONTENT["p1_awareness_body"])}</p>'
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

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    render_red_kpi_card(k1, "Total Patients", f"{n_total:,}", "Cleaned from 5,110 raw records", "patients", "anim-d1")
    render_red_kpi_card(k2, "Stroke Cases", f"{pct_stroke:.2f}%", f"{n_stroke:,} recorded events (minority class)", "stroke", "anim-d2")
    render_red_kpi_card(k3, "Non-Stroke Cases", f"{pct_non_stroke:.2f}%", f"{n_non_stroke:,} patients without stroke", "healthy", "anim-d3")
    render_red_kpi_card(k4, "Missing BMI Handled", f"{n_missing_bmi:,} -> {rem_missing}", "Filled via KNN (k=10), zero leakage", "bmi", "anim-d4")

    st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)

    col_data, col_ref = st.columns([1.15, 1], gap="large")
    with col_data:
        render_section_heading("Dataset Overview & Preview", eyebrow="SOURCE & RECORDS", icon_kind="benchmark")
        render_html(
            f'<div class="med-card" style="padding:1.05rem 1.25rem;margin-bottom:0.75rem;">'
            f'<p class="text-anim" style="font-size:0.89rem;line-height:1.58;color:{TEXT_PRIMARY};margin:0 0 0.85rem 0;">'
            f'{html_lib.escape(CONTENT["p1_dataset_context"])}'
            f'</p>'
            f'<a class="kaggle-btn" href="{KAGGLE_URL}" target="_blank" rel="noopener noreferrer">'
            f'Open Original Dataset on Kaggle -></a>'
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
        render_section_heading("Clinical Reference", eyebrow="VARIABLE DICTIONARY", icon_kind="dictionary")
        st.caption("Plain-English guide to each column in the cleaned dataset.")
        dict_df = pd.DataFrame(
            [
                ("age", "Numeric", "Patient age in years (0.08 to 82.0)."),
                ("avg_glucose_level", "Numeric", "Average blood glucose level (mg/dL)."),
                ("bmi", "Numeric", "Body Mass Index (kg/m^2)."),
                ("gender", "Categorical", "Female or Male (1 'Other' row removed)."),
                ("hypertension", "Binary", "High blood pressure history (1 = Yes, 0 = No)."),
                ("heart_disease", "Binary", "Recorded heart condition (1 = Yes, 0 = No)."),
                ("ever_married", "Categorical", "Marital history (Yes / No)."),
                ("work_type", "Categorical", "Private, Self-employed, Govt_job, children, Never_worked."),
                ("residence_type", "Categorical", "Urban or Rural living environment."),
                ("smoking_status", "Categorical", "never smoked, formerly smoked, smokes, or Unknown."),
                ("stroke", "Target", "Outcome: 1 = Stroke occurred, 0 = No Stroke."),
                ("bmi_imputed_flag", "Flag", "1 if BMI was originally missing and KNN-imputed."),
            ],
            columns=["Variable", "Type", "Description"],
        )
        render_styled_table(dict_df, badge_cols=["Type"], max_height=468)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    render_section_heading(CONTENT["p1_cleaning_title"], CONTENT["p1_cleaning_sub"], eyebrow="DATA QUALITY PIPELINE", icon_kind="journey")
    steps = CONTENT["p1_cleaning_steps"]
    st.session_state.setdefault("cleaning_step_idx", 0)
    st.session_state.setdefault("clean_slider_widget", st.session_state["cleaning_step_idx"])

    def _step_cleaning(delta: int) -> None:
        nxt = min(len(steps) - 1, max(0, st.session_state["cleaning_step_idx"] + delta))
        st.session_state["cleaning_step_idx"] = nxt
        st.session_state["clean_slider_widget"] = nxt

    def _sync_slider() -> None:
        st.session_state["cleaning_step_idx"] = int(st.session_state["clean_slider_widget"])

    step_labels = [f"{s['step']} - {s['title']}" for s in steps]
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
        f'{html_lib.escape(cur["title"])}: <span class="text-shimmer-inline">{html_lib.escape(cur["highlight"])}</span>'
        f'</div>'
        f'<p class="text-anim" style="font-size:0.92rem;color:{TEXT_SECONDARY};margin:0;line-height:1.55;">{html_lib.escape(cur["detail"])}</p>'
        f'</div>'
    )

    render_section_heading(CONTENT["p1_knn_title"], eyebrow="IMPUTATION BENCHMARK", icon_kind="dive")
    rmse_df = load_imputation_rmse()
    c_bar, c_txt = st.columns([1.45, 1], gap="large")
    plot_rmse = rmse_df.sort_values("RMSE", ascending=False).reset_index(drop=True)
    min_rmse = float(plot_rmse["RMSE"].min())
    colors = [PRIMARY_RED if abs(v - min_rmse) < 1e-6 else "#E8BABA" for v in plot_rmse["RMSE"]]
    labels_txt = [f"{v:.3f} (Lowest Error)" if abs(v - min_rmse) < 1e-6 else f"{v:.3f}" for v in plot_rmse["RMSE"]]
    fig_rmse = go.Figure(
        go.Bar(
            y=plot_rmse["Method"],
            x=plot_rmse["RMSE"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=labels_txt,
            textposition="outside",
            textfont=dict(size=12, color=TEXT_PRIMARY, family="Inter"),
            hovertemplate="<b>%{y}</b><br>Holdout RMSE: %{x:.3f} kg/m^2<extra></extra>",
        )
    )
    fig_rmse.update_layout(
        title="BMI Imputation Error (10% Holdout RMSE)",
        xaxis_title="RMSE (kg/m^2, lower is better)",
        yaxis_title="",
        xaxis_range=[0, float(plot_rmse["RMSE"].max()) * 1.42],
    )
    fig_rmse.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig_rmse.update_yaxes(showgrid=False)
    render_chart_card(fig_rmse, target=c_bar, height=275, show_legend=False)

    with c_txt:
        render_html(
            f'<div class="med-card" style="height:100%;display:flex;flex-direction:column;justify-content:center;">'
            f'<div style="font-size:0.78rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;letter-spacing:0.6px;margin-bottom:0.35rem;">Takeaway</div>'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.15rem;font-weight:700;color:{TEXT_PRIMARY};margin-bottom:0.45rem;">'
            f'KNN (k=10) Wins with RMSE {wrap_countup_numbers(f"{min_rmse:.3f}")}</div>'
            f'<p class="text-anim" style="font-size:0.9rem;line-height:1.6;color:{TEXT_SECONDARY};margin:0;">{html_lib.escape(CONTENT["p1_knn_summary"])}</p>'
            f'</div>'
        )

    render_html("</div>")


# ==============================================================================
# 7. PAGE 2: EXPLORING THE PATTERNS
# Order:
#   1) Interactive Cohort Filter Panel
#   2) SUMMARY (2x2 KPI cards with illustrations)
#   3) CORE SIGNALS : Outcome Imbalance & Age Progression
#   4) INTERACTIVE DEEP DIVE: Focused Clinical Comparisons
# ==============================================================================
def reset_eda_filters(smoke_defaults: List[str], work_defaults: List[str]) -> None:
    st.session_state["eda_age"] = (0, 82)
    st.session_state["eda_gender"] = ["Female", "Male"]
    st.session_state["eda_hyp"] = "All"
    st.session_state["eda_heart"] = "All"
    st.session_state["eda_smoke"] = smoke_defaults
    st.session_state["eda_work"] = work_defaults


def build_animated_age_progression_fig(dff: pd.DataFrame) -> go.Figure:
    bins = [0, 30, 45, 60, 75, 120]
    labels = ["< 30", "30-44", "45-59", "60-74", "75+"]
    age_grp = pd.cut(dff["age"], bins=bins, labels=labels, right=False)
    ar = dff.assign(age_group=age_grp).groupby("age_group", observed=False)["stroke"].agg(["mean", "count"]).reset_index()
    ar["rate_pct"] = ar["mean"].fillna(0.0) * 100.0
    ymax = max(float(ar["rate_pct"].max()) * 1.35, 6.0)

    bar_colors = ["#E8A8A8", "#D87C7C", "#C44E4E", "#B02525", PRIMARY_RED]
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
        title="Stroke Rate Across Age Brackets",
        xaxis_title="Age Group (Years)",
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
                        label="Play Wipe",
                        method="animate",
                        args=[None, {"frame": {"duration": 380, "redraw": True}, "fromcurrent": False, "transition": {"duration": 240}}],
                    )
                ],
            )
        ],
    )
    return fig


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

    # 1) Interactive Cohort Filter Panel
    render_section_heading(
        "Interactive Cohort Filter Panel",
        "Filter patients below to update the summary cards and charts.",
        eyebrow="COHORT CONTROLS",
        icon_kind="filter",
    )

    with st.container(border=True):
        g1, g2, g3 = st.columns([1.15, 1, 1.3], gap="large")
        with g1:
            render_html(f'<div class="text-anim" style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Demographics</div>')
            age_range = st.slider("Age Range (Years)", 0, 82, key="eda_age")
            sel_gender = st.multiselect("Gender", ["Female", "Male"], key="eda_gender")
        with g2:
            render_html(f'<div class="text-anim" style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Clinical History</div>')
            sel_hyp = st.selectbox("Hypertension", ["All", "Yes (1)", "No (0)"], key="eda_hyp")
            sel_heart = st.selectbox("Heart Disease", ["All", "Yes (1)", "No (0)"], key="eda_heart")
        with g3:
            render_html(f'<div class="text-anim" style="font-size:0.76rem;font-weight:700;color:{PRIMARY_RED};text-transform:uppercase;margin-bottom:0.35rem;">Lifestyle & Employment</div>')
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
                    f"**{int(dff['stroke'].sum()):,} strokes** (**{dff['stroke'].mean()*100:.2f}%** rate)."
                )
        with act_r:
            st.button("Reset All Filters", type="secondary", use_container_width=True, on_click=reset_eda_filters, args=(all_smoke, all_work))

    if dff.empty:
        st.warning("No patients match these filter settings. Reset or widen filters.")
        render_html("</div>")
        return

    med_a1 = dff.loc[dff["stroke"] == 1, "age"].median() if (dff["stroke"] == 1).any() else np.nan
    med_a0 = dff.loc[dff["stroke"] == 0, "age"].median() if (dff["stroke"] == 0).any() else np.nan
    rate_all = dff["stroke"].mean() * 100.0
    hyp_r = dff.loc[dff["hypertension"] == 1, "stroke"].mean() * 100.0 if (dff["hypertension"] == 1).any() else np.nan
    hd_r = dff.loc[dff["heart_disease"] == 1, "stroke"].mean() * 100.0 if (dff["heart_disease"] == 1).any() else np.nan
    g1_med = dff.loc[dff["stroke"] == 1, "avg_glucose_level"].median() if (dff["stroke"] == 1).any() else np.nan
    g0_med = dff.loc[dff["stroke"] == 0, "avg_glucose_level"].median() if (dff["stroke"] == 0).any() else np.nan

    # 2) SUMMARY
    render_section_heading("SUMMARY", "Key cohort metrics at a glance.", eyebrow="COHORT HIGHLIGHTS", icon_kind="summary")
    takeaways = [
        (
            "imbalance",
            f"{rate_all:.2f}%",
            "Stroke Rate in Selection",
            f"{int(dff['stroke'].sum()):,} of {len(dff):,} filtered rows; class imbalance favors Recall & PR-AUC.",
        ),
        (
            "age",
            f"{med_a1:.0f} vs {med_a0:.0f} yrs" if pd.notna(med_a1) and pd.notna(med_a0) else "N/A",
            "Median Age (Stroke vs. No Stroke)",
            "Older age stands out clearly among recorded stroke cases.",
        ),
        (
            "heart",
            f"{hd_r:.1f}% / {hyp_r:.1f}%" if pd.notna(hd_r) and pd.notna(hyp_r) else "N/A",
            "Stroke Rate: Heart Disease / Hypertension",
            "Cardiovascular history coincides with higher stroke rates.",
        ),
        (
            "glucose",
            f"{g1_med:.1f} vs {g0_med:.1f}" if pd.notna(g1_med) and pd.notna(g0_med) else "N/A",
            "Median Glucose (mg/dL)",
            "Higher glucose levels appear more often in stroke cases.",
        ),
    ]
    t_top = st.columns(2, gap="medium")
    t_bot = st.columns(2, gap="medium")
    for slot, (ik, sv_txt, tt, td) in zip([t_top[0], t_top[1], t_bot[0], t_bot[1]], takeaways):
        render_html(
            f'<div class="takeaway-card">'
            f'<div class="takeaway-icon">{get_white_icon_svg(ik, size=26)}</div>'
            f'<div>'
            f'<div class="takeaway-stat">{wrap_countup_numbers(sv_txt)}</div>'
            f'<div class="takeaway-title text-anim">{html_lib.escape(tt)}</div>'
            f'<p class="takeaway-desc">{html_lib.escape(td)}</p>'
            f'</div>'
            f'</div>',
            target=slot,
        )

    # 3) CORE SIGNALS : Outcome Imbalance & Age Progression
    render_section_heading(
        "CORE SIGNALS : Outcome Imbalance & Age Progression",
        "Compare target balance on the left with age-bracket stroke rates on the right.",
        eyebrow="PRIMARY PATTERNS",
        icon_kind="signals",
    )
    c1, c2 = st.columns([1, 1.3], gap="large")
    cls_counts = dff["stroke_label"].value_counts().reset_index()
    cls_counts.columns = ["Outcome", "Patients"]
    fig_donut = px.pie(
        cls_counts,
        names="Outcome",
        values="Patients",
        hole=0.62,
        color="Outcome",
        color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": PRIMARY_RED},
        title="Outcome Share in Filtered Cohort",
    )
    fig_donut.update_traces(
        textinfo="percent+label",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
        hovertemplate="<b>%{label}</b><br>%{value:,} patients (%{percent})<extra></extra>",
    )
    fig_donut.add_annotation(
        text=f"<b>{rate_all:.2f}%</b><br><span style='font-size:11px'>Stroke</span>",
        x=0.5,
        y=0.5,
        font=dict(size=17, color=PRIMARY_RED),
        showarrow=False,
    )
    render_chart_card(fig_donut, target=c1, height=365)
    with c1:
        render_chart_note_and_guide(
            short_note=f"Stroke makes up {rate_all:.2f}% ({int(dff['stroke'].sum()):,}) of this selection.",
            how_to_read="Compare the red slice (Stroke) against the grey ring (No Stroke); the center shows the exact percentage.",
            detailed_insight="Because stroke is a small share of the cohort, a model guessing 'No Stroke' for everyone looks accurate on paper while missing all stroke cases.",
            guide_label="How to Read Donut Chart & Details",
        )

    render_chart_card(build_animated_age_progression_fig(dff), target=c2, height=365, show_legend=False)
    with c2:
        age_note = (
            f"Stroke rate jumps in older age groups (median {med_a1:.0f} yrs for stroke vs. {med_a0:.0f} yrs for no stroke)."
            if pd.notna(med_a1) and pd.notna(med_a0)
            else "Click 'Play Wipe' to step through age brackets."
        )
        render_chart_note_and_guide(
            short_note=age_note,
            how_to_read="Each bar shows observed stroke prevalence within an age bracket from younger (<30) to older (75+); click 'Play Wipe' to animate.",
            detailed_insight="Age drives a steep upward slope in stroke risk, making it the single strongest demographic signal in the dataset.",
            guide_label="How to Read Age Chart & Details",
        )

    # 4) INTERACTIVE DEEP DIVE: Focused Clinical Comparisons
    render_section_heading(
        "INTERACTIVE DEEP DIVE: Focused Clinical Comparisons",
        "Pick a tab to inspect metabolic distributions, comorbidities, lifestyle groups, or correlations.",
        eyebrow="FOCUSED EXPLORATION",
        icon_kind="dive",
    )

    tab_met, tab_cardio, tab_life, tab_corr = st.tabs(
        ["Glucose & BMI", "Cardiovascular History", "Lifestyle & Demographics", "Correlation & Imputation"]
    )

    with tab_met:
        met_pick = st.radio(
            "Measurement:",
            ["Average Glucose Level (mg/dL)", "Body Mass Index (kg/m^2)"],
            horizontal=True,
            key="eda_met_pick",
        )
        mcol = "avg_glucose_level" if "Glucose" in met_pick else "bmi"
        ml, mr = st.columns([1.25, 1], gap="large")

        # Keep No Stroke consistently slate grey (#94A3B8) across Glucose & BMI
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
        render_chart_card(fig_h, target=ml, height=345)

        fig_v = px.violin(
            dff,
            x="stroke_label",
            y=mcol,
            color="stroke_label",
            box=True,
            color_discrete_map={"No Stroke": SLATE_NEUTRAL, "Stroke": "#E11D48"},
            title=f"{met_pick} Distribution Shape",
            labels={"stroke_label": "", mcol: met_pick},
        )
        render_chart_card(fig_v, target=mr, height=345, show_legend=False)

        m1 = dff.loc[dff["stroke"] == 1, mcol].median() if (dff["stroke"] == 1).any() else np.nan
        m0 = dff.loc[dff["stroke"] == 0, mcol].median() if (dff["stroke"] == 0).any() else np.nan
        met_short = (
            f"Stroke median is {m1:.1f} vs. {m0:.1f} in No Stroke (No Stroke stays in grey)."
            if pd.notna(m1) and pd.notna(m0)
            else "Single outcome group in current filter."
        )
        render_chart_note_and_guide(
            short_note=met_short,
            how_to_read="The histogram shows where values cluster (density); the violin/box plot shows median, quartiles, and spread for each group.",
            detailed_insight="Elevated blood glucose (>180 mg/dL) shows a clear bump among stroke patients, whereas BMI distributions overlap more closely.",
            guide_label="How to Read Glucose/BMI Charts & Details",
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
            color="rate_pct",
            color_continuous_scale=["#FDE68A", "#F97316", HIGH_RISK],
            text=cdf.apply(lambda r: f"{r['rate_pct']:.1f}% (n={int(r['count'])})", axis=1),
            title="Stroke Rate Across Cardiovascular History Groups",
            labels={"rate_pct": "Stroke Rate (%)", "profile": ""},
        )
        fig_cm.update_traces(textposition="outside")
        fig_cm.update_xaxes(range=[0, max(float(cdf["rate_pct"].max()) * 1.35, 8.0)])
        render_chart_card(fig_cm, target=st, height=350, show_legend=False)
        render_chart_note_and_guide(
            short_note="Hypertension and heart disease groups show markedly higher stroke rates than patients with neither.",
            how_to_read="Longer bars indicate a higher percentage of patients in that cardiovascular group who had a stroke.",
            detailed_insight="Both conditions associate with higher stroke prevalence, though sample counts in combined subgroups can be small and age also plays a role.",
            guide_label="How to Read Comorbidity Chart & Details",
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
        palette_life = ["#0D9488", "#0284C7", "#D97706", "#BE123C", "#7E0D0D"]
        bar_pal = [palette_life[i % len(palette_life)] for i in range(len(cat_df))]
        fig_cat = go.Figure(
            go.Bar(
                x=cat_df["rate_pct"],
                y=cat_df[ccol],
                orientation="h",
                marker_color=bar_pal,
                text=cat_df.apply(lambda r: f"{r['rate_pct']:.2f}% (n={int(r['count'])})", axis=1),
                textposition="outside",
            )
        )
        fig_cat.update_layout(
            title=f"Observed Stroke Rate by {chosen}",
            xaxis_title="Stroke Rate (%)",
            yaxis_title="",
            xaxis_range=[0, max(float(cat_df["rate_pct"].max()) * 1.35, 5.0)],
        )
        render_chart_card(fig_cat, target=st, height=345, show_legend=False)
        render_chart_note_and_guide(
            short_note="Self-employed, ever-married, and former smokers have higher raw stroke shares than Gender or Residence.",
            how_to_read="Compare percentages across categories; check n in parentheses to see how large each subgroup is.",
            detailed_insight="Higher percentages in some categories partly reflect older age within those groups rather than direct causation.",
            guide_label="How to Read Subgroup Chart & Details",
        )

    with tab_corr:
        cl, cr = st.columns(2, gap="large")
        ccols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
        clabs = ["Age", "Glucose", "BMI", "Hypertension", "Heart Dis.", "Stroke"]
        cmat = dff[ccols].corr(method="spearman").round(2)
        cmat.index, cmat.columns = clabs, clabs
        fig_cr = px.imshow(
            cmat,
            text_auto=True,
            color_continuous_scale=["#0EA5E9", "#F8FAFC", PRIMARY_RED],
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Spearman Rank Correlation Matrix",
        )
        render_chart_card(fig_cr, target=cl, height=360, show_legend=False)

        if "bmi_imputed_flag" in dff.columns and (dff["bmi_imputed_flag"] == 0).sum() > 5 and len(dff) > 5:
            b_obs = dff.loc[dff["bmi_imputed_flag"] == 0, "bmi"].dropna()
            b_all = dff["bmi"].dropna()
            xg = np.linspace(max(10.0, float(b_all.min()) - 2), min(68.0, float(b_all.max()) + 2), 220)
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=xg, y=stats.gaussian_kde(b_obs)(xg), mode="lines", name="Observed BMI", line=dict(color="#0D9488", width=2.6)))
            fig_k.add_trace(go.Scatter(x=xg, y=stats.gaussian_kde(b_all)(xg), mode="lines", name="After KNN Imputation", line=dict(color=PRIMARY_RED, width=2.6, dash="dash")))
            fig_k.update_layout(title="BMI Density Before vs. After Imputation", xaxis_title="BMI (kg/m^2)", yaxis_title="Density")
            render_chart_card(fig_k, target=cr, height=360)
        else:
            with cr:
                st.info("Not enough observed BMI rows in this slice to plot density.")

        render_chart_note_and_guide(
            short_note="Age links positively with key risk markers, while KNN imputation preserves the BMI curve.",
            how_to_read="Correlation values run from -1 to +1 (darker red = stronger positive rank link); overlapping BMI curves mean imputation kept the shape.",
            detailed_insight="Because predictors move together with age, multivariate models and SHAP are needed to separate individual effects.",
            guide_label="How to Read Correlation & Imputation & Details",
        )

    render_html("</div>")


# ==============================================================================
# 8. PAGE 3: BEHIND THE PREDICTION (STAGE-FOCUSED VIEW + PR-AUC/ROC-AUC RATIONALE)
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

    render_section_heading(
        "How the Model Was Built",
        "Use the arrow buttons or stage pills to jump straight to that stage without long scrolling.",
        eyebrow="VALIDATION WORKFLOW",
        icon_kind="journey",
    )

    stages = CONTENT["p3_stages"]
    st.session_state.setdefault("journey_stage_idx", 2)

    def _move_stage(delta: int) -> None:
        st.session_state["journey_stage_idx"] = min(len(stages) - 1, max(0, st.session_state["journey_stage_idx"] + delta))

    def _select_stage(i: int) -> None:
        st.session_state["journey_stage_idx"] = i

    cur_i = int(st.session_state["journey_stage_idx"])

    nav_cols = st.columns([0.65, 1, 1, 1, 1, 1, 0.65], gap="small")
    nav_cols[0].button(
        "<-",
        type="secondary",
        use_container_width=True,
        disabled=cur_i <= 0,
        on_click=_move_stage,
        args=(-1,),
        key="stage_prev_arrow",
        help="Previous stage",
    )
    for idx, stg in enumerate(stages):
        nav_cols[idx + 1].button(
            stg["short"],
            type="primary" if cur_i == idx else "secondary",
            use_container_width=True,
            on_click=_select_stage,
            args=(idx,),
            key=f"stage_pill_{idx}",
        )
    nav_cols[-1].button(
        "->",
        type="secondary",
        use_container_width=True,
        disabled=cur_i >= len(stages) - 1,
        on_click=_move_stage,
        args=(1,),
        key="stage_next_arrow",
        help="Next stage",
    )

    st.progress((cur_i + 1) / len(stages))
    cur_s = stages[cur_i]

    render_html(
        f'<div class="stage-spotlight">'
        f'<span class="stage-pill">Stage 0{cur_i + 1} / 0{len(stages)} &bull; {html_lib.escape(cur_s["tag"])}</span>'
        f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.25rem;font-weight:700;color:{TEXT_PRIMARY};margin-bottom:0.35rem;">'
        f'{html_lib.escape(cur_s["title"])}</div>'
        f'<p class="text-anim" style="font-size:0.93rem;color:{TEXT_PRIMARY};line-height:1.58;margin:0 0 0.65rem 0;">{html_lib.escape(cur_s["summary"])}</p>'
        f'<ul style="margin:0;padding-left:1.2rem;font-size:0.87rem;color:{TEXT_SECONDARY};line-height:1.55;">'
        f'<li>{html_lib.escape(cur_s["bullet_1"])}</li>'
        f'<li>{html_lib.escape(cur_s["bullet_2"])}</li>'
        f'</ul>'
        f'</div>'
    )

    thr_active, thr_f2, thr_youden, thr_crit = get_threshold_values(metadata)

    # --- Stage 01 & 02 Focused View: Data Prep & Imbalance ---
    if cur_i in (0, 1):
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
                    render_chart_card(fig_f1, target=fc1, height=330)

                    m_df = fp_df.sort_values(mi_col, ascending=True)
                    fig_f2 = px.bar(
                        m_df,
                        x=mi_col,
                        y=var_col,
                        orientation="h",
                        title="Mutual Information with Stroke",
                        labels={mi_col: "Mutual Information", var_col: ""},
                    )
                    fig_f2.update_traces(marker_color="#0284C7")
                    render_chart_card(fig_f2, target=fc2, height=330, show_legend=False)

                sig_c = find_column(filter_df, ["signifikan_(adj<0.05)", "signifikan", "significant"])
                render_styled_table(filter_df, badge_cols=[sig_c] if sig_c else [], max_height=310, float_decimals=4)

    # --- Stage 03 Focused View: Comparing Models & Imbalance Strategies ---
    elif cur_i == 2:
        render_section_heading(
            "Comparing Models & Imbalance Strategies",
            "All three algorithms were evaluated across three imbalance setups using 10-fold stratified CV.",
            eyebrow="MODEL BENCHMARK",
            icon_kind="benchmark",
        )
        render_html('<span class="split-badge split-cv">Training Split: Stratified 10-Fold Cross-Validation</span>')

        render_html(
            f'<div class="insight-callout">'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-weight:700;color:{TEXT_ACCENT};margin-bottom:0.25rem;">Why We Pick Models Using PR-AUC and ROC-AUC</div>'
            f'<div class="text-anim">With under 5% stroke cases, accuracy is dominated by non-stroke rows. '
            f'<b>PR-AUC</b> is our primary selector because it focuses directly on precision and recall for rare stroke cases (random baseline ~0.049), '
            f'while <b>ROC-AUC</b> serves as a ranking check across all thresholds.</div>'
            f'</div>'
        )

        if cv_df is not None:
            m_col = find_column(cv_df, ["model", "algorithm"])
            s_col = find_column(cv_df, ["skenario", "scenario", "imbalance"])
            pr_col = find_column(cv_df, ["pr_auc", "average_precision"])
            roc_col = find_column(cv_df, ["roc_auc", "auc"])

            best_m = metadata.get("best_model") if metadata else None
            best_s = metadata.get("best_scenario") if metadata else None

            if best_m and best_s and m_col and s_col:
                b_rows = cv_df[(cv_df[m_col] == best_m) & (cv_df[s_col] == best_s)]
                pr_v = f"{float(b_rows[pr_col].iloc[0]):.3f}" if (not b_rows.empty and pr_col) else "N/A"
                roc_v = f"{float(b_rows[roc_col].iloc[0]):.3f}" if (not b_rows.empty and roc_col) else "N/A"
                h1, h2 = st.columns([1.2, 1], gap="medium")
                render_html(
                    f'<div class="kpi-red-card" style="padding:1.1rem 1.3rem;">'
                    f'<div class="kpi-red-label">SELECTED PIPELINE (10-FOLD CV)</div>'
                    f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.35rem;font-weight:800;color:#FFFFFF;margin-bottom:0.3rem;">'
                    f'{html_lib.escape(str(best_m))} + {html_lib.escape(str(best_s))}</div>'
                    f'<div style="font-size:0.88rem;color:#FFE4E4;">PR-AUC: <b>{wrap_countup_numbers(pr_v)}</b> | ROC-AUC: <b>{wrap_countup_numbers(roc_v)}</b> | Beats SMOTENC across all models</div>'
                    f'</div>',
                    target=h1,
                )
                render_html(
                    f'<div class="med-card" style="height:100%;border-left:5px solid {MOD_RISK};margin-bottom:0;">'
                    f'<div style="font-size:0.76rem;font-weight:700;color:#B45309;text-transform:uppercase;margin-bottom:0.25rem;">Accuracy Trap on Imbalanced Data</div>'
                    f'<p class="text-anim" style="font-size:0.88rem;line-height:1.55;color:{TEXT_PRIMARY};margin:0;">Baseline models hit <b>~95% accuracy</b> at cutoff 0.50 with <b>0.0% Sensitivity</b>, missing every stroke patient.</p>'
                    f'</div>',
                    target=h2,
                )
                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

            if m_col and s_col and pr_col and roc_col:
                c_hm1, c_hm2 = st.columns(2, gap="large")
                piv_pr = cv_df.pivot(index=m_col, columns=s_col, values=pr_col)
                fig_hm1 = px.imshow(
                    piv_pr,
                    text_auto=".3f",
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    aspect="auto",
                    title="PR-AUC Across 10 CV Folds",
                    labels=dict(x="Strategy", y="Model", color="PR-AUC"),
                )
                render_chart_card(fig_hm1, target=c_hm1, height=300, show_legend=False)

                piv_roc = cv_df.pivot(index=m_col, columns=s_col, values=roc_col)
                fig_hm2 = px.imshow(
                    piv_roc,
                    text_auto=".3f",
                    color_continuous_scale=["#EFF6FF", "#93C5FD", "#1D4ED8"],
                    aspect="auto",
                    title="ROC-AUC Across 10 CV Folds",
                    labels=dict(x="Strategy", y="Model", color="ROC-AUC"),
                )
                render_chart_card(fig_hm2, target=c_hm2, height=300, show_legend=False)

            win_idxs = (
                [i for i, r in cv_df.iterrows() if str(r[m_col]) == str(best_m) and str(r[s_col]) == str(best_s)]
                if (best_m and best_s and m_col and s_col)
                else []
            )
            render_styled_table(cv_df, highlight_rows=win_idxs, badge_cols=[s_col] if s_col else [], max_height=340, float_decimals=4)
        else:
            st.warning("`artifacts/cv_results.csv` is missing.")

    # --- Stage 04 Focused View: ONLY Threshold Tuning: Choosing the Screening Cutoff ---
    elif cur_i == 3:
        render_section_heading(
            "THRESHOLD TUNING: Choosing the Screening Cutoff",
            "Adjusting the cutoff trades off catching stroke cases against false alarms.",
            eyebrow="THRESHOLD SELECTION",
            icon_kind="threshold",
        )
        render_html('<span class="split-badge split-oof">Training Out-of-Fold (OOF) Predictions</span>')

        if thr_active is not None:
            tc1, tc2, tc3 = st.columns(3, gap="medium")
            render_white_metric_card(tc1, "Active Cutoff", f"{thr_active:.2f}", f"Criterion: {thr_crit or 'F2'}", PRIMARY_RED)
            render_white_metric_card(tc2, "Optimal F2 Cutoff", f"{thr_f2:.2f}" if thr_f2 is not None else "N/A", "Prioritizes Recall", HIGH_RISK)
            render_white_metric_card(tc3, "Youden's J Cutoff", f"{thr_youden:.2f}" if thr_youden is not None else "N/A", "Max Sens + Spec - 1", LOW_RISK)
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
                fig_t.add_trace(go.Bar(name="Default 0.50", x=tp_df["Label"], y=tp_df[s50_col], marker_color="#94A3B8", text=[f"{v:.2f}" for v in tp_df[s50_col]], textposition="outside"))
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
                fig_t.update_layout(barmode="group", title="Sensitivity After Threshold Tuning Across Models", yaxis_title="Sensitivity", yaxis_range=[0, 1.15])
                fig_t.update_xaxes(tickangle=-22)
                render_chart_card(fig_t, target=st, height=340)

            with st.expander("View Full Threshold Comparison Table", expanded=False):
                render_styled_table(thr_all_df, badge_cols=[ts_col] if ts_col else [], max_height=310, float_decimals=3)

        if oof_df is not None:
            yo_col, po_col, _ = inspect_prediction_df(oof_df)
            if yo_col and po_col:
                def_sl = thr_active if (thr_active is not None and 0.05 <= thr_active <= 0.90) else 0.50
                sim_thr = st.slider(
                    "Interactive OOF Cutoff Simulator:",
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
                fig_sw = go.Figure()
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["sensitivity"], mode="lines", name="Sensitivity", line=dict(color=PRIMARY_RED, width=2.6)))
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["specificity"], mode="lines", name="Specificity", line=dict(color=LOW_RISK, width=2.6)))
                fig_sw.add_trace(go.Scatter(x=sw_df["thr"], y=sw_df["f2"], mode="lines", name="F2-Score", line=dict(color=MOD_RISK, width=2.2, dash="dot")))
                fig_sw.add_vline(x=sim_thr, line_dash="dash", line_color=TEXT_PRIMARY)
                fig_sw.update_layout(title="OOF Threshold Trade-Off Curve", xaxis_title="Threshold", yaxis_title="Score", yaxis_range=[0, 1.05])
                render_chart_card(fig_sw, target=oc1, height=320)

                cmo = np.array([[om["tn"], om["fp"]], [om["fn"], om["tp"]]])
                fig_cmo = px.imshow(
                    cmo,
                    text_auto=True,
                    x=["Pred: No", "Pred: Stroke"],
                    y=["Actual: No", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=f"OOF Confusion Matrix (t={sim_thr:.2f})",
                )
                render_chart_card(fig_cmo, target=oc2, height=320, show_legend=False)

    # --- Stage 05 Focused View: Final Test Set + SHAP Explainability ---
    else:
        render_section_heading(
            "Performance on Unseen Test Patients",
            "Evaluated once on the 20% holdout set after training and threshold selection.",
            eyebrow="INDEPENDENT TEST SET",
            icon_kind="test",
        )
        render_html('<span class="split-badge split-test">Unseen 20% Holdout Test Set</span>')

        if test_df is not None:
            yt_c, pt_c, _ = inspect_prediction_df(test_df)
            if yt_c and pt_c:
                yt_te, yp_te = test_df[yt_c].values, test_df[pt_c].values
                eval_thr = thr_active if thr_active is not None else 0.50
                tm_opt = compute_binary_metrics(yt_te, yp_te, eval_thr)

                tk1, tk2, tk3, tk4, tk5 = st.columns(5, gap="small")
                render_white_metric_card(tk1, "Test ROC-AUC", f"{tm_opt['roc_auc']:.3f}", f"n={len(yt_te):,} ({int(yt_te.sum())} strokes)", PRIMARY_RED)
                render_white_metric_card(tk2, "Test PR-AUC", f"{tm_opt['pr_auc']:.3f}", f"Random = {yt_te.mean():.3f}", TEXT_ACCENT)
                render_white_metric_card(tk3, f"Sensitivity (@{eval_thr:.2f})", f"{tm_opt['sensitivity']*100:.1f}%", f"{tm_opt['tp']}/{tm_opt['tp']+tm_opt['fn']} caught", HIGH_RISK)
                render_white_metric_card(tk4, f"Specificity (@{eval_thr:.2f})", f"{tm_opt['specificity']*100:.1f}%", f"TN={tm_opt['tn']} | FP={tm_opt['fp']}", LOW_RISK)
                render_white_metric_card(tk5, f"Precision (@{eval_thr:.2f})", f"{tm_opt['precision']*100:.1f}%", f"F2={tm_opt['f2']:.3f}", MOD_RISK)

                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
                t_c1, t_c2, t_c3 = st.columns(3, gap="medium")

                cm_t = np.array([[tm_opt["tn"], tm_opt["fp"]], [tm_opt["fn"], tm_opt["tp"]]])
                fig_cmt = px.imshow(
                    cm_t,
                    text_auto=True,
                    x=["Pred: No", "Pred: Stroke"],
                    y=["Actual: No", "Actual: Stroke"],
                    color_continuous_scale=["#FFF5F5", SOFT_RED, PRIMARY_RED],
                    title=f"Test Confusion Matrix (t={eval_thr:.2f})",
                )
                render_chart_card(fig_cmt, target=t_c1, height=330, show_legend=False)

                fpr, tpr, _ = roc_curve(yt_te, yp_te)
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={tm_opt['roc_auc']:.3f}", line=dict(color="#0284C7", width=2.6)))
                fig_roc.add_trace(go.Scatter(x=[1 - tm_opt["specificity"]], y=[tm_opt["sensitivity"]], mode="markers", name=f"t={eval_thr:.2f}", marker=dict(color=PRIMARY_RED, size=10, symbol="diamond")))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=SLATE_LIGHT, dash="dash")))
                fig_roc.update_layout(title="Test ROC Curve", xaxis_title="1 - Specificity", yaxis_title="Sensitivity")
                render_chart_card(fig_roc, target=t_c2, height=330)

                pc, rc, _ = precision_recall_curve(yt_te, yp_te)
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(x=rc, y=pc, mode="lines", name=f"AP={tm_opt['pr_auc']:.3f}", line=dict(color="#0D9488", width=2.6)))
                fig_pr.add_trace(go.Scatter(x=[tm_opt["sensitivity"]], y=[tm_opt["precision"]], mode="markers", name=f"t={eval_thr:.2f}", marker=dict(color=PRIMARY_RED, size=10, symbol="diamond")))
                fig_pr.add_hline(y=float(yt_te.mean()), line_dash="dash", line_color=SLATE_LIGHT)
                fig_pr.update_layout(title="Test Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
                render_chart_card(fig_pr, target=t_c3, height=330)
        else:
            st.warning("`artifacts/test_predictions.csv` is missing.")

        render_section_heading(
            "How SHAP Explains the Model",
            "Breaking down model scores into clear feature contributions.",
            eyebrow="EXPLAINABLE AI",
            icon_kind="shap",
        )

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
                    vp = var_imp.sort_values("SharePct", ascending=True)
                    fig_v = px.bar(
                        vp,
                        x="SharePct",
                        y="Label",
                        orientation="h",
                        text=vp["SharePct"].map(lambda x: f"{x:.1f}%"),
                        title="Global Impact Share by Clinical Variable",
                        labels={"SharePct": "Share of Total Impact (%)", "Label": ""},
                    )
                    fig_v.update_traces(marker_color=PRIMARY_RED, textposition="outside")
                    fig_v.update_xaxes(range=[0, min(100, float(vp["SharePct"].max()) * 1.25)])
                    render_chart_card(fig_v, target=sh1, height=380, show_legend=False)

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
                    fig_f.update_traces(marker_color="#0F766E", textposition="outside")
                    fig_f.update_xaxes(range=[0, float(tf["MeanAbsSHAP"].max()) * 1.25])
                    render_chart_card(fig_f, target=sh2, height=380, show_legend=False)

    render_html("</div>")


# ==============================================================================
# 9. PAGE 4: CHECK YOUR RISK (WEIGHT & HEIGHT -> BMI, INTEGER AGE, RESULT CARD + PNG)
# ==============================================================================
def apply_patient_preset(preset_name: str) -> None:
    preset = PATIENT_PRESETS[preset_name]
    st.session_state["risk_age"] = int(preset["age"])
    st.session_state["risk_glucose"] = float(preset["avg_glucose_level"])
    st.session_state["risk_weight_kg"] = float(preset["weight_kg"])
    st.session_state["risk_height_cm"] = float(preset["height_cm"])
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

    render_section_heading(CONTENT["p4_title"], CONTENT["p4_intro"], eyebrow="LIVE SCREENING ESTIMATE", icon_kind="risk")

    if pipe is None:
        st.error(f"Prediction unavailable because the saved model could not be loaded. {pipe_err}")
        render_html("</div>")
        return

    effective_thr = thr_active if thr_active is not None else 0.50
    thr_note = f"Cutoff ({thr_crit or 'F2'}): {effective_thr*100:.0f}%" if thr_active is not None else "Reference cutoff: 50%"

    if "risk_age" not in st.session_state:
        apply_patient_preset("Moderate Risk Profile")

    # Three styled preset buttons (Low = light red, Moderate = standard red, High = dark red)
    p1, p2, p3 = st.columns(3, gap="medium")
    p1.button(
        "Low Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("Low Risk Profile",),
        key="preset_low_btn",
    )
    p2.button(
        "Moderate Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("Moderate Risk Profile",),
        key="preset_mod_btn",
    )
    p3.button(
        "High Risk Profile",
        type="secondary",
        use_container_width=True,
        on_click=apply_patient_preset,
        args=("High Risk Profile",),
        key="preset_high_btn",
    )

    bmi_unknown = st.checkbox("Not sure about weight or height (auto-estimate BMI via KNN Imputer)", key="risk_bmi_unknown")

    with st.form("clinical_risk_form", border=True):
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            render_field_icon_label("Age (years)", "age")
            age_val = st.number_input("Age (years)", min_value=1, max_value=100, step=1, format="%d", label_visibility="collapsed", key="risk_age")

            render_field_icon_label("Gender", "gender")
            gender_val = st.selectbox("Gender", ["Female", "Male"], label_visibility="collapsed", key="risk_gender")

            render_field_icon_label("Ever Married", "ever_married")
            married_val = st.selectbox("Ever Married", ["Yes", "No"], label_visibility="collapsed", key="risk_married")

            render_field_icon_label("Work Type", "work_type")
            work_val = st.selectbox("Work Type", WORK_TYPE_OPTIONS, format_func=lambda x: WORK_TYPE_LABELS.get(x, x), label_visibility="collapsed", key="risk_work")

            render_field_icon_label("Residence Type", "residence_type")
            res_val = st.selectbox("Residence Type", ["Urban", "Rural"], label_visibility="collapsed", key="risk_res")

        with col_r:
            render_field_icon_label("Average Glucose (mg/dL)", "avg_glucose_level")
            gluc_val = st.number_input("Average Glucose (mg/dL)", min_value=50.0, max_value=300.0, step=1.0, label_visibility="collapsed", key="risk_glucose")

            w_col, h_col = st.columns(2, gap="small")
            with w_col:
                render_field_icon_label("Weight (kg)", "weight")
                weight_val = st.number_input("Weight (kg)", min_value=15.0, max_value=250.0, step=0.5, label_visibility="collapsed", key="risk_weight_kg", disabled=bmi_unknown)
            with h_col:
                render_field_icon_label("Height (cm)", "height")
                height_val = st.number_input("Height (cm)", min_value=80.0, max_value=230.0, step=0.5, label_visibility="collapsed", key="risk_height_cm", disabled=bmi_unknown)

            render_field_icon_label("Hypertension", "hypertension")
            hyp_val = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", label_visibility="collapsed", key="risk_hyp")

            render_field_icon_label("Heart Disease", "heart_disease")
            heart_val = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", label_visibility="collapsed", key="risk_heart")

            render_field_icon_label("Smoking Status", "smoking_status")
            smoke_val = st.selectbox("Smoking Status", SMOKING_OPTIONS, format_func=lambda x: SMOKING_LABELS.get(x, x), label_visibility="collapsed", key="risk_smoke")

        if bmi_unknown:
            computed_bmi: Optional[float] = np.nan
            st.caption("Computed BMI: Auto-estimated by KNN Imputer")
        else:
            height_m = float(height_val) / 100.0
            computed_bmi = round(float(weight_val) / (height_m * height_m), 1)
            st.caption(f"Computed BMI from weight and height: **{computed_bmi:.1f} kg/m^2**")

        submitted = st.form_submit_button("Estimate Stroke Risk", type="primary", use_container_width=True)

    if submitted:
        x_in = pd.DataFrame(
            [
                {
                    "age": float(int(age_val)),
                    "avg_glucose_level": float(gluc_val),
                    "bmi": np.nan if bmi_unknown else float(computed_bmi),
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

            st.session_state["last_prediction_result"] = {
                "x_in": x_in,
                "bmi_unknown": bmi_unknown,
                "computed_bmi": computed_bmi,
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
            risk_tier = "high"
            tier_badge_txt = f"Above screening threshold ({thr_used:.2f})"
            status_label = "High Risk Alert"
            grad_hdr = "linear-gradient(130deg, #6E0A0A 0%, #991B1B 60%, #B91C1C 100%)"
            s_col, b_soft, b_border = "#881313", "#FEF2F2", "#DC2626"
        elif prob >= caution_lo:
            risk_tier = "moderate"
            tier_badge_txt = f"Near screening threshold ({thr_used:.2f})"
            status_label = "Moderate Caution"
            grad_hdr = "linear-gradient(130deg, #92400E 0%, #D97706 62%, #F59E0B 100%)"
            s_col, b_soft, b_border = "#92400E", "#FFFBEB", "#F59E0B"
        else:
            risk_tier = "low"
            tier_badge_txt = f"Below screening threshold ({thr_used:.2f})"
            status_label = "Low Risk Range"
            grad_hdr = "linear-gradient(130deg, #065F46 0%, #059669 62%, #10B981 100%)"
            s_col, b_soft, b_border = "#065F46", "#ECFDF5", "#108981"

        ldf = res["local_shap_df"]
        top_3_items: List[Tuple[str, str]] = []
        other_names: List[str] = []
        other_pct: Optional[float] = None

        if ldf is not None and not ldf.empty:
            ldf_sorted = ldf.copy()
            ldf_sorted["Abs"] = ldf_sorted["SHAP"].abs()
            ldf_sorted = ldf_sorted.sort_values("Abs", ascending=False).reset_index(drop=True)
            for _, r_sh in ldf_sorted.head(3).iterrows():
                v_code, disp_txt = format_driver_display(str(r_sh["Feature"]), float(r_sh["SHAP"]), res["x_in"])
                top_3_items.append((v_code, disp_txt))

            for _, r_rem in ldf_sorted.iloc[3:6].iterrows():
                rem_name = prettify_feature_name(map_feature_to_variable(str(r_rem["Feature"])))
                if rem_name not in other_names:
                    other_names.append(rem_name)

            tot_abs = float(ldf_sorted["Abs"].sum())
            top3_abs = float(ldf_sorted.head(3)["Abs"].sum())
            if tot_abs > 0:
                other_pct = max(0.0, (tot_abs - top3_abs) / tot_abs * 100.0)

        if top_3_items:
            tiles_html = "".join(
                f'<div class="top-driver-tile" style="border:1.5px solid {b_border}55;background:{b_soft};">'
                f'<div class="top-driver-icon-badge" style="background:#FFFFFF;border:1.5px solid {b_border}55;">'
                f'{get_factor_icon_svg(vc, size=34, stroke_color=s_col)}'
                f'</div>'
                f'<div>'
                f'<div class="top-driver-title">{html_lib.escape(dtxt)}</div>'
                f'<div class="top-driver-sub">Top #{i_rank} SHAP factor</div>'
                f'</div>'
                f'</div>'
                for i_rank, (vc, dtxt) in enumerate(top_3_items, start=1)
            )
            drivers_block = (
                f'<div class="health-drivers-heading" style="color:{s_col};">Top 3 SHAP Drivers for This Patient</div>'
                f'<div class="health-drivers-grid">{tiles_html}</div>'
            )
        else:
            drivers_block = ""

        if other_pct is not None:
            names_part = f" such as {', '.join(other_names[:3])}" if other_names else ""
            other_note = f"Note: other factors{names_part} account for only {other_pct:.1f}% of total impact."
        else:
            other_note = "Note: remaining factors contribute smaller individual shifts."

        bmi_info = "KNN-imputed" if res["bmi_unknown"] else f"{res['computed_bmi']:.1f} kg/m^2"
        ring_svg = get_radial_gauge_svg(prob, thr_used, b_border, size=108)
        brain_svg = get_mood_brain_svg(risk_tier, size=76)

        render_html(
            f'<div class="health-result-shell" style="border:2px solid {b_border};">'
            f'<div class="health-result-header" style="background:{grad_hdr};">'
            f'<div style="flex:1 1 320px;">'
            f'<div class="health-status-pill">Your Status &bull; {html_lib.escape(status_label)}</div>'
            f'<div class="health-score-line">Risk score {wrap_countup_numbers(f"{prob:.2f}")}</div>'
            f'<div class="health-sub-line">{html_lib.escape(tier_badge_txt)} &bull; BMI used: {html_lib.escape(bmi_info)}</div>'
            f'</div>'
            f'<div class="health-visual-pair">'
            f'{ring_svg}'
            f'<div style="background:rgba(255,255,255,0.94);border-radius:18px;padding:6px;box-shadow:0 6px 18px rgba(0,0,0,0.18);">{brain_svg}</div>'
            f'</div>'
            f'</div>'
            f'<div class="health-card-body">'
            f'{drivers_block}'
            f'<div class="health-other-note">{html_lib.escape(other_note)}</div>'
            f'<div class="health-card-warning">'
            f'<div style="flex-shrink:0;">{get_warning_sign_svg(52)}</div>'
            f'<div>'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.05rem;font-weight:800;letter-spacing:0.4px;text-transform:uppercase;color:#7E0D0D;margin-bottom:0.2rem;">Screening Tool, Not a Medical Diagnosis</div>'
            f'<div style="font-size:0.9rem;line-height:1.55;font-weight:600;">{html_lib.escape(CONTENT["p4_medical_alert"])}</div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</div>'
        )

        png_bytes = generate_result_card_png(
            prob=prob,
            thr_used=thr_used,
            risk_tier=risk_tier,
            tier_label=tier_badge_txt,
            top_3_items=top_3_items if top_3_items else [("age", "Age"), ("avg_glucose_level", "Glucose"), ("hypertension", "Hypertension")],
            other_note_text=other_note,
            warning_text=CONTENT["p4_medical_alert"],
        )
        st.download_button(
            label="Download result card",
            data=png_bytes,
            file_name="strokescope_result_card.png",
            mime="image/png",
            type="secondary",
            use_container_width=True,
        )

        if ldf is not None:
            with st.expander("View Full Individual SHAP Breakdown Chart (Top 7 Factors)", expanded=False):
                ldf_bar = ldf.copy()
                ldf_bar["Abs"] = ldf_bar["SHAP"].abs()
                top_l = ldf_bar.sort_values("Abs", ascending=False).head(7).sort_values("SHAP")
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
                render_chart_card(fig_wf, target=st, height=330)
    else:
        render_html(
            f'<div class="medical-warning-box">'
            f'<div style="flex-shrink:0;">{get_warning_sign_svg(50)}</div>'
            f'<div>'
            f'<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.05rem;font-weight:800;letter-spacing:0.4px;text-transform:uppercase;color:#7E0D0D;margin-bottom:0.2rem;">Screening Tool, Not a Medical Diagnosis</div>'
            f'<div style="font-size:0.9rem;line-height:1.58;font-weight:600;">{html_lib.escape(CONTENT["p4_medical_alert"])}</div>'
            f'</div>'
            f'</div>'
        )

    render_html("</div>")


# ==============================================================================
# 10. FULL-WIDTH RED FOOTER & MAIN ROUTER
# ==============================================================================
def render_footer() -> None:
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
    attach_cursor_gradient_tracker()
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
