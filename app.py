import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
import streamlit as st

try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except ImportError:
    HAS_OPTION_MENU = False

# ==============================================================================
# KONFIGURASI HALAMAN & TEMA RUMAH SAKIT MERAH-PUTIH (ALA HALODOC)
# ==============================================================================
st.set_page_config(
    page_title="StrokeCare AI — Analisis & Skrining Risiko Stroke",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRIMARY_RED = "#E0004D"
DARK_RED = "#B5003E"
SOFT_RED = "#FFF0F4"
BORDER_PINK = "#F3D1DC"
TEXT_DARK = "#1F2937"
TEXT_MUTED = "#6B7280"
SAFE_GREEN = "#10B981"
WARN_AMBER = "#F59E0B"
DANGER_RED = "#DC2626"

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
RAW_COLS = NUM_COLS + CAT_COLS

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: {TEXT_DARK};
    }}
    .stApp {{
        background-color: #F8F9FB;
    }}
    #MainMenu, footer {{visibility: hidden;}}
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }}
    .clinic-header {{
        background: linear-gradient(135deg, {PRIMARY_RED} 0%, {DARK_RED} 100%);
        color: #FFFFFF;
        padding: 1.55rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(224, 0, 77, 0.16);
    }}
    .clinic-badge {{
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 0.45rem;
    }}
    .clinic-header h1 {{
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
    }}
    .clinic-header p {{
        color: rgba(255, 255, 255, 0.92);
        font-size: 0.95rem;
        margin: 0;
    }}
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_PINK};
        border-top: 4px solid {PRIMARY_RED};
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 4px 14px rgba(17, 24, 39, 0.04);
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {TEXT_MUTED};
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.7rem;
        font-weight: 800;
        color: {TEXT_DARK};
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {PRIMARY_RED};
        font-weight: 600;
        margin-top: 0.3rem;
    }}
    .clinic-card {{
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 4px 12px rgba(17, 24, 39, 0.03);
        margin-bottom: 1rem;
    }}
    .clinic-callout {{
        background: {SOFT_RED};
        border-left: 4px solid {PRIMARY_RED};
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        font-size: 0.9rem;
        color: {TEXT_DARK};
        margin: 0.75rem 0 1rem 0;
    }}
    .risk-banner {{
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
        font-weight: 600;
    }}
    .disclaimer-box {{
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid {WARN_AMBER};
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        font-size: 0.85rem;
        color: #78350F;
        margin-top: 1.25rem;
    }}
    .stButton > button[kind="primary"] {{
        background-color: {PRIMARY_RED};
        border-color: {PRIMARY_RED};
        border-radius: 10px;
        font-weight: 700;
        padding: 0.55rem 1.25rem;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: {DARK_RED};
        border-color: {DARK_RED};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# FALLBACK HASIL TERVERIFIKASI DARI NOTEBOOK ANGGOTA 1 & ANGGOTA 2
# (Otomatis dipakai jika folder artifacts/ belum diisi; langsung diganti
# secara otomatis bila file CSV/JSON final tersedia di artifacts/)
# ==============================================================================
DEFAULT_RMSE_DF = pd.DataFrame(
    {
        "Metode": ["KNN (k=10)", "Iterative Imputer", "Median"],
        "RMSE": [7.323, 7.585, 8.273],
    }
)

DEFAULT_FILTER_DF = pd.DataFrame(
    [
        ("age", "Mann-Whitney U", 645600.0, 3.484e-57, 0.6688, 3.484e-56, True, 0.03774),
        ("hypertension", "Chi-square", 76.16, 2.614e-18, 0.1365, 1.307e-17, True, 0.006676),
        ("heart_disease", "Chi-square", 60.21, 8.539e-15, 0.1214, 2.846e-14, True, 0.004953),
        ("ever_married", "Chi-square", 46.99, 7.147e-12, 0.1072, 1.787e-11, True, 0.006816),
        ("work_type", "Chi-square", 44.12, 6.068e-09, 0.1039, 1.214e-08, True, 0.007644),
        ("avg_glucose_level", "Mann-Whitney U", 463200.0, 2.551e-06, 0.1974, 4.252e-06, True, 0.006143),
        ("smoking_status", "Chi-square", 22.84, 4.364e-05, 0.07475, 6.235e-05, True, 0.002696),
        ("bmi", "Mann-Whitney U", 357000.0, 0.0002154, 0.1714, 0.0002693, True, 0.01324),
        ("residence_type", "Chi-square", 1.349, 0.2455, 0.01816, 0.2728, False, 0.0001652),
        ("gender", "Chi-square", 0.4837, 0.4868, 0.01088, 0.4868, False, 5.888e-05),
    ],
    columns=[
        "variabel",
        "uji",
        "statistik",
        "p_value",
        "effect_size",
        "p_adj_BH",
        "signifikan_(adj<0.05)",
        "mutual_info",
    ],
)

DEFAULT_CV_DF = pd.DataFrame(
    [
        ("LogReg", "class_weight", 0.8413, 0.0390, 0.2145, 0.0700, 0.7947, 0.7392, 0.1356, 0.2314, 0.7419),
        ("LogReg", "baseline", 0.8417, 0.0395, 0.2037, 0.0643, 0.0000, 1.0000, 0.0000, 0.0000, 0.9513),
        ("RandomForest", "baseline", 0.8338, 0.0464, 0.1827, 0.0440, 0.0000, 1.0000, 0.0000, 0.0000, 0.9513),
        ("RandomForest", "class_weight", 0.8292, 0.0509, 0.1773, 0.0495, 0.7592, 0.7654, 0.1433, 0.2408, 0.7651),
        ("XGBoost", "class_weight", 0.8157, 0.0459, 0.1719, 0.0456, 0.6289, 0.8012, 0.1391, 0.2275, 0.7928),
        ("LogReg", "smotenc", 0.8091, 0.0404, 0.1698, 0.0379, 0.5226, 0.8465, 0.1490, 0.2314, 0.8307),
        ("XGBoost", "baseline", 0.8241, 0.0402, 0.1666, 0.0412, 0.0000, 0.9982, 0.0000, 0.0000, 0.9496),
        ("RandomForest", "smotenc", 0.8080, 0.0436, 0.1508, 0.0390, 0.3913, 0.8938, 0.1579, 0.2244, 0.8694),
        ("XGBoost", "smotenc", 0.7934, 0.0421, 0.1448, 0.0250, 0.3166, 0.9048, 0.1481, 0.2013, 0.8762),
    ],
    columns=[
        "model",
        "skenario",
        "roc_auc",
        "roc_auc_sd",
        "pr_auc",
        "pr_auc_sd",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "accuracy",
    ],
)

DEFAULT_SHAP_VAR_DF = pd.DataFrame(
    [
        ("age", 1.5690, 53.83),
        ("work_type", 0.4639, 15.92),
        ("smoking_status", 0.3130, 10.74),
        ("avg_glucose_level", 0.1621, 5.56),
        ("hypertension", 0.1151, 3.95),
        ("residence_type", 0.0868, 2.98),
        ("ever_married", 0.0749, 2.57),
        ("gender", 0.0662, 2.27),
        ("bmi", 0.0488, 1.67),
        ("heart_disease", 0.0143, 0.49),
    ],
    columns=["variabel", "mean_abs_shap", "persen_kontribusi"],
)

DEFAULT_METADATA = {
    "best_model": "LogReg",
    "best_scenario": "class_weight",
    "feature_mode": "all",
    "threshold_criterion": "f2",
    "threshold_active": 0.48,
    "threshold_f2": 0.48,
    "threshold_youden": 0.47,
    "explainer_type": "linear",
    "raw_columns": RAW_COLS,
    "test_metrics_at_050": {
        "roc_auc": 0.839,
        "pr_auc": 0.259,
        "sensitivity": 0.800,
        "specificity": 0.736,
        "precision": 0.135,
        "f1": 0.231,
        "f2": 0.402,
        "accuracy": 0.739,
    },
    "test_metrics_at_opt": {
        "roc_auc": 0.839,
        "pr_auc": 0.259,
        "sensitivity": 0.800,
        "specificity": 0.715,
        "precision": 0.126,
        "f1": 0.218,
        "f2": 0.387,
        "accuracy": 0.719,
    },
}

# ==============================================================================
# UTILITAS DATA, PIPELINE, DAN SHAP (ANTI-CRASH UNTUK STREAMLIT CLOUD)
# ==============================================================================
DATA_XLSX = Path("data/stroke_clean.xlsx")
DATA_CSV = Path("data/healthcare-dataset-stroke-data.csv")
STAT_XLSX = Path("data/statistika_deskriptif.xlsx")
ART_DIR = Path("artifacts")


def clean_raw_csv(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = df.columns.str.lower()
    for c in df.select_dtypes(exclude="number"):
        df[c] = df[c].astype(str).str.strip()
    if "bmi" in df.columns:
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df = df[df["gender"] != "Other"]
    if "id" in df.columns:
        df = df.drop_duplicates(subset="id")
    df = df.reset_index(drop=True)

    bmi_asli = df["bmi"].copy()
    df["bmi_imputed_flag"] = bmi_asli.isna().astype(int)
    if bmi_asli.isna().any():
        x_imp = pd.get_dummies(
            df[["age", "avg_glucose_level", "hypertension", "heart_disease", "gender", "bmi"]],
            columns=["gender"],
            drop_first=True,
            dtype=float,
        )
        i_bmi = x_imp.columns.get_loc("bmi")
        sc = StandardScaler()
        imp = KNNImputer(n_neighbors=10)
        filled = sc.inverse_transform(imp.fit_transform(sc.fit_transform(x_imp)))[:, i_bmi]
        df["bmi"] = bmi_asli.fillna(pd.Series(filled, index=df.index)).round(1)
    return df


@st.cache_data
def load_dataset():
    if DATA_XLSX.exists():
        df = pd.read_excel(DATA_XLSX, sheet_name=0)
        df.columns = df.columns.str.lower()
        source = f"File Excel bersih (`{DATA_XLSX}`)"
    elif DATA_CSV.exists():
        df_raw = pd.read_csv(DATA_CSV, na_values=["N/A"])
        df = clean_raw_csv(df_raw)
        source = f"File CSV mentah dibersihkan otomatis (`{DATA_CSV}`)"
    else:
        return None, None
    df["stroke_label"] = df["stroke"].map({0: "Tidak Stroke", 1: "Stroke"})
    return df, source


@st.cache_data
def load_imputation_rmse():
    if STAT_XLSX.exists():
        try:
            tbl = pd.read_excel(STAT_XLSX, sheet_name="evaluasi_imputasi", index_col=0)
            tbl = tbl.reset_index()
            tbl.columns = ["Metode", "RMSE"]
            return tbl
        except Exception:
            pass
    return DEFAULT_RMSE_DF.copy()


@st.cache_data
def load_artifacts_tables():
    out = {}
    for key, fname in [
        ("cv", "cv_results.csv"),
        ("filter", "filter_selection.csv"),
        ("oof", "oof_predictions.csv"),
        ("test", "test_predictions.csv"),
        ("bg", "shap_background.csv"),
    ]:
        p = ART_DIR / fname
        if p.exists():
            out[key] = pd.read_csv(p)
    meta_path = ART_DIR / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            out["meta"] = json.load(f)
    return out


def build_fallback_logreg_pipeline():
    """Pipeline identik dengan pemenang notebook Anggota 2 (LogReg + class_weight)."""
    num_pipe = Pipeline([("scale", RobustScaler()), ("impute", KNNImputer(n_neighbors=10))])
    cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    prep = ColumnTransformer(
        [("num", num_pipe, NUM_COLS), ("cat", cat_enc, CAT_COLS)],
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )
    n_num, n_cat = len(NUM_COLS), len(CAT_COLS)
    ohe = ColumnTransformer(
        [
            ("num", "passthrough", list(range(n_num))),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                list(range(n_num, n_num + n_cat)),
            ),
        ],
        sparse_threshold=0,
    )
    model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    return Pipeline([("prep", prep), ("ohe", ohe), ("select", "passthrough"), ("model", model)])


def get_ohe_feature_names(pipe_obj):
    prep = pipe_obj.named_steps["prep"]
    ohe = pipe_obj.named_steps["ohe"]
    oe = prep.named_transformers_["cat"]
    enc = ohe.named_transformers_["cat"]
    drops = enc.drop_idx_ if enc.drop_idx_ is not None else [None] * len(CAT_COLS)
    names = list(NUM_COLS)
    for i, col in enumerate(CAT_COLS):
        for j, code_ in enumerate(enc.categories_[i]):
            if drops[i] is not None and j == drops[i]:
                continue
            names.append(f"{col}_{oe.categories_[i][int(code_)]}")
    sel = pipe_obj.named_steps.get("select", "passthrough")
    if not isinstance(sel, str) and hasattr(sel, "support_"):
        names = [n for n, keep in zip(names, sel.support_) if keep]
    return names


@st.cache_resource
def get_model_and_oof(df_for_fit: pd.DataFrame):
    """Muat joblib dari artifacts/ bila tersedia; jika belum/beda versi, latih pipeline LogReg identik."""
    joblib_path = ART_DIR / "best_model_pipeline.joblib"
    loaded_from = "auto_trained"
    pipe_obj = None

    if joblib_path.exists():
        try:
            pipe_obj = joblib.load(joblib_path)
            loaded_from = "joblib"
        except Exception:
            pipe_obj = None

    # Siapkan data mentah (kembalikan BMI imputed menjadi NaN agar anti-leakage saat auto-fit)
    df_model = df_for_fit.copy()
    if "bmi_imputed_flag" in df_model.columns:
        df_model.loc[df_model["bmi_imputed_flag"] == 1, "bmi"] = np.nan

    X_all = df_model[RAW_COLS].copy()
    y_all = df_model["stroke"].astype(int).copy()
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all, random_state=42)

    if pipe_obj is None:
        pipe_obj = build_fallback_logreg_pipeline()
        pipe_obj.fit(X_tr, y_tr)

    # Hitung OOF predictions untuk slider threshold tuning jika artifacts/oof_predictions.csv belum ada
    oof_path = ART_DIR / "oof_predictions.csv"
    if oof_path.exists():
        oof_df = pd.read_csv(oof_path)
    else:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        oof_prob = np.zeros(len(y_tr))
        for tr_idx, va_idx in skf.split(X_tr, y_tr):
            m_cv = build_fallback_logreg_pipeline()
            m_cv.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            oof_prob[va_idx] = m_cv.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof_df = pd.DataFrame({"y_true": y_tr.values, "y_prob": oof_prob})

    bg_path = ART_DIR / "shap_background.csv"
    if bg_path.exists():
        bg_df = pd.read_csv(bg_path)
    else:
        bg_df = X_tr.sample(n=min(250, len(X_tr)), random_state=42).reset_index(drop=True)

    feat_names = get_ohe_feature_names(pipe_obj)
    return pipe_obj, oof_df, bg_df, feat_names, loaded_from


def transform_until_model(pipe_obj, x_df: pd.DataFrame) -> np.ndarray:
    x_prep = pipe_obj.named_steps["prep"].transform(x_df[RAW_COLS])
    x_ohe = pipe_obj.named_steps["ohe"].transform(x_prep)
    sel = pipe_obj.named_steps.get("select", "passthrough")
    if isinstance(sel, str):
        return x_ohe
    return sel.transform(x_ohe)


def compute_local_shap(pipe_obj, bg_df: pd.DataFrame, x_in: pd.DataFrame, feat_names: list, explainer_type: str):
    """Hitung kontribusi SHAP lokal; otomatis fallback ke formula analitik untuk model linier."""
    x_bg_t = transform_until_model(pipe_obj, bg_df)
    x_in_t = transform_until_model(pipe_obj, x_in)
    mdl = pipe_obj.named_steps["model"]

    try:
        import shap

        if explainer_type == "linear" or hasattr(mdl, "coef_"):
            ex = shap.LinearExplainer(mdl, shap.maskers.Independent(x_bg_t, max_samples=len(x_bg_t)))
            sv = ex.shap_values(x_in_t)
            sv = np.asarray(sv)[0]
        else:
            ex = shap.TreeExplainer(mdl)
            sv_raw = ex.shap_values(x_in_t)
            if isinstance(sv_raw, list):
                sv = np.asarray(sv_raw[1])[0]
            else:
                sv_arr = np.asarray(sv_raw)
                sv = sv_arr[0, :, 1] if sv_arr.ndim == 3 else sv_arr[0]
        return pd.DataFrame({"Fitur": feat_names, "SHAP": sv})
    except Exception:
        # Formula eksak Linear SHAP dengan asumsi independensi: phi_j = beta_j * (x_j - E[X_j])
        if hasattr(mdl, "coef_"):
            coefs = mdl.coef_.ravel()
            sv = coefs * (x_in_t[0] - x_bg_t.mean(axis=0))
            return pd.DataFrame({"Fitur": feat_names, "SHAP": sv})
        return None


def calc_metrics_at(y_true, y_prob, thr: float):
    y_pred = (np.asarray(y_prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    acc = (tp + tn) / len(y_true)
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    f2 = 5 * prec * sens / (4 * prec + sens) if (4 * prec + sens) else 0.0
    return dict(acc=acc, sens=sens, spec=spec, prec=prec, f1=f1, f2=f2, tn=tn, fp=fp, fn=fn, tp=tp)


def render_kpi(col, label, value, sub):
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig, height=370):
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT_DARK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=20, r=20, t=48, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F3F4F6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F3F4F6", zeroline=False)
    return fig


# ==============================================================================
# HEADER & NAVIGASI UTAMA (4 MENU)
# ==============================================================================
st.markdown(
    """
    <div class="clinic-header">
        <div class="clinic-badge">🏥 FINAL PROJECT DATA MINING & VISUALIZATION • STATISTIKA ITS</div>
        <h1>StrokeCare AI — Dashboard Analisis & Skrining Risiko Stroke</h1>
        <p>Eksplorasi faktor risiko klinis, evaluasi klasifikasi data tidak seimbang, dan skrining risiko stroke berbasis Explainable AI (SHAP).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

MENUS = ["Profil Dataset", "Hasil EDA", "Hasil Analisis", "Prediksi Risiko"]
if HAS_OPTION_MENU:
    selected_menu = option_menu(
        menu_title=None,
        options=MENUS,
        icons=["hospital", "bar-chart-line", "cpu", "heart-pulse"],
        orientation="horizontal",
        styles={
            "container": {
                "padding": "6px",
                "background-color": "#FFFFFF",
                "border": f"1px solid {BORDER_PINK}",
                "border-radius": "14px",
                "margin-bottom": "1.2rem",
            },
            "icon": {"color": PRIMARY_RED, "font-size": "16px"},
            "nav-link": {
                "font-size": "0.92rem",
                "font-weight": "600",
                "color": TEXT_DARK,
                "border-radius": "10px",
                "margin": "0 4px",
            },
            "nav-link-selected": {
                "background-color": PRIMARY_RED,
                "color": "#FFFFFF",
                "icon-color": "#FFFFFF",
            },
        },
    )
else:
    selected_menu = st.radio("Navigasi", MENUS, horizontal=True, label_visibility="collapsed")

# Muat data dari repositori atau unggah manual jika belum ada di folder data/
df, data_source = load_dataset()
if df is None:
    st.warning(
        "File dataset belum ditemukan di folder `data/` (`data/stroke_clean.xlsx` atau `data/healthcare-dataset-stroke-data.csv`). "
        "Unggah file dataset sementara di bawah ini untuk langsung mencoba dashboard, atau masukkan ke folder `data/` di repositori GitHub."
    )
    uploaded = st.file_uploader("Unggah `stroke_clean.xlsx` atau `healthcare-dataset-stroke-data.csv`", type=["xlsx", "csv"])
    if uploaded is None:
        st.stop()
    if uploaded.name.endswith(".xlsx"):
        df = pd.read_excel(uploaded, sheet_name=0)
        df.columns = df.columns.str.lower()
    else:
        df = clean_raw_csv(pd.read_csv(uploaded, na_values=["N/A"]))
    df["stroke_label"] = df["stroke"].map({0: "Tidak Stroke", 1: "Stroke"})
    data_source = f"Unggahan manual (`{uploaded.name}`)"

art = load_artifacts_tables()
meta = art.get("meta", DEFAULT_METADATA)
cv_df = art.get("cv", DEFAULT_CV_DF)
filter_df = art.get("filter", DEFAULT_FILTER_DF)

pipe, oof_df, bg_df, feat_names, model_origin = get_model_and_oof(df)

# ==============================================================================
# MENU 1: PROFIL DATASET & ASAL-USUL
# ==============================================================================
if selected_menu == "Profil Dataset":
    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_non = n_total - n_stroke
    n_imputed = int(df["bmi_imputed_flag"].sum()) if "bmi_imputed_flag" in df.columns else 201

    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Total Pasien Bersih", f"{n_total:,}", "Awal: 5.110 (1 'Other' dibuang)")
    render_kpi(c2, "Kasus Stroke (Kelas 1)", f"{n_stroke:,}", f"{n_stroke / n_total * 100:.2f}% — Sangat Timpang")
    render_kpi(c3, "Tidak Stroke (Kelas 0)", f"{n_non:,}", f"{n_non / n_total * 100:.2f}% populasi")
    render_kpi(c4, "Missing BMI Tertangani", f"{n_imputed:,} → 0", "KNN Imputer (k=10, RMSE 7,323)")

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        st.markdown(
            f"""
            <div class="clinic-card">
                <h3 style="margin-top:0; color:{PRIMARY_RED};">🩺 Latar Belakang & Asal-Usul Dataset</h3>
                <p style="line-height:1.65;">
                    Stroke merupakan salah satu penyebab utama kematian dan kecacatan permanen secara global.
                    Skrining dini berbasis profil demografis dan riwayat klinis membantu fasilitas kesehatan
                    memprioritaskan pasien berisiko tinggi untuk evaluasi medis lebih lanjut.
                </p>
                <p style="line-height:1.65;">
                    Dataset yang dianalisis adalah <b>Stroke Prediction Dataset</b> (Kaggle — <i>fedesoriano</i>)
                    yang berisi <b>5.110 catatan pasien</b> dengan 10 prediktor klinis & demografis serta
                    1 target biner (<code>stroke</code>). Sumber aktif: {data_source}.
                </p>
                <div class="clinic-callout">
                    <b>Ringkasan Cleaning & Preprocessing:</b><br>
                    1. Menyeragamkan nama kolom & menghapus 1 baris <code>gender = 'Other'</code> (0,02% data) → <b>5.109 pasien bersih</b>.<br>
                    2. Mempertahankan kategori <code>Unknown</code> pada <i>smoking_status</i> (1.544 observasi) serta <i>outlier</i> klinis glukosa/BMI karena valid secara medis.<br>
                    3. Membandingkan 3 metode imputasi untuk 201 <i>missing value</i> BMI tanpa melibatkan target <code>stroke</code>; <b>KNN (k=10)</b> meraih RMSE terendah (7,323) dan diterapkan di dalam <i>pipeline</i> pemodelan agar bebas <i>data leakage</i>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        rmse_df = load_imputation_rmse()
        colors = [PRIMARY_RED if i == 0 else "#F8B4C8" for i in range(len(rmse_df))]
        fig_rmse = px.bar(
            rmse_df,
            x="Metode",
            y="RMSE",
            text=rmse_df["RMSE"].map(lambda x: f"{x:.3f}"),
            title="Evaluasi Imputasi BMI (10% Holdout RMSE — Makin Kecil Makin Baik)",
        )
        fig_rmse.update_traces(marker_color=colors, textposition="outside")
        fig_rmse.update_yaxes(range=[0, rmse_df["RMSE"].max() * 1.2])
        st.plotly_chart(style_plotly(fig_rmse, height=375), use_container_width=True)

    st.subheader("Kamus Variabel Klinis & Demografis")
    kamus = pd.DataFrame(
        [
            ("age", "Numerik", "Usia pasien (tahun), rentang 0,08 – 82 tahun"),
            ("avg_glucose_level", "Numerik", "Rata-rata kadar glukosa darah (mg/dL)"),
            ("bmi", "Numerik", "Indeks Massa Tubuh / Body Mass Index (kg/m²)"),
            ("gender", "Kategorik", "Jenis kelamin pasien (Female / Male)"),
            ("hypertension", "Biner (0/1)", "Riwayat hipertensi / tekanan darah tinggi (0 = Tidak, 1 = Ya)"),
            ("heart_disease", "Biner (0/1)", "Riwayat penyakit jantung (0 = Tidak, 1 = Ya)"),
            ("ever_married", "Kategorik", "Status pernah menikah (Yes / No)"),
            ("work_type", "Kategorik", "Jenis pekerjaan (Private, Self-employed, Govt_job, children, Never_worked)"),
            ("residence_type", "Kategorik", "Tipe tempat tinggal (Urban / Rural)"),
            ("smoking_status", "Kategorik", "Status merokok (never smoked, formerly smoked, smokes, Unknown)"),
            ("stroke", "Target (0/1)", "Status kejadian stroke (0 = Tidak Stroke, 1 = Stroke)"),
        ],
        columns=["Variabel", "Tipe Data", "Keterangan Medis"],
    )
    st.dataframe(kamus, use_container_width=True, hide_index=True)

    with st.expander("📋 Pratinjau Dataset Bersih", expanded=False):
        st.dataframe(df.drop(columns=["stroke_label"], errors="ignore"), use_container_width=True, height=300)

# ==============================================================================
# MENU 2: HASIL EDA (EKSPLORASI DATA INTERAKTIF)
# ==============================================================================
elif selected_menu == "Hasil EDA":
    st.subheader("Filter Populasi Pasien")
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1.3])
    age_range = f1.slider("Rentang Usia (tahun)", 0, 82, (0, 82))
    sel_gender = f2.multiselect("Jenis Kelamin", ["Female", "Male"], default=["Female", "Male"])
    sel_hyp = f3.selectbox("Riwayat Hipertensi", ["Semua", "Ya (1)", "Tidak (0)"])
    smoke_opts = sorted(df["smoking_status"].unique().tolist())
    sel_smoke = f4.multiselect("Status Merokok", smoke_opts, default=smoke_opts)

    dff = df[
        (df["age"].between(age_range[0], age_range[1]))
        & (df["gender"].isin(sel_gender))
        & (df["smoking_status"].isin(sel_smoke))
    ]
    if sel_hyp == "Ya (1)":
        dff = dff[dff["hypertension"] == 1]
    elif sel_hyp == "Tidak (0)":
        dff = dff[dff["hypertension"] == 0]

    if dff.empty:
        st.warning("Tidak ada pasien yang cocok dengan kombinasi filter saat ini.")
        st.stop()

    st.caption(
        f"Menampilkan **{len(dff):,} pasien** ({int(dff['stroke'].sum()):,} kasus stroke | prevalensi **{dff['stroke'].mean()*100:.2f}%**)."
    )

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        counts = dff["stroke_label"].value_counts().reset_index()
        counts.columns = ["Status", "Jumlah"]
        fig_pie = px.pie(
            counts,
            names="Status",
            values="Jumlah",
            hole=0.58,
            color="Status",
            color_discrete_map={"Tidak Stroke": "#CBD5E1", "Stroke": PRIMARY_RED},
            title="Proporsi Kelas Target (Class Imbalance)",
        )
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(style_plotly(fig_pie, height=350), use_container_width=True)

    with r1c2:
        bmi_before = df.loc[df["bmi_imputed_flag"] == 0, "bmi"] if "bmi_imputed_flag" in df.columns else df["bmi"]
        bmi_after = df["bmi"]
        x_grid = np.linspace(10, 70, 250)
        kde_before = stats.gaussian_kde(bmi_before.dropna())(x_grid)
        kde_after = stats.gaussian_kde(bmi_after.dropna())(x_grid)

        fig_kde = go.Figure()
        fig_kde.add_trace(
            go.Scatter(
                x=x_grid,
                y=kde_before,
                mode="lines",
                name=f"Sebelum Imputasi (n={len(bmi_before):,})",
                line=dict(color="#64748B", width=2.5),
            )
        )
        fig_kde.add_trace(
            go.Scatter(
                x=x_grid,
                y=kde_after,
                mode="lines",
                name=f"Sesudah KNN Imputasi (n={len(bmi_after):,})",
                line=dict(color=PRIMARY_RED, width=2.5, dash="dash"),
            )
        )
        fig_kde.update_layout(
            title="Distribusi BMI Sebelum vs Sesudah Imputasi KNN",
            xaxis_title="BMI (kg/m²)",
            yaxis_title="Densitas",
        )
        st.plotly_chart(style_plotly(fig_kde, height=350), use_container_width=True)

    st.markdown("---")
    num_map = {
        "Usia (age)": "age",
        "Kadar Glukosa Rata-rata (avg_glucose_level)": "avg_glucose_level",
        "Indeks Massa Tubuh (bmi)": "bmi",
    }
    chosen_num_label = st.selectbox("Pilih Variabel Numerik untuk Perbandingan Kelas:", list(num_map.keys()))
    num_col = num_map[chosen_num_label]

    nc1, nc2 = st.columns([1.3, 1])
    with nc1:
        fig_hist = px.histogram(
            dff,
            x=num_col,
            color="stroke_label",
            barmode="overlay",
            histnorm="probability density",
            nbins=35,
            color_discrete_map={"Tidak Stroke": "#94A3B8", "Stroke": PRIMARY_RED},
            opacity=0.65,
            title=f"Distribusi Densitas {chosen_num_label}",
        )
        st.plotly_chart(style_plotly(fig_hist, height=360), use_container_width=True)

    with nc2:
        fig_box = px.box(
            dff,
            x="stroke_label",
            y=num_col,
            color="stroke_label",
            color_discrete_map={"Tidak Stroke": "#94A3B8", "Stroke": PRIMARY_RED},
            title=f"Boxplot {chosen_num_label} per Status Stroke",
        )
        st.plotly_chart(style_plotly(fig_box, height=360), use_container_width=True)

    med_0 = dff.loc[dff["stroke"] == 0, num_col].median() if (dff["stroke"] == 0).any() else np.nan
    med_1 = dff.loc[dff["stroke"] == 1, num_col].median() if (dff["stroke"] == 1).any() else np.nan
    mean_0 = dff.loc[dff["stroke"] == 0, num_col].mean() if (dff["stroke"] == 0).any() else np.nan
    mean_1 = dff.loc[dff["stroke"] == 1, num_col].mean() if (dff["stroke"] == 1).any() else np.nan
    st.markdown(
        f"""
        <div class="clinic-callout">
            <b>Insight Klinis ({num_col}):</b> Pasien <b>Stroke</b> memiliki median <b>{med_1:.2f}</b> (rata-rata {mean_1:.2f}),
            dibanding pasien <b>Tidak Stroke</b> dengan median <b>{med_0:.2f}</b> (rata-rata {mean_0:.2f}).
        </div>
        """,
        unsafe_allow_html=True,
    )

    r3c1, r3c2 = st.columns([1.15, 1])
    with r3c1:
        sel_kat = st.selectbox(
            "Pilih Faktor Risiko Kategorikal:",
            ["heart_disease", "hypertension", "ever_married", "work_type", "smoking_status", "residence_type", "gender"],
            index=0,
        )
        rate_df = dff.groupby(sel_kat)["stroke"].agg(["mean", "count"]).reset_index()
        rate_df["persen"] = rate_df["mean"] * 100
        rate_df[sel_kat] = rate_df[sel_kat].astype(str)
        rate_df = rate_df.sort_values("persen", ascending=True)

        fig_kat = px.bar(
            rate_df,
            x="persen",
            y=sel_kat,
            orientation="h",
            text=rate_df.apply(lambda r: f"{r['persen']:.2f}% (n={int(r['count'])})", axis=1),
            title=f"Persentase Kejadian Stroke menurut {sel_kat}",
            labels={"persen": "% Stroke", sel_kat: ""},
        )
        fig_kat.update_traces(marker_color=PRIMARY_RED, textposition="outside")
        fig_kat.update_xaxes(range=[0, max(rate_df["persen"].max() * 1.32, 5)])
        st.plotly_chart(style_plotly(fig_kat, height=380), use_container_width=True)

    with r3c2:
        corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
        corr_mat = dff[corr_cols].corr(method="spearman").round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale=["#2563EB", "#FFFFFF", PRIMARY_RED],
            zmin=-1,
            zmax=1,
            title="Matriks Korelasi Spearman",
        )
        st.plotly_chart(style_plotly(fig_corr, height=430), use_container_width=True)

# ==============================================================================
# MENU 3: HASIL ANALISIS & MODEL
# ==============================================================================
elif selected_menu == "Hasil Analisis":
    t_fs, t_cv, t_thr, t_shap = st.tabs(
        [
            "1. Seleksi Fitur",
            "2. Perbandingan Model (10-Fold CV)",
            "3. Threshold Tuning & Kurva",
            "4. Explainable AI (SHAP Global)",
        ]
    )

    with t_fs:
        uji_plot = filter_df.sort_values("p_adj_BH", ascending=False).copy()
        uji_plot["neg_log_p"] = -np.log10(uji_plot["p_adj_BH"].clip(lower=1e-300))
        uji_plot["Status"] = np.where(uji_plot["p_adj_BH"] < 0.05, "Signifikan (p-adj < 0,05)", "Tidak Signifikan")

        fc1, fc2 = st.columns(2)
        with fc1:
            fig_p = px.bar(
                uji_plot,
                x="neg_log_p",
                y="variabel",
                orientation="h",
                color="Status",
                color_discrete_map={"Signifikan (p-adj < 0,05)": PRIMARY_RED, "Tidak Signifikan": "#CBD5E1"},
                title="Signifikansi Statistik Filter (-log10 p-adj BH)",
                labels={"neg_log_p": "-log10(p_adj BH)", "variabel": ""},
            )
            fig_p.add_vline(x=-np.log10(0.05), line_dash="dash", line_color="#111827")
            st.plotly_chart(style_plotly(fig_p, height=380), use_container_width=True)

        with fc2:
            mi_plot = filter_df.sort_values("mutual_info", ascending=True)
            fig_mi = px.bar(
                mi_plot,
                x="mutual_info",
                y="variabel",
                orientation="h",
                title="Mutual Information terhadap Stroke (Data Latih)",
                labels={"mutual_info": "Mutual Information", "variabel": ""},
            )
            fig_mi.update_traces(marker_color=DARK_RED)
            st.plotly_chart(style_plotly(fig_mi, height=380), use_container_width=True)

        st.markdown(
            """
            <div class="clinic-callout">
                <b>Keputusan Seleksi Fitur:</b> 8 dari 10 variabel signifikan secara statistik setelah koreksi Benjamini-Hochberg
                (hanya <code>residence_type</code> dan <code>gender</code> yang tidak signifikan). Pada pengujian 10-Fold CV,
                mempertahankan <b>seluruh 10 variabel (17 fitur pasca-encoding)</b> mengungguli subset RFE 3 fitur pada metrik PR-AUC
                sehingga seluruh prediktor klinis dipertahankan untuk menjaga informasi glukosa, BMI, dan riwayat penyakit jantung.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(filter_df, use_container_width=True, hide_index=True)

    with t_cv:
        st.markdown(
            f"""
            <div class="clinic-callout">
                <b>Model Terbaik (Stratified 10-Fold CV berbasis PR-AUC):</b>
                <b>{meta.get('best_model', 'LogReg')}</b> + skenario <b>{meta.get('best_scenario', 'class_weight')}</b>
                (ROC-AUC = <b>0,841</b> | PR-AUC = <b>0,215</b>).<br>
                <b>Temuan Kunci:</b> Pada skenario <i>baseline</i> (threshold 0,50), seluruh model menunjukkan akurasi ~95% yang <b>menyesatkan</b>
                karena <b>Sensitivity = 0,000</b> (gagal mendeteksi pasien stroke). Sementara itu, <b>SMOTENC</b> justru menurunkan PR-AUC
                pada ketiga algoritma karena data sintetis menambah <i>noise</i> pada kelas minoritas.
            </div>
            """,
            unsafe_allow_html=True,
        )

        hc1, hc2 = st.columns(2)
        for col_slot, metric_col, ttl in [
            (hc1, "pr_auc", "PR-AUC (Rata-rata 10-Fold CV)"),
            (hc2, "roc_auc", "ROC-AUC (Rata-rata 10-Fold CV)"),
        ]:
            piv = cv_df.pivot(index="model", columns="skenario", values=metric_col)
            fig_hm = px.imshow(
                piv,
                text_auto=".3f",
                color_continuous_scale=["#FFF0F4", "#F472B6", PRIMARY_RED],
                title=ttl,
            )
            col_slot.plotly_chart(style_plotly(fig_hm, height=320), use_container_width=True)

        st.dataframe(cv_df.round(4), use_container_width=True, hide_index=True)

    with t_thr:
        default_thr = float(meta.get("threshold_active", 0.48))
        thr_val = st.slider(
            "Simulasi Decision Threshold (Prediksi Out-of-Fold Data Latih — geser untuk mengamati trade-off klinis):",
            min_value=0.05,
            max_value=0.90,
            value=default_thr,
            step=0.01,
        )
        m = calc_metrics_at(oof_df["y_true"], oof_df["y_prob"], thr_val)

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        render_kpi(mc1, "Sensitivity (Recall)", f"{m['sens']*100:.1f}%", f"TP={m['tp']} | FN={m['fn']}")
        render_kpi(mc2, "Specificity", f"{m['spec']*100:.1f}%", f"TN={m['tn']} | FP={m['fp']}")
        render_kpi(mc3, "F2-Score", f"{m['f2']:.3f}", "Bobot 4x pada Recall")
        render_kpi(mc4, "Precision", f"{m['prec']*100:.1f}%", f"F1 = {m['f1']:.3f}")
        render_kpi(mc5, "Accuracy", f"{m['acc']*100:.1f}%", f"Threshold = {thr_val:.2f}")

        st.markdown("<br>", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: Non-Stroke", "Pred: Stroke"],
                y=["Aktual: Non-Stroke", "Aktual: Stroke"],
                color_continuous_scale=["#FFF0F4", PRIMARY_RED],
                title=f"Confusion Matrix OOF (thr={thr_val:.2f})",
            )
            st.plotly_chart(style_plotly(fig_cm, height=330), use_container_width=True)

        with cc2:
            fpr, tpr, _ = roc_curve(oof_df["y_true"], oof_df["y_prob"])
            auc_val = roc_auc_score(oof_df["y_true"], oof_df["y_prob"])
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc_val:.3f})", line=dict(color=PRIMARY_RED, width=2.5))
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[1 - m["spec"]],
                    y=[m["sens"]],
                    mode="markers",
                    name=f"thr={thr_val:.2f}",
                    marker=dict(color=TEXT_DARK, size=10),
                )
            )
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak", line=dict(color="#94A3B8", dash="dash")))
            fig_roc.update_layout(title="Kurva ROC (OOF)", xaxis_title="1 - Specificity (FPR)", yaxis_title="Sensitivity (TPR)")
            st.plotly_chart(style_plotly(fig_roc, height=330), use_container_width=True)

        with cc3:
            prec_arr, rec_arr, _ = precision_recall_curve(oof_df["y_true"], oof_df["y_prob"])
            pr_val = average_precision_score(oof_df["y_true"], oof_df["y_prob"])
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(x=rec_arr, y=prec_arr, mode="lines", name=f"PR (AP={pr_val:.3f})", line=dict(color=DARK_RED, width=2.5))
            )
            fig_pr.add_trace(
                go.Scatter(
                    x=[m["sens"]],
                    y=[m["prec"]],
                    mode="markers",
                    name=f"thr={thr_val:.2f}",
                    marker=dict(color=TEXT_DARK, size=10),
                )
            )
            fig_pr.update_layout(title="Kurva Precision-Recall (OOF)", xaxis_title="Recall (Sensitivity)", yaxis_title="Precision")
            st.plotly_chart(style_plotly(fig_pr, height=330), use_container_width=True)

        tm_opt = meta.get("test_metrics_at_opt", DEFAULT_METADATA["test_metrics_at_opt"])
        st.markdown(
            f"""
            <div class="clinic-callout">
                <b>Hasil Evaluasi Final pada Test Set (20%, n = 1.022; 50 kasus stroke):</b>
                ROC-AUC = <b>{tm_opt.get('roc_auc', 0.839):.3f}</b> | PR-AUC = <b>{tm_opt.get('pr_auc', 0.259):.3f}</b> (baseline acak 0,049) |
                Sensitivity = <b>{tm_opt.get('sensitivity', 0.800)*100:.1f}%</b> (40 dari 50 pasien stroke terdeteksi) |
                Specificity = <b>{tm_opt.get('specificity', 0.715)*100:.1f}%</b> | Precision = <b>{tm_opt.get('precision', 0.126)*100:.1f}%</b>.<br>
                Precision ~13% berarti sekitar 1 dari 8 pasien yang ditandai benar-benar mengalami stroke — cocok untuk <b>penapisan awal (screening)</b> guna menekan kasus terlewat (<i>False Negative</i>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    with t_shap:
        sc1, sc2 = st.columns([1.25, 1])
        with sc1:
            shap_var = DEFAULT_SHAP_VAR_DF.sort_values("persen_kontribusi", ascending=True)
            fig_sv = px.bar(
                shap_var,
                x="persen_kontribusi",
                y="variabel",
                orientation="h",
                text=shap_var["persen_kontribusi"].map(lambda x: f"{x:.1f}%"),
                title="Kontribusi Kepentingan Global per Variabel (Agregat mean |SHAP|)",
                labels={"persen_kontribusi": "Persentase Kontribusi (%)", "variabel": ""},
            )
            fig_sv.update_traces(marker_color=PRIMARY_RED, textposition="outside")
            fig_sv.update_xaxes(range=[0, 65])
            st.plotly_chart(style_plotly(fig_sv, height=400), use_container_width=True)

        with sc2:
            st.markdown(
                """
                <div class="clinic-card">
                    <h4 style="margin-top:0; color:#E0004D;">🔍 Interpretasi Global SHAP</h4>
                    <ul style="line-height:1.7; padding-left:1.15rem;">
                        <li><b>Usia (53,8%)</b> merupakan faktor paling dominan — semakin bertambah usia, dorongan risiko terhadap stroke meningkat tajam.</li>
                        <li><b>Jenis Pekerjaan (15,9%)</b> & <b>Status Merokok (10,7%)</b> turut berkontribusi tinggi, sebagian dipengaruhi korelasi dengan kelompok usia (misalnya kategori anak-anak).</li>
                        <li><b>Kadar Glukosa (5,6%)</b> & <b>Hipertensi (4,0%)</b> konsisten mendorong prediksi ke arah positif stroke.</li>
                        <li><b>BMI (1,7%)</b> & <b>Penyakit Jantung (0,5%)</b> memberi pengaruh tambahan yang lebih kecil secara parsial karena sebagian informasinya telah terwakili oleh usia.</li>
                    </ul>
                    <div class="clinic-callout" style="margin-bottom:0;">
                        <b>Catatan Ilmiah:</b> Nilai SHAP menjelaskan <i>perilaku prediksi model</i> (bukan hubungan sebab-akibat kausal klinis).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==============================================================================
# MENU 4: SKRINING & PREDIKSI RISIKO + SHAP LOKAL + SIMULASI WHAT-IF
# ==============================================================================
elif selected_menu == "Prediksi Risiko":
    thr_opt = float(meta.get("threshold_active", 0.48))

    st.subheader("Profil Cepat untuk Simulasi Presentasi")
    PRESETS = {
        "Rendah": dict(
            age=28.0,
            avg_glucose_level=85.0,
            bmi=22.4,
            gender="Female",
            hypertension=0,
            heart_disease=0,
            ever_married="No",
            work_type="Private",
            residence_type="Urban",
            smoking_status="never smoked",
        ),
        "Sedang": dict(
            age=58.0,
            avg_glucose_level=142.0,
            bmi=30.5,
            gender="Male",
            hypertension=1,
            heart_disease=0,
            ever_married="Yes",
            work_type="Self-employed",
            residence_type="Urban",
            smoking_status="formerly smoked",
        ),
        "Tinggi": dict(
            age=76.0,
            avg_glucose_level=235.0,
            bmi=34.2,
            gender="Male",
            hypertension=1,
            heart_disease=1,
            ever_married="Yes",
            work_type="Private",
            residence_type="Urban",
            smoking_status="smokes",
        ),
    }

    if "preset" not in st.session_state:
        st.session_state["preset"] = PRESETS["Sedang"]

    pb1, pb2, pb3 = st.columns(3)
    if pb1.button("🟢 Contoh Risiko Rendah (28 th)", use_container_width=True):
        st.session_state["preset"] = PRESETS["Rendah"]
    if pb2.button("🟡 Contoh Risiko Menengah (58 th)", use_container_width=True):
        st.session_state["preset"] = PRESETS["Sedang"]
    if pb3.button("🔴 Contoh Risiko Tinggi (76 th)", use_container_width=True):
        st.session_state["preset"] = PRESETS["Tinggi"]

    p_init = st.session_state["preset"]

    with st.form("form_skrining"):
        st.markdown("#### 🩺 Formulir Skrining Klinis Pasien")
        col_a, col_b = st.columns(2)
        with col_a:
            age = st.number_input("Usia (tahun)", min_value=1.0, max_value=100.0, value=float(p_init["age"]), step=1.0)
            gender = st.selectbox("Jenis Kelamin", ["Female", "Male"], index=["Female", "Male"].index(p_init["gender"]))
            ever_married = st.selectbox("Pernah Menikah", ["Yes", "No"], index=["Yes", "No"].index(p_init["ever_married"]))
            work_opts = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            work_type = st.selectbox("Jenis Pekerjaan", work_opts, index=work_opts.index(p_init["work_type"]))
            residence_type = st.selectbox("Tempat Tinggal", ["Urban", "Rural"], index=["Urban", "Rural"].index(p_init["residence_type"]))
        with col_b:
            avg_glucose_level = st.number_input(
                "Rata-rata Kadar Glukosa (mg/dL)",
                min_value=50.0,
                max_value=300.0,
                value=float(p_init["avg_glucose_level"]),
                step=1.0,
            )
            bmi = st.number_input(
                "BMI / Indeks Massa Tubuh (kg/m²)",
                min_value=10.0,
                max_value=70.0,
                value=float(p_init["bmi"]),
                step=0.1,
            )
            hypertension = st.selectbox(
                "Riwayat Hipertensi",
                [0, 1],
                format_func=lambda x: "Ya (Memiliki Hipertensi)" if x == 1 else "Tidak",
                index=int(p_init["hypertension"]),
            )
            heart_disease = st.selectbox(
                "Riwayat Penyakit Jantung",
                [0, 1],
                format_func=lambda x: "Ya (Memiliki Penyakit Jantung)" if x == 1 else "Tidak",
                index=int(p_init["heart_disease"]),
            )
            smoke_opts = ["never smoked", "formerly smoked", "smokes", "Unknown"]
            smoking_status = st.selectbox("Status Merokok", smoke_opts, index=smoke_opts.index(p_init["smoking_status"]))

        submitted = st.form_submit_button("🩺 Analisis Risiko Stroke Sekarang", type="primary", use_container_width=True)

    if submitted or "last_input" in st.session_state:
        if submitted:
            st.session_state["last_input"] = pd.DataFrame(
                [
                    {
                        "age": age,
                        "avg_glucose_level": avg_glucose_level,
                        "bmi": bmi,
                        "gender": gender,
                        "hypertension": hypertension,
                        "heart_disease": heart_disease,
                        "ever_married": ever_married,
                        "work_type": work_type,
                        "residence_type": residence_type,
                        "smoking_status": smoking_status,
                    }
                ]
            )

        x_in = st.session_state["last_input"]
        prob = float(pipe.predict_proba(x_in)[0, 1])

        if prob >= thr_opt:
            status_txt = "RISIKO TINGGI — Disarankan Evaluasi Medis"
            status_col = DANGER_RED
            bg_col = "#FEF2F2"
            saran = "Skor melebihi batas penapisan optimal. Disarankan melakukan pemeriksaan tekanan darah, profil gula darah, serta konsultasi langsung dengan dokter."
        elif prob >= thr_opt * 0.65:
            status_txt = "WASPADA — Pantau Faktor Risiko Secara Berkala"
            status_col = WARN_AMBER
            bg_col = "#FFFBEB"
            saran = "Skor berada di zona peringatan menengah. Jaga pola makan rendah gula/garam, kontrol berat badan, dan lakukan cek kesehatan rutin."
        else:
            status_txt = "RISIKO RENDAH — Pertahankan Gaya Hidup Sehat"
            status_col = SAFE_GREEN
            bg_col = "#ECFDF5"
            saran = "Skor risiko relatif rendah terhadap batas penapisan. Pertahankan aktivitas fisik rutin dan pola hidup seimbang."

        st.markdown(
            f"""
            <div class="risk-banner" style="background:{bg_col}; border-left:5px solid {status_col}; color:{TEXT_DARK};">
                <span style="color:{status_col}; font-size:1.05rem;">● {status_txt}</span><br>
                <span style="font-weight:400; font-size:0.9rem;">{saran}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rc1, rc2 = st.columns([1, 1.25])
        with rc1:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"size": 36, "color": status_col}},
                    title={
                        "text": f"<b>Skor Risiko Model</b><br><span style='font-size:12px;color:#6B7280'>Threshold Optimal (F2): {thr_opt*100:.0f}%</span>"
                    },
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": status_col},
                        "steps": [
                            {"range": [0, thr_opt * 65], "color": "#ECFDF5"},
                            {"range": [thr_opt * 65, thr_opt * 100], "color": "#FFFBEB"},
                            {"range": [thr_opt * 100, 100], "color": "#FEF2F2"},
                        ],
                        "threshold": {"line": {"color": TEXT_DARK, "width": 3}, "value": thr_opt * 100},
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_g, height=320), use_container_width=True)

        with rc2:
            shap_df = compute_local_shap(pipe, bg_df, x_in, feat_names, meta.get("explainer_type", "linear"))
            if shap_df is not None:
                shap_df["Abs"] = shap_df["SHAP"].abs()
                top_shap = shap_df.sort_values("Abs", ascending=False).head(8).sort_values("SHAP")
                top_shap["Arah"] = np.where(top_shap["SHAP"] >= 0, "Meningkatkan Risiko", "Menurunkan Risiko")
                fig_shap = px.bar(
                    top_shap,
                    x="SHAP",
                    y="Fitur",
                    orientation="h",
                    color="Arah",
                    color_discrete_map={"Meningkatkan Risiko": PRIMARY_RED, "Menurunkan Risiko": SAFE_GREEN},
                    title="Faktor Pendorong Risiko Pasien Ini (Kontribusi SHAP Lokal)",
                    labels={"SHAP": "Kontribusi Log-Odds (SHAP)", "Fitur": ""},
                )
                fig_shap.add_vline(x=0, line_color="#64748B", line_width=1)
                st.plotly_chart(style_plotly(fig_shap, height=320), use_container_width=True)

        with st.expander("✨ Simulasi 'What-If': Efek Perubahan Gaya Hidup terhadap Risiko", expanded=True):
            w1, w2, w3 = st.columns(3)
            new_gluc = w1.slider("Target Kadar Glukosa (mg/dL)", 60.0, 260.0, float(x_in["avg_glucose_level"].iloc[0]), 1.0)
            new_bmi = w2.slider("Target BMI (kg/m²)", 15.0, 50.0, float(x_in["bmi"].iloc[0]), 0.5)
            smoke_choices = ["never smoked", "formerly smoked", "smokes", "Unknown"]
            new_smoke = w3.selectbox(
                "Target Status Merokok",
                smoke_choices,
                index=smoke_choices.index(x_in["smoking_status"].iloc[0]),
            )
            x_sim = x_in.copy()
            x_sim["avg_glucose_level"] = new_gluc
            x_sim["bmi"] = new_bmi
            x_sim["smoking_status"] = new_smoke
            prob_sim = float(pipe.predict_proba(x_sim)[0, 1])
            delta = (prob_sim - prob) * 100

            sm1, sm2 = st.columns(2)
            sm1.metric("Skor Risiko Awal", f"{prob*100:.1f}%")
            sm2.metric(
                "Estimasi Risiko Setelah Perubahan Gaya Hidup",
                f"{prob_sim*100:.1f}%",
                delta=f"{delta:+.1f}% dibanding kondisi awal",
                delta_color="inverse",
            )

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>⚠️ Disclaimer Medis:</b> Aplikasi ini dikembangkan untuk tujuan akademik (Final Project Data Mining & Visualization — Statistika ITS).
            Skor probabilitas adalah hasil estimasi statistik dari model <i>machine learning</i> (alat bantu penapisan awal) dan
            <b>bukan merupakan diagnosis medis</b>. Konsultasikan selalu dengan dokter atau fasilitas layanan kesehatan resmi untuk evaluasi klinis.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption(
    f"Tim Penyusun: Baiq Bening Rahmadiani • Fitriana Puji Setyowati • Zahwa Erinda Putri | "
    f"Mode Model: {'Artefak Joblib' if model_origin == 'joblib' else 'Auto-Fit Pipeline (LogReg + class_weight)'}"
)
