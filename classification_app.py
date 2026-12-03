"""
PART B

Streamlit front end for the Pima Indians diabetes classifier trained in model_train.py.
Run with:  streamlit run classification_app.py
"""

# LIBRARIES
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

# PAGE CONFIG (must be the first Streamlit call)
st.set_page_config(
    page_title="Diabetes Risk Classifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CONSTANTS
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "classification_model.joblib"
DATA_PATH = BASE_DIR / "Data" / "pima-indians-diabetes.csv"

cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
features = cols[:-1]
trgt_names = ["No diabetes", "Diabetes"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Colour system. Class colours are a colour-blind-safe blue/orange pair and are used
# for the same meaning on every chart. Status colours are only used for risk levels.
BLUE = "#257de0"      # No diabetes
ORANGE = "#f47230"    # Diabetes
AQUA = "#00b894"      # This patient
VIOLET = "#6a4ce2"    # Model-level charts (ROC, importance)
SLATE = "#64748b"     # Data-quality charts
STATUS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#dc3c3d"}
STATUS_ICON = {"low": "✓", "moderate": "!", "high": "▲"}
CLASS_SCALE = alt.Scale(domain=trgt_names, range=[BLUE, ORANGE])
FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"

NICE = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Pedigree function",
    "Age": "Age",
}

# Input controls: label, unit, range, default, step, help text
INPUTS = {
    "Pregnancies": dict(label="Pregnancies", unit="", lo=0, hi=17, default=3, step=1,
                        help="Number of times pregnant."),
    "Glucose": dict(label="Glucose (mg/dL)", unit="mg/dL", lo=40, hi=200, default=117, step=1,
                    help="Plasma glucose concentration, 2 hours into an oral glucose tolerance test."),
    "BloodPressure": dict(label="Blood pressure (mm Hg)", unit="mm Hg", lo=20, hi=125, default=72, step=1,
                          help="Diastolic blood pressure."),
    "SkinThickness": dict(label="Skin thickness (mm)", unit="mm", lo=5, hi=100, default=29, step=1,
                          help="Triceps skinfold thickness."),
    "Insulin": dict(label="Insulin (µU/mL)", unit="µU/mL", lo=10, hi=850, default=125, step=1,
                    help="2-hour serum insulin."),
    "BMI": dict(label="BMI (kg/m²)", unit="kg/m²", lo=15.0, hi=70.0, default=32.3, step=0.1,
                help="Body mass index: weight in kg / (height in m)²."),
    "DiabetesPedigreeFunction": dict(label="Diabetes pedigree function", unit="", lo=0.05, hi=2.50,
                                     default=0.37, step=0.01,
                                     help="Score for diabetes likelihood from family history."),
    "Age": dict(label="Age (years)", unit="years", lo=21, hi=90, default=29, step=1,
                help="Age in years."),
}

INPUT_GROUPS = [
    ("Profile", ["Age", "Pregnancies"]),
    ("Blood sugar", ["Glucose", "Insulin"]),
    ("Body measurements", ["BMI", "BloodPressure", "SkinThickness"]),
    ("Family history", ["DiabetesPedigreeFunction"]),
]

# Quick-fill profiles. "Lower risk" is the median non-diabetic patient in the dataset.
PRESETS = {
    "Typical": dict(Pregnancies=3, Glucose=117, BloodPressure=72, SkinThickness=29, Insulin=125,
                    BMI=32.3, DiabetesPedigreeFunction=0.37, Age=29),
    "Low risk": dict(Pregnancies=2, Glucose=107, BloodPressure=70, SkinThickness=27, Insulin=102,
                     BMI=30.1, DiabetesPedigreeFunction=0.34, Age=27),
    "High risk": dict(Pregnancies=6, Glucose=165, BloodPressure=80, SkinThickness=35, Insulin=200,
                      BMI=38.0, DiabetesPedigreeFunction=0.70, Age=48),
}

# STYLES
# Colours below use translucent greys and inherited text colour so the page works in
# both Streamlit's light and dark themes.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --accent: #2370cd;
  --accent-text: #2f80e6;
  --line: rgba(128, 128, 128, 0.22);
  --soft: rgba(128, 128, 128, 0.06);
  --softer: rgba(128, 128, 128, 0.035);
  --shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 6px 20px rgba(16, 24, 40, 0.06);
  --good: #0aac23; --warn: #fbb315; --crit: #dc3c3d;
}

html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

[data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1260px; padding-top: 2.4rem; padding-bottom: 4rem; }

/* Headings */
.stApp h3 { font-weight: 700; letter-spacing: -0.01em; }
.stApp h4 { font-size: 1.05rem; font-weight: 650; letter-spacing: -0.005em; padding: 0 0 0.1rem 0; }
.muted { opacity: 0.68; }
.section-sub { opacity: 0.68; font-size: 0.9rem; margin: -0.35rem 0 0.6rem 0; line-height: 1.45; }

/* Primary colour: buttons, tabs and sliders follow the accent instead of Streamlit red */
[data-testid="stBaseButton-primary"] {
  background: var(--accent); border-color: var(--accent); border-radius: 10px; font-weight: 600;
  box-shadow: 0 2px 8px rgba(35, 112, 205, 0.28);
}
[data-testid="stBaseButton-primary"]:hover { background: #1b64be; border-color: #1b64be; color: #fff; }
[data-testid="stBaseButton-primary"]:focus:not(:active) { border-color: #1b64be; color: #fff; }
[data-testid="stBaseButton-secondary"] { border-radius: 10px; font-weight: 500; }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent); color: var(--accent-text); }
[data-testid="stSlider"] [data-baseweb="slider"] { filter: hue-rotate(220deg); }
[data-testid="stNumberInput"] input:focus { caret-color: var(--accent); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: 48px; padding: 0 18px; border-radius: 10px 10px 0 0; }
.stTabs [data-baseweb="tab"] p { font-size: 0.95rem; font-weight: 600; }
.stTabs [data-baseweb="tab"]:hover { background: var(--soft); }
.stTabs [data-baseweb="tab"][aria-selected="true"] p,
.stTabs [data-baseweb="tab"]:hover p { color: var(--accent-text); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 3px; border-radius: 3px 3px 0 0; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

/* Cards: a bordered st.container that holds a .card-marker gets the card treatment */
[data-testid="stElementContainer"]:has(.card-marker) { display: none; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .card-marker),
[data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .card-marker) {
  border-radius: 18px; border-color: var(--line); background: var(--softer);
  box-shadow: var(--shadow); padding: 1.15rem 1.25rem 0.9rem 1.25rem;
}

/* Hero */
.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 30px 34px 26px 34px; color: #fff;
  background:
    radial-gradient(900px 380px at 105% -10%, rgba(0, 184, 148, 0.55), transparent 60%),
    linear-gradient(135deg, #0d1f4d 0%, #163f8f 50%, #1f6fc4 100%);
  box-shadow: 0 12px 32px rgba(13, 31, 77, 0.28); margin-bottom: 0.6rem;
}
.hero-eyebrow { text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.72rem; font-weight: 600; opacity: 0.78; }
.hero-title { font-size: clamp(1.8rem, 3.2vw, 2.55rem); font-weight: 800; letter-spacing: -0.025em; line-height: 1.1; margin: 0.35rem 0 0.5rem 0; }
.hero-sub { color: rgba(255, 255, 255, 0.86); max-width: 620px; font-size: 1.02rem; line-height: 1.5; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; }
.hero-chip {
  background: rgba(255, 255, 255, 0.13); border: 1px solid rgba(255, 255, 255, 0.22);
  padding: 5px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 500;
}
.hero-pulse { position: absolute; right: 28px; top: 50%; transform: translateY(-50%); width: 300px; opacity: 0.35; }
@media (max-width: 900px) { .hero-pulse { display: none; } .hero { padding: 24px 22px; } }

/* Stat tiles */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0.2rem 0 0.4rem 0; }
.tile { border: 1px solid var(--line); background: var(--softer); border-radius: 16px; padding: 14px 16px; box-shadow: var(--shadow); }
.tile-label { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; opacity: 0.62; }
.tile-value { font-size: 1.85rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.15; margin-top: 4px; }
.tile-sub { font-size: 0.82rem; opacity: 0.66; margin-top: 4px; line-height: 1.35; }

/* Risk card */
.risk { border-radius: 18px; border: 1px solid var(--line); background: var(--softer); box-shadow: var(--shadow);
        padding: 20px 22px 18px 22px; position: relative; overflow: hidden; }
.risk::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--risk-color); }
.risk-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
.eyebrow { font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.62; }
.risk-value { font-size: 3.6rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1; margin-top: 6px; }
.risk-value span { font-size: 1.6rem; font-weight: 700; opacity: 0.55; margin-left: 2px; }
.badge { display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px;
         font-size: 0.85rem; font-weight: 650; border: 1px solid var(--line); background: var(--soft); white-space: nowrap; }
.badge-icon { display: inline-grid; place-items: center; width: 18px; height: 18px; border-radius: 50%;
              font-size: 0.68rem; font-weight: 800; color: #fff; }
.meter { position: relative; height: 12px; border-radius: 999px; margin: 26px 0 8px 0;
  background: linear-gradient(90deg,
    rgba(10, 172, 35, 0.30) 0%, rgba(10, 172, 35, 0.30) 30%,
    rgba(251, 179, 21, 0.38) 30%, rgba(251, 179, 21, 0.38) 50%,
    rgba(220, 60, 61, 0.32) 50%, rgba(220, 60, 61, 0.32) 100%); }
.meter-dot { position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 50%; transform: translate(-50%, -50%);
             background: var(--risk-color); border: 3px solid #fff; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25); }
.meter-threshold { position: absolute; left: 50%; top: -7px; bottom: -7px; width: 2px; background: currentColor; opacity: 0.45; }
.meter-scale { display: flex; justify-content: space-between; font-size: 0.74rem; opacity: 0.6; }
.meter-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.76rem; opacity: 0.75; margin-top: 10px; }
.meter-legend i { display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 5px; }
.risk-text { margin-top: 14px; font-size: 0.93rem; line-height: 1.55; opacity: 0.9; }

/* Key readings */
.readings { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }
.reading { border: 1px solid var(--line); border-radius: 14px; padding: 11px 12px; background: var(--softer); }
.reading-label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.6; }
.reading-value { font-size: 1.25rem; font-weight: 700; margin-top: 2px; }
.reading-value small { font-size: 0.72rem; font-weight: 500; opacity: 0.6; margin-left: 3px; }
.reading-status { display: flex; align-items: center; gap: 6px; font-size: 0.78rem; margin-top: 4px; font-weight: 550; }
.reading-status i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }
@media (max-width: 640px) { .readings { grid-template-columns: 1fr; } }

/* Pipeline steps */
.pipeline { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 0.2rem 0 1rem 0; }
.step { border: 1px solid var(--line); background: var(--softer); padding: 8px 14px; border-radius: 12px; font-size: 0.88rem; }
.step b { font-weight: 650; }
.step-arrow { opacity: 0.45; font-weight: 700; }

/* Mini stats beside the feature explorer */
.mini { border-left: 3px solid var(--c); padding: 4px 0 4px 12px; margin-bottom: 14px; }
.mini-label { font-size: 0.76rem; opacity: 0.65; font-weight: 550; }
.mini-value { font-size: 1.3rem; font-weight: 700; }

/* Empty state & footer */
.empty { border: 1px dashed var(--line); border-radius: 14px; padding: 22px; text-align: center; opacity: 0.75; font-size: 0.92rem; }
.footer { margin-top: 2.4rem; padding-top: 1rem; border-top: 1px solid var(--line); font-size: 0.8rem; opacity: 0.6; text-align: center; }

/* Sidebar */
[data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.side-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.side-logo { width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center; font-size: 1.1rem;
             background: linear-gradient(135deg, #163f8f, #1f6fc4); color: #fff; box-shadow: 0 4px 12px rgba(22, 63, 143, 0.3); }
.side-title { font-weight: 750; font-size: 1.02rem; line-height: 1.15; }
.side-sub { font-size: 0.78rem; opacity: 0.62; }
.side-group { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; opacity: 0.55;
              margin: 0.9rem 0 -0.2rem 0; padding-top: 0.75rem; border-top: 1px solid var(--line); }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] { padding: 0.25rem 0.4rem; min-height: 2.1rem; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p { font-size: 0.8rem; }
</style>
"""

PULSE_SVG = (
    '<svg class="hero-pulse" viewBox="0 0 300 80" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<polyline points="0,40 70,40 85,40 95,18 108,64 120,8 132,58 142,40 170,40 185,40 193,30 201,40 300,40" '
    'stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


# HELPERS
def html(markup: str) -> None:
    """Render raw HTML. Lines are joined so Markdown never treats indentation as a code block."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def card_marker() -> None:
    """Placed first inside st.container(border=True) to give that container the card style."""
    st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f"#### {title}")
    if subtitle:
        html(f'<div class="section-sub">{subtitle}</div>')


def tiles(items) -> None:
    """items: list of (label, value, sub) tuples rendered as a responsive grid of stat tiles."""
    body = "".join(
        f'<div class="tile"><div class="tile-label">{label}</div>'
        f'<div class="tile-value">{value}</div><div class="tile-sub">{sub}</div></div>'
        for label, value, sub in items
    )
    html(f'<div class="tiles">{body}</div>')


def fmt_value(feature: str, value: float) -> str:
    if feature == "DiabetesPedigreeFunction":
        return f"{value:.2f}"
    if feature == "BMI":
        return f"{value:.1f}"
    return f"{value:.0f}"


def show_chart(chart, height: int) -> None:
    """Apply the shared chart styling (quiet axes, no frame, top legend) and render."""
    chart = (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12,
                        titleFontWeight=500, titleOpacity=0.75, labelOpacity=0.85, domain=False,
                        ticks=False, labelPadding=8, titlePadding=12, gridOpacity=0.5)
        .configure_legend(labelFont=FONT, labelFontSize=12, orient="top", symbolType="circle",
                          symbolSize=110, columnPadding=18, padding=4)
        .configure_text(font=FONT)
    )
    st.altair_chart(chart, use_container_width=True)


def risk_level(p: float):
    if p < 0.30:
        return "low", "Low risk"
    if p < 0.50:
        return "moderate", "Moderate risk"
    return "high", "High risk"


def glucose_status(v):
    if v < 140:
        return "Normal range", "low"
    if v < 200:
        return "Impaired tolerance", "moderate"
    return "Diabetes range", "high"


def bmi_status(v):
    if v < 18.5:
        return "Underweight", "moderate"
    if v < 25:
        return "Healthy weight", "low"
    if v < 30:
        return "Overweight", "moderate"
    return "Obese range", "high"


def bp_status(v):
    if v < 80:
        return "Normal range", "low"
    if v < 90:
        return "Stage 1 high", "moderate"
    return "Stage 2 high", "high"


# LOADERS
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, header=None, names=cols)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


@st.cache_data
def evaluate(df: pd.DataFrame):
    """Score the model on the same 20% stratified test split used in model_train.py."""
    X = df.drop(columns="Outcome")
    y = df["Outcome"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return y_test.to_numpy(), y_pred, y_prob


model = load_model()
try:
    df = load_data()
except FileNotFoundError:
    df = None

if df is not None:
    y_test, y_pred, y_prob = evaluate(df)
    test_accuracy = accuracy_score(y_test, y_pred)

# SESSION STATE
if "history" not in st.session_state:
    st.session_state.history = []
for f, spec in INPUTS.items():
    st.session_state.setdefault(f"in_{f}", spec["default"])


def apply_preset(name: str) -> None:
    for f, v in PRESETS[name].items():
        st.session_state[f"in_{f}"] = v


def clear_history() -> None:
    st.session_state.history = []


st.markdown(CSS, unsafe_allow_html=True)

# SIDEBAR: PATIENT INPUTS
with st.sidebar:
    html("""
    <div class="side-brand">
      <div class="side-logo">🩺</div>
      <div><div class="side-title">Patient profile</div>
      <div class="side-sub">Changes update the risk estimate instantly</div></div>
    </div>
    """)

    st.caption("Quick fill")
    preset_cols = st.columns(3)
    for col, name in zip(preset_cols, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), use_container_width=True,
                   help=f"Load the {name.lower()} example profile")

    for group, group_features in INPUT_GROUPS:
        html(f'<div class="side-group">{group}</div>')
        for f in group_features:
            spec = INPUTS[f]
            if f == "Pregnancies":
                st.number_input(spec["label"], min_value=0, max_value=20, step=1,
                                key=f"in_{f}", help=spec["help"])
            else:
                st.slider(spec["label"], spec["lo"], spec["hi"], step=spec["step"],
                          key=f"in_{f}", help=spec["help"])

    html('<div class="footer" style="margin-top:1.5rem">Defaults are typical values from the dataset.</div>')

# CURRENT PREDICTION
values = {f: st.session_state[f"in_{f}"] for f in features}
row = pd.DataFrame([[values[f] for f in features]], columns=features)
pred = int(model.predict(row)[0])
proba = model.predict_proba(row)[0]
p_diab = float(proba[1])
level, level_label = risk_level(p_diab)

# HERO
chips = ["Random forest · 200 trees", "8 clinical features"]
if df is not None:
    chips = [f"{df.shape[0]} patients"] + chips + [f"{test_accuracy:.0%} test accuracy"]
chip_html = "".join(f'<span class="hero-chip">{c}</span>' for c in chips)
html(f"""
<div class="hero">
  {PULSE_SVG}
  <div class="hero-eyebrow">Pima Indians Diabetes Dataset</div>
  <div class="hero-title">Diabetes Risk Classifier</div>
  <div class="hero-sub">Random forest model trained on the Pima Indians Diabetes dataset.
  Set the patient's measurements in the sidebar and the risk estimate updates as you go.</div>
  <div class="hero-chips">{chip_html}</div>
</div>
""")

tab_predict, tab_eda, tab_model = st.tabs(
    [":material/monitor_heart: Live Prediction",
     ":material/insights: Data Overview",
     ":material/model_training: Model Performance"]
)

# LIVE PREDICTION
with tab_predict:
    left, right = st.columns([5, 6], gap="large")

    with left:
        color = STATUS[level]
        verdict = trgt_names[pred]
        if pred == 1:
            explain = (f"The model puts this profile at <b>{p_diab:.0%}</b>, at or above the 50% decision "
                       f"threshold, so it is classified as <b>{verdict}</b>.")
        else:
            explain = (f"The model puts this profile at <b>{p_diab:.0%}</b>, below the 50% decision "
                       f"threshold, so it is classified as <b>{verdict}</b>.")
        dot_pos = min(max(p_diab * 100, 0), 100)
        html(f"""
        <div class="risk" style="--risk-color:{color}">
          <div class="risk-head">
            <div>
              <div class="eyebrow">Estimated probability of diabetes</div>
              <div class="risk-value">{p_diab * 100:.0f}<span>%</span></div>
            </div>
            <div class="badge"><span class="badge-icon" style="background:{color};
              color:{'#0b0b0b' if level == 'moderate' else '#fff'}">{STATUS_ICON[level]}</span>{level_label}</div>
          </div>
          <div class="meter">
            <div class="meter-threshold" title="50% decision threshold"></div>
            <div class="meter-dot" style="left:{dot_pos:.1f}%"></div>
          </div>
          <div class="meter-scale"><span>0%</span><span>50% threshold</span><span>100%</span></div>
          <div class="meter-legend">
            <span><i style="background:{STATUS['low']}"></i>Low &lt;30%</span>
            <span><i style="background:{STATUS['moderate']}"></i>Moderate 30–49%</span>
            <span><i style="background:{STATUS['high']}"></i>High ≥50%</span>
          </div>
          <div class="risk-text">{explain}</div>
        </div>
        """)

        readings = [
            ("Glucose", values["Glucose"], "mg/dL", *glucose_status(values["Glucose"])),
            ("BMI", values["BMI"], "kg/m²", *bmi_status(values["BMI"])),
            ("Blood pressure", values["BloodPressure"], "mm Hg", *bp_status(values["BloodPressure"])),
        ]
        cells = "".join(
            f'<div class="reading"><div class="reading-label">{name}</div>'
            f'<div class="reading-value">{val:g}<small>{unit}</small></div>'
            f'<div class="reading-status"><i style="background:{STATUS[lvl]}"></i>{status}</div></div>'
            for name, val, unit, status, lvl in readings
        )
        html(f'<div class="readings">{cells}</div>')
        st.caption("Reference ranges: 2-hour glucose tolerance test, adult BMI classes and diastolic "
                   "blood pressure stages. Shown for context; the model does not use these cut-offs.")

        if st.button("Save to history", type="primary", icon=":material/bookmark_add:",
                     use_container_width=True):
            st.session_state.history.append(
                {**{NICE[f]: values[f] for f in features},
                 "Prediction": verdict, "Risk": round(p_diab * 100, 1)}
            )
            st.toast(f"Saved: {verdict} ({p_diab:.0%})", icon="✅")

    with right:
        with st.container(border=True):
            card_marker()
            section("How this patient compares",
                    "Where each measurement sits among all patients in the dataset (percentile), "
                    "next to the median patient in each outcome group.")
            if df is not None:
                order = [NICE[f] for f in features]
                rows = []
                for f in features:
                    s = df[f].dropna()
                    rows.append(dict(Feature=NICE[f], Marker="This patient",
                                     Percentile=float((s <= values[f]).mean() * 100),
                                     Value=fmt_value(f, values[f])))
                    for cls, name in enumerate(trgt_names):
                        med = float(df.loc[df["Outcome"] == cls, f].median())
                        rows.append(dict(Feature=NICE[f], Marker=f"Median · {name}",
                                         Percentile=float((s <= med).mean() * 100),
                                         Value=fmt_value(f, med)))
                comp = pd.DataFrame(rows)
                markers = ["Median · No diabetes", "Median · Diabetes", "This patient"]
                marker_scale = alt.Scale(domain=markers, range=[BLUE, ORANGE, AQUA])
                y_enc = alt.Y("Feature:N", sort=order, title=None,
                              axis=alt.Axis(labelFontSize=13, labelLimit=160, grid=False))
                x_enc = alt.X("Percentile:Q", scale=alt.Scale(domain=[0, 100]),
                              title="Percentile among all patients",
                              axis=alt.Axis(values=[0, 25, 50, 75, 100]))
                tooltip = [alt.Tooltip("Feature:N"), alt.Tooltip("Marker:N", title="Marker"),
                           alt.Tooltip("Value:N"), alt.Tooltip("Percentile:Q", format=".0f")]

                track = alt.Chart(pd.DataFrame({"Feature": order, "lo": 0, "hi": 100})).mark_rule(
                    strokeWidth=8, strokeCap="round", opacity=0.12, color="gray"
                ).encode(y=alt.Y("Feature:N", sort=order), x="lo:Q", x2="hi:Q")
                base = alt.Chart(comp).encode(
                    y=y_enc, x=x_enc,
                    color=alt.Color("Marker:N", scale=marker_scale, legend=alt.Legend(title=None)),
                    tooltip=tooltip,
                )
                medians = base.transform_filter(alt.datum.Marker != "This patient").mark_tick(
                    thickness=3, size=18, cornerRadius=2)
                dot = base.transform_filter(alt.datum.Marker == "This patient").mark_circle(
                    size=190, opacity=1, stroke="white", strokeWidth=2)
                show_chart(track + medians + dot, height=330)
            else:
                st.warning("Data/pima-indians-diabetes.csv was not found, so comparisons are unavailable.")

    # What-if analysis
    with st.container(border=True):
        card_marker()
        section("What if one measurement changed?",
                "Holding everything else fixed, this shows how the model's estimate moves as one value changes.")
        what_cols = st.columns([2, 5])
        wf = what_cols[0].selectbox("Measurement to vary", features, index=1, format_func=NICE.get,
                                    key="whatif_feature")
        spec = INPUTS[wf]
        grid = np.linspace(spec["lo"], spec["hi"], 120)
        sweep = pd.concat([row] * len(grid), ignore_index=True)
        sweep[wf] = grid
        sweep_p = model.predict_proba(sweep)[:, 1]
        curve = pd.DataFrame({"x": grid, "p": sweep_p})

        above = curve.loc[curve["p"] >= 0.5, "x"]
        unit = f" {spec['unit']}" if spec["unit"] else ""
        if above.empty:
            insight = f"Across the full range of {NICE[wf].lower()}, this profile stays below the 50% threshold."
        elif len(above) == len(curve):
            insight = f"Across the full range of {NICE[wf].lower()}, this profile stays at or above the 50% threshold."
        else:
            insight = (f"The estimate first reaches the 50% threshold at about "
                       f"<b>{fmt_value(wf, above.iloc[0])}{unit}</b>.")
        with what_cols[0]:
            html(f"""
            <div class="mini" style="--c:{AQUA}"><div class="mini-label">This patient</div>
              <div class="mini-value">{fmt_value(wf, values[wf])}{unit}</div></div>
            <div class="mini" style="--c:{ORANGE}"><div class="mini-label">Estimate across range</div>
              <div class="mini-value">{sweep_p.min():.0%} – {sweep_p.max():.0%}</div></div>
            <div class="section-sub" style="margin-top:0">{insight}</div>
            """)

        with what_cols[1]:
            x_title = f"{NICE[wf]} ({spec['unit']})" if spec["unit"] else NICE[wf]
            hover = alt.selection_point(nearest=True, on="pointerover", fields=["x"], empty=False)
            cbase = alt.Chart(curve).encode(
                x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[spec["lo"], spec["hi"]], nice=False)))
            area = cbase.mark_area(opacity=0.12, color=ORANGE, interpolate="monotone").encode(
                y=alt.Y("p:Q", title="P(Diabetes)", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])))
            line = cbase.mark_line(color=ORANGE, strokeWidth=2.5, interpolate="monotone").encode(y="p:Q")
            threshold = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
                strokeDash=[5, 4], color="gray", opacity=0.7).encode(y="y:Q")
            threshold_label = alt.Chart(
                pd.DataFrame({"x": [spec["hi"]], "y": [0.5], "t": ["50% threshold"]})
            ).mark_text(align="right", dy=-8, fontSize=11, opacity=0.7).encode(x="x:Q", y="y:Q", text="t:N")
            hover_pts = cbase.mark_point(size=300, opacity=0).encode(
                y="p:Q",
                tooltip=[alt.Tooltip("x:Q", title=NICE[wf], format=".2f" if wf == "DiabetesPedigreeFunction" else ".0f"),
                         alt.Tooltip("p:Q", title="P(Diabetes)", format=".0%")],
            ).add_params(hover)
            hover_rule = cbase.mark_rule(color="gray", opacity=0.5).encode().transform_filter(hover)
            hover_dot = cbase.mark_circle(size=70, color=ORANGE).encode(y="p:Q").transform_filter(hover)
            current = alt.Chart(pd.DataFrame({"x": [values[wf]], "p": [p_diab], "t": ["This patient"]}))
            current_dot = current.mark_circle(size=200, color=AQUA, opacity=1, stroke="white",
                                              strokeWidth=2).encode(x="x:Q", y="p:Q")
            current_label = current.mark_text(dy=-16, fontSize=12, fontWeight=600).encode(
                x="x:Q", y="p:Q", text="t:N")
            show_chart(area + line + threshold + threshold_label + hover_rule + hover_pts + hover_dot
                       + current_dot + current_label, height=300)

    # History
    with st.container(border=True):
        card_marker()
        hist_head = st.columns([3, 1, 1])
        with hist_head[0]:
            section("Predictions this session",
                    "Save a profile to compare it with others. History clears when the page is reloaded.")
        if st.session_state.history:
            hist_df = pd.DataFrame(st.session_state.history)
            hist_head[1].download_button(
                "Download CSV", hist_df.to_csv(index=False).encode("utf-8"),
                file_name="diabetes_predictions.csv", mime="text/csv",
                icon=":material/download:", use_container_width=True)
            hist_head[2].button("Clear", on_click=clear_history, icon=":material/delete:",
                                use_container_width=True)
            hist_df = hist_df[["Prediction", "Risk"] + [NICE[f] for f in features]]
            st.dataframe(
                hist_df, hide_index=True, use_container_width=True,
                column_config={
                    "Risk": st.column_config.ProgressColumn("P(Diabetes)", format="%.0f%%",
                                                            min_value=0, max_value=100, width="medium"),
                    "Prediction": st.column_config.TextColumn("Prediction", width="small"),
                    "BMI": st.column_config.NumberColumn(format="%.1f"),
                    "Pedigree function": st.column_config.NumberColumn(format="%.2f"),
                },
            )
        else:
            html('<div class="empty">No saved predictions yet. Use <b>Save to history</b> to keep a record '
                 'of a profile and compare it with others.</div>')
            st.write("")

# DATA OVERVIEW
with tab_eda:
    if df is None:
        st.warning("Data/pima-indians-diabetes.csv was not found. Live prediction still works.")
    else:
        n = df.shape[0]
        rows_missing = df[ZERO_AS_MISSING].isna().any(axis=1).mean()
        tiles([
            ("Patients", f"{n:,}", "Women aged 21+ of Pima heritage"),
            ("Features", f"{len(features)}", "Clinical measurements per patient"),
            ("Diabetes rate", f"{df['Outcome'].mean():.0%}", f"{int(df['Outcome'].sum())} of {n} patients"),
            ("Rows with gaps", f"{rows_missing:.0%}", "Have one or more 0 values treated as missing"),
        ])
        st.write("")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                card_marker()
                section("Class balance", "About one in three patients has diabetes, so the classes are uneven.")
                bal = df["Outcome"].map(dict(enumerate(trgt_names))).value_counts().reindex(trgt_names)
                bal = bal.rename_axis("Group").reset_index(name="Patients")
                bal["Label"] = bal["Patients"].astype(str) + "  ·  " + (bal["Patients"] / n).map("{:.0%}".format)
                bars = alt.Chart(bal).mark_bar(cornerRadiusEnd=5, height=34).encode(
                    y=alt.Y("Group:N", sort=trgt_names, title=None, axis=alt.Axis(labelFontSize=13, grid=False)),
                    x=alt.X("Patients:Q", title="Patients", scale=alt.Scale(domain=[0, bal["Patients"].max() * 1.3])),
                    color=alt.Color("Group:N", scale=CLASS_SCALE, legend=None),
                    tooltip=["Group:N", "Patients:Q"],
                )
                labels = bars.mark_text(align="left", dx=8, fontSize=12, fontWeight=600).encode(
                    text="Label:N", color=alt.value("gray"))
                show_chart(bars + labels, height=170)
        with c2:
            with st.container(border=True):
                card_marker()
                section("Missing values", "Zeros in these columns are physically impossible, so they count as missing.")
                miss = df[ZERO_AS_MISSING].isna().sum().rename_axis("Feature").reset_index(name="Missing")
                miss["Feature"] = miss["Feature"].map(NICE)
                miss["Label"] = miss["Missing"].astype(str) + "  ·  " + (miss["Missing"] / n).map("{:.0%}".format)
                order_m = miss.sort_values("Missing", ascending=False)["Feature"].tolist()
                mbars = alt.Chart(miss).mark_bar(cornerRadiusEnd=4, height=18, color=SLATE).encode(
                    y=alt.Y("Feature:N", sort=order_m, title=None, axis=alt.Axis(grid=False)),
                    x=alt.X("Missing:Q", title="Missing values", scale=alt.Scale(domain=[0, n * 0.7])),
                    tooltip=["Feature:N", "Missing:Q"],
                )
                mlabels = mbars.mark_text(align="left", dx=6, fontSize=11.5, color="gray").encode(text="Label:N")
                show_chart(mbars + mlabels, height=170)

        # Feature explorer
        with st.container(border=True):
            card_marker()
            section("Feature explorer",
                    "Compare how a measurement is distributed in each group. Each curve is scaled to its own group "
                    "size so the shapes are comparable.")
            fe_left, fe_right = st.columns([1, 3], gap="large")
            feat = fe_left.selectbox("Choose a feature to inspect", features, index=1,
                                     format_func=NICE.get, key="explore_feature")
            fdata = df[[feat, "Outcome"]].dropna().copy()
            fdata["Group"] = fdata["Outcome"].map(dict(enumerate(trgt_names)))
            med_no = fdata.loc[fdata["Outcome"] == 0, feat].median()
            med_yes = fdata.loc[fdata["Outcome"] == 1, feat].median()
            unit = f" {INPUTS[feat]['unit']}" if INPUTS[feat]["unit"] else ""
            with fe_left:
                html(f"""
                <div class="mini" style="--c:{BLUE}"><div class="mini-label">Median · No diabetes</div>
                  <div class="mini-value">{fmt_value(feat, med_no)}{unit}</div></div>
                <div class="mini" style="--c:{ORANGE}"><div class="mini-label">Median · Diabetes</div>
                  <div class="mini-value">{fmt_value(feat, med_yes)}{unit}</div></div>
                <div class="mini" style="--c:{AQUA}"><div class="mini-label">This patient</div>
                  <div class="mini-value">{fmt_value(feat, values[feat])}{unit}</div></div>
                """)
            with fe_right:
                lo, hi = float(fdata[feat].min()), float(fdata[feat].max())
                dens = alt.Chart(fdata).transform_density(
                    feat, groupby=["Group"], as_=["value", "density"], extent=[lo, hi], steps=200
                )
                d_area = dens.mark_area(opacity=0.16, interpolate="monotone").encode(
                    x=alt.X("value:Q", title=f"{NICE[feat]} ({INPUTS[feat]['unit']})" if unit else NICE[feat],
                            scale=alt.Scale(domain=[lo, hi], nice=False)),
                    y=alt.Y("density:Q", title="Share of group", axis=alt.Axis(labels=False, grid=False)),
                    color=alt.Color("Group:N", scale=CLASS_SCALE, legend=alt.Legend(title=None)),
                )
                d_line = dens.mark_line(strokeWidth=2.2, interpolate="monotone").encode(
                    x="value:Q", y="density:Q", color=alt.Color("Group:N", scale=CLASS_SCALE))
                pv = min(max(float(values[feat]), lo), hi)
                p_df = pd.DataFrame({"v": [pv], "t": ["This patient"]})
                p_rule = alt.Chart(p_df).mark_rule(color=AQUA, strokeWidth=2.5).encode(x="v:Q")
                p_text = alt.Chart(p_df).mark_text(align="left", dx=6, fontSize=12, fontWeight=600).encode(
                    x="v:Q", y=alt.value(10), text="t:N")
                show_chart(d_area + d_line + p_rule + p_text, height=290)

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            with st.container(border=True):
                card_marker()
                section("Diabetic vs non-diabetic averages",
                        "How much higher the average is for patients with diabetes.")
                means = df.groupby("Outcome")[features].mean()
                diff = pd.DataFrame({
                    "Feature": [NICE[f] for f in features],
                    "Diff": ((means.loc[1] - means.loc[0]) / means.loc[0] * 100).values,
                    "No diabetes": means.loc[0].round(2).values,
                    "Diabetes": means.loc[1].round(2).values,
                })
                diff["Label"] = diff["Diff"].map("{:+.0f}%".format)
                order_d = diff.sort_values("Diff", ascending=False)["Feature"].tolist()
                dbars = alt.Chart(diff).mark_bar(cornerRadiusEnd=4, height=18, color=ORANGE).encode(
                    y=alt.Y("Feature:N", sort=order_d, title=None, axis=alt.Axis(grid=False)),
                    x=alt.X("Diff:Q", title="Diabetic average vs non-diabetic average (%)",
                            scale=alt.Scale(domain=[0, diff["Diff"].max() * 1.25])),
                    tooltip=["Feature:N", alt.Tooltip("No diabetes:Q", title="Avg · No diabetes"),
                             alt.Tooltip("Diabetes:Q", title="Avg · Diabetes"),
                             alt.Tooltip("Diff:Q", title="Difference (%)", format="+.1f")],
                )
                dlabels = dbars.mark_text(align="left", dx=6, fontSize=11.5, color="gray").encode(text="Label:N")
                show_chart(dbars + dlabels, height=300)
                with st.expander("Exact averages"):
                    st.dataframe(diff.set_index("Feature")[["No diabetes", "Diabetes"]],
                                 use_container_width=True)
        with c4:
            with st.container(border=True):
                card_marker()
                section("Feature correlations",
                        "Values near 1 or -1 mean two features move together. Hover for details.")
                corr = df[features].corr()
                pairs = [
                    dict(A=NICE[a], B=NICE[b], r=float(corr.loc[a, b]))
                    for i, a in enumerate(features) for j, b in enumerate(features) if i > j
                ]
                cdf = pd.DataFrame(pairs)
                names = [NICE[f] for f in features]
                rect = alt.Chart(cdf).mark_rect(cornerRadius=4, stroke=None).encode(
                    x=alt.X("B:N", sort=names[:-1], title=None, axis=alt.Axis(labelAngle=-35, grid=False)),
                    y=alt.Y("A:N", sort=names[1:], title=None, axis=alt.Axis(grid=False)),
                    color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[BLUE, "#ececec", "#ec4647"]),
                                    legend=alt.Legend(title="r", orient="right", gradientLength=160)),
                    tooltip=[alt.Tooltip("A:N", title="Feature"), alt.Tooltip("B:N", title="vs"),
                             alt.Tooltip("r:Q", format=".2f")],
                )
                ctext = alt.Chart(cdf).mark_text(fontSize=11, fontWeight=600).encode(
                    x=alt.X("B:N", sort=names[:-1]), y=alt.Y("A:N", sort=names[1:]),
                    text=alt.Text("r:Q", format=".2f"),
                    color=alt.condition("abs(datum.r) > 0.45", alt.value("white"), alt.value("#1f2328")),
                )
                st.altair_chart(
                    (rect + ctext).properties(height=300)
                    .configure_view(stroke=None)
                    .configure_axis(labelFont=FONT, labelFontSize=11.5, domain=False, ticks=False, labelPadding=6)
                    .configure_legend(labelFont=FONT, titleFont=FONT)
                    .configure_text(font=FONT),
                    use_container_width=True,
                )

        # Scatter
        with st.container(border=True):
            card_marker()
            section("Scatter plot", "Pick any two features. Scroll to zoom, drag to pan, double-click to reset.")
            s1, s2, _ = st.columns([1, 1, 2])
            x_feat = s1.selectbox("X axis", features, index=1, format_func=NICE.get)   # default Glucose
            y_feat = s2.selectbox("Y axis", features, index=5, format_func=NICE.get)   # default BMI
            if x_feat == y_feat:
                st.info("Choose two different features to compare.")
            else:
                scat = df[[x_feat, y_feat, "Outcome"]].dropna().copy()
                scat["Group"] = scat["Outcome"].map(dict(enumerate(trgt_names)))
                pts = alt.Chart(scat).mark_circle(size=55, opacity=0.6).encode(
                    x=alt.X(f"{x_feat}:Q", title=NICE[x_feat], scale=alt.Scale(zero=False)),
                    y=alt.Y(f"{y_feat}:Q", title=NICE[y_feat], scale=alt.Scale(zero=False)),
                    color=alt.Color("Group:N", scale=CLASS_SCALE, legend=alt.Legend(title=None)),
                    tooltip=[alt.Tooltip(f"{x_feat}:Q", title=NICE[x_feat]),
                             alt.Tooltip(f"{y_feat}:Q", title=NICE[y_feat]), "Group:N"],
                ).interactive()
                me = pd.DataFrame({x_feat: [values[x_feat]], y_feat: [values[y_feat]], "t": ["This patient"]})
                me_pt = alt.Chart(me).mark_point(shape="diamond", size=320, filled=True, color=AQUA,
                                                 stroke="white", strokeWidth=2, opacity=1).encode(
                    x=f"{x_feat}:Q", y=f"{y_feat}:Q")
                me_lbl = alt.Chart(me).mark_text(dy=-18, fontSize=12, fontWeight=700).encode(
                    x=f"{x_feat}:Q", y=f"{y_feat}:Q", text="t:N")
                show_chart(pts + me_pt + me_lbl, height=420)

        with st.expander("Sample rows", icon=":material/table_rows:"):
            st.dataframe(df.head(25), use_container_width=True, hide_index=True)
        with st.expander("Summary statistics", icon=":material/functions:"):
            st.dataframe(df[features].describe().T.round(2), use_container_width=True)

# MODEL PERFORMANCE
with tab_model:
    html("""
    <div class="pipeline">
      <div class="step"><b>Median imputer</b> <span class="muted">fills missing values</span></div>
      <span class="step-arrow">→</span>
      <div class="step"><b>StandardScaler</b> <span class="muted">puts features on one scale</span></div>
      <span class="step-arrow">→</span>
      <div class="step"><b>RandomForestClassifier</b> <span class="muted">200 trees · max depth 6</span></div>
    </div>
    """)
    st.caption("Metrics use the same 20% stratified test split as model_train.py (random_state=42).")

    if df is None:
        st.warning("Data/pima-indians-diabetes.csv was not found, so test metrics cannot be computed.")
    else:
        tiles([
            ("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}", "Share of test patients classified correctly"),
            ("Precision", f"{precision_score(y_test, y_pred):.3f}", "When it predicts diabetes, how often it's right"),
            ("Recall", f"{recall_score(y_test, y_pred):.3f}", "Share of diabetic patients it catches"),
            ("F1", f"{f1_score(y_test, y_pred):.3f}", "Balance of precision and recall"),
            ("ROC AUC", f"{roc_auc_score(y_test, y_prob):.3f}", "How well it ranks diabetic above non-diabetic"),
        ])
        st.write("")

        m1, m2 = st.columns(2, gap="medium")
        with m1:
            with st.container(border=True):
                card_marker()
                section("Confusion matrix", f"Counts on the {len(y_test)} held-out test patients.")
                cm = confusion_matrix(y_test, y_pred)
                tags = [["True negative", "False positive"], ["False negative", "True positive"]]
                cm_df = pd.DataFrame([
                    dict(Actual=trgt_names[i], Predicted=trgt_names[j], Count=int(cm[i, j]),
                         Share=f"{cm[i, j] / cm[i].sum():.0%} of actual {trgt_names[i].lower()}",
                         Tag=tags[i][j])
                    for i in range(2) for j in range(2)
                ])
                cm_base = alt.Chart(cm_df).encode(
                    x=alt.X("Predicted:N", sort=trgt_names, title="Predicted",
                            axis=alt.Axis(orient="top", labelFontSize=13, labelAngle=0, grid=False)),
                    y=alt.Y("Actual:N", sort=trgt_names, title="Actual", axis=alt.Axis(labelFontSize=13, grid=False)),
                )
                cm_rect = cm_base.mark_rect(cornerRadius=8).encode(
                    color=alt.Color("Count:Q", scale=alt.Scale(range=["#cce3fd", "#0f4a96"]), legend=None),
                    tooltip=["Actual:N", "Predicted:N", "Count:Q", "Share:N"],
                )
                dark_cell = f"datum.Count > {cm.max() / 2}"
                cm_num = cm_base.mark_text(fontSize=30, fontWeight=700, dy=-8).encode(
                    text="Count:Q", color=alt.condition(dark_cell, alt.value("white"), alt.value("#0e3d7e")))
                cm_tag = cm_base.mark_text(fontSize=12, fontWeight=500, dy=20).encode(
                    text="Tag:N", color=alt.condition(dark_cell, alt.value("white"), alt.value("#0e3d7e")))
                show_chart(cm_rect + cm_num + cm_tag, height=300)
        with m2:
            with st.container(border=True):
                card_marker()
                auc = roc_auc_score(y_test, y_prob)
                section("ROC curve", f"Trade-off between catching diabetes and false alarms. AUC = {auc:.3f}.")
                fpr, tpr, thr = roc_curve(y_test, y_prob)
                roc = pd.DataFrame({"FPR": fpr, "TPR": tpr, "Threshold": np.clip(thr, 0, 1)})
                roc_area = alt.Chart(roc).mark_area(opacity=0.12, color=VIOLET, interpolate="step-after").encode(
                    x=alt.X("FPR:Q", title="False positive rate", axis=alt.Axis(format="%")),
                    y=alt.Y("TPR:Q", title="True positive rate (recall)", axis=alt.Axis(format="%")))
                roc_line = alt.Chart(roc).mark_line(color=VIOLET, strokeWidth=2.5, interpolate="step-after").encode(
                    x="FPR:Q", y="TPR:Q")
                roc_pts = alt.Chart(roc).mark_point(size=200, opacity=0).encode(
                    x="FPR:Q", y="TPR:Q",
                    tooltip=[alt.Tooltip("Threshold:Q", format=".2f"),
                             alt.Tooltip("TPR:Q", title="True positive rate", format=".0%"),
                             alt.Tooltip("FPR:Q", title="False positive rate", format=".0%")])
                chance = alt.Chart(pd.DataFrame({"a": [0, 1], "b": [0, 1]})).mark_line(
                    strokeDash=[5, 4], color="gray", opacity=0.6).encode(x="a:Q", y="b:Q")
                chance_lbl = alt.Chart(pd.DataFrame({"a": [0.72], "b": [0.64], "t": ["Random guess"]})).mark_text(
                    angle=0, fontSize=11, opacity=0.6, align="left").encode(x="a:Q", y="b:Q", text="t:N")
                show_chart(roc_area + chance + chance_lbl + roc_line + roc_pts, height=300)

        m3, m4 = st.columns(2, gap="medium")
        with m3:
            with st.container(border=True):
                card_marker()
                section("Feature importance", "How much each feature contributes to the forest's decisions.")
                imp = pd.DataFrame({
                    "Feature": [NICE[f] for f in features],
                    "Importance": model.named_steps["classifier"].feature_importances_,
                })
                imp["Label"] = imp["Importance"].map("{:.0%}".format)
                order_i = imp.sort_values("Importance", ascending=False)["Feature"].tolist()
                ibars = alt.Chart(imp).mark_bar(cornerRadiusEnd=4, height=18, color=VIOLET).encode(
                    y=alt.Y("Feature:N", sort=order_i, title=None, axis=alt.Axis(grid=False)),
                    x=alt.X("Importance:Q", title="Share of total importance", axis=alt.Axis(format="%"),
                            scale=alt.Scale(domain=[0, imp["Importance"].max() * 1.2])),
                    tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".1%")],
                )
                ilabels = ibars.mark_text(align="left", dx=6, fontSize=11.5, color="gray").encode(text="Label:N")
                show_chart(ibars + ilabels, height=300)
        with m4:
            with st.container(border=True):
                card_marker()
                section("Classification report", "Per-class scores on the test split.")
                rep = pd.DataFrame(classification_report(y_test, y_pred, target_names=trgt_names,
                                                         output_dict=True)).T
                rep = rep.drop(index="accuracy").rename(index={"macro avg": "Macro average",
                                                               "weighted avg": "Weighted average"})
                rep["support"] = rep["support"].astype(int)
                score_col = dict(format="%.2f", min_value=0.0, max_value=1.0)
                st.dataframe(
                    rep, use_container_width=True,
                    column_config={
                        "_index": st.column_config.TextColumn("Class"),
                        "precision": st.column_config.ProgressColumn("Precision", **score_col),
                        "recall": st.column_config.ProgressColumn("Recall", **score_col),
                        "f1-score": st.column_config.ProgressColumn("F1", **score_col),
                        "support": st.column_config.NumberColumn("Patients"),
                    },
                )
                with st.expander("Plain-text report"):
                    st.code(classification_report(y_test, y_pred, target_names=trgt_names), language=None)

html('<div class="footer">For education only. This app does not give a medical diagnosis. '
     'Model and data: Pima Indians Diabetes dataset (UCI / NIDDK).</div>')
