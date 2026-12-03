"""
PART B

"""

# LIBRARIES
import pandas as pd
import numpy as np
import joblib
import streamlit as st
from pathlib import Path
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split

# CONSTANTS
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "classification_model.joblib"
DATA_PATH = BASE_DIR / "Data" / "pima-indians-diabetes.csv"

cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
features = cols[:-1]
trgt_names = ["No diabetes", "Diabetes"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# LOADERS
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def load_data():
    df = pd.read_csv(DATA_PATH, header=None, names=cols)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df

model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

# HEADER
st.title("Diabetes Risk Classifier")
st.caption(
    "Random forest model trained on the Pima Indians Diabetes dataset. "
    "Enter patient measurements in the Live Prediction tab, then click **Predict**."
)

tab_predict, tab_eda, tab_model = st.tabs(
    ["Live Prediction", "Data Overview", "Model Performance"]
)

# LIVE PREDICTION
with tab_predict:
    st.header("Live Prediction")
    st.markdown("Set each value with the controls. Default values are typical values from the dataset.")

    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input(
            "Pregnancies (count)", min_value=0, max_value=20, value=3, step=1,
            help="Number of times pregnant.",
        )
        glucose = st.slider(
            "Glucose (mg/dL)", 40, 200, 117,
            help="Plasma glucose concentration, 2 hours into an oral glucose tolerance test.",
        )
        blood_pressure = st.slider(
            "Blood pressure (mm Hg)", 20, 125, 72,
            help="Diastolic blood pressure.",
        )
        skin_thickness = st.slider(
            "Skin thickness (mm)", 5, 100, 29,
            help="Triceps skinfold thickness.",
        )
    with col2:
        insulin = st.slider(
            "Insulin (µU/mL)", 10, 850, 125,
            help="2-hour serum insulin.",
        )
        bmi = st.slider(
            "BMI (kg/m²)", 15.0, 70.0, 32.3, 0.1,
            help="Body mass index: weight in kg / (height in m)².",
        )
        dpf = st.slider(
            "Diabetes pedigree function", 0.05, 2.50, 0.37, 0.01,
            help="Score for diabetes likelihood from family history.",
        )
        age = st.slider("Age (years)", 21, 90, 29)

    if st.button("Predict", type="primary"):
        row = pd.DataFrame(
            [[pregnancies, glucose, blood_pressure, skin_thickness,
              insulin, bmi, dpf, age]],
            columns=features,
        )
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0]

        if pred == 1:
            st.error(f"Prediction: **{trgt_names[pred]}** (probability {proba[1]:.0%})")
        else:
            st.success(f"Prediction: **{trgt_names[pred]}** (probability {proba[0]:.0%})")
        st.bar_chart(pd.Series(proba, index=trgt_names, name="Probability"))

        st.session_state.history.append(
            {**row.iloc[0].to_dict(), "Prediction": trgt_names[pred],
             "P(Diabetes)": round(float(proba[1]), 3)}
        )

    if st.session_state.history:
        st.subheader("Predictions this session")
        st.dataframe(pd.DataFrame(st.session_state.history))

    st.info("For education only. This app does not give a medical diagnosis.")

# DATA OVERVIEW
with tab_eda:
    st.header("Data Overview")
    try:
        df = load_data()
    except FileNotFoundError:
        st.warning("Data/pima-indians-diabetes.csv was not found. Live prediction still works.")
        df = None

    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Patients", df.shape[0])
        c2.metric("Features", len(features))
        c3.metric("Diabetes rate", f"{df['Outcome'].mean():.0%}")

        st.subheader("Sample rows")
        st.dataframe(df.head(10))

        st.subheader("Class balance")
        st.bar_chart(df["Outcome"].map(dict(enumerate(trgt_names))).value_counts())

        st.subheader("Missing values (0 values changed to missing)")
        st.bar_chart(df[ZERO_AS_MISSING].isna().sum())

        # ---------- NEW 1: Feature explorer ----------
        st.subheader("Feature explorer")
        feat = st.selectbox("Choose a feature to inspect", features)
        fdata = df[[feat, "Outcome"]].dropna()
        bins = np.linspace(fdata[feat].min(), fdata[feat].max(), 21)
        hist = pd.DataFrame(index=np.round(bins[:-1], 1))
        for cls, name in enumerate(trgt_names):
            counts, _ = np.histogram(fdata.loc[fdata["Outcome"] == cls, feat], bins=bins)
            hist[name] = counts
        hist.index.name = feat
        st.bar_chart(hist)
        st.caption("Distribution of the selected feature, split by diabetes outcome.")

        # ---------- NEW 2: Feature averages by outcome ----------
        st.subheader("Feature averages: diabetic vs non-diabetic")
        means = df.groupby("Outcome")[features].mean()
        means.index = [trgt_names[i] for i in means.index]
        spread = df[features].max() - df[features].min()
        norm = (means - df[features].min()) / spread
        st.bar_chart(norm.T)
        st.caption("Scaled 0–1 per feature so different units are comparable. Exact averages below.")
        st.dataframe(means.T)

        # ---------- NEW 3: Correlations ----------
        st.subheader("Feature correlations")
        st.dataframe(df[features].corr().round(2))
        st.caption("Values near 1 or -1 mean two features move together.")

        # ---------- NEW 4: Scatter plot ----------
        st.subheader("Scatter plot")
        s1, s2 = st.columns(2)
        x_feat = s1.selectbox("X axis", features, index=1)   # default Glucose
        y_feat = s2.selectbox("Y axis", features, index=5)   # default BMI
        scat = df[[x_feat, y_feat, "Outcome"]].dropna().copy()
        scat["Group"] = scat["Outcome"].map(dict(enumerate(trgt_names)))
        st.scatter_chart(scat, x=x_feat, y=y_feat, color="Group")

        st.subheader("Summary statistics")
        st.dataframe(df[features].describe().T)

# MODEL PERFORMANCE
with tab_model:
    st.header("Model Performance")
    st.markdown(
        "Pipeline: **median imputer → StandardScaler → RandomForestClassifier**. "
        "Metrics use the same 20% stratified test split as `model_train.py` (random_state=42)."
    )
    if df is not None:
        X = df.drop(columns="Outcome")
        y = df["Outcome"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        y_pred = model.predict(X_test)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
        m2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
        m3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
        m4.metric("F1", f"{f1_score(y_test, y_pred):.3f}")

        st.subheader("Confusion matrix")
        cm = pd.DataFrame(
            confusion_matrix(y_test, y_pred),
            index=[f"Actual: {n}" for n in trgt_names],
            columns=[f"Predicted: {n}" for n in trgt_names],
        )
        st.dataframe(cm)

        st.subheader("Classification report")
        st.text(classification_report(y_test, y_pred, target_names=trgt_names))

    st.subheader("Feature importance")
    importances = pd.Series(
        model.named_steps["classifier"].feature_importances_, index=features
    ).sort_values(ascending=False)
    st.bar_chart(importances)