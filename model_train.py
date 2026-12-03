"""
PART A

Dataset: Pima Indians
Target: Outcome (1=Diabetes, 0=no diabetes)
Model: Random Forest

"""

# LIBRARIES
import pandas as pd
import numpy as np
import joblib
import sklearn
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

print("scikit-learn version:", sklearn.__version__)


# DATASET
cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
trgt_names = ["No diabetes", "Diabetes"]
data_path = Path(__file__).resolve().parent / "Data" / "pima-indians-diabetes.csv"
df = pd.read_csv(data_path, header=None, names=cols)

print(df.head())

# PREPROCESSING
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
print("Missing values per column:\n", df[ZERO_AS_MISSING].isna().sum())

X = df.drop(columns="Outcome")
y = df["Outcome"]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train shape: {X_train.shape} - Test shape: {X_test.shape}")

# PIPELINE
model_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=42
    )),
])

# TRAINING
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall: {recall_score(y_test, y_pred):.3f}")
print(f"F1: {f1_score(y_test, y_pred):.3f}")
print("\nConfusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=trgt_names))

# SAVING
model_path = Path(__file__).resolve().parent / "classification_model.joblib"
joblib.dump(model_pipeline, model_path)
print("saved", model_path)

