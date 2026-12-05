# Diabetes Risk Classifier

**Group Two** </br>
**Last Updated**: December 5, 2026

A Streamlit app that predicts diabetes risk from eight patient measurements. It uses a Random Forest model trained on the Pima Indians Diabetes dataset.

**Live app:** https://bda700-group-two.streamlit.app/

> For education only. This app does not give a medical diagnosis.

## Features

The app has three tabs:

- **Live Prediction** – Enter patient values and click **Predict**. The app shows the predicted class, the class probabilities and a table of all predictions made in the session.
- **Data Overview** – Class balance, missing values, a feature explorer split by outcome, feature averages, correlations, a scatter plot and summary statistics.
- **Model Performance** – Accuracy, precision, recall, F1, the confusion matrix and the classification report on the held-out test set, plus feature importance.

## Model

`model_train.py` trains a scikit-learn pipeline:

1. `SimpleImputer` (median)
2. `StandardScaler`
3. `RandomForestClassifier` (200 trees, `max_depth=6`)

The data is split 80/20, stratified on `Outcome`, with `random_state=42`. The app uses the same split, so the metrics on the Model Performance tab come from data the model did not see during training.

In the columns `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI`, a value of 0 is not physically possible so they are treated as missing values and filled with the median.

## Dataset

`Data/pima-indians-diabetes.csv` has 768 rows and no header row. The columns are, in order:

| Column | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose 2 hours into an oral glucose tolerance test (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (µU/mL) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Diabetes likelihood score from family history |
| Age | Age (years) |
| Outcome | Target: 1 = diabetes, 0 = no diabetes |

## Project structure

```
├── classification_app.py          # Streamlit app
├── model_train.py                 # Trains and saves the model
├── classification_model.joblib    # Trained pipeline
├── Data/
│   └── pima-indians-diabetes.csv
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/nathanbrasse/Pima-Indians-Streamlit.git
cd Pima-Indians-Streamlit
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run classification_app.py
```

The app opens at http://localhost:8501.

## Retrain the model

```bash
python model_train.py
```

The script prints the test metrics and overwrites `classification_model.joblib`.

Keep the scikit-learn version in `requirements.txt` the same as the version that trained the model. A `.joblib` file saved with one scikit-learn version may not load, or may give warnings, in a different version.