"""Data loading for the UCI Heart Disease (Cleveland) dataset.

Run `python -m src.data` to download the data and print metadata/variables.
The first successful download is cached to data/heart_disease_cleveland.csv.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "heart_disease_cleveland.csv"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
TARGET = "num"  # 0 = <50% vessel narrowing, 1-4 = disease present

# Human-readable metadata, used by the Streamlit calculator and plots.
# "options" maps the dataset's numeric code -> label (categorical features);
# "range" gives (min, max, default) for numeric features.
FEATURE_INFO = {
    "age": {"label": "Age (years)", "range": (29, 77, 55)},
    "sex": {"label": "Sex", "options": {0: "Female", 1: "Male"}},
    "cp": {"label": "Chest pain type",
           "options": {1: "Typical angina", 2: "Atypical angina",
                       3: "Non-anginal pain", 4: "Asymptomatic"}},
    "trestbps": {"label": "Resting blood pressure (mm Hg)", "range": (90, 200, 130)},
    "chol": {"label": "Serum cholesterol (mg/dl)", "range": (120, 570, 240)},
    "fbs": {"label": "Fasting blood sugar > 120 mg/dl",
            "options": {0: "No", 1: "Yes"}},
    "restecg": {"label": "Resting ECG",
                "options": {0: "Normal", 1: "ST-T wave abnormality",
                            2: "Left ventricular hypertrophy"}},
    "thalach": {"label": "Max heart rate achieved (bpm)", "range": (70, 210, 150)},
    "exang": {"label": "Exercise-induced angina", "options": {0: "No", 1: "Yes"}},
    "oldpeak": {"label": "ST depression (exercise vs rest)", "range": (0.0, 6.5, 1.0)},
    "slope": {"label": "Peak exercise ST slope",
              "options": {1: "Upsloping", 2: "Flat", 3: "Downsloping"}},
    "ca": {"label": "Major vessels colored by fluoroscopy (0-3)", "range": (0, 3, 0)},
    "thal": {"label": "Thalassemia (thal) result",
             "options": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}},
}
CATEGORICAL = [f for f, v in FEATURE_INFO.items() if "options" in v]


def load_data(use_cache: bool = True, verbose: bool = False):
    """Return (X, y) with y binarised: 1 = heart disease present."""
    if use_cache and CACHE.exists():
        df = pd.read_csv(CACHE)
    else:
        from ucimlrepo import fetch_ucirepo

        # fetch dataset
        heart_disease = fetch_ucirepo(id=45)

        # data (as pandas dataframes)
        X = heart_disease.data.features
        y = heart_disease.data.targets

        if verbose:
            # metadata
            print(heart_disease.metadata)
            # variable information
            print(heart_disease.variables)

        df = pd.concat([X, y], axis=1)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE, index=False)

    X = df[FEATURES].astype(float)
    y = (df[TARGET] > 0).astype(int).rename("target")
    return X, y


def split_data(X, y, seed: int = 42, test_size: float = 0.2):
    """Stratified hold-out split shared by training, explanation and the app."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


if __name__ == "__main__":
    X, y = load_data(use_cache=False, verbose=True)
    print(f"\nX: {X.shape}, positives: {int(y.sum())} ({y.mean():.1%})")
    print("Missing values per column:\n", X.isna().sum()[X.isna().sum() > 0])
