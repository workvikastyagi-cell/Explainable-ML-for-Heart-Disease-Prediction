"""Model definitions: SVM (RBF) and XGBoost, each with an imputer as step 0.

Both pipelines impute with the training-set median *inside* the pipeline, so
cross-validation never leaks information from validation folds.
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_models(seed: int = 42):
    svm = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        # Platt scaling via CalibratedClassifierCV (SVC(probability=True) is deprecated in sklearn>=1.9)
        ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed),
                                       method="sigmoid", cv=5, ensemble=False)),
    ])
    svm_grid = {"clf__estimator__C": [0.1, 1, 10],
                "clf__estimator__gamma": ["scale", 0.01, 0.1]}

    xgb = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1)),
    ])
    xgb_grid = {"clf__max_depth": [2, 3, 4],
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1]}

    return {"svm": (svm, svm_grid), "xgboost": (xgb, xgb_grid)}
