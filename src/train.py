"""Train, tune and evaluate SVM and XGBoost.

Usage:  python -m src.train
Outputs: models/*.joblib, results/metrics.csv, results/roc.png, results/calibration.png
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .data import ROOT, load_data, split_data
from .models import build_models

MODELS_DIR, RESULTS_DIR = ROOT / "models", ROOT / "results"


def main(seed: int = 42):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    X, y = load_data(verbose=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y, seed)
    print(f"\nTrain: {X_tr.shape}, Test: {X_te.shape}, prevalence: {y.mean():.1%}")

    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    fig_cal, ax_cal = plt.subplots(figsize=(5, 5))
    rows = []

    for name, (pipe, grid) in build_models(seed).items():
        inner = StratifiedKFold(5, shuffle=True, random_state=seed)
        outer = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=-1)

        # Nested CV (tuning inside each outer fold) = unbiased estimate on train data
        nested = cross_val_score(search, X_tr, y_tr, cv=outer, scoring="roc_auc")

        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        proba = best.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "brier": brier_score_loss(y_te, proba),
            "nested_cv_auc_mean": nested.mean(),
            "nested_cv_auc_std": nested.std(),
            "best_params": json.dumps(search.best_params_),
        })
        RocCurveDisplay.from_predictions(y_te, proba, name=name, ax=ax_roc)
        CalibrationDisplay.from_predictions(y_te, proba, n_bins=5, strategy="quantile",
                                            name=name, ax=ax_cal)
        joblib.dump(best, MODELS_DIR / f"{name}.joblib")
        print(f"[{name}] test AUC={rows[-1]['roc_auc']:.3f}  "
              f"nested CV AUC={nested.mean():.3f}±{nested.std():.3f}")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_title("ROC curves (hold-out test set)")
    ax_cal.set_title("Calibration (hold-out test set)")
    fig_roc.tight_layout(); fig_roc.savefig(RESULTS_DIR / "roc.png", dpi=150)
    fig_cal.tight_layout(); fig_cal.savefig(RESULTS_DIR / "calibration.png", dpi=150)

    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(RESULTS_DIR / "metrics.csv")
    print("\n", df.drop(columns="best_params").round(3).to_string())


if __name__ == "__main__":
    main()
