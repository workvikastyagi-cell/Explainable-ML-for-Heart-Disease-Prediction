"""SHAP and LIME explanations for the trained models.

All explanations are in *probability units* (percentage points of predicted
risk), so SVM and XGBoost are directly comparable.

Usage:  python -m src.explain
Outputs (results/): shap_summary_*.png, shap_bar_*.png, shap_importance.csv,
                    lime_example_*.png, shap_vs_lime.csv, example_waterfall_*.png
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from .data import CATEGORICAL, FEATURES, ROOT, load_data, split_data

MODELS_DIR, RESULTS_DIR = ROOT / "models", ROOT / "results"
CLASS_NAMES = ["No disease", "Disease"]


# ------------------------------------------------------------------ helpers
def impute(pipe, X):
    """Apply the pipeline's fitted imputer (step 0) -> complete DataFrame."""
    return pd.DataFrame(pipe[0].transform(X), columns=FEATURES, index=X.index)


def predict_fn(pipe):
    """Probability-of-disease function operating on *imputed* features."""
    rest = pipe[1:]
    return lambda a: rest.predict_proba(np.asarray(a, dtype=float))


def build_shap_explainer(name, pipe, X_train, n_background=40, seed=0):
    bg = shap.sample(impute(pipe, X_train), n_background, random_state=seed)
    if name == "xgboost":
        return shap.TreeExplainer(pipe.named_steps["clf"], data=bg,
                                  feature_perturbation="interventional",
                                  model_output="probability")
    f = lambda a: predict_fn(pipe)(a)[:, 1]
    return shap.KernelExplainer(f, bg)


def shap_values(name, explainer, X_imp):
    kwargs = {"nsamples": 500} if name == "svm" else {}
    if name == "xgboost":
        kwargs = {"check_additivity": False}
    vals = explainer.shap_values(X_imp, **kwargs)
    if isinstance(vals, list):          # older shap versions
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:                  # (n, features, classes)
        vals = vals[:, :, 1]
    return vals


def base_value(explainer):
    return float(np.ravel(explainer.expected_value)[0])


def build_lime_explainer(pipe, X_train, seed=0):
    X_imp = impute(pipe, X_train)
    return LimeTabularExplainer(
        X_imp.values, feature_names=FEATURES, class_names=CLASS_NAMES,
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
        mode="classification", discretize_continuous=True, random_state=seed)


def lime_weights(lime_exp, pipe, x_row, num_samples=2000):
    """LIME weights for the 'Disease' class as a vector in FEATURES order."""
    exp = lime_exp.explain_instance(x_row.values, predict_fn(pipe),
                                    num_features=len(FEATURES), num_samples=num_samples)
    w = np.zeros(len(FEATURES))
    for idx, weight in exp.as_map()[1]:
        w[idx] = weight
    return w, exp


# --------------------------------------------------------------------- main
def main(seed=42, n_lime=30):
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = split_data(X, y, seed)

    importance, agreement = {}, []
    for name in ["svm", "xgboost"]:
        pipe = joblib.load(MODELS_DIR / f"{name}.joblib")
        X_te_imp = impute(pipe, X_te)

        # ---- SHAP (global + local)
        expl = build_shap_explainer(name, pipe, X_tr)
        sv = shap_values(name, expl, X_te_imp)
        importance[name] = pd.Series(np.abs(sv).mean(0), index=FEATURES)

        plt.figure(); shap.summary_plot(sv, X_te_imp, show=False)
        plt.title(f"SHAP summary – {name} (probability units)")
        plt.tight_layout(); plt.savefig(RESULTS_DIR / f"shap_summary_{name}.png", dpi=150); plt.close()
        plt.figure(); shap.summary_plot(sv, X_te_imp, plot_type="bar", show=False)
        plt.tight_layout(); plt.savefig(RESULTS_DIR / f"shap_bar_{name}.png", dpi=150); plt.close()

        # example patient: highest predicted risk in the test set
        i = int(np.argmax(predict_fn(pipe)(X_te_imp.values)[:, 1]))
        shap.plots.waterfall(shap.Explanation(
            values=sv[i], base_values=base_value(expl),
            data=X_te_imp.iloc[i].values, feature_names=FEATURES), show=False)
        plt.tight_layout(); plt.savefig(RESULTS_DIR / f"example_waterfall_{name}.png", dpi=150); plt.close()

        # ---- LIME on the first n_lime test patients + agreement with SHAP
        lime_exp = build_lime_explainer(pipe, X_tr)
        _, example = lime_weights(lime_exp, pipe, X_te_imp.iloc[i])
        example.as_pyplot_figure(label=1); plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"lime_example_{name}.png", dpi=150); plt.close()

        n = min(n_lime, len(X_te_imp))
        L = np.vstack([lime_weights(lime_exp, pipe, X_te_imp.iloc[j])[0] for j in range(n)])
        S = sv[:n]
        rho = [spearmanr(np.abs(S[j]), np.abs(L[j]))[0] for j in range(n)]
        top3 = [len(set(np.argsort(-np.abs(S[j]))[:3]) & set(np.argsort(-np.abs(L[j]))[:3])) / 3
                for j in range(n)]
        sign = np.mean(np.sign(S) == np.sign(L))
        agreement.append({"model": name, "n_patients": n,
                          "mean_spearman_rank_corr": np.nanmean(rho),
                          "mean_top3_overlap": np.mean(top3),
                          "sign_agreement": sign})
        print(f"[{name}] SHAP/LIME rank corr={np.nanmean(rho):.2f}, "
              f"top-3 overlap={np.mean(top3):.2f}, sign agreement={sign:.2f}")

    imp = pd.DataFrame(importance)
    imp.sort_values("xgboost", ascending=False).to_csv(RESULTS_DIR / "shap_importance.csv")
    pd.DataFrame(agreement).to_csv(RESULTS_DIR / "shap_vs_lime.csv", index=False)
    print("\nMean |SHAP| (probability units):\n", imp.round(3).sort_values("xgboost", ascending=False))


if __name__ == "__main__":
    main()
