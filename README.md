# Heart Disease Prediction: Explainable ML Comparison + Risk Calculator

Compares **SVM (RBF)** and **XGBoost** on the **UCI Heart Disease (Cleveland)** data,
explains them with **SHAP** and **LIME**, and serves a **clinician-facing risk
calculator** that shows how much each feature moved a patient's predicted risk.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data      # downloads via ucimlrepo (id=45), prints metadata + variables, caches CSV
python -m src.train     # tunes + evaluates both models  -> models/, results/metrics.csv, roc.png, calibration.png
python -m src.explain   # SHAP + LIME + agreement study  -> results/*.png, *.csv
streamlit run app.py    # risk calculator
```

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
streamlit run app.py    # risk calculator
```

## Structure
| File | Purpose |
|---|---|
| `src/data.py` | `fetch_ucirepo(id=45)` loader, CSV cache, target binarisation (`num>0` = disease), feature metadata, shared train/test split |
| `src/models.py` | SVM (RBF, Platt-calibrated) and XGBoost pipelines, each with median imputation inside the pipeline |
| `src/train.py` | Grid search (5-fold), **nested CV** AUC, hold-out accuracy / sensitivity / specificity / F1 / AUC / Brier, ROC + calibration plots |
| `src/explain.py` | SHAP (TreeExplainer for XGBoost, KernelExplainer for SVM) and LIME, all in **probability units**; SHAP-vs-LIME agreement |
| `app.py` | Streamlit calculator: risk, baseline, SHAP waterfall, LIME cross-check, per-feature table |

## Method notes
- **Leakage control:** imputation (6 missing `ca`/`thal` values) and scaling are fitted inside CV folds only.
- **Evaluation:** with only 303 patients the hold-out set is ~61 rows, so its metrics are noisy. Prefer the nested-CV AUC (mean ± std) in `metrics.csv` when comparing models.
- **Comparable explanations:** SHAP is computed on predicted probability (interventional `TreeExplainer` for XGBoost, `KernelExplainer` for SVM), so effects read as "+12 percentage points of risk" for both models.
- **Explanation agreement:** `shap_vs_lime.csv` reports Spearman rank correlation, top-3 overlap and sign agreement between SHAP and LIME on test patients.
- **Encoding:** categorical features keep their dataset codes (e.g. `cp` 1-4) so each original feature gets one attribution. One-hot encoding for the SVM is a possible extension (sum SHAP values per feature group).

## Limitations (include in your report)
- Single-centre, 303 patients, 1980s data; not a validated clinical tool.
- SHAP/LIME explain the *model*, not causal effects; correlated features share credit (see Kumar et al., ICML 2020).
- The Kaggle Heart Failure dataset reportedly combines Cleveland with other cohorts. If you add it, avoid training on one and testing on the other without checking for overlap.

## Ideas to extend
Add the Kaggle dataset as an external check, calibration-curve comparison, a decision-curve analysis, and SHAP interaction values for XGBoost.
# Explainable-ML-for-Heart-Disease-Prediction
