"""Heart-disease risk calculator for clinicians (Streamlit).

Run:  streamlit run app.py      (after `python -m src.train`)
Shows the model's predicted probability plus how much each input pushed the
risk up or down (SHAP, in percentage points), with a LIME cross-check.
DECISION SUPPORT ONLY – trained on 303 Cleveland patients; not a diagnostic device.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.data import FEATURE_INFO, FEATURES, ROOT, load_data, split_data
from src.explain import (base_value, build_lime_explainer, build_shap_explainer,
                         impute, lime_weights, shap_values)

st.set_page_config(page_title="Heart Disease Risk Calculator", page_icon="🫀", layout="wide")
MODEL_FILES = {"XGBoost": "xgboost", "SVM (RBF)": "svm"}


@st.cache_resource
def load_everything(name):
    path = ROOT / "models" / f"{name}.joblib"
    if not path.exists():
        return None
    pipe = joblib.load(path)
    X, y = load_data()
    X_tr, *_ = split_data(X, y)
    return pipe, X_tr, build_shap_explainer(name, pipe, X_tr), build_lime_explainer(pipe, X_tr)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Patient inputs")
choice = st.sidebar.radio("Model", list(MODEL_FILES))
name = MODEL_FILES[choice]
values = {}
for f in FEATURES:
    info = FEATURE_INFO[f]
    if "options" in info:
        opts = list(info["options"])
        values[f] = st.sidebar.selectbox(info["label"], opts,
                                         format_func=lambda k, f=f: FEATURE_INFO[f]["options"][k])
    else:
        lo, hi, default = info["range"]
        if isinstance(lo, float) or isinstance(default, float):
            values[f] = st.sidebar.slider(info["label"], float(lo), float(hi), float(default), 0.1)
        else:
            values[f] = st.sidebar.slider(info["label"], int(lo), int(hi), int(default))

# --------------------------------------------------------------------- main
st.title("🫀 Heart Disease Risk Calculator")
st.caption("Decision support only – trained on the UCI Cleveland cohort (n = 303). "
           "Not validated for clinical use; does not replace clinical judgement.")

loaded = load_everything(name)
if loaded is None:
    st.error("Models not found. Run `python -m src.train` first.")
    st.stop()
pipe, X_train, shap_expl, lime_expl = loaded

x = pd.DataFrame([values], columns=FEATURES).astype(float)
x_imp = impute(pipe, x)
risk = float(pipe.predict_proba(x)[0, 1])
sv = shap_values(name, shap_expl, x_imp)[0]
base = base_value(shap_expl)

c1, c2, c3 = st.columns(3)
c1.metric("Predicted probability of heart disease", f"{risk:.0%}")
c2.metric("Average patient in training data", f"{base:.0%}")
c3.metric("Difference", f"{(risk - base) * 100:+.0f} pp")

tab_shap, tab_lime, tab_table = st.tabs(["Feature effects (SHAP)", "LIME cross-check", "Table"])

with tab_shap:
    st.write("Each bar shows how much that input moved this patient's risk away from the "
             "average, in percentage points (pp). Red raises risk, blue lowers it.")
    fig = plt.figure()
    shap.plots.waterfall(shap.Explanation(values=sv, base_values=base,
                                          data=x_imp.iloc[0].values, feature_names=FEATURES),
                         show=False)
    st.pyplot(fig, clear_figure=True)

with tab_lime:
    st.write("LIME fits a simple local model around this patient. Agreement with SHAP "
             "increases confidence in the explanation; disagreement is a warning sign.")
    w, exp = lime_weights(lime_expl, pipe, x_imp.iloc[0], num_samples=1500)
    fig = exp.as_pyplot_figure(label=1)
    st.pyplot(fig, clear_figure=True)

with tab_table:
    def show(f, v):
        opts = FEATURE_INFO[f].get("options")
        return opts[int(v)] if opts else v
    df = pd.DataFrame({
        "Feature": [FEATURE_INFO[f]["label"] for f in FEATURES],
        "Value": [str(show(f, values[f])) for f in FEATURES],
        "SHAP effect (pp)": np.round(sv * 100, 1),
        "LIME weight (pp)": np.round(w * 100, 1),
    }).sort_values("SHAP effect (pp)", key=np.abs, ascending=False)
    st.dataframe(df, hide_index=True)

st.info("SHAP/LIME describe what the *model* uses, not causal effects of changing a "
        "patient's physiology. Correlated inputs share credit.")
