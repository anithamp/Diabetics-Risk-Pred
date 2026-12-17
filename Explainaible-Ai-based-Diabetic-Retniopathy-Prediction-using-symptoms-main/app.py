import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
from sklearn.model_selection import train_test_split

# ============================================================
# PROJECT PATHS
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for _p in (CURRENT_DIR, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from phase_2_model_development.models.ann_model import ANN_DR_Model
    from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model
    from phase_2_model_development.models.lstm_model import LSTM_DR_Model
except (ImportError, ModuleNotFoundError):
    from ann_model import ANN_DR_Model
    from cnn1d_model import CNN1D_DR_Model
    from lstm_model import LSTM_DR_Model

from train_models import EnsembleHead, evaluate_all_models, train_and_save

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Diabetic Retinopathy Multi-Model Dashboard",
    page_icon="🩺",
    layout="wide",
)

# ============================================================
# FILE RESOLUTION HELPERS
# ============================================================
def _resolve_asset_path(*relative_candidates: str) -> str:
    roots = [CURRENT_DIR, PROJECT_ROOT]
    for root in roots:
        for rel in relative_candidates:
            candidate = os.path.join(root, rel)
            if os.path.exists(candidate):
                return candidate
    return os.path.join(PROJECT_ROOT, relative_candidates[0])


def _resolve_model_path(filename: str) -> str:
    return _resolve_asset_path(
        os.path.join("phase_2_model_development", "saved_models", filename),
        os.path.join("saved_models", filename),
    )


DATA_PATH = _resolve_asset_path(os.path.join("data", "Retinopathy_Debrecen.csv"))
ANN_MODEL_PATH = _resolve_model_path("ann_best_model.pth")
CNN_MODEL_PATH = _resolve_model_path("cnn1d_best_model.pth")
LSTM_MODEL_PATH = _resolve_model_path("lstm_best_model.pth")
ENSEMBLE_PATH = _resolve_model_path("ensemble_model.pth")
SCALER_PATH = _resolve_model_path("scaler.pkl")

# ============================================================
# FEATURE DEFINITIONS (18 Debrecen Features)
# ============================================================
FEATURE_GROUPS = {
    "🧪 Pre-Screening": [
        ("pre_screening", "Initial abnormality screening (0 = Normal, 1 = Abnormal)", 0.0, 1.0, 1.0, 1.0),
    ],
    "🔴 Microaneurysm Features": [
        ("ma1", "Microaneurysm count at alpha=0.5", 1.0, 151.0, 38.0, 1.0),
        ("ma2", "Microaneurysm count at alpha=0.6", 1.0, 132.0, 37.0, 1.0),
        ("ma3", "Microaneurysm count at alpha=0.7", 1.0, 120.0, 35.0, 1.0),
        ("ma4", "Microaneurysm count at alpha=0.8", 1.0, 105.0, 32.0, 1.0),
        ("ma5", "Microaneurysm count at alpha=0.9", 1.0, 97.0, 29.0, 1.0),
        ("ma6", "Microaneurysm count at alpha=1.0", 1.0, 89.0, 21.0, 1.0),
    ],
    "🟡 Exudate Features": [
        ("exudate1", "Exudate area/intensity level 1", 0.0, 410.0, 64.0, 0.5),
        ("exudate2", "Exudate area/intensity level 2", 0.0, 170.0, 23.0, 0.5),
        ("exudate3", "Exudate area/intensity level 3", 0.0, 110.0, 8.7, 0.1),
        ("exudate4", "Exudate area/intensity level 4", 0.0, 60.0, 1.8, 0.1),
        ("exudate5", "Exudate area/intensity level 5", 0.0, 55.0, 0.56, 0.05),
        ("exudate6", "Exudate area/intensity level 6", 0.0, 25.0, 0.21, 0.01),
        ("exudate7", "Exudate area/intensity level 7", 0.0, 6.0, 0.09, 0.01),
        ("exudate8", "Exudate area/intensity level 8", 0.0, 3.5, 0.04, 0.01),
    ],
    "👁 Retinal Anatomy": [
        ("macula_opticdisc_distance", "Euclidean distance between macula & optic disc", 0.35, 0.65, 0.52, 0.01),
        ("opticdisc_diameter", "Diameter of the optic disc", 0.05, 0.25, 0.11, 0.01),
        ("am_fm_classification", "AM/FM fundus classification (0 = Normal, 1 = Abnormal)", 0.0, 1.0, 0.0, 1.0),
    ],
}

FEATURE_SPECS = [f for g in FEATURE_GROUPS.values() for f in g]
FEATURE_NAMES = [f[0] for f in FEATURE_SPECS]
INPUT_DIM = len(FEATURE_NAMES)
MODEL_NAMES = ["ANN", "CNN-1D", "LSTM", "Ensemble"]
MODEL_COLORS = {
    "ANN": "#1f77b4",
    "CNN-1D": "#2ca02c",
    "LSTM": "#9467bd",
    "Ensemble": "#d62728",
}

# ============================================================
# RESOURCE LOADERS & ATTRIBUTION HELPERS
# ============================================================
@st.cache_resource
def load_models_and_scaler():
    device = torch.device("cpu")
    ann = ANN_DR_Model(INPUT_DIM).to(device)
    cnn = CNN1D_DR_Model(INPUT_DIM).to(device)
    lstm = LSTM_DR_Model(INPUT_DIM).to(device)
    ensemble = EnsembleHead().to(device)

    status = {
        "ANN": os.path.exists(ANN_MODEL_PATH),
        "CNN-1D": os.path.exists(CNN_MODEL_PATH),
        "LSTM": os.path.exists(LSTM_MODEL_PATH),
        "Ensemble": os.path.exists(ENSEMBLE_PATH),
        "Scaler": os.path.exists(SCALER_PATH),
    }

    if status["ANN"]:
        ann.load_state_dict(torch.load(ANN_MODEL_PATH, map_location=device))
    if status["CNN-1D"]:
        cnn.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=device))
    if status["LSTM"]:
        lstm.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=device))
    if status["Ensemble"]:
        ensemble.load_state_dict(torch.load(ENSEMBLE_PATH, map_location=device))

    ann.eval()
    cnn.eval()
    lstm.eval()
    ensemble.eval()

    scaler = None
    if status["Scaler"]:
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

    return ann, cnn, lstm, ensemble, scaler, status


def predict_all_models(ann, cnn, lstm, ensemble, scaler, x_raw: np.ndarray) -> dict:
    x_scaled = scaler.transform(x_raw) if scaler is not None else x_raw
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    with torch.no_grad():
        p_ann = ann(x_tensor).item()
        p_cnn = cnn(x_tensor).item()
        p_lstm = lstm(x_tensor).item()
        ens_in = torch.tensor([[p_ann, p_cnn, p_lstm]], dtype=torch.float32)
        p_ens = ensemble(ens_in).item()
    return {
        "ANN": p_ann,
        "CNN-1D": p_cnn,
        "LSTM": p_lstm,
        "Ensemble": p_ens,
    }


def compute_ensemble_attribution(ann, cnn, lstm, ensemble, scaler, x_raw: np.ndarray) -> np.ndarray:
    """Compute gradient-based feature attribution (|grad * x_scaled|) through the Ensemble graph."""
    x_scaled = scaler.transform(x_raw) if scaler is not None else x_raw
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, requires_grad=True)

    # Note: CuDNN LSTM backward requires train mode only on GPU; on CPU eval mode works cleanly.
    p_ann = ann(x_tensor)
    p_cnn = cnn(x_tensor)
    p_lstm = lstm(x_tensor)
    ens_out = ensemble(torch.cat([p_ann, p_cnn, p_lstm], dim=1))
    ens_out.sum().backward()

    grads = x_tensor.grad.detach().numpy()[0]
    raw_attr = np.abs(grads * (np.abs(x_scaled[0]) + 1e-6))
    total = raw_attr.sum()
    if total <= 0:
        return np.zeros(INPUT_DIM, dtype=np.float32)
    return raw_attr / total


@st.cache_data
def load_dataset(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def run_benchmark(df: pd.DataFrame, ann, cnn, lstm, ensemble, scaler) -> tuple:
    X = df[FEATURE_NAMES].values
    y = df["class"].values.astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_test_scaled = scaler.transform(X_test) if scaler is not None else X_test
    results = evaluate_all_models(ann, cnn, lstm, ensemble, X_test_scaled, y_test)
    return results, X_test, y_test


# ============================================================
# CHART RENDERING HELPERS
# ============================================================
def plot_metrics_comparison(metrics_df: pd.DataFrame):
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette=MODEL_COLORS, ax=ax)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Model Performance Comparison (Held-out Test Set)")
    ax.set_ylabel("Score")
    ax.legend(title="Model", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    fig.tight_layout()
    return fig


def plot_roc_curves(results: dict):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in MODEL_NAMES:
        m = results[name]
        ax.plot(
            m["fpr"],
            m["tpr"],
            color=MODEL_COLORS[name],
            lw=2,
            label=f"{name} (AUC = {m['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves Across All Models")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_probability_distributions(results: dict, y_test: np.ndarray):
    rows = []
    for name in MODEL_NAMES:
        for prob, actual in zip(results[name]["y_prob"], y_test):
            rows.append({
                "Model": name,
                "Predicted Probability": prob,
                "Actual Class": "DR (1)" if actual == 1 else "No DR (0)",
            })
    prob_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.boxplot(
        data=prob_df,
        x="Model",
        y="Predicted Probability",
        hue="Actual Class",
        palette={"No DR (0)": "#4c72b0", "DR (1)": "#dd8452"},
        ax=ax,
    )
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Threshold = 0.5")
    ax.set_title("Predicted Probability Separation by Actual Class")
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: list, model_name: str):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No DR", "DR"],
        yticklabels=["No DR", "DR"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(model_name)
    fig.tight_layout()
    return fig


# ============================================================
# HEADER & SIDEBAR
# ============================================================
st.markdown(
    """
    <h1>🩺 Diabetic Retinopathy Multi-Model Dashboard</h1>
    <h4>ANN, CNN-1D, LSTM &amp; Ensemble Evaluation with Explainable AI</h4>
    """,
    unsafe_allow_html=True,
)

ann, cnn, lstm, ensemble, scaler, model_status = load_models_and_scaler()

with st.sidebar:
    st.header("⚙️ Model Controls")
    for k, loaded in model_status.items():
        st.write(f"{'✅' if loaded else '❌'} **{k}**")

    st.divider()
    if st.button("🔄 Retrain All Models", width="stretch"):
        with st.spinner("Training ANN, CNN-1D, LSTM, and Ensemble on Debrecen dataset..."):
            train_and_save(DATA_PATH)
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Retraining complete! Reloading models...")
        st.rerun()

    uploaded_csv = st.file_uploader(
        "Optional: Evaluate custom CSV (18 features + `class`)",
        type=["csv"],
    )

# ============================================================
# MAIN TABS
# ============================================================
tab_eval, tab_predict = st.tabs([
    "📊 All Models Accuracy & Charts",
    "🔍 Patient Risk Prediction & XAI",
])

# ------------------------------------------------------------
# TAB 1: ALL MODELS EVALUATION & CHARTS
# ------------------------------------------------------------
with tab_eval:
    if uploaded_csv is not None:
        eval_df = pd.read_csv(uploaded_csv)
    elif os.path.exists(DATA_PATH):
        eval_df = load_dataset(DATA_PATH)
    else:
        eval_df = None

    if eval_df is None:
        st.error(f"Dataset not found at `{DATA_PATH}`. Upload a CSV in the sidebar to evaluate all models.")
    elif not all(col in eval_df.columns for col in FEATURE_NAMES + ["class"]):
        st.error("CSV must contain the 18 Debrecen feature columns plus `class`.")
    else:
        results, X_test_raw, y_test = run_benchmark(eval_df, ann, cnn, lstm, ensemble, scaler)

        metrics_rows = [
            {
                "Model": name,
                "Accuracy": results[name]["accuracy"],
                "Precision": results[name]["precision"],
                "Recall": results[name]["recall"],
                "F1-Score": results[name]["f1"],
                "ROC AUC": results[name]["auc"],
            }
            for name in MODEL_NAMES
        ]
        metrics_df = pd.DataFrame(metrics_rows)

        best_acc_row = metrics_df.loc[metrics_df["Accuracy"].idxmax()]
        best_auc_row = metrics_df.loc[metrics_df["ROC AUC"].idxmax()]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Accuracy", f"{best_acc_row['Accuracy']:.2%}", best_acc_row["Model"])
        k2.metric("Best ROC AUC", f"{best_auc_row['ROC AUC']:.3f}", best_auc_row["Model"])
        k3.metric("Test Samples", f"{len(y_test)}", f"Total: {len(eval_df)}")
        k4.metric("Ensemble Accuracy", f"{results['Ensemble']['accuracy']:.2%}", f"AUC {results['Ensemble']['auc']:.3f}")

        st.markdown("### 📋 Model Metrics Summary")
        st.dataframe(
            metrics_df.style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC AUC": "{:.4f}",
            }).highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"],
                color="#d4edda",
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("### 📈 Accuracy & Metric Comparison")
        st.pyplot(plot_metrics_comparison(metrics_df), width="stretch")

        col_roc, col_dist = st.columns(2)
        with col_roc:
            st.markdown("### 📉 ROC Curves (All 4 Models)")
            st.pyplot(plot_roc_curves(results), width="stretch")
        with col_dist:
            st.markdown("### 🎯 Probability Separation")
            st.pyplot(plot_probability_distributions(results, y_test), width="stretch")

        st.markdown("### 🧮 Confusion Matrices")
        cm_cols = st.columns(4)
        for col, name in zip(cm_cols, MODEL_NAMES):
            with col:
                st.pyplot(plot_confusion_matrix(results[name]["confusion_matrix"], name), width="stretch")

# ------------------------------------------------------------
# TAB 2: PATIENT RISK PREDICTION
# ------------------------------------------------------------
with tab_predict:
    st.markdown("## 📥 Enter Patient Clinical Features")
    st.caption("Values use the Diabetic Retinopathy Debrecen dataset scale and are standardized via `StandardScaler` before inference.")

    # Optional quick-fill presets from held-out test samples
    if os.path.exists(DATA_PATH):
        preset_df = load_dataset(DATA_PATH)
        p_col1, p_col2, p_col3 = st.columns([1, 1, 2])
        if p_col1.button("Load Sample Positive (DR) Case"):
            sample_row = preset_df[preset_df["class"] == 1].iloc[0]
            for name in FEATURE_NAMES:
                st.session_state[name] = float(sample_row[name])
        if p_col2.button("Load Sample Negative (No DR) Case"):
            sample_row = preset_df[preset_df["class"] == 0].iloc[0]
            for name in FEATURE_NAMES:
                st.session_state[name] = float(sample_row[name])

    user_input = []
    for section, features in FEATURE_GROUPS.items():
        st.markdown(f"### {section}")
        cols = st.columns(3)
        for i, (short, desc, min_v, max_v, default_v, step_v) in enumerate(features):
            with cols[i % 3]:
                st.markdown(f"**{short}**")
                st.caption(f"{desc} | Range: {min_v} – {max_v}")
                if short not in st.session_state:
                    st.session_state[short] = float(default_v)
                val = st.slider(
                    label=short,
                    label_visibility="collapsed",
                    min_value=float(min_v),
                    max_value=float(max_v),
                    step=float(step_v),
                    key=short,
                )
                user_input.append(val)

    x_raw = np.array(user_input, dtype=np.float32).reshape(1, -1)
    st.divider()

    if st.button("🔍 Predict Across All Models", width="stretch"):
        preds = predict_all_models(ann, cnn, lstm, ensemble, scaler, x_raw)

        st.markdown("## 📊 Prediction Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ANN Probability", f"{preds['ANN']:.3f}")
        c2.metric("CNN-1D Probability", f"{preds['CNN-1D']:.3f}")
        c3.metric("LSTM Probability", f"{preds['LSTM']:.3f}")
        c4.metric("Ensemble Score", f"{preds['Ensemble']:.3f}")

        p_ens = preds["Ensemble"]
        if p_ens >= 0.6:
            st.error("🔴 **High Risk of Diabetic Retinopathy**")
        elif p_ens >= 0.3:
            st.warning("🟠 **Moderate Risk of Diabetic Retinopathy**")
        else:
            st.success("🟢 **Low Risk of Diabetic Retinopathy**")

        col_bar, col_xai = st.columns(2)
        with col_bar:
            st.markdown("### 📊 Model Probability Comparison")
            pred_df = pd.DataFrame({
                "Model": list(preds.keys()),
                "DR Probability": list(preds.values()),
            })
            fig_pred, ax_pred = plt.subplots(figsize=(5.5, 3.8))
            sns.barplot(
                data=pred_df,
                x="Model",
                y="DR Probability",
                hue="Model",
                palette=MODEL_COLORS,
                legend=False,
                ax=ax_pred,
            )
            ax_pred.axhline(0.5, color="red", linestyle="--", linewidth=1)
            ax_pred.set_ylim(0, 1.05)
            for container in ax_pred.containers:
                ax_pred.bar_label(container, fmt="%.3f", padding=2)
            fig_pred.tight_layout()
            st.pyplot(fig_pred, width="stretch")

        with col_xai:
            st.markdown("### 🧠 Ensemble Feature Attribution")
            contrib = compute_ensemble_attribution(ann, cnn, lstm, ensemble, scaler, x_raw)
            explain_df = (
                pd.DataFrame({"Feature": FEATURE_NAMES, "Attribution": contrib})
                .sort_values(by="Attribution", ascending=False)
                .head(10)
            )
            fig_xai, ax_xai = plt.subplots(figsize=(5.5, 3.8))
            sns.barplot(data=explain_df, y="Feature", x="Attribution", color="#2ca02c", ax=ax_xai)
            ax_xai.set_title("Top 10 Influential Features (Gradient x Input)")
            fig_xai.tight_layout()
            st.pyplot(fig_xai, width="stretch")
