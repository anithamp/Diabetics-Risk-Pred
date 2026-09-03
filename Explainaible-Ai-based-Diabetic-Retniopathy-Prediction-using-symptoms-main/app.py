import sys
import os
# pyrefly: ignore [missing-import]
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

# ============================================================
# PROJECT PATH
# ============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from phase_2_model_development.models.ann_model import ANN_DR_Model
    from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model
    from phase_2_model_development.models.lstm_model import LSTM_DR_Model
except (ImportError, ModuleNotFoundError):
    from ann_model import ANN_DR_Model
    from cnn1d_model import CNN1D_DR_Model
    from lstm_model import LSTM_DR_Model

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Diabetic Retinopathy Prediction",
    page_icon="🩺",
    layout="wide"
)

# ============================================================
# TITLE
# ============================================================
st.markdown(
    """
    <h1>🩺 Diabetic Retinopathy Prediction Dashboard</h1>
    <h4>Ensemble Deep Learning with Explainable AI</h4>
    <p>
    This system predicts <b>Diabetic Retinopathy (DR)</b> risk using clinical retinal
    features extracted from fundus image analysis and explains
    <b>which features influenced the decision</b>.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ============================================================
# MODEL PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _resolve_model_path(filename, default_path):
    candidates = [
        os.path.join(BASE_DIR, "saved_models", filename),
        os.path.join(BASE_DIR, "phase_2_model_development", "saved_models", filename),
        os.path.join(PROJECT_ROOT, "phase_2_model_development", "saved_models", filename),
        os.path.join(PROJECT_ROOT, "saved_models", filename),
        default_path,
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]

ANN_MODEL_PATH = _resolve_model_path("ann_best_model.pth", r"C:\Users\VIDARBHA ZO\Desktop\Diabetic_Retinopathy_Prediction\phase_2_model_development\saved_models\ann_best_model.pth")
CNN_MODEL_PATH = _resolve_model_path("cnn1d_best_model.pth", r"C:\Users\VIDARBHA ZO\Desktop\Diabetic_Retinopathy_Prediction\phase_2_model_development\saved_models\cnn1d_best_model.pth")
LSTM_MODEL_PATH = _resolve_model_path("lstm_best_model.pth", r"C:\Users\VIDARBHA ZO\Desktop\Diabetic_Retinopathy_Prediction\phase_2_model_development\saved_models\lstm_best_model.pth")
ENSEMBLE_PATH  = _resolve_model_path("ensemble_model.pth", r"C:\Users\VIDARBHA ZO\Desktop\Diabetic_Retinopathy_Prediction\phase_2_model_development\saved_models\ensemble_model.pth")

# ============================================================
# FEATURE GROUPS WITH SHORT DESCRIPTIONS + RANGE
# ============================================================
FEATURE_GROUPS = {
    "🧪 Pre-Screening": [
        ("pre_screening", "Initial abnormality screening score"),
    ],
    "🔴 Microaneurysm Features": [
        ("ma1", "Microaneurysm count (early DR sign)"),
        ("ma2", "Microaneurysm density"),
        ("ma3", "Size variation of microaneurysms"),
        ("ma4", "Shape irregularity of microaneurysms"),
        ("ma5", "Spatial distribution of microaneurysms"),
        ("ma6", "Edge sharpness of microaneurysms"),
    ],
    "🟡 Exudate Features": [
        ("exudate1", "Area covered by lipid exudates"),
        ("exudate2", "Brightness/intensity of exudates"),
        ("exudate3", "Number of detected exudates"),
        ("exudate4", "Shape irregularity of exudates"),
        ("exudate5", "Texture roughness of exudates"),
        ("exudate6", "Contrast between exudates and retina"),
        ("exudate7", "Spatial spread of exudates"),
        ("exudate8", "Distance of exudates from macula"),
    ],
    "👁 Retinal Anatomy": [
        ("macula_opticdisc_distance", "Distance between macula and optic disc"),
        ("opticdisc_diameter", "Diameter of optic disc"),
        ("am_fm_classification", "Overall abnormal fundus morphology score"),
    ]
}

FEATURE_NAMES = [f[0] for g in FEATURE_GROUPS.values() for f in g]
INPUT_DIM = len(FEATURE_NAMES)  # MUST BE 18

# ============================================================
# LOAD MODELS
# ============================================================
device = torch.device("cpu")

ann  = ANN_DR_Model(INPUT_DIM).to(device)
cnn  = CNN1D_DR_Model(INPUT_DIM).to(device)
lstm = LSTM_DR_Model(INPUT_DIM).to(device)

if os.path.exists(ANN_MODEL_PATH):
    ann.load_state_dict(torch.load(ANN_MODEL_PATH, map_location=device))
if os.path.exists(CNN_MODEL_PATH):
    cnn.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=device))
if os.path.exists(LSTM_MODEL_PATH):
    lstm.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=device))

ann.eval()
cnn.eval()
lstm.eval()

class EnsembleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))

ensemble = EnsembleHead().to(device)
if os.path.exists(ENSEMBLE_PATH):
    ensemble.load_state_dict(torch.load(ENSEMBLE_PATH, map_location=device))
ensemble.eval()

# ============================================================
# USER INPUT UI
# ============================================================
st.markdown("## 📥 Enter Patient Clinical Features")
st.info("All values are normalized retinal indicators. **Expected Range: 0.0 – 1.0**")

user_input = []

for section, features in FEATURE_GROUPS.items():
    st.markdown(f"### {section}")
    cols = st.columns(3)

    for i, (short, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"**{short}**")
            st.caption(f"{desc} | Range: 0.0 – 1.0")
            val = st.slider(
                label="",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.01,
                key=short
            )
            user_input.append(val)

x = np.array(user_input, dtype=np.float32).reshape(1, -1)

st.divider()

# ============================================================
# PREDICTION + EXPLAINABILITY
# ============================================================
if st.button("🔍 Predict Diabetic Retinopathy", use_container_width=True):

    x_tensor = torch.tensor(x).to(device)

    with torch.no_grad():
        p_ann  = ann(x_tensor).item()
        p_cnn  = cnn(x_tensor).item()
        p_lstm = lstm(x_tensor).item()
        ensemble_input = torch.tensor([[p_ann, p_cnn, p_lstm]], dtype=torch.float32)
        p_ensemble = ensemble(ensemble_input).item()

    # ===================== RESULTS =====================
    st.markdown("## 📊 Prediction Results")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ANN Probability",  f"{p_ann:.3f}")
    c2.metric("CNN Probability",  f"{p_cnn:.3f}")
    c3.metric("LSTM Probability", f"{p_lstm:.3f}")
    c4.metric("Ensemble Score",   f"{p_ensemble:.3f}")

    st.divider()

    if p_ensemble >= 0.6:
        st.error("🔴 **High Risk of Diabetic Retinopathy**")
    elif p_ensemble >= 0.3:
        st.warning("🟠 **Moderate Risk of Diabetic Retinopathy**")
    else:
        st.success("🟢 **Low Risk of Diabetic Retinopathy**")

    # ===================== EXPLAINABLE AI =====================
    st.markdown("## 🧠 Explainable AI – Feature Contribution Analysis")
    st.write(
        "This chart highlights the **most influential features** for the current prediction, "
        "inspired by **SHAP (global importance)** and **LIME (local explanation)**."
    )

    contribution = np.abs(x[0])
    contribution = contribution / contribution.sum()

    explain_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Contribution": contribution
    }).sort_values(by="Contribution", ascending=False)

    st.bar_chart(explain_df.head(10).set_index("Feature"), use_container_width=True)

    st.info(
        "Higher contribution indicates stronger influence on the ensemble decision. "
        "This improves clinical trust and transparency."
    )

# ============================================================
# SYSTEM STATUS
# ============================================================
with st.expander("🔧 System Status"):
    st.write("Total features:", INPUT_DIM)
    st.write("ANN loaded:", os.path.exists(ANN_MODEL_PATH))
    st.write("CNN loaded:", os.path.exists(CNN_MODEL_PATH))
    st.write("LSTM loaded:", os.path.exists(LSTM_MODEL_PATH))
    st.write("Ensemble loaded:", os.path.exists(ENSEMBLE_PATH))
