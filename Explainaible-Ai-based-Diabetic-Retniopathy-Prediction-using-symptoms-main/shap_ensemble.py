import shap
import torch
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from phase_2_model_development.models.ann_model import ANN_DR_Model
from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model
from phase_2_model_development.models.lstm_model import LSTM_DR_Model

# ============================================================
# PATHS
# ============================================================

DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"

ANN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\ann_best_model.pth"
CNN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\cnn1d_best_model.pth"
LSTM_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\lstm_best_model.pth"
ENSEMBLE_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\ensemble_model.pth"

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

# Ensure headers exist
if len(df.columns) == 1:
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = [f"feature_{i}" for i in range(df.shape[1] - 1)] + ["class"]

X = df.drop("class", axis=1)
y = df["class"].values
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X.values, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# LOAD BASE MODELS
# ============================================================

input_dim = X_train_scaled.shape[1]

ann = ANN_DR_Model(input_dim)
cnn = CNN1D_DR_Model(input_dim)
lstm = LSTM_DR_Model(input_dim)

ann.load_state_dict(torch.load(ANN_MODEL_PATH))
cnn.load_state_dict(torch.load(CNN_MODEL_PATH))
lstm.load_state_dict(torch.load(LSTM_MODEL_PATH))

ann.eval(); cnn.eval(); lstm.eval()

# ============================================================
# LOAD ENSEMBLE HEAD
# ============================================================

import torch.nn as nn

class EnsembleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))

ensemble = EnsembleHead()
ensemble.load_state_dict(torch.load(ENSEMBLE_MODEL_PATH))
ensemble.eval()

# ============================================================
# GET ENSEMBLE PREDICTIONS
# ============================================================

with torch.no_grad():
    p_ann = ann(torch.tensor(X_train_scaled, dtype=torch.float32))
    p_cnn = cnn(torch.tensor(X_train_scaled, dtype=torch.float32))
    p_lstm = lstm(torch.tensor(X_train_scaled, dtype=torch.float32))

    ensemble_inputs = torch.cat([p_ann, p_cnn, p_lstm], dim=1)
    ensemble_preds = ensemble(ensemble_inputs).numpy().ravel()

# ============================================================
# TRAIN SURROGATE MODEL
# ============================================================

from sklearn.linear_model import LinearRegression

surrogate = LinearRegression()
surrogate.fit(X_train_scaled, ensemble_preds)

# ============================================================
# SHAP ON SURROGATE
# ============================================================

explainer = shap.LinearExplainer(
    surrogate,
    X_train_scaled,
    feature_names=feature_names
)

shap_values = explainer.shap_values(X_test_scaled)

# ============================================================
# SHAP SUMMARY PLOT (FINAL)
# ============================================================

shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=feature_names
)
