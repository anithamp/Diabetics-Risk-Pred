# ============================================================
# Ensemble Model Evaluation & Metrics
# Phase 2: Final Evaluation
# ============================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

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
X = df.drop("class", axis=1).values
y = df["class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ============================================================
# SCALE DATA
# ============================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_test = torch.tensor(X_test, dtype=torch.float32)

# ============================================================
# LOAD MODELS
# ============================================================

input_dim = X_test.shape[1]

ann = ANN_DR_Model(input_dim)
cnn = CNN1D_DR_Model(input_dim)
lstm = LSTM_DR_Model(input_dim)

ann.load_state_dict(torch.load(ANN_MODEL_PATH))
cnn.load_state_dict(torch.load(CNN_MODEL_PATH))
lstm.load_state_dict(torch.load(LSTM_MODEL_PATH))

ann.eval()
cnn.eval()
lstm.eval()

# Ensemble head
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
# PREDICTIONS
# ============================================================

with torch.no_grad():
    p_ann = ann(X_test)
    p_cnn = cnn(X_test)
    p_lstm = lstm(X_test)

    ensemble_input = torch.cat([p_ann, p_cnn, p_lstm], dim=1)
    y_prob = ensemble(ensemble_input).numpy().flatten()

y_pred = (y_prob >= 0.5).astype(int)

# ============================================================
# METRICS
# ============================================================

print("\n=== ENSEMBLE MODEL METRICS ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))
print("AUC      :", roc_auc_score(y_test, y_prob))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Ensemble Model")
plt.show()

# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.3f}")
plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Ensemble Model")
plt.legend()
plt.show()
