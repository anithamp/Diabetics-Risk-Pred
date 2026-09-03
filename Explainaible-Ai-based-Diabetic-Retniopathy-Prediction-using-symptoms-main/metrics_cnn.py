# ============================================================
# CNN-1D Model Evaluation
# Diabetic Retinopathy Prediction using Symptoms
# Phase 2: Evaluation
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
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

from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model

# ------------------------------------------------------------
# Paths (robust & module-safe)
# ------------------------------------------------------------
DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"
MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\cnn1d_best_model.pth"
SCALER_PATH = "../saved_models/scaler_cnn.pth"
OUTPUT_DIR = "outputs"

# ------------------------------------------------------------
# Device
# ------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

X = df.drop("class", axis=1).values
y = df["class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ------------------------------------------------------------
# Load Scaler (PyTorch 2.6+ safe loading)
# ------------------------------------------------------------
from sklearn.preprocessing import StandardScaler
import torch.serialization

torch.serialization.add_safe_globals([StandardScaler])
scaler = torch.load(SCALER_PATH, weights_only=False)

X_test = scaler.transform(X_test)

# ------------------------------------------------------------
# Load Model
# ------------------------------------------------------------
input_features = X_test.shape[1]
model = CNN1D_DR_Model(input_features)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

with torch.no_grad():
    y_probs = model(X_test_tensor).cpu().numpy().flatten()

y_pred = (y_probs >= 0.5).astype(int)

# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_probs)

print("\n=== CNN-1D Evaluation Metrics ===")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"AUC       : {auc:.4f}")

# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["No DR", "DR"],
    yticklabels=["No DR", "DR"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - CNN-1D")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_cnn.png"))
plt.show()

# ------------------------------------------------------------
# ROC Curve
# ------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_probs)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - CNN-1D")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve_cnn.png"))
plt.show()
