import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)

from phase_2_model_development.models.lstm_model import LSTM_DR_Model

# ---------------- PATHS ----------------
DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"
MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\lstm_best_model.pth"
SCALER_PATH = "../saved_models/scaler_lstm.pth"

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)
X = df.drop("class", axis=1).values
y = df["class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = torch.load(SCALER_PATH, weights_only=False)
X_test = scaler.transform(X_test)

# ---------------- LOAD MODEL ----------------
model = LSTM_DR_Model(X_test.shape[1])
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# ---------------- PREDICTIONS ----------------
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
with torch.no_grad():
    y_prob = model(X_test_tensor).numpy().flatten()

y_pred = (y_prob >= 0.5).astype(int)

# ---------------- METRICS ----------------
print("\n=== LSTM Evaluation Metrics ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))
print("AUC      :", roc_auc_score(y_test, y_prob))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples")
plt.title("Confusion Matrix - LSTM")
plt.show()

# ---------------- ROC ----------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label="LSTM")
plt.plot([0,1],[0,1],"--")
plt.legend()
plt.title("ROC Curve - LSTM")
plt.show()
