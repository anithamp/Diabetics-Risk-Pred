import shap
import torch
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model

# ---------------- PATHS ----------------
DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"
CNN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\cnn1d_best_model.pth"

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)

# Ensure headers exist
if len(df.columns) == 1:
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = [f"feature_{i}" for i in range(df.shape[1]-1)] + ["class"]

X = df.drop("class", axis=1)
y = df["class"].values
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X.values, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- LOAD CNN ----------------
cnn = CNN1D_DR_Model(X_train.shape[1])
cnn.load_state_dict(torch.load(CNN_MODEL_PATH))
cnn.eval()

# ---------------- CNN PREDICTIONS ----------------
with torch.no_grad():
    cnn_train_preds = cnn(torch.tensor(X_train_scaled, dtype=torch.float32)).numpy().ravel()

# ---------------- TRAIN SURROGATE MODEL ----------------
surrogate = LogisticRegression(max_iter=1000)
surrogate.fit(X_train_scaled, cnn_train_preds > 0.5)

# ---------------- SHAP ON SURROGATE ----------------
explainer = shap.LinearExplainer(
    surrogate,
    X_train_scaled,
    feature_names=feature_names
)

shap_values = explainer.shap_values(X_test_scaled)

# ---------------- SHAP SUMMARY PLOT ----------------
shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=feature_names
)
