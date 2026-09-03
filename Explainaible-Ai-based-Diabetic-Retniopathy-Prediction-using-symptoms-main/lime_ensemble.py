import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from phase_2_model_development.models.ann_model import ANN_DR_Model
from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model
from phase_2_model_development.models.lstm_model import LSTM_DR_Model

# ============================================================
# PATHS (ABSOLUTE – SAFE ON WINDOWS)
# ============================================================

DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"

ANN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\ann_best_model.pth"
CNN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\cnn1d_best_model.pth"
LSTM_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\lstm_best_model.pth"
ENSEMBLE_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\ensemble_model.pth"

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

# Safety check for headers
if len(df.columns) == 1:
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = [f"feature_{i}" for i in range(df.shape[1] - 1)] + ["class"]

X = df.drop("class", axis=1).values
y = df["class"].values
feature_names = df.drop("class", axis=1).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================================
# LOAD BASE MODELS
# ============================================================

input_dim = X_train.shape[1]

ann = ANN_DR_Model(input_dim)
cnn = CNN1D_DR_Model(input_dim)
lstm = LSTM_DR_Model(input_dim)

ann.load_state_dict(torch.load(ANN_MODEL_PATH))
cnn.load_state_dict(torch.load(CNN_MODEL_PATH))
lstm.load_state_dict(torch.load(LSTM_MODEL_PATH))

ann.eval()
cnn.eval()
lstm.eval()

# ============================================================
# LOAD ENSEMBLE HEAD
# ============================================================

class EnsembleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))

ensemble = EnsembleHead()
ensemble.load_state_dict(torch.load(ENSEMBLE_PATH))
ensemble.eval()

# ============================================================
# ENSEMBLE PREDICTION FUNCTION (FOR LIME)
# ============================================================

def ensemble_predict(x):
    x_tensor = torch.tensor(x, dtype=torch.float32)

    with torch.no_grad():
        p_ann = ann(x_tensor)
        p_cnn = cnn(x_tensor)
        p_lstm = lstm(x_tensor)

        stacked = torch.cat([p_ann, p_cnn, p_lstm], dim=1)
        preds = ensemble(stacked).numpy()

    # LIME expects probability for both classes
    return np.hstack([1 - preds, preds])

# ============================================================
# LIME EXPLAINER
# ============================================================

explainer = LimeTabularExplainer(
    X_train,
    feature_names=feature_names,
    class_names=["No DR", "DR"],
    discretize_continuous=True,
    mode="classification"
)

# ============================================================
# EXPLAIN A SINGLE INSTANCE
# ============================================================

idx = 3  # change index to explain different patients

exp = explainer.explain_instance(
    X_test[idx],
    ensemble_predict,
    num_features=10
)

# ============================================================
# PLOT (IMPORTANT: plt.show())
# ============================================================

fig = exp.as_pyplot_figure()
fig.tight_layout()
plt.show()
