import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from phase_2_model_development.models.cnn1d_model import CNN1D_DR_Model

# ---------------- PATHS ----------------
DATA_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_1_data_understanding\\data\\raw\\Retinopathy_Debrecen.csv"
CNN_MODEL_PATH = "C:\\Users\\VIDARBHA ZO\\Desktop\\Diabetic_Retinopathy_Prediction\\phase_2_model_development\\saved_models\\cnn1d_best_model.pth"

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)

if len(df.columns) == 1:
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = [f"feature_{i}" for i in range(df.shape[1]-1)] + ["class"]

X = df.drop("class", axis=1).values
y = df["class"].values
feature_names = df.drop("class", axis=1).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- LOAD CNN ----------------
model = CNN1D_DR_Model(X_train.shape[1])
model.load_state_dict(torch.load(CNN_MODEL_PATH))
model.eval()

# ---------------- PREDICT FUNCTION ----------------
def cnn_predict(x):
    x_tensor = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        preds = model(x_tensor).numpy()
    return np.hstack([1 - preds, preds])

# ---------------- LIME EXPLAINER ----------------
explainer = LimeTabularExplainer(
    X_train,
    feature_names=feature_names,
    class_names=["No DR", "DR"],
    discretize_continuous=True,
    mode="classification"
)

# ---------------- EXPLAIN ONE INSTANCE ----------------
idx = 5  # any test sample
exp = explainer.explain_instance(
    X_test[idx],
    cnn_predict,
    num_features=10
)
# ---------------- EXPLAIN ONE INSTANCE ----------------
idx = 5  # any test sample

exp = explainer.explain_instance(
    X_test[idx],
    cnn_predict,
    num_features=10
)

# ---------------- PLOT USING MATPLOTLIB ----------------
# ---------------- PLOT USING MATPLOTLIB ----------------
fig = exp.as_pyplot_figure()
fig.tight_layout()
plt.show()
