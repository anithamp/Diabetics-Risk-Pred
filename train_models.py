"""Train and evaluate ANN, CNN-1D, LSTM, and Ensemble models on Retinopathy_Debrecen.csv."""

import copy
import json
import os
import pickle
import random
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
INNER_DIR = os.path.join(
    ROOT_DIR,
    "Explainaible-Ai-based-Diabetic-Retniopathy-Prediction-using-symptoms-main",
)
for path in (INNER_DIR, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from ann_model import ANN_DR_Model
from cnn1d_model import CNN1D_DR_Model
from lstm_model import LSTM_DR_Model

DATA_PATH = os.path.join(ROOT_DIR, "data", "Retinopathy_Debrecen.csv")
SAVED_MODELS_DIRS = [
    os.path.join(ROOT_DIR, "phase_2_model_development", "saved_models"),
    os.path.join(INNER_DIR, "saved_models"),
    os.path.join(INNER_DIR, "phase_2_model_development", "saved_models"),
]


class EnsembleHead(nn.Module):
    """Meta-learner combining ANN, CNN-1D, and LSTM probability outputs."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(x))


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_base_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 150,
    lr: float = 1e-3,
    batch_size: int = 32,
) -> nn.Module:
    device = torch.device("cpu")
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=12
    )

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = model(x_val_t).cpu().numpy().ravel()
        val_auc = roc_auc_score(y_val, val_probs)
        scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def _train_ensemble(
    models: Tuple[nn.Module, nn.Module, nn.Module],
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 300,
    lr: float = 0.05,
) -> EnsembleHead:
    ann, cnn, lstm = models
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        stacked = torch.cat([ann(x_val_t), cnn(x_val_t), lstm(x_val_t)], dim=1)

    ensemble = EnsembleHead()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(ensemble.parameters(), lr=lr)

    best_loss = float("inf")
    best_state = copy.deepcopy(ensemble.state_dict())

    for _ in range(epochs):
        ensemble.train()
        optimizer.zero_grad()
        out = ensemble(stacked)
        loss = criterion(out, y_val_t)
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(ensemble.state_dict())

    ensemble.load_state_dict(best_state)
    ensemble.eval()
    return ensemble


def evaluate_all_models(
    ann: nn.Module,
    cnn: nn.Module,
    lstm: nn.Module,
    ensemble: EnsembleHead,
    x_test_scaled: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Dict]:
    x_t = torch.tensor(x_test_scaled, dtype=torch.float32)
    with torch.no_grad():
        p_ann = ann(x_t).numpy().ravel()
        p_cnn = cnn(x_t).numpy().ravel()
        p_lstm = lstm(x_t).numpy().ravel()
        ens_in = torch.tensor(
            np.column_stack([p_ann, p_cnn, p_lstm]), dtype=torch.float32
        )
        p_ens = ensemble(ens_in).numpy().ravel()

    probs_map = {
        "ANN": p_ann,
        "CNN-1D": p_cnn,
        "LSTM": p_lstm,
        "Ensemble": p_ens,
    }

    results = {}
    for name, y_prob in probs_map.items():
        y_pred = (y_prob >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "auc": float(roc_auc_score(y_test, y_prob)),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "y_prob": y_prob.tolist(),
            "y_pred": y_pred.tolist(),
        }
    return results


def train_and_save(data_path: str = DATA_PATH) -> Dict[str, Dict]:
    set_seed(42)
    df = pd.read_csv(data_path)
    X = df.drop("class", axis=1).values
    y = df["class"].values.astype(int)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    input_dim = X_train_scaled.shape[1]

    ann = _train_base_model(
        ANN_DR_Model(input_dim), X_train_scaled, y_train, X_val_scaled, y_val, epochs=150, lr=1e-3
    )
    cnn = _train_base_model(
        CNN1D_DR_Model(input_dim), X_train_scaled, y_train, X_val_scaled, y_val, epochs=150, lr=1e-3
    )
    lstm = _train_base_model(
        LSTM_DR_Model(input_dim), X_train_scaled, y_train, X_val_scaled, y_val, epochs=180, lr=3e-3
    )
    ensemble = _train_ensemble((ann, cnn, lstm), X_val_scaled, y_val)

    results = evaluate_all_models(ann, cnn, lstm, ensemble, X_test_scaled, y_test)

    for save_dir in SAVED_MODELS_DIRS:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(ann.state_dict(), os.path.join(save_dir, "ann_best_model.pth"))
        torch.save(cnn.state_dict(), os.path.join(save_dir, "cnn1d_best_model.pth"))
        torch.save(lstm.state_dict(), os.path.join(save_dir, "lstm_best_model.pth"))
        torch.save(ensemble.state_dict(), os.path.join(save_dir, "ensemble_model.pth"))
        with open(os.path.join(save_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        with open(os.path.join(save_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    metrics = train_and_save()
    print("\n=== Test Set Evaluation (all models) ===")
    for name, m in metrics.items():
        print(
            f"{name:10s} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} "
            f"| Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | AUC: {m['auc']:.4f}"
        )
