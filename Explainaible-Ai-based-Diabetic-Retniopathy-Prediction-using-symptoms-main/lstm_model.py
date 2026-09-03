# ============================================================
# LSTM Model - PyTorch
# Diabetic Retinopathy Prediction using Symptoms
# Phase 2: Model Development
# ============================================================

import torch
import torch.nn as nn


class LSTM_DR_Model(nn.Module):
    """
    LSTM-based model for Diabetic Retinopathy Prediction
    """

    def __init__(self, input_features, hidden_size=64, num_layers=1):
        super(LSTM_DR_Model, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # Input: (batch_size, features)
        x = x.unsqueeze(-1)  # (batch_size, features, 1)

        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        out = out[:, -1, :]  # Last time-step
        out = self.dropout(out)

        out = torch.sigmoid(self.fc(out))
        return out


# ============================================================
# Sanity Test
# ============================================================
if __name__ == "__main__":
    print("Running LSTM sanity check...")

    INPUT_FEATURES = 18
    model = LSTM_DR_Model(INPUT_FEATURES)

    print(model)

    dummy_input = torch.randn(4, INPUT_FEATURES)
    output = model(dummy_input)

    print("Forward pass successful!")
    print("Output shape:", output.shape)
