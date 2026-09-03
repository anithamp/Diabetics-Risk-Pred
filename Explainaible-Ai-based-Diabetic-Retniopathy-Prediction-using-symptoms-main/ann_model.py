# ============================================================
# Artificial Neural Network (ANN) - PyTorch
# Diabetic Retinopathy Prediction using Symptoms
# Phase 2: Model Development
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class ANN_DR_Model(nn.Module):
    """
    Fully Connected Artificial Neural Network for
    Diabetic Retinopathy Prediction
    """

    def __init__(self, input_dim: int):
        super(ANN_DR_Model, self).__init__()

        # -------------------------------
        # Hidden Layers
        # -------------------------------
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(p=0.3)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.drop2 = nn.Dropout(p=0.3)

        self.fc3 = nn.Linear(32, 16)
        self.drop3 = nn.Dropout(p=0.2)

        # -------------------------------
        # Output Layer
        # -------------------------------
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.drop1(x)

        x = F.relu(self.bn2(self.fc2(x)))
        x = self.drop2(x)

        x = F.relu(self.fc3(x))
        x = self.drop3(x)

        x = torch.sigmoid(self.out(x))
        return x


# ============================================================
# Sanity Test (Run file directly to test model)
# ============================================================
if __name__ == "__main__":
    print("Running ANN sanity check...")

    INPUT_DIM = 18  # Debrecen dataset has 18 features
    model = ANN_DR_Model(INPUT_DIM)

    print("\nModel architecture:\n")
    print(model)

    # Dummy input: batch_size = 4, features = 18
    dummy_input = torch.randn(4, INPUT_DIM)

    # Forward pass
    output = model(dummy_input)

    print("\nForward pass successful!")
    print("Output shape:", output.shape)
