# ============================================================
# CNN-1D Model - PyTorch
# Diabetic Retinopathy Prediction using Symptoms
# Phase 2: Model Development
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D_DR_Model(nn.Module):
    """
    1D Convolutional Neural Network for
    Diabetic Retinopathy Prediction
    """

    def __init__(self, input_features: int):
        super(CNN1D_DR_Model, self).__init__()

        # -------------------------------
        # Convolutional Layers
        # -------------------------------
        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm1d(64)

        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.3)

        # -------------------------------
        # Fully Connected Layers
        # -------------------------------
        conv_output_size = (input_features // 2) * 64

        self.fc1 = nn.Linear(conv_output_size, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # Input shape: (batch_size, features)
        x = x.unsqueeze(1)  # (batch, 1, features)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))

        return x


# ============================================================
# Sanity Test
# ============================================================
if __name__ == "__main__":
    print("Running CNN-1D sanity check...")

    INPUT_FEATURES = 18
    model = CNN1D_DR_Model(INPUT_FEATURES)

    print(model)

    dummy_input = torch.randn(4, INPUT_FEATURES)
    output = model(dummy_input)

    print("Forward pass successful!")
    print("Output shape:", output.shape)
