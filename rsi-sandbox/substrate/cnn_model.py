"""
SandboxCNN — Convolutional Neural Network Substrate Model for RSI Sandbox.

Supports dynamic hyperparameter updates (conv channels, FC width, dropout rate).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple


class SandboxCNN(nn.Module):
    """
    Convolutional Neural Network model substrate.
    Architecture: Conv2d -> ReLU -> MaxPool -> Conv2d -> ReLU -> MaxPool -> FC1 -> Dropout -> FC2
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        out_channels_1: int = 16,
        out_channels_2: int = 32,
        fc_hidden: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.out_channels_1 = out_channels_1
        self.out_channels_2 = out_channels_2
        self.fc_hidden = fc_hidden
        self.dropout_rate = dropout

        self.conv1 = nn.Conv2d(in_channels, out_channels_1, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(out_channels_1, out_channels_2, kernel_size=3, padding=1)
        
        # For 28x28 input (MNIST): after two 2x2 pools, spatial size is 7x7
        self.fc1 = nn.Linear(out_channels_2 * 7 * 7, fc_hidden)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape flat 784 tensor to (B, 1, 28, 28) if needed
        if x.dim() == 2 and x.size(1) == 784:
            x = x.view(-1, 1, 28, 28)

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def param_count(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict[str, Any]:
        """Return current architecture configuration dictionary."""
        return {
            "model_type": "cnn",
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "out_channels_1": self.out_channels_1,
            "out_channels_2": self.out_channels_2,
            "fc_hidden": self.fc_hidden,
            "dropout": self.dropout_rate,
            "param_count": self.param_count(),
        }

    def update_dropout(self, new_dropout: float) -> None:
        """Dynamically update dropout probability."""
        self.dropout_rate = max(0.0, min(0.9, new_dropout))
        self.dropout.p = self.dropout_rate
