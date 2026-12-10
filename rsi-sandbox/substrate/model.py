"""
MLP model for the self-modification sandbox.

Architecture: 784 → 128 → 64 → 10
Activation: ReLU
Dropout: Configurable (applied after each hidden layer)

Deliberately kept small (~110K parameters) so hundreds of
experiments can run quickly on a normal laptop CPU.
"""

from typing import Dict, Any
import torch
import torch.nn as nn


class SandboxMLP(nn.Module):
    """
    Small MLP for MNIST classification.

    Args:
        input_size: Input feature dimension (784 for flattened 28x28).
        hidden_1: First hidden layer size.
        hidden_2: Second hidden layer size.
        output_size: Number of output classes.
        dropout: Dropout probability after each hidden layer.
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_1: int = 128,
        hidden_2: int = 64,
        output_size: int = 10,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_1 = hidden_1
        self.hidden_2 = hidden_2
        self.output_size = output_size
        self.dropout_rate = dropout

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input shape: (batch, 784). Output: (batch, 10)."""
        return self.network(x)

    def get_config(self) -> Dict[str, Any]:
        """Return model configuration as a dictionary."""
        return {
            "input_size": self.input_size,
            "hidden_1": self.hidden_1,
            "hidden_2": self.hidden_2,
            "output_size": self.output_size,
            "dropout": self.dropout_rate,
        }

    def param_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def update_dropout(self, new_rate: float) -> None:
        """
        Update dropout rate for all Dropout layers in the network.

        This modifies the model in-place — used by the self-modification
        controller when changing dropout as an action.
        """
        self.dropout_rate = new_rate
        for module in self.network.modules():
            if isinstance(module, nn.Dropout):
                module.p = new_rate


def create_model(config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to create a model from a config dictionary.

    Args:
        config: Dictionary with keys matching SandboxMLP or SandboxCNN constructor args.

    Returns:
        Configured model instance (SandboxMLP or SandboxCNN).
    """
    model_type = config.get("model_type", "mlp").lower()
    if model_type == "cnn":
        from substrate.cnn_model import SandboxCNN
        return SandboxCNN(
            in_channels=config.get("in_channels", 1),
            num_classes=config.get("num_classes", 10),
            out_channels_1=config.get("out_channels_1", 16),
            out_channels_2=config.get("out_channels_2", 32),
            fc_hidden=config.get("fc_hidden", 128),
            dropout=config.get("dropout", 0.2),
        )

    return SandboxMLP(
        input_size=config.get("input_size", 784),
        hidden_1=config.get("hidden_1", 128),
        hidden_2=config.get("hidden_2", 64),
        output_size=config.get("output_size", 10),
        dropout=config.get("dropout", 0.2),
    )
