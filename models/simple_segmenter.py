"""
Simple MLP-based Point Cloud Segmenter

For Phase 1 PoC - a basic model to test RMPU safety mechanisms.
Phase 2 will use Point Transformer backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplePointSegmenter(nn.Module):
    """Simple MLP for point cloud segmentation."""

    def __init__(self, input_dim: int = 3, hidden_dim: int = 64,
                 num_classes: int = 3):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Simple MLP architecture
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (N, 3) tensor of xyz coordinates

        Returns:
            logits: (N, num_classes) tensor of class logits
        """
        return self.mlp(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class probabilities.

        Args:
            x: (N, 3) tensor of xyz coordinates

        Returns:
            probs: (N, num_classes) tensor of class probabilities
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class labels.

        Args:
            x: (N, 3) tensor of xyz coordinates

        Returns:
            labels: (N,) tensor of predicted class labels
        """
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=-1)


def initialize_model(config: dict, device: str = 'cpu') -> SimplePointSegmenter:
    """Initialize model with random weights."""
    model = SimplePointSegmenter(
        input_dim=config['input_dim'],
        hidden_dim=config['hidden_dim'],
        num_classes=config['num_classes']
    )
    model.to(device)
    return model


if __name__ == "__main__":
    # Test model
    model = SimplePointSegmenter(input_dim=3, hidden_dim=64, num_classes=3)

    # Test forward pass
    x = torch.randn(100, 3)
    logits = model(x)
    probs = model.predict_proba(x)
    preds = model.predict(x)

    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Probs shape: {probs.shape}")
    print(f"Preds shape: {preds.shape}")
    print(f"Probs sum (should be ~1): {probs[0].sum():.4f}")
