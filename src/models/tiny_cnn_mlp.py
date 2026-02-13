from __future__ import annotations

import torch
import torch.nn as nn


class TinyCNNMLP(nn.Module):
    def __init__(self, feature_bins: int = 256, n_bands: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 24, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, 24, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Flatten(),
            nn.Linear(24 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_bands),
        )
        self.feature_bins = feature_bins
        self.n_bands = n_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, 1, feature_bins]
        return self.net(x)
