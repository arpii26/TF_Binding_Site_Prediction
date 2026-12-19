"""DeepSEA (Zhou & Troyanskaya, Nature Methods 2015) adapted to the 495-target v2 grid.

Architecture (unchanged except for the output layer):
    Conv1d(4->320, k=8)  -> ReLU -> MaxPool(4) -> Dropout(0.2)
    Conv1d(320->480, k=8) -> ReLU -> MaxPool(4) -> Dropout(0.2)
    Conv1d(480->960, k=8) -> ReLU -> Dropout(0.5)
    Flatten (960 x 53 = 50,880) -> Linear(925) -> ReLU
    Linear(925 -> 495)   [was 919]  -> raw logits (sigmoid applied outside the model)

Input: (B, 4, 1000) one-hot, channel order A, C, G, T (matches the HDF5 X layout).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSEA(nn.Module):
    def __init__(
        self,
        n_targets: int = 495,
        seq_len: int = 1000,
        conv_channels: Sequence[int] = (320, 480, 960),
        kernel_size: int = 8,
        pool_size: int = 4,
        dropouts: Sequence[float] = (0.2, 0.2, 0.5),
        fc_units: int = 925,
    ):
        super().__init__()
        c1, c2, c3 = conv_channels
        self.conv1 = nn.Conv1d(4, c1, kernel_size)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size)
        self.conv3 = nn.Conv1d(c2, c3, kernel_size)
        self.pool = nn.MaxPool1d(pool_size, pool_size)
        self.drop1 = nn.Dropout(dropouts[0])
        self.drop2 = nn.Dropout(dropouts[1])
        self.drop3 = nn.Dropout(dropouts[2])
        length = seq_len - kernel_size + 1
        length = length // pool_size - kernel_size + 1
        length = length // pool_size - kernel_size + 1
        if length <= 0:
            raise ValueError("sequence too short for this architecture")
        self.flat_dim = c3 * length
        self.fc = nn.Linear(self.flat_dim, fc_units)
        self.out = nn.Linear(fc_units, n_targets)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        x = self.drop1(self.pool(F.relu(self.conv1(x))))
        x = self.drop2(self.pool(F.relu(self.conv2(x))))
        x = self.drop3(F.relu(self.conv3(x)))
        h = F.relu(self.fc(x.flatten(1)))
        logits = self.out(h)
        return (logits, h) if return_hidden else logits

    def weight_layers(self):
        return [self.conv1, self.conv2, self.conv3, self.fc, self.out]

    @torch.no_grad()
    def apply_max_norm(self, max_norm: float) -> None:
        """Max-norm constraint: rescale each output unit's incoming weight vector to L2 <= max_norm."""
        for layer in self.weight_layers():
            w = layer.weight
            w2 = w.view(w.size(0), -1)
            w2.copy_(torch.renorm(w2, p=2, dim=0, maxnorm=max_norm))


def build_deepsea(model_cfg: dict) -> DeepSEA:
    return DeepSEA(
        n_targets=model_cfg.get("n_targets", 495),
        seq_len=model_cfg.get("seq_len", 1000),
        conv_channels=tuple(model_cfg.get("conv_channels", (320, 480, 960))),
        kernel_size=model_cfg.get("kernel_size", 8),
        pool_size=model_cfg.get("pool_size", 4),
        dropouts=tuple(model_cfg.get("dropouts", (0.2, 0.2, 0.5))),
        fc_units=model_cfg.get("fc_units", 925),
    )
