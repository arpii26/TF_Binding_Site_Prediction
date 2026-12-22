"""DanQ (Quang & Xie, NAR 2016) adapted to the 495-target v2 grid.

PyTorch reimplementation of the architecture in uci-cbcl/DanQ (DanQ_train.py).
Architecture (unchanged except for the output layer):
    Conv1d(4->320, k=26) -> ReLU -> MaxPool(13, stride 13) -> Dropout(0.2)
    BiLSTM(320 -> 320 per direction, full output sequence) -> Dropout(0.5)
    Flatten (75 x 640 = 48,000) -> Linear(925) -> ReLU
    Linear(925 -> 495)   [was 919]  -> raw logits (sigmoid applied outside the model)

Input: (B, 4, 1000) one-hot, channel order A, C, G, T (matches the HDF5 X layout),
identical to the tensor DeepSEA consumes.

Deviations from the original Keras/Theano implementation are listed in the module
docstring of this file's companion config (configs/danq_adam.json) and in DEVIATIONS below.

DEVIATIONS (for the methods section):
  1. Output layer is 495 units instead of 919, and returns raw logits: the original
     applied a sigmoid, but core/loss.py uses binary_cross_entropy_with_logits.
  2. Trained on the shared optimisation budget (Adam, lr 1e-3 with 1/(1+5e-5*t) decay,
     batch 256, masked BCE, early stopping on masked val macro AUPRC) rather than DanQ's
     original RMSprop + plain BCE + val-loss checkpointing.
  3. Regularisation is per-architecture, not shared: DanQ's published setup used neither
     max-norm nor an activity L1 penalty, so both are disabled in danq_adam.json
     (max_norm: null, l1_hidden: 0) while DeepSEA keeps its own. DanQ's own dropout
     (0.2 after pooling, 0.5 after the BiLSTM) is retained. apply_max_norm() is still
     implemented for interface parity with DeepSEA, but the trainer never calls it under
     this config; were it enabled, it would cover conv1/fc/out only, since renorming
     gate-stacked LSTM weight matrices has no counterpart in either paper.
  4. Initialisation is PyTorch's default (Kaiming-uniform for conv/linear, uniform
     +/-1/sqrt(hidden) for the LSTM); Keras 0.2.0 defaulted to Glorot-uniform for the
     conv/dense layers and orthogonal recurrent weights.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DanQ(nn.Module):
    def __init__(
        self,
        n_targets: int = 495,
        seq_len: int = 1000,
        conv_filters: int = 320,
        kernel_size: int = 26,
        pool_size: int = 13,
        lstm_hidden: int = 320,
        dropouts: Sequence[float] = (0.2, 0.5),
        fc_units: int = 925,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(4, conv_filters, kernel_size)
        self.pool = nn.MaxPool1d(pool_size, pool_size)
        self.drop1 = nn.Dropout(dropouts[0])
        self.lstm = nn.LSTM(conv_filters, lstm_hidden, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(dropouts[1])
        length = (seq_len - kernel_size + 1) // pool_size
        if length <= 0:
            raise ValueError("sequence too short for this architecture")
        self.flat_dim = length * 2 * lstm_hidden
        self.fc = nn.Linear(self.flat_dim, fc_units)
        self.out = nn.Linear(fc_units, n_targets)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        x = self.drop1(self.pool(F.relu(self.conv1(x))))
        x = x.permute(0, 2, 1)                 # (B, C, L) -> (B, L, C) for batch_first LSTM
        x, _ = self.lstm(x)                    # full output sequence, (B, L, 2*hidden)
        x = self.drop2(x)
        h = F.relu(self.fc(x.flatten(1)))
        logits = self.out(h)
        return (logits, h) if return_hidden else logits

    def weight_layers(self):
        """Layers the max-norm constraint applies to (LSTM weights are left alone; see DEVIATIONS)."""
        return [self.conv1, self.fc, self.out]

    @torch.no_grad()
    def apply_max_norm(self, max_norm: float) -> None:
        """Max-norm constraint: rescale each output unit's incoming weight vector to L2 <= max_norm."""
        for layer in self.weight_layers():
            w = layer.weight
            w2 = w.view(w.size(0), -1)
            w2.copy_(torch.renorm(w2, p=2, dim=0, maxnorm=max_norm))


def build_danq(model_cfg: dict) -> DanQ:
    return DanQ(
        n_targets=model_cfg.get("n_targets", 495),
        seq_len=model_cfg.get("seq_len", 1000),
        conv_filters=model_cfg.get("conv_filters", 320),
        kernel_size=model_cfg.get("kernel_size", 26),
        pool_size=model_cfg.get("pool_size", 13),
        lstm_hidden=model_cfg.get("lstm_hidden", 320),
        dropouts=tuple(model_cfg.get("dropouts", (0.2, 0.5))),
        fc_units=model_cfg.get("fc_units", 925),
    )
