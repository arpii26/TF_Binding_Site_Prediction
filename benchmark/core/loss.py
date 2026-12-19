"""Unweighted masked binary cross-entropy (Y == -1 never contributes to loss or gradients)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(logits: torch.Tensor, y: torch.Tensor):
    """loss = (BCE_none(logits, y.clamp(min=0)) * (y >= 0)).sum() / (y >= 0).sum().clamp(min=1)

    Returns (loss, bce_sum.detach(), n_valid.detach()) so epoch-level losses can be
    accumulated exactly (weighted by the number of labelled entries).
    """
    logits = logits.float()
    mask = y >= 0
    target = y.clamp(min=0).to(logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = bce * mask.to(bce.dtype)
    bce_sum = bce.sum()
    n_valid = mask.sum()
    loss = bce_sum / n_valid.clamp(min=1).to(bce.dtype)
    return loss, bce_sum.detach(), n_valid.detach()
