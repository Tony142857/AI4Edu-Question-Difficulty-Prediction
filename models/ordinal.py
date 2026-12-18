# -*- coding: utf-8 -*-
"""Ordinal regression helpers (CORAL-style cumulative binary decomposition)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def coral_targets(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer labels in [0, K-1] to K-1 cumulative binary targets.

    For label ``y``: target_j = 1 if y > j else 0, for j = 0 .. K-2.
    """
    labels = labels.long().view(-1, 1)
    levels = torch.arange(max(1, num_classes - 1), device=labels.device).view(1, -1)
    return (labels > levels).to(torch.float32)


class CoralLoss(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = int(num_classes)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        targets = coral_targets(labels, self.num_classes).to(logits.device)
        return self.bce(logits, targets)


def coral_predict(logits: torch.Tensor) -> torch.Tensor:
    """Predict integer level: number of cumulative probabilities above 0.5."""
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1).long()


def coral_probs_from_boundary(boundary) -> np.ndarray:
    """Derive class probabilities from cumulative boundary probabilities.

    ``boundary`` has shape (N, K-1) with entries P(y > k).  Values are made
    non-increasing via cumulative minimum, differenced into class probabilities
    and renormalized.  Accepts a torch tensor or any array-like object.
    """
    if isinstance(boundary, torch.Tensor):
        cum = boundary.detach().cpu().numpy()
    else:
        cum = np.asarray(boundary)
    cum = cum.astype(np.float64)
    if cum.ndim == 1:
        cum = cum.reshape(1, -1)
    n, k_minus_1 = cum.shape
    k = k_minus_1 + 1
    if k_minus_1 < 1:
        return np.ones((n, max(1, k)), dtype=np.float64)
    cum = np.clip(cum, 0.0, 1.0)
    cum = np.minimum.accumulate(cum, axis=1)
    probs = np.zeros((n, k), dtype=np.float64)
    probs[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, k - 1):
        probs[:, j] = cum[:, j - 1] - cum[:, j]
    probs[:, k - 1] = cum[:, k - 2]
    probs = np.clip(probs, 0.0, None)
    row_sum = probs.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] <= 1e-12
    if np.any(bad):
        probs[bad] = 1.0 / k
        row_sum = probs.sum(axis=1, keepdims=True)
    probs = probs / row_sum
    return probs


def coral_probs_np(logits, num_classes: Optional[int] = None) -> np.ndarray:
    """Approximate class probabilities from CORAL logits for display/ensembling.

    P(y > k) = sigmoid(logit_k) is made non-increasing via cumulative minimum,
    then differenced into class probabilities and renormalized.
    """
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().cpu().numpy()
    else:
        arr = np.asarray(logits)
    arr = arr.astype(np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n, k_minus_1 = arr.shape
    k = num_classes if num_classes is not None else k_minus_1 + 1
    if k - 1 != k_minus_1:
        # Infer K from logits when num_classes is omitted/inconsistent.
        k = k_minus_1 + 1
    cum = 1.0 / (1.0 + np.exp(-np.clip(arr, -60, 60)))  # (N, K-1)
    probs = coral_probs_from_boundary(cum)
    if probs.shape[1] != k:
        k = probs.shape[1]
    return probs
