# -*- coding: utf-8 -*-
"""Ordinal regression & ranking losses (CORAL, OrderedLogit, Balanced DRPS, Multi-Task Rank Loss)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
        return self.bce(logits.float(), targets)


def compute_ordinal_pos_weights(labels: Sequence[int], num_classes: int, max_weight: float = 4.0) -> torch.Tensor:
    """Compute per-boundary positive class weights ``(neg / pos)`` clamped to ``[0.5, max_weight]``."""
    arr = np.asarray(list(labels), dtype=np.int64)
    k_minus_1 = max(1, int(num_classes) - 1)
    if arr.size == 0:
        return torch.ones(k_minus_1, dtype=torch.float32)
    weights = []
    for j in range(k_minus_1):
        pos = float(np.sum(arr > j))
        neg = float(np.sum(arr <= j))
        if pos <= 0 or neg <= 0:
            w = 1.0
        else:
            w = float(np.clip(neg / pos, 0.5, max_weight))
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)


def compute_ordinal_sample_class_weights(
    labels: Sequence[int],
    num_classes: int,
    power: float = 0.5,
    min_weight: float = 0.75,
    max_weight: float = 1.5,
) -> torch.Tensor:
    """Compute mild, unskewed per-class sample weights normalized to mean 1.0.

    Unlike boundary ``pos_weight = neg / pos``, sample-level weights keep the
    Bayes-optimal cumulative probability threshold unbiased at 0.5 while gently
    upweighting rarer difficulty classes (and equal exactly 1.0 on balanced data).
    """
    k = max(1, int(num_classes))
    arr = np.asarray(list(labels), dtype=np.int64)
    if arr.size == 0:
        return torch.ones(k, dtype=torch.float32)
    counts = np.bincount(np.clip(arr, 0, k - 1), minlength=k).astype(np.float64)
    present = counts > 0
    if not np.any(present):
        return torch.ones(k, dtype=torch.float32)
    total = float(counts.sum())
    raw = np.ones(k, dtype=np.float64)
    raw[present] = (total / (float(np.sum(present)) * counts[present])) ** float(power)
    raw = np.clip(raw, float(min_weight), float(max_weight))
    mean_present = float(np.mean(raw[present]))
    if mean_present > 0:
        raw[present] = raw[present] / mean_present
    raw = np.clip(raw, float(min_weight), float(max_weight))
    return torch.tensor(raw, dtype=torch.float32)


class OrderedLogitHead(nn.Module):
    """Rank-consistent ordinal head with strictly increasing learnable cutpoints.

    Guarantees ``logit_0 >= logit_1 >= ... >= logit_{K-2}`` so cumulative
    probabilities ``P(y > j) = sigmoid(s(x) - tau_j)`` are strictly monotonic.
    Also incorporates Multi-Sample Dropout (MSD) for stronger generalization.
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        dropout: float = 0.2,
        num_msd: int = 5,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.num_boundaries = max(1, self.num_classes - 1)
        self.num_msd = max(1, int(num_msd))

        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.num_msd)])
        self.proj = nn.Linear(self.in_dim, 1, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)

        # Parameterize strictly ordered cutpoints: tau_0 = first_cutpoint,
        # tau_j = tau_{j-1} + softplus(delta_{j-1}) + 1e-4
        # With delta_j = 0, softplus(0) = ln(2), so center cutpoints around 0.0.
        init_first = -0.5 * math.log(2.0) * max(0, self.num_boundaries - 1)
        self.first_cutpoint = nn.Parameter(torch.tensor(float(init_first), dtype=torch.float32))
        if self.num_boundaries > 1:
            self.cutpoint_deltas = nn.Parameter(torch.zeros(self.num_boundaries - 1, dtype=torch.float32))
        else:
            self.register_parameter("cutpoint_deltas", None)

    def get_cutpoints(self) -> torch.Tensor:
        tau0 = self.first_cutpoint.view(1)
        if self.cutpoint_deltas is None:
            return tau0
        deltas = F.softplus(self.cutpoint_deltas) + 1e-4
        rest = tau0 + torch.cumsum(deltas, dim=0)
        return torch.cat([tau0, rest], dim=0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if self.training and self.num_msd > 1:
            scores = sum(self.proj(dp(feat)) for dp in self.dropouts) / float(self.num_msd)
        else:
            scores = self.proj(feat)
        cutpoints = self.get_cutpoints().to(device=scores.device, dtype=scores.dtype)
        return scores - cutpoints.unsqueeze(0)


class BalancedOrdinalLoss(nn.Module):
    """Balanced cumulative BCE + Soft Discrete Ranked Probability Score (DRPS).

    Inspired by Balanced DRPS / OrderedLogitNN (Thuy et al., 2025): penalizes
    distant ordinal errors quadratically while gently reweighting rare classes
    without shifting the cumulative 0.5 decision threshold when ``class_weight``
    is supplied. ``pos_weight`` is retained for backward compatibility.
    """

    def __init__(
        self,
        num_classes: int,
        pos_weight: Optional[torch.Tensor] = None,
        class_weight: Optional[torch.Tensor] = None,
        drps_weight: float = 0.3,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.drps_weight = float(drps_weight)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float().clone())
        else:
            self.register_buffer("pos_weight", None)
        if class_weight is not None:
            self.register_buffer("class_weight", class_weight.float().clone())
        else:
            self.register_buffer("class_weight", None)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        labels_l = labels.long().to(logits_f.device)
        targets = coral_targets(labels_l, self.num_classes).to(logits_f.device)
        pw = self.pos_weight.to(logits_f.device) if self.pos_weight is not None else None
        if self.class_weight is not None:
            cw = self.class_weight.to(logits_f.device)[labels_l.clamp(0, self.num_classes - 1)]
            w_sum = cw.sum().clamp(min=1e-8)
            bce_per = F.binary_cross_entropy_with_logits(
                logits_f, targets, pos_weight=pw, reduction="none"
            ).mean(dim=1)
            bce = (bce_per * cw).sum() / w_sum
            if self.drps_weight <= 0.0:
                return bce
            probs = torch.sigmoid(logits_f)
            drps_per = ((probs - targets) ** 2).mean(dim=1)
            drps = (drps_per * cw).sum() / w_sum
            return bce + self.drps_weight * drps

        bce = F.binary_cross_entropy_with_logits(logits_f, targets, pos_weight=pw)
        if self.drps_weight <= 0.0:
            return bce
        probs = torch.sigmoid(logits_f)
        drps = F.mse_loss(probs, targets)
        return bce + self.drps_weight * drps


class DifficultyRegressionLoss(nn.Module):
    """Composite calibrated regression + differentiable Pearson & Pairwise Ranking loss."""

    def __init__(
        self,
        reg_loss: str = "mse",
        rank_loss_weight: float = 0.25,
        pair_margin: float = 0.03,
    ):
        super().__init__()
        self.reg_loss = reg_loss
        self.rank_loss_weight = float(rank_loss_weight)
        self.pair_margin = float(pair_margin)
        if reg_loss == "mse":
            self.point_loss = nn.MSELoss()
        elif reg_loss == "huber":
            self.point_loss = nn.SmoothL1Loss(beta=0.08)
        elif reg_loss == "bce":
            self.point_loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported reg_loss: {reg_loss}")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.view(-1).float()
        y = targets.view(-1).float()
        preds = torch.sigmoid(logits_f)
        if self.reg_loss == "bce":
            base = self.point_loss(logits_f, y)
        else:
            base = self.point_loss(preds, y)

        if self.rank_loss_weight <= 0.0 or y.numel() < 3:
            return base

        # Differentiable Pearson correlation loss
        y_centered = y - y.mean()
        p_centered = preds - preds.mean()
        y_var = torch.sum(y_centered * y_centered)
        p_var = torch.sum(p_centered * p_centered)
        if float(y_var.detach()) > 1e-8 and float(p_var.detach()) > 1e-8:
            corr = torch.sum(y_centered * p_centered) / torch.sqrt(y_var * p_var + 1e-8)
            pearson_loss = 1.0 - corr.clamp(-1.0, 1.0)
        else:
            pearson_loss = logits_f.new_tensor(0.0)

        # Pairwise ordering loss on pairs with non-trivial target difference
        dy = y.unsqueeze(1) - y.unsqueeze(0)
        dp = preds.unsqueeze(1) - preds.unsqueeze(0)
        valid = dy > self.pair_margin
        if bool(valid.any()):
            pair_loss = F.smooth_l1_loss(dp[valid], dy[valid], beta=0.05) + 0.5 * F.relu(
                0.5 * self.pair_margin - dp[valid]
            ).mean()
        else:
            pair_loss = logits_f.new_tensor(0.0)

        return base + self.rank_loss_weight * (0.5 * pearson_loss + 0.5 * pair_loss)


def coral_predict(logits: torch.Tensor) -> torch.Tensor:
    """Predict integer level: number of cumulative probabilities above 0.5."""
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1).long()


def coral_probs_from_boundary(boundary) -> np.ndarray:
    """Derive class probabilities from cumulative boundary probabilities.

    ``boundary`` has shape (N, K-1) with entries P(y > k). Values are made
    non-increasing via cumulative minimum, differenced into class probabilities
    and renormalized. Accepts a torch tensor or any array-like object.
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
    """Approximate class probabilities from CORAL / OrderedLogit logits."""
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
        k = k_minus_1 + 1
    cum = 1.0 / (1.0 + np.exp(-np.clip(arr, -60, 60)))
    probs = coral_probs_from_boundary(cum)
    if probs.shape[1] != k:
        k = probs.shape[1]
    return probs
