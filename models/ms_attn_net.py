# -*- coding: utf-8 -*-
"""Multi-Scale CNN + Packed Bi-LSTM + Multi-Head Attention + Psychometric Gated Net."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import NUM_PSYCH_FEATURES, GatedFeatureFusion
from .ordinal import OrderedLogitHead


class _MaskedConv1d(nn.Module):
    """Length-preserving 1D convolution with symmetric zero-padding (works for even/odd k)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.pad_left = (self.kernel_size - 1) // 2
        self.pad_right = self.kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=self.kernel_size, padding=0)
        nn.init.xavier_uniform_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

    def forward(self, x_bct: torch.Tensor, mask_b1t: torch.Tensor) -> torch.Tensor:
        # x_bct is already zeroed at padding positions so right-padding length never leaks.
        if self.pad_left or self.pad_right:
            x_bct = F.pad(x_bct, (self.pad_left, self.pad_right), value=0.0)
        out = F.gelu(self.conv(x_bct))
        return out * mask_b1t


class MultiScaleAttnNet(nn.Module):
    """Innovative lightweight educational QDP architecture upgrading Bi-LSTM+Attn/TACNN.

    Combines:
    1. Spatial-dropout token embeddings;
    2. Parallel Multi-Scale 1D CNNs (k=2, 3, 5) + 2-layer Packed Bi-LSTM with gated fusion;
    3. Multi-Head Additive Self-Attention pooling (float32-safe under AMP fp16);
    4. Gated Psychometric-Linguistic Feature Fusion (``models.features``);
    5. Multi-Sample Dropout (5 masks) + OrderedLogit (for ordinal) / Multi-Task aux head (for regression).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 192,
        hidden_dim: int = 160,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 3,
        task: str = "classification",
        pad_id: int = 0,
        num_heads: int = 4,
        attn_dim: Optional[int] = None,
        num_features: int = NUM_PSYCH_FEATURES,
        use_psych_features: bool = True,
        aux_ordinal: bool = True,
        num_msd: int = 5,
        kernels: Tuple[int, ...] = (2, 3, 5),
    ):
        super().__init__()
        if task not in {"regression", "classification", "ordinal"}:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.num_classes = int(num_classes)
        self.pad_id = int(pad_id)
        self.num_heads = max(1, int(num_heads))
        self.use_psych_features = bool(use_psych_features and num_features > 0)
        self.num_features = int(num_features) if self.use_psych_features else 0
        self.aux_ordinal = bool(aux_ordinal and task == "regression" and self.num_classes > 1)
        self.num_msd = max(1, int(num_msd))
        self.output_dim = (
            1
            if task == "regression"
            else (self.num_classes if task == "classification" else max(1, self.num_classes - 1))
        )

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.emb_drop = nn.Dropout(min(0.25, dropout * 0.6))

        seq_dim = hidden_dim * 2
        branch_dim = max(32, seq_dim // len(kernels))
        self.conv_branches = nn.ModuleList([_MaskedConv1d(embed_dim, branch_dim, k) for k in kernels])
        self.conv_proj = nn.Sequential(
            nn.Linear(branch_dim * len(kernels), seq_dim),
            nn.LayerNorm(seq_dim),
            nn.GELU(),
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.lstm_norm = nn.LayerNorm(seq_dim)
        self.seq_gate = nn.Linear(seq_dim * 2, seq_dim)
        self.seq_norm = nn.LayerNorm(seq_dim)

        attn_hidden = attn_dim or hidden_dim
        self.attn = nn.Sequential(
            nn.Linear(seq_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, self.num_heads),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(seq_dim * self.num_heads, seq_dim),
            nn.LayerNorm(seq_dim),
            nn.GELU(),
        )

        pooled_dim = seq_dim * 3  # multi-head attn context + mean + max
        repr_dim = seq_dim
        self.repr_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, repr_dim),
            nn.LayerNorm(repr_dim),
            nn.GELU(),
        )

        if self.use_psych_features:
            self.psych_fusion: Optional[GatedFeatureFusion] = GatedFeatureFusion(
                text_dim=repr_dim,
                num_features=self.num_features,
                out_dim=repr_dim,
                dropout=min(0.3, dropout),
            )
        else:
            self.psych_fusion = None

        self.ms_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.num_msd)])
        if task == "ordinal":
            self.ordinal_head: Optional[OrderedLogitHead] = OrderedLogitHead(
                in_dim=repr_dim, num_classes=self.num_classes, dropout=dropout, num_msd=self.num_msd
            )
            self.primary_linear: Optional[nn.Linear] = None
            self.aux_head: Optional[OrderedLogitHead] = None
        else:
            self.ordinal_head = None
            self.primary_linear = nn.Linear(repr_dim, self.output_dim)
            self.aux_head = (
                OrderedLogitHead(
                    in_dim=repr_dim, num_classes=self.num_classes, dropout=dropout, num_msd=self.num_msd
                )
                if self.aux_ordinal
                else None
            )

        self.last_attn_weights: Optional[torch.Tensor] = None
        self.last_aux_logits: Optional[torch.Tensor] = None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.embedding.weight[self.pad_id].fill_(0.0)
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for module in [self.conv_proj, self.seq_gate, self.attn, self.ctx_proj, self.repr_mlp, self.primary_linear]:
            if module is None:
                continue
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        mask = attention_mask.bool()
        emb = self.emb_drop(self.embedding(input_ids))
        mask_f = mask.unsqueeze(-1).to(emb.dtype)
        emb = emb * mask_f

        # Multi-scale 1D CNN branches (masked & padding-invariant)
        emb_bct = emb.transpose(1, 2)
        mask_b1t = mask_f.transpose(1, 2)
        cnn_branches = [branch(emb_bct, mask_b1t) for branch in self.conv_branches]
        cnn_cat = torch.cat(cnn_branches, dim=1).transpose(1, 2)  # (B, T, 3*branch_dim)
        cnn_repr = self.conv_proj(cnn_cat) * mask_f

        # Packed Bi-LSTM branch
        seq_lengths = mask.sum(dim=1).clamp(min=1).to(device="cpu", dtype=torch.long)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, seq_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=int(input_ids.size(1))
        )
        lstm_repr = self.lstm_norm(lstm_out) * mask_f

        # Gated fusion of sequential & local n-gram features
        seq_gate = torch.sigmoid(self.seq_gate(torch.cat([lstm_repr, cnn_repr], dim=-1)))
        out = self.seq_norm(lstm_repr + seq_gate * cnn_repr) * mask_f

        # Masked mean & max pooling
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_p = out.sum(dim=1) / denom
        masked_out = out.masked_fill(~mask.unsqueeze(-1), torch.finfo(out.dtype).min)
        max_p = masked_out.max(dim=1).values
        has_token = mask.any(dim=1, keepdim=True)
        max_p = torch.where(has_token, max_p, torch.zeros_like(max_p))

        # Multi-head additive self-attention computed in float32 for AMP fp16 safety
        scores = self.attn(out).float()  # (B, T, H)
        scores = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)  # (B, T, H)
        self.last_attn_weights = weights.mean(dim=-1).detach()  # (B, T) float32
        ctx_heads = torch.einsum("bth,btc->bhc", weights.to(out.dtype), out)
        ctx = self.ctx_proj(ctx_heads.reshape(out.size(0), -1))

        repr_vec = self.repr_mlp(torch.cat([ctx, mean_p, max_p], dim=-1))
        if self.psych_fusion is not None:
            repr_vec = self.psych_fusion(repr_vec, features)

        if self.ordinal_head is not None:
            self.last_aux_logits = None
            return self.ordinal_head(repr_vec)

        assert self.primary_linear is not None
        if self.training and self.num_msd > 1:
            logits = sum(self.primary_linear(dp(repr_vec)) for dp in self.ms_dropouts) / float(self.num_msd)
        else:
            logits = self.primary_linear(repr_vec)
        self.last_aux_logits = self.aux_head(repr_vec) if self.aux_head is not None else None
        return logits
