# -*- coding: utf-8 -*-
"""Bi-LSTM models with optional additive self-attention.

This is a modern re-implementation inspired by TARNN / TACNN (Huang et al.,
AAAI 2017; RandolphVI/Question-Difficulty-Prediction) without copying legacy
TensorFlow/PyTorch 1.6 code.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 3,
        task: str = "classification",
        pad_id: int = 0,
        use_attention: bool = True,
        attn_dim: int | None = None,
    ):
        super().__init__()
        if task not in {"regression", "classification", "ordinal"}:
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.num_classes = int(num_classes)
        self.pad_id = int(pad_id)
        self.use_attention = bool(use_attention)
        self.output_dim = (
            1
            if task == "regression"
            else (self.num_classes if task == "classification" else self.num_classes - 1)
        )
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        if self.use_attention:
            attn_dim = attn_dim or hidden_dim
            self.attn = nn.Sequential(
                nn.Linear(hidden_dim * 2, attn_dim),
                nn.Tanh(),
                nn.Linear(attn_dim, 1),
            )
            pooled_dim = hidden_dim * 2 * 3  # attention context + mean + max
        else:
            self.attn = None
            pooled_dim = hidden_dim * 2 * 2  # mean + max
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim),
        )
        self.last_attn_weights = None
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
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if self.attn is not None:
            for module in self.attn.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask=None, lengths=None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        mask = attention_mask.bool()
        emb = self.embedding(input_ids)
        # Pack variable-length sequences so that right-padding zeros never affect
        # the backward LSTM states (training and inference stay consistent).
        seq_lengths = mask.sum(dim=1).clamp(min=1).to(device="cpu", dtype=torch.long)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, seq_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=int(input_ids.size(1))
        )  # (B, T, 2H); padding positions are zero
        mask_f = mask.unsqueeze(-1).to(out.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean = (out * mask_f).sum(dim=1) / denom
        masked_out = out.masked_fill(~mask.unsqueeze(-1), torch.finfo(out.dtype).min)
        maxp = masked_out.max(dim=1).values
        has_token = mask.any(dim=1, keepdim=True)
        maxp = torch.where(has_token, maxp, torch.zeros_like(maxp))

        if self.attn is not None:
            # Compute attention logits/softmax in float32 even under CUDA autocast
            # (float16 cannot represent large mask constants such as -1e9).
            scores = self.attn(out).squeeze(-1).float()  # (B, T) float32
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)
            self.last_attn_weights = weights.detach()
            ctx = torch.bmm(weights.to(out.dtype).unsqueeze(1), out).squeeze(1)
            feat = torch.cat([ctx, mean, maxp], dim=-1)
        else:
            self.last_attn_weights = None
            feat = torch.cat([mean, maxp], dim=-1)
        logits = self.head(feat)
        return logits
