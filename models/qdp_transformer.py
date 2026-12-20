# -*- coding: utf-8 -*-
"""Flagship Transformer QDP wrapper: Multi-Layer Pooling + Attention + Psychometric Fusion + LLRD."""

from __future__ import annotations

import re
import warnings
from typing import Dict, List, Optional

import utils as _utils  # noqa: F401,E402

import torch
import torch.nn as nn

from .features import NUM_PSYCH_FEATURES, GatedFeatureFusion
from .ordinal import OrderedLogitHead
from .transformer_model import load_pretrained_encoder

_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layer|layers|block)\.(\d+)\.")


class QDPTransformerModel(nn.Module):
    """Flagship Transformer model tailored for Question Difficulty Prediction.

    Upgrades plain ``TransformerModel`` with:
    1. Weighted Multi-Layer Pooling across the top ``num_pool_layers`` Transformer layers;
    2. Masked Additive Self-Attention + Mean Pooling (and stores token attention weights);
    3. Gated Psychometric-Linguistic Feature Fusion (full-text complexity & distractor signals);
    4. Multi-Sample Dropout (5 masks) + OrderedLogit / Multi-Task auxiliary ordinal head;
    5. Layer-wise Learning Rate Decay (LLRD) parameter grouping helper.
    """

    def __init__(
        self,
        encoder_name: str,
        num_classes: int = 3,
        task: str = "classification",
        dropout: float = 0.1,
        num_features: int = NUM_PSYCH_FEATURES,
        use_psych_features: bool = True,
        aux_ordinal: bool = True,
        num_msd: int = 5,
        num_pool_layers: int = 4,
        grad_checkpointing: bool = False,
        residual_pool: bool = False,
    ):
        super().__init__()
        if task not in {"regression", "classification", "ordinal"}:
            raise ValueError(f"Unsupported task: {task}")
        self.encoder_name = encoder_name
        self.task = task
        self.num_classes = int(num_classes)
        self.use_psych_features = bool(use_psych_features and num_features > 0)
        self.num_features = int(num_features) if self.use_psych_features else 0
        self.aux_ordinal = bool(aux_ordinal and task == "regression" and self.num_classes > 1)
        self.num_msd = max(1, int(num_msd))
        self.num_pool_layers = max(1, int(num_pool_layers))
        self.residual_pool = bool(residual_pool)
        self.output_dim = (
            1
            if task == "regression"
            else (self.num_classes if task == "classification" else max(1, self.num_classes - 1))
        )

        self.encoder = load_pretrained_encoder(encoder_name)

        cfg = self.encoder.config
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False
        if grad_checkpointing:
            if hasattr(self.encoder, "activation_checkpointing_enable"):
                try:
                    self.encoder.activation_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.encoder.activation_checkpointing_enable()
            elif hasattr(self.encoder, "gradient_checkpointing_enable"):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r".*gradient_checkpointing_enable.*deprecated.*",
                        category=FutureWarning,
                    )
                    try:
                        self.encoder.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        self.encoder.gradient_checkpointing_enable()

        hidden = (
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "dim", None)
            or getattr(cfg, "n_embd", None)
        )
        if hidden is None:
            raise ValueError(f"Cannot infer hidden size for encoder {encoder_name}")
        self.hidden_size = int(hidden)
        self.num_hidden_layers = int(
            getattr(cfg, "num_hidden_layers", None)
            or getattr(cfg, "n_layers", None)
            or getattr(cfg, "num_layers", 12)
        )

        if self.num_pool_layers > 1:
            init_lw = torch.linspace(-0.6, 0.6, self.num_pool_layers, dtype=torch.float32)
        else:
            init_lw = torch.zeros(1, dtype=torch.float32)
        self.layer_weights = nn.Parameter(init_lw)
        attn_hidden = max(64, self.hidden_size // 2)
        self.attn = nn.Sequential(
            nn.Linear(self.hidden_size, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self.pool_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )

        if self.use_psych_features:
            self.psych_fusion: Optional[GatedFeatureFusion] = GatedFeatureFusion(
                text_dim=self.hidden_size,
                num_features=self.num_features,
                out_dim=self.hidden_size,
                dropout=max(0.1, min(0.3, dropout * 2.0)),
            )
        else:
            self.psych_fusion = None

        self.ms_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.num_msd)])
        if task == "ordinal":
            self.ordinal_head: Optional[OrderedLogitHead] = OrderedLogitHead(
                in_dim=self.hidden_size,
                num_classes=self.num_classes,
                dropout=dropout,
                num_msd=self.num_msd,
            )
            self.primary_linear: Optional[nn.Linear] = None
            self.aux_head: Optional[OrderedLogitHead] = None
        else:
            self.ordinal_head = None
            self.primary_linear = nn.Linear(self.hidden_size, self.output_dim)
            self.aux_head = (
                OrderedLogitHead(
                    in_dim=self.hidden_size,
                    num_classes=self.num_classes,
                    dropout=dropout,
                    num_msd=self.num_msd,
                )
                if self.aux_ordinal
                else None
            )

        self.last_attn_weights: Optional[torch.Tensor] = None
        self.last_aux_logits: Optional[torch.Tensor] = None
        self._init_head_weights()

    def _init_head_weights(self) -> None:
        for mod in [self.attn, self.pool_proj, self.primary_linear]:
            if mod is None:
                continue
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _pool_hidden_states(self, outputs) -> torch.Tensor:
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states and len(hidden_states) >= 2:
            # Exclude input embeddings (index 0) when transformer layers are available
            candidates = hidden_states[1:]
            k = min(self.num_pool_layers, len(candidates))
            selected = candidates[-k:]
            w = torch.softmax(self.layer_weights[:k].float(), dim=0)
            stacked = torch.stack([h.float() for h in selected], dim=0)  # (K, B, T, H)
            pooled = torch.sum(stacked * w.view(k, 1, 1, 1), dim=0)
            return pooled.to(selected[-1].dtype)
        return outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "output_hidden_states": True}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        try:
            outputs = self.encoder(**kwargs)
        except TypeError:
            kwargs.pop("output_hidden_states", None)
            outputs = self.encoder(**kwargs)

        hidden = self._pool_hidden_states(outputs)
        if attention_mask is None:
            mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
        else:
            mask = attention_mask.bool()
        mask_f = mask.unsqueeze(-1).to(hidden.dtype)
        hidden_valid = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        mean_pool = hidden_valid.sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        # Float32 masked attention pooling with safe constant for AMP/DeBERTa stability & visualization
        scores = self.attn(hidden_valid).squeeze(-1).float()
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1)
        self.last_attn_weights = weights.detach()
        attn_ctx = torch.bmm(weights.to(hidden_valid.dtype).unsqueeze(1), hidden_valid).squeeze(1)

        pooled_delta = self.pool_proj(torch.cat([attn_ctx, mean_pool], dim=-1))
        if self.residual_pool:
            repr_vec = 0.5 * (attn_ctx + mean_pool) + 0.5 * pooled_delta
        else:
            repr_vec = pooled_delta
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

    def get_llrd_param_groups(
        self,
        base_lr: float,
        weight_decay: float,
        llrd: float = 0.9,
        head_lr_mult: float = 5.0,
    ) -> List[dict]:
        """Build AdamW parameter groups with Layer-wise Learning Rate Decay (LLRD)."""
        no_decay_terms = ("bias", "layernorm", "layer_norm", "cutpoint", "layer_weights")
        groups: Dict[tuple, List[nn.Parameter]] = {}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            wd = 0.0 if any(nd in lname for nd in no_decay_terms) else float(weight_decay)

            if not name.startswith("encoder."):
                lr = float(base_lr) * float(head_lr_mult)
            else:
                m = _LAYER_IDX_RE.search(name)
                if m:
                    layer_idx = int(m.group(1))
                    exponent = max(0, self.num_hidden_layers - 1 - layer_idx)
                    lr = float(base_lr) * (float(llrd) ** exponent)
                elif "embeddings" in lname:
                    lr = float(base_lr) * (float(llrd) ** self.num_hidden_layers)
                else:
                    lr = float(base_lr)

            key = (round(lr, 12), round(wd, 12))
            groups.setdefault(key, []).append(param)

        return [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in groups.items()
            if params
        ]
