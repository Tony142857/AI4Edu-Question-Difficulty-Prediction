# -*- coding: utf-8 -*-
"""Transformer encoder (BERT / DistilBERT / RoBERTa family) wrapper."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

# Ensure project-local cache env (HF_HOME etc.) even when this module is imported
# directly without train.py/app.py having imported utils first.  Prevents any
# accidental cache write to the user's home directory.
import utils as _utils  # noqa: F401,E402

import torch
import torch.nn as nn


def get_tokenizer(encoder_name: str):
    """Load a tokenizer, preferring the local cache (works offline after restore)."""
    from transformers import AutoTokenizer

    for use_fast in (True, False):
        try:
            return AutoTokenizer.from_pretrained(
                encoder_name, local_files_only=True, use_fast=use_fast
            )
        except Exception:
            pass
    for use_fast in (True, False):
        try:
            return AutoTokenizer.from_pretrained(encoder_name, use_fast=use_fast)
        except Exception as e:
            last_err = e
    raise last_err


class TransformerModel(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        num_classes: int = 3,
        task: str = "classification",
        dropout: float = 0.1,
    ):
        super().__init__()
        from transformers import AutoModel

        if task not in {"regression", "classification", "ordinal"}:
            raise ValueError(f"Unsupported task: {task}")
        self.encoder_name = encoder_name
        self.task = task
        self.num_classes = int(num_classes)
        self.output_dim = (
            1
            if task == "regression"
            else (self.num_classes if task == "classification" else self.num_classes - 1)
        )
        try:
            # Fast path: use the local project cache without any network round-trip
            # (after the first download, Transformer training works offline too).
            self.encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(encoder_name)
        cfg = self.encoder.config
        hidden = (
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "dim", None)
            or getattr(cfg, "n_embd", None)
        )
        if hidden is None:
            raise ValueError(f"Cannot infer hidden size for encoder {encoder_name}")
        self.hidden_size = int(hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.hidden_size, self.output_dim)

    def forward(self, input_ids, attention_mask=None, lengths=None):
        kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        outputs = self.encoder(**kwargs)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        if attention_mask is None:
            attention_mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=hidden.dtype)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.head(self.dropout(pooled))
        return logits


def tokenize_texts(
    texts: Sequence[str],
    encoder_name: str,
    max_len: int,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-tokenize texts into fixed-length padded tensors."""
    tokenizer = get_tokenizer(encoder_name)
    ids_list: List[torch.Tensor] = []
    mask_list: List[torch.Tensor] = []
    texts = [str(t) for t in texts]
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        ids_list.append(enc["input_ids"].long())
        mask_list.append(enc["attention_mask"].long())
    if not ids_list:
        return torch.zeros((0, max_len), dtype=torch.long), torch.zeros((0, max_len), dtype=torch.long)
    return torch.cat(ids_list, dim=0), torch.cat(mask_list, dim=0)
