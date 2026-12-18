# -*- coding: utf-8 -*-
"""Model registry."""

from .bilstm_attn import BiLSTMModel
from .ordinal import CoralLoss, coral_predict, coral_probs_np, coral_targets

ALL_MODELS = ["mean", "tfidf_ridge", "tfidf_logreg", "bilstm", "bilstm_attn", "transformer"]
NEURAL_MODELS = ["bilstm", "bilstm_attn", "transformer"]
BASELINE_MODELS = ["mean", "tfidf_ridge", "tfidf_logreg"]


def build_model(model_name: str, **kwargs):
    if model_name in ("bilstm", "bilstm_attn"):
        kwargs = dict(kwargs)
        kwargs["use_attention"] = model_name == "bilstm_attn"
        return BiLSTMModel(**kwargs)
    if model_name == "transformer":
        from .transformer_model import TransformerModel

        return TransformerModel(**kwargs)
    raise ValueError(f"build_model does not handle '{model_name}'; use the baseline code path.")


__all__ = [
    "ALL_MODELS",
    "NEURAL_MODELS",
    "BASELINE_MODELS",
    "BiLSTMModel",
    "CoralLoss",
    "coral_predict",
    "coral_probs_np",
    "coral_targets",
    "build_model",
]
