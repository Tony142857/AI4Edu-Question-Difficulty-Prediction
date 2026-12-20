# -*- coding: utf-8 -*-
"""Model registry."""

from .bilstm_attn import BiLSTMModel
from .features import FEATURE_LABELS_ZH, FEATURE_NAMES, NUM_PSYCH_FEATURES, GatedFeatureFusion
from .ms_attn_net import MultiScaleAttnNet
from .ordinal import (
    BalancedOrdinalLoss,
    CoralLoss,
    DifficultyRegressionLoss,
    OrderedLogitHead,
    compute_ordinal_pos_weights,
    compute_ordinal_sample_class_weights,
    coral_predict,
    coral_probs_np,
    coral_targets,
)

ALL_MODELS = [
    "mean",
    "tfidf_ridge",
    "tfidf_logreg",
    "bilstm",
    "bilstm_attn",
    "ms_attn_net",
    "transformer",
    "qdp_transformer",
]
NEURAL_MODELS = ["bilstm", "bilstm_attn", "ms_attn_net", "transformer", "qdp_transformer"]
BASELINE_MODELS = ["mean", "tfidf_ridge", "tfidf_logreg"]


def build_model(model_name: str, **kwargs):
    if model_name in ("bilstm", "bilstm_attn"):
        kwargs = dict(kwargs)
        kwargs["use_attention"] = model_name == "bilstm_attn"
        return BiLSTMModel(**kwargs)
    if model_name == "ms_attn_net":
        return MultiScaleAttnNet(**kwargs)
    if model_name == "transformer":
        from .transformer_model import TransformerModel

        return TransformerModel(**kwargs)
    if model_name == "qdp_transformer":
        from .qdp_transformer import QDPTransformerModel

        return QDPTransformerModel(**kwargs)
    raise ValueError(f"build_model does not handle '{model_name}'; use the baseline code path.")


__all__ = [
    "ALL_MODELS",
    "NEURAL_MODELS",
    "BASELINE_MODELS",
    "FEATURE_NAMES",
    "FEATURE_LABELS_ZH",
    "NUM_PSYCH_FEATURES",
    "BiLSTMModel",
    "MultiScaleAttnNet",
    "GatedFeatureFusion",
    "OrderedLogitHead",
    "BalancedOrdinalLoss",
    "DifficultyRegressionLoss",
    "compute_ordinal_pos_weights",
    "compute_ordinal_sample_class_weights",
    "CoralLoss",
    "coral_predict",
    "coral_probs_np",
    "coral_targets",
    "build_model",
]
