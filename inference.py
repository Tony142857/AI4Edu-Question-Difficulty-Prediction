# -*- coding: utf-8 -*-
"""Model discovery and CPU/GPU inference helpers shared by the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from data_pipeline.preprocess import build_input_text
from models import BiLSTMModel, MultiScaleAttnNet, coral_probs_np
from models.features import (
    FeatureScaler,
    extract_psychometric_features_batch,
    feature_vector_to_dict,
)
from utils import (
    ROOT,
    encode_tokens,
    map_scores_to_levels,
    read_json,
    tokenize_text,
    torch_load,
)


def list_model_cards(saved_dir: Optional[Path] = None) -> List[dict]:
    """Scan ``saved_models/`` or ``results/runs/`` for model cards with usable checkpoints."""
    base = Path(saved_dir) if saved_dir else ROOT / "saved_models"
    cards: List[dict] = []
    if not base.exists():
        return cards
    for card_path in sorted(base.rglob("model_card.json")):
        try:
            card = read_json(card_path)
        except Exception:
            continue
        artifact = card.get("artifact")
        if not artifact:
            continue
        artifact_path = card_path.parent / artifact
        if not artifact_path.exists():
            continue
        card = dict(card)
        card["_card_path"] = str(card_path)
        card["_artifact_path"] = str(artifact_path)
        cards.append(card)
    cards.sort(key=lambda c: (c.get("dataset", ""), c.get("model", ""), c.get("task", ""), c.get("seed", 0)))
    return cards


def _merge_subword_attention(tokens: Sequence[str], weights: Sequence[float]) -> List[dict]:
    """Merge WordPiece (``##``), SentencePiece (``▁``), and BPE (``Ġ``) subword attentions."""
    skip_tokens = {"[CLS]", "[PAD]", "<s>", "</s>", "<pad>", "<unk>"}
    sep_tokens = {"[SEP]", "</s>"}
    merged: List[dict] = []

    for tok, w in zip(tokens, weights):
        w = float(w)
        if tok in ("[CLS]", "[PAD]", "<s>", "<pad>"):
            continue
        if tok in sep_tokens:
            if merged and merged[-1]["token"] != "[sep]":
                merged.append({"token": "[sep]", "weight": w})
            continue
        if tok in skip_tokens:
            continue
        if tok.startswith("##"):
            piece = tok[2:]
            if merged and merged[-1]["token"] != "[sep]":
                merged[-1]["token"] += piece
                merged[-1]["weight"] += w
            else:
                merged.append({"token": piece or tok, "weight": w})
        elif tok.startswith("▁") or tok.startswith("Ġ"):
            piece = tok[1:]
            if piece:
                merged.append({"token": piece, "weight": w})
        else:
            # SentencePiece continuation when no leading marker and previous token is ASCII word
            if (
                merged
                and merged[-1]["token"] != "[sep]"
                and tok.isascii()
                and tok.isalnum()
                and merged[-1]["token"].isascii()
                and merged[-1]["token"].isalnum()
            ):
                merged[-1]["token"] += tok
                merged[-1]["weight"] += w
            else:
                merged.append({"token": tok, "weight": w})

    if merged and merged[-1]["token"] == "[sep]":
        merged.pop()
    total = sum(x["weight"] for x in merged)
    if total > 0:
        for x in merged:
            x["weight"] = float(x["weight"] / total)
    return merged


class Predictor:
    """Load a saved neural checkpoint and run inference on raw text inputs."""

    def __init__(self, checkpoint: dict, device: str = "cpu"):
        self.ckpt = checkpoint
        self.config = checkpoint["config"]
        self.device = torch.device(device)
        self.model_name = self.config["model_name"]
        self.dataset = self.config["dataset"]
        self.task = self.config["task"]
        self.input_mode = self.config.get("input_mode", "q")
        self.max_len = int(self.config.get("max_len", 128))
        self.num_classes = int(self.config.get("num_classes", 3))
        self.class_names = list(self.config.get("class_names", [f"class {i}" for i in range(self.num_classes)]))
        self.class_names_zh = list(self.config.get("class_names_zh", self.class_names))
        self.centers = [float(x) for x in self.config.get("class_score_centers", [])]
        self.thresholds = [float(x) for x in self.config.get("label_thresholds", [])]
        self.vocab = checkpoint.get("vocab")
        self.feature_scaler = FeatureScaler.from_dict(checkpoint.get("feature_scaler"))
        self.pad_id = 0
        self.tokenizer_name = self.config.get("tokenizer_name") or self.config.get("encoder_name")
        self.tokenizer = None

        if self.model_name in ("bilstm", "bilstm_attn"):
            kwargs = dict(self.config["model_kwargs"])
            kwargs.setdefault("use_attention", self.model_name == "bilstm_attn")
            self.pad_id = int(kwargs.get("pad_id", 0))
            self.model = BiLSTMModel(**kwargs)
        elif self.model_name == "ms_attn_net":
            kwargs = dict(self.config["model_kwargs"])
            self.pad_id = int(kwargs.get("pad_id", 0))
            self.model = MultiScaleAttnNet(**kwargs)
        elif self.model_name == "transformer":
            from models.transformer_model import TransformerModel, get_tokenizer

            self.model = TransformerModel(**self.config["model_kwargs"])
            self.tokenizer = get_tokenizer(self.tokenizer_name)
        elif self.model_name == "qdp_transformer":
            from models.qdp_transformer import QDPTransformerModel
            from models.transformer_model import get_tokenizer

            kwargs = dict(self.config["model_kwargs"])
            kwargs["grad_checkpointing"] = False
            self.model = QDPTransformerModel(**kwargs)
            self.tokenizer = get_tokenizer(self.tokenizer_name)
        else:
            raise ValueError(f"Predictor does not support model '{self.model_name}'")

        state = checkpoint.get("model_state") or checkpoint.get("state_dict")
        if state is None:
            raise ValueError("Checkpoint does not contain model weights.")
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(cls, checkpoint_path, device: str = "cpu") -> "Predictor":
        ckpt = torch_load(checkpoint_path, map_location="cpu")
        return cls(ckpt, device=device)

    @classmethod
    def from_card(cls, card: dict, device: str = "cpu") -> "Predictor":
        return cls.load(card["_artifact_path"], device=device)

    def build_text(self, question: str, options="", context: str = "") -> str:
        return build_input_text(question, options, context, self.input_mode)

    def _decode(
        self,
        logits: np.ndarray,
        attn_items_list: Optional[List[Optional[List[dict]]]] = None,
        raw_features: Optional[np.ndarray] = None,
    ) -> List[dict]:
        n = logits.shape[0]
        out: List[dict] = []
        for i in range(n):
            row = logits[i]
            attn_items = attn_items_list[i] if attn_items_list is not None else None
            psych_dict = feature_vector_to_dict(raw_features[i]) if raw_features is not None else None
            if self.task == "regression":
                score = float(1.0 / (1.0 + np.exp(-np.clip(row[0], -60, 60))))
                level = int(map_scores_to_levels([score], self.thresholds)[0]) if self.thresholds else 0
                level = min(max(level, 0), self.num_classes - 1)
                probs = None
                boundary = None
                confidence = None
            elif self.task == "classification":
                z = row - np.max(row)
                p = np.exp(z)
                p = p / np.sum(p)
                level = int(np.argmax(p))
                probs = [float(v) for v in p]
                boundary = None
                confidence = float(max(p))
                if len(self.centers) == self.num_classes:
                    score = float(np.dot(p, np.asarray(self.centers)))
                else:
                    score = float(level) / max(1, self.num_classes - 1)
                score = float(min(1.0, max(0.0, score)))
            else:  # ordinal (CORAL / OrderedLogit)
                sig = 1.0 / (1.0 + np.exp(-np.clip(row, -60, 60)))
                level = int(np.sum(sig > 0.5))
                level = min(max(level, 0), self.num_classes - 1)
                probs_arr = coral_probs_np(row.reshape(1, -1), self.num_classes)[0]
                probs = [float(v) for v in probs_arr]
                boundary = [float(v) for v in sig]
                confidence = float(max(probs))
                if len(self.centers) == self.num_classes:
                    score = float(np.dot(probs_arr, np.asarray(self.centers)))
                else:
                    score = float(level) / max(1, self.num_classes - 1)
                score = float(min(1.0, max(0.0, score)))
            out.append(
                {
                    "level": level,
                    "level_name": self.class_names[level] if level < len(self.class_names) else str(level),
                    "level_name_zh": self.class_names_zh[level] if level < len(self.class_names_zh) else str(level),
                    "score": score,
                    "probs": probs,
                    "boundary_probs": boundary,
                    "confidence": confidence,
                    "attention": attn_items,
                    "psych_features": psych_dict,
                    "task": self.task,
                }
            )
        return out

    def _predict_rnn(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        scaled_features: Optional[np.ndarray] = None,
        raw_features: Optional[np.ndarray] = None,
    ) -> List[dict]:
        results: List[dict] = []
        use_feats = bool(getattr(self.model, "use_psych_features", False))
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            token_lists = [tokenize_text(t) for t in chunk]
            ids_list = [encode_tokens(toks, self.vocab, max_len=self.max_len) for toks in token_lists]
            maxlen = max(len(x) for x in ids_list) if ids_list else 1
            input_ids = torch.full((len(ids_list), maxlen), self.pad_id, dtype=torch.long)
            for i, ids in enumerate(ids_list):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask = input_ids.ne(self.pad_id)
            feat_t = None
            if use_feats and scaled_features is not None:
                feat_t = torch.from_numpy(scaled_features[start : start + len(chunk)]).to(self.device)
            with torch.no_grad():
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                if use_feats and hasattr(self.model, "use_psych_features"):
                    logits = self.model(input_ids, attention_mask=attention_mask, features=feat_t)
                else:
                    logits = self.model(input_ids, attention_mask=attention_mask)
                logits_np = logits.detach().cpu().numpy()
                attn_np = None
                if getattr(self.model, "last_attn_weights", None) is not None:
                    attn_np = self.model.last_attn_weights.detach().cpu().numpy()
            attn_items_list = None
            if attn_np is not None:
                attn_items_list = []
                for i, toks in enumerate(token_lists):
                    w = attn_np[i][: len(toks)] if len(attn_np[i]) >= len(toks) else attn_np[i]
                    attn_items_list.append([{"token": t, "weight": float(x)} for t, x in zip(toks, w)])
            raw_slice = raw_features[start : start + len(chunk)] if raw_features is not None else None
            results.extend(self._decode(logits_np, attn_items_list, raw_slice))
        return results

    def _predict_transformer(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
        scaled_features: Optional[np.ndarray] = None,
        raw_features: Optional[np.ndarray] = None,
    ) -> List[dict]:
        results: List[dict] = []
        use_feats = bool(getattr(self.model, "use_psych_features", False))
        for start in range(0, len(texts), batch_size):
            chunk = [str(t) for t in texts[start : start + batch_size]]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids_cpu = enc["input_ids"].long()
            mask_cpu = enc["attention_mask"].long()
            input_ids = input_ids_cpu.to(self.device)
            attention_mask = mask_cpu.to(self.device)
            feat_t = None
            if use_feats and scaled_features is not None:
                feat_t = torch.from_numpy(scaled_features[start : start + len(chunk)]).to(self.device)
            with torch.no_grad():
                if use_feats and hasattr(self.model, "use_psych_features"):
                    logits = self.model(input_ids, attention_mask=attention_mask, features=feat_t)
                else:
                    logits = self.model(input_ids, attention_mask=attention_mask)
                logits_np = logits.detach().cpu().numpy()
                attn_np = None
                if getattr(self.model, "last_attn_weights", None) is not None:
                    attn_np = self.model.last_attn_weights.detach().cpu().numpy()

            attn_items_list = None
            if attn_np is not None:
                attn_items_list = []
                for i in range(len(chunk)):
                    valid_len = int(mask_cpu[i].sum().item())
                    ids_i = input_ids_cpu[i, :valid_len].tolist()
                    toks_i = self.tokenizer.convert_ids_to_tokens(ids_i)
                    w_i = attn_np[i, :valid_len]
                    attn_items_list.append(_merge_subword_attention(toks_i, w_i))
            raw_slice = raw_features[start : start + len(chunk)] if raw_features is not None else None
            results.extend(self._decode(logits_np, attn_items_list, raw_slice))
        return results

    def _prepare_features(
        self,
        questions: Sequence[str],
        options: Sequence,
        contexts: Sequence[str],
    ):
        raw_feats = extract_psychometric_features_batch(
            questions, options, contexts, input_mode=self.input_mode
        )
        if self.feature_scaler is not None:
            scaled_feats = self.feature_scaler.transform(raw_feats)
        else:
            scaled_feats = None
        return scaled_feats, raw_feats

    def predict_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[dict]:
        if not texts:
            return []
        # Heuristically split `[SEP]` segments so psychometric features stay reasonable
        qs, opts, ctxs = [], [], []
        for t in texts:
            parts = [p.strip() for p in str(t).split("[SEP]") if p.strip()]
            q = parts[0] if parts else str(t)
            o = parts[1:-1] if ("c" in self.input_mode and len(parts) >= 3) else (parts[1:] if "o" in self.input_mode and len(parts) >= 2 else [])
            c = parts[-1] if ("c" in self.input_mode and len(parts) >= 2 and (len(parts) >= 3 or "o" not in self.input_mode)) else ""
            qs.append(q)
            opts.append(o)
            ctxs.append(c)
        scaled_feats, raw_feats = self._prepare_features(qs, opts, ctxs)
        if self.model_name in ("bilstm", "bilstm_attn", "ms_attn_net"):
            return self._predict_rnn(texts, batch_size=batch_size, scaled_features=scaled_feats, raw_features=raw_feats)
        return self._predict_transformer(
            texts, batch_size=min(batch_size, 16), scaled_features=scaled_feats, raw_features=raw_feats
        )

    def predict_components(self, questions, options=None, contexts=None, batch_size: int = 32) -> List[dict]:
        n = len(questions)
        if n == 0:
            return []
        options = options if options is not None else [""] * n
        contexts = contexts if contexts is not None else [""] * n
        texts = [self.build_text(q, o, c) for q, o, c in zip(questions, options, contexts)]
        scaled_feats, raw_feats = self._prepare_features(questions, options, contexts)
        if self.model_name in ("bilstm", "bilstm_attn", "ms_attn_net"):
            return self._predict_rnn(texts, batch_size=batch_size, scaled_features=scaled_feats, raw_features=raw_feats)
        return self._predict_transformer(
            texts, batch_size=min(batch_size, 16), scaled_features=scaled_feats, raw_features=raw_feats
        )
