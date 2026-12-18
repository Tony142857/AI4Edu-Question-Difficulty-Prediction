# -*- coding: utf-8 -*-
"""Model discovery and CPU inference helpers shared by the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from data_pipeline.preprocess import build_input_text
from models import BiLSTMModel, coral_probs_np
from utils import (
    ROOT,
    encode_tokens,
    map_scores_to_levels,
    read_json,
    tokenize_text,
    torch_load,
)


def list_model_cards(saved_dir: Optional[Path] = None) -> List[dict]:
    """Scan ``saved_models/`` for model cards with usable checkpoints."""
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
        self.pad_id = 0
        self.tokenizer_name = self.config.get("tokenizer_name") or self.config.get("encoder_name")
        self.tokenizer = None

        if self.model_name in ("bilstm", "bilstm_attn"):
            kwargs = dict(self.config["model_kwargs"])
            # Backward compatibility for earlier demo checkpoints without this key.
            kwargs.setdefault("use_attention", self.model_name == "bilstm_attn")
            self.pad_id = int(kwargs.get("pad_id", 0))
            self.model = BiLSTMModel(**kwargs)
        elif self.model_name == "transformer":
            from models.transformer_model import TransformerModel, get_tokenizer

            self.model = TransformerModel(**self.config["model_kwargs"])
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

    def _decode(self, logits: np.ndarray, attn: Optional[List[List[float]]] = None, tokens_list: Optional[List[List[str]]] = None) -> List[dict]:
        n = logits.shape[0]
        out: List[dict] = []
        for i in range(n):
            row = logits[i]
            attn_items = None
            if attn is not None and tokens_list is not None:
                toks = tokens_list[i]
                w = attn[i][: len(toks)] if len(attn[i]) >= len(toks) else attn[i]
                attn_items = [{"token": t, "weight": float(x)} for t, x in zip(toks, w)]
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
            else:  # ordinal (CORAL)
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
                    "task": self.task,
                }
            )
        return out

    def _predict_bilstm(self, texts: Sequence[str], batch_size: int = 32) -> List[dict]:
        results: List[dict] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            token_lists = [tokenize_text(t) for t in chunk]
            ids_list = [encode_tokens(toks, self.vocab, max_len=self.max_len) for toks in token_lists]
            maxlen = max(len(x) for x in ids_list) if ids_list else 1
            input_ids = torch.full((len(ids_list), maxlen), self.pad_id, dtype=torch.long)
            for i, ids in enumerate(ids_list):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask = input_ids.ne(self.pad_id)
            with torch.no_grad():
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                logits = self.model(input_ids, attention_mask=attention_mask)
                logits_np = logits.detach().cpu().numpy()
                attn_np = None
                if getattr(self.model, "last_attn_weights", None) is not None:
                    attn_np = self.model.last_attn_weights.detach().cpu().numpy()
            results.extend(self._decode(logits_np, attn_np, token_lists))
        return results

    def _predict_transformer(self, texts: Sequence[str], batch_size: int = 16) -> List[dict]:
        results: List[dict] = []
        for start in range(0, len(texts), batch_size):
            chunk = [str(t) for t in texts[start : start + batch_size]]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].long().to(self.device)
            attention_mask = enc["attention_mask"].long().to(self.device)
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask=attention_mask)
                logits_np = logits.detach().cpu().numpy()
            results.extend(self._decode(logits_np, None, None))
        return results

    def predict_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[dict]:
        if not texts:
            return []
        if self.model_name in ("bilstm", "bilstm_attn"):
            return self._predict_bilstm(texts, batch_size=batch_size)
        return self._predict_transformer(texts, batch_size=min(batch_size, 16))

    def predict_components(self, questions, options=None, contexts=None, batch_size: int = 32) -> List[dict]:
        n = len(questions)
        options = options if options is not None else [""] * n
        contexts = contexts if contexts is not None else [""] * n
        texts = [self.build_text(q, o, c) for q, o, c in zip(questions, options, contexts)]
        return self.predict_texts(texts, batch_size=batch_size)
