# -*- coding: utf-8 -*-
"""Educational psychometric & linguistic feature extraction and gated fusion.

Extracts 26 leak-free domain features from question stem, options (distractors),
and passage/context strictly respecting ``input_mode`` (``q``, ``o``, ``c``).
These domain signals complement deep sequence encoders by capturing global
structural complexity (e.g., distractor similarity, full-passage readability,
negation/trap cues, cognitive complexity) even when token sequences are
truncated.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from data_pipeline.preprocess import parse_options

FEATURE_NAMES: List[str] = [
    # Stem features (12)
    "q_log_chars",
    "q_log_tokens",
    "q_avg_token_len",
    "q_long_word_ratio",
    "q_ttr",
    "q_char_entropy",
    "q_digit_ratio",
    "q_punct_clause_count",
    "q_negation_flag",
    "q_higher_order_cue",
    "q_lower_order_cue",
    "q_upper_acronym_ratio",
    # Option / distractor features (8, active iff 'o' in input_mode)
    "opt_count",
    "opt_mean_log_tokens",
    "opt_std_tokens",
    "opt_len_ratio",
    "opt_pairwise_jaccard_mean",
    "opt_pairwise_jaccard_max",
    "opt_q_overlap_mean",
    "opt_negation_ratio",
    # Passage / context features (6, active iff 'c' in input_mode)
    "ctx_log_chars",
    "ctx_log_tokens",
    "ctx_avg_sent_len",
    "ctx_long_word_ratio",
    "ctx_q_overlap",
    "ctx_opt_overlap_max",
]

FEATURE_LABELS_ZH: Dict[str, str] = {
    "q_log_chars": "题干字符对数长度",
    "q_log_tokens": "题干词元对数长度",
    "q_avg_token_len": "题干平均词长",
    "q_long_word_ratio": "题干长词/复杂词比例",
    "q_ttr": "题干词汇丰富度 (TTR)",
    "q_char_entropy": "题干字符信息熵",
    "q_digit_ratio": "题干数字/数值密度",
    "q_punct_clause_count": "题干分句/标点复杂度",
    "q_negation_flag": "题干否定/反向陷阱线索",
    "q_higher_order_cue": "题干高阶推理/陷阱线索",
    "q_lower_order_cue": "题干基础记忆线索",
    "q_upper_acronym_ratio": "题干大写缩写/符号比例",
    "opt_count": "选项数量",
    "opt_mean_log_tokens": "选项平均对数长度",
    "opt_std_tokens": "选项长度离散度",
    "opt_len_ratio": "选项/题干长度比",
    "opt_pairwise_jaccard_mean": "干扰项平均词汇相似度",
    "opt_pairwise_jaccard_max": "最强干扰项相似度",
    "opt_q_overlap_mean": "选项-题干重合度",
    "opt_negation_ratio": "选项含否定/绝对词比例",
    "ctx_log_chars": "上下文字符对数长度",
    "ctx_log_tokens": "上下文词元对数长度",
    "ctx_avg_sent_len": "上下文平均句长",
    "ctx_long_word_ratio": "上下文高阶词汇比例",
    "ctx_q_overlap": "上下文-题干词汇重合度",
    "ctx_opt_overlap_max": "上下文-选项最大重合度",
}

NUM_PSYCH_FEATURES = len(FEATURE_NAMES)

# Precompiled regexes for fast batch extraction
_RE_TOKEN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?|[\u4e00-\u9fff]")
_RE_ALPHA_WORD = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
_RE_DIGIT = re.compile(r"\d")
_RE_PUNCT_CLAUSE = re.compile(r"[,;:\(\)\[\]—–\-，；：（）《》【】、。？！?!]")
_RE_SENT_SPLIT = re.compile(r"[.!?。？！;\n]+")
_RE_UPPER_TOKEN = re.compile(r"\b[A-Z]{2,}\b")

_RE_NEGATION_EN = re.compile(
    r"\b(?:not|never|except|false|incorrect|wrong|neither|nor|without|unable|"
    r"cannot|can't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|least|no)\b"
)
_RE_NEGATION_ZH = re.compile(
    r"(?:不正确|不属于|不包括|不包含|不符合|不是|不能|不得|不可|禁止|严禁|违法|"
    r"错误|无关|例外|除了|并非|没有|未按|未经)"
)

_RE_HIGHER_EN = re.compile(
    r"\b(?:infer|imply|implies|conclude|conclusion|attitude|purpose|tone|"
    r"main idea|best title|mainly about|compare|contrast|evaluate|explain|"
    r"predict|calculate|derive|prove|relationship|cause|effect|most likely|"
    r"least likely|according to|following is true|which statement)\b"
)
_RE_HIGHER_ZH = re.compile(
    r"(?:推断|推理|原因|为什么|区别|比较|评价|计算|推导|证明|下列哪项|"
    r"下列关于|说法|叙述|应当|注意|记分|吊销|拘留|罚款|优先|让行|责任)"
)

_RE_LOWER_EN = re.compile(
    r"\b(?:what is|who is|when did|where is|how many|define|capital|called|color)\b"
)
_RE_LOWER_ZH = re.compile(r"(?:是什么|多少|哪座|几天|几个月|简称|含义|标志)")


def _safe_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _char_entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    if n <= 1:
        return 0.0
    counts = Counter(text)
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return float(ent)


def _negation_count(text_lower: str) -> int:
    return len(_RE_NEGATION_EN.findall(text_lower)) + len(_RE_NEGATION_ZH.findall(text_lower))


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter / len(a | b))


def extract_psychometric_features(
    question: str,
    options="",
    context: str = "",
    input_mode: str = "qo",
) -> np.ndarray:
    """Extract the 26-dim psychometric/linguistic feature vector for one item."""
    mode = input_mode or "q"
    q = _safe_str(question) if "q" in mode else ""
    q_lower = q.lower()
    q_toks_raw = _RE_TOKEN.findall(q)
    q_toks = [t.lower() for t in q_toks_raw]
    q_set = set(q_toks)
    n_chars = len(q)
    n_toks = len(q_toks)

    if n_toks > 0:
        avg_tok_len = sum(len(t) for t in q_toks) / n_toks
        long_words = sum(1 for t in q_toks if len(t) >= 7)
        long_ratio = long_words / n_toks
        ttr = len(q_set) / n_toks
    else:
        avg_tok_len = 0.0
        long_ratio = 0.0
        ttr = 0.0

    alpha_words = _RE_ALPHA_WORD.findall(q)
    upper_acronyms = len(_RE_UPPER_TOKEN.findall(q))
    upper_ratio = upper_acronyms / max(1, len(alpha_words)) if alpha_words else 0.0

    digit_ratio = len(_RE_DIGIT.findall(q)) / max(1, n_chars)
    punct_clauses = float(len(_RE_PUNCT_CLAUSE.findall(q)))
    neg_flag = 1.0 if _negation_count(q_lower) > 0 else 0.0
    higher_cues = float(len(_RE_HIGHER_EN.findall(q_lower)) + len(_RE_HIGHER_ZH.findall(q_lower)))
    lower_cues = float(len(_RE_LOWER_EN.findall(q_lower)) + len(_RE_LOWER_ZH.findall(q_lower)))

    vec = np.zeros(NUM_PSYCH_FEATURES, dtype=np.float32)
    vec[0] = math.log1p(n_chars)
    vec[1] = math.log1p(n_toks)
    vec[2] = avg_tok_len
    vec[3] = long_ratio
    vec[4] = ttr
    vec[5] = _char_entropy(q_lower)
    vec[6] = digit_ratio
    vec[7] = math.log1p(punct_clauses)
    vec[8] = neg_flag
    vec[9] = math.log1p(higher_cues)
    vec[10] = math.log1p(lower_cues)
    vec[11] = upper_ratio

    opt_sets: List[set] = []
    if "o" in mode:
        opts = parse_options(options)
        if opts:
            opt_toks_list = [[t.lower() for t in _RE_TOKEN.findall(o)] for o in opts]
            opt_lens = [len(ts) for ts in opt_toks_list]
            opt_sets = [set(ts) for ts in opt_toks_list]
            opt_neg_hits = [1.0 if _negation_count(o.lower()) > 0 else 0.0 for o in opts]

            pair_jacc = []
            for i in range(len(opt_sets)):
                for j in range(i + 1, len(opt_sets)):
                    pair_jacc.append(_jaccard(opt_sets[i], opt_sets[j]))
            q_overlaps = [_jaccard(q_set, os_) for os_ in opt_sets] if q_set else [0.0]

            mean_opt_len = float(np.mean(opt_lens))
            vec[12] = float(len(opts))
            vec[13] = math.log1p(mean_opt_len)
            vec[14] = float(np.std(opt_lens)) if len(opt_lens) > 1 else 0.0
            vec[15] = mean_opt_len / max(1.0, float(n_toks))
            vec[16] = float(np.mean(pair_jacc)) if pair_jacc else 0.0
            vec[17] = float(np.max(pair_jacc)) if pair_jacc else 0.0
            vec[18] = float(np.mean(q_overlaps)) if q_overlaps else 0.0
            vec[19] = float(np.mean(opt_neg_hits))

    if "c" in mode:
        ctx = _safe_str(context)
        if ctx:
            ctx_toks = [t.lower() for t in _RE_TOKEN.findall(ctx)]
            ctx_n_toks = len(ctx_toks)
            ctx_set = set(ctx_toks)
            sents = [s.strip() for s in _RE_SENT_SPLIT.split(ctx) if s.strip()]
            n_sents = max(1, len(sents))
            ctx_long = (
                sum(1 for t in ctx_toks if len(t) >= 7) / ctx_n_toks if ctx_n_toks > 0 else 0.0
            )
            ctx_q_ov = _jaccard(q_set, ctx_set) if q_set else 0.0
            ctx_opt_ov_max = max((_jaccard(os_, ctx_set) for os_ in opt_sets), default=0.0)
            vec[20] = math.log1p(len(ctx))
            vec[21] = math.log1p(ctx_n_toks)
            vec[22] = math.log1p(ctx_n_toks / n_sents)
            vec[23] = ctx_long
            vec[24] = ctx_q_ov
            vec[25] = ctx_opt_ov_max

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_psychometric_features_batch(
    questions: Sequence[str],
    options_list: Optional[Sequence] = None,
    contexts: Optional[Sequence[str]] = None,
    input_mode: str = "qo",
) -> np.ndarray:
    """Batch wrapper returning shape ``(N, NUM_PSYCH_FEATURES)`` float32."""
    n = len(questions)
    if n == 0:
        return np.zeros((0, NUM_PSYCH_FEATURES), dtype=np.float32)
    opts = options_list if options_list is not None else [""] * n
    ctxs = contexts if contexts is not None else [""] * n
    out = np.empty((n, NUM_PSYCH_FEATURES), dtype=np.float32)
    for i, (q, o, c) in enumerate(zip(questions, opts, ctxs)):
        out[i] = extract_psychometric_features(q, o, c, input_mode=input_mode)
    return out


def feature_vector_to_dict(vec: Sequence[float]) -> Dict[str, float]:
    """Convert a raw 26-dim feature vector into a named float dictionary."""
    return {name: float(vec[i]) for i, name in enumerate(FEATURE_NAMES) if i < len(vec)}


class FeatureScaler:
    """Z-score normalizer fit strictly on training split with outlier clamping."""

    def __init__(
        self,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
        clip_val: float = 6.0,
    ):
        self.clip_val = float(clip_val)
        self.mean_ = (
            np.asarray(mean, dtype=np.float32)
            if mean is not None
            else np.zeros(NUM_PSYCH_FEATURES, dtype=np.float32)
        )
        self.std_ = (
            np.asarray(std, dtype=np.float32)
            if std is not None
            else np.ones(NUM_PSYCH_FEATURES, dtype=np.float32)
        )

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        arr = np.asarray(X, dtype=np.float64)
        if arr.size == 0:
            self.mean_ = np.zeros(NUM_PSYCH_FEATURES, dtype=np.float32)
            self.std_ = np.ones(NUM_PSYCH_FEATURES, dtype=np.float32)
            return self
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.mean_ = np.nan_to_num(mean, nan=0.0).astype(np.float32)
        self.std_ = np.nan_to_num(std, nan=1.0).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        z = (arr - self.mean_) / np.maximum(self.std_, 1e-6)
        z = np.clip(z, -self.clip_val, self.clip_val)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "feature_names": list(FEATURE_NAMES),
            "mean": [float(x) for x in self.mean_.tolist()],
            "std": [float(x) for x in self.std_.tolist()],
            "clip_val": self.clip_val,
        }

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> Optional["FeatureScaler"]:
        if not payload or "mean" not in payload or "std" not in payload:
            return None
        return cls(
            mean=payload["mean"],
            std=payload["std"],
            clip_val=float(payload.get("clip_val", 6.0)),
        )


class GatedFeatureFusion(nn.Module):
    """Residual gated fusion between deep text representations and psychometric features."""

    def __init__(
        self,
        text_dim: int,
        num_features: int = NUM_PSYCH_FEATURES,
        out_dim: Optional[int] = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.num_features = int(num_features)
        self.out_dim = int(out_dim or text_dim)

        if self.text_dim == self.out_dim:
            self.text_proj: nn.Module = nn.Identity()
        else:
            self.text_proj = nn.Sequential(
                nn.Linear(self.text_dim, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.GELU(),
            )

        hidden = max(32, min(128, self.out_dim // 2))
        self.psych_proj = nn.Sequential(
            nn.Linear(self.num_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )
        self.gate = nn.Linear(self.out_dim * 2, self.out_dim)
        self.out_norm = nn.LayerNorm(self.out_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, text_feat: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        t_proj = self.text_proj(text_feat)
        if features is None:
            return self.out_norm(t_proj)
        feat = features.to(device=t_proj.device, dtype=t_proj.dtype)
        p_proj = self.psych_proj(feat)
        g = torch.sigmoid(self.gate(torch.cat([t_proj, p_proj], dim=-1)))
        return self.out_norm(t_proj + g * p_proj)
