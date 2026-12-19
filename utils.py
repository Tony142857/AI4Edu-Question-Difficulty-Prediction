# -*- coding: utf-8 -*-
"""Shared utilities: paths, cache dirs, seeding, tokenizer, metrics, plotting, IO.

Importing this module keeps all caches inside the project directory (``.cache/``)
so that the project does not pollute global/home directories.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Keep caches/config inside the project directory
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"


def _init_cache_env() -> None:
    targets = {
        "MPLCONFIGDIR": CACHE_DIR / "matplotlib",
        "HF_HOME": CACHE_DIR / "huggingface",
        "HF_HUB_CACHE": CACHE_DIR / "huggingface" / "hub",
        "TORCH_HOME": CACHE_DIR / "torch",
    }
    for key, path in targets.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(path))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


_init_cache_env()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ---------------------------------------------------------------------------
# Tokenizer / vocabulary
# ---------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SEP_TOKEN = "[sep]"
PAD_ID = 0
UNK_ID = 1
SEP_ID = 2

_TOKEN_PATTERN = re.compile(r"\[sep\]|[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[\u4e00-\u9fff]")


def tokenize_text(text: str) -> List[str]:
    """Language-agnostic word/char tokenizer used by the Bi-LSTM models.

    English words and numbers are kept as tokens; Chinese characters are
    tokenized character-by-character; the ``[SEP]`` marker is preserved.
    """
    if text is None:
        return []
    return _TOKEN_PATTERN.findall(str(text).lower())


def build_vocab(
    texts: Iterable[str], max_size: int = 30000, min_freq: int = 2
) -> Dict[str, int]:
    """Build a vocabulary from training texts. Specials always occupy 0/1/2."""
    counter: Counter = Counter()
    for text in texts:
        counter.update(tokenize_text(text))
    vocab: Dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, SEP_TOKEN: SEP_ID}
    items = [
        (tok, freq)
        for tok, freq in counter.items()
        if tok not in vocab and freq >= min_freq
    ]
    items.sort(key=lambda x: (-x[1], x[0]))
    for tok, _ in items:
        if len(vocab) >= max_size:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode_tokens(tokens: Sequence[str], vocab: Dict[str, int], max_len: Optional[int] = None) -> List[int]:
    if max_len is not None:
        tokens = tokens[:max_len]
    ids = [vocab.get(tok, UNK_ID) for tok in tokens]
    if not ids:
        ids = [UNK_ID]
    return ids


def encode_text(text: str, vocab: Dict[str, int], max_len: Optional[int] = None) -> List[int]:
    return encode_tokens(tokenize_text(text), vocab, max_len=max_len)


def tfidf_analyzer(text: str) -> List[str]:
    """Feature analyzer for the TF-IDF baselines: unigrams + adjacent bigrams."""
    toks = tokenize_text(text)
    feats: List[str] = list(toks)
    if len(toks) > 1:
        feats.extend(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
    return feats


def collate_lstm(batch):
    """Pad variable-length id sequences for RNN / MultiScaleAttnNet models.

    Supports 2-tuples ``(ids, label)``, 3-tuples ``(ids, label, features)``,
    and 4-tuples ``(ids, label, features, aux_label)``.
    """
    first = batch[0]
    ids_list = [b[0] for b in batch]
    labels = [b[1] for b in batch]
    lengths = [len(x) for x in ids_list]
    max_len = max(lengths) if lengths else 1
    input_ids = torch.full((len(ids_list), max_len), PAD_ID, dtype=torch.long)
    for i, ids in enumerate(ids_list):
        if ids:
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    attention_mask = input_ids.ne(PAD_ID)
    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.float32),
    }
    if len(first) >= 3 and first[2] is not None:
        feats = np.stack([np.asarray(b[2], dtype=np.float32) for b in batch], axis=0)
        out["features"] = torch.from_numpy(feats)
    if len(first) >= 4 and first[3] is not None:
        out["aux_labels"] = torch.tensor([b[3] for b in batch], dtype=torch.long)
    return out


def compute_class_weights(y: Sequence[int], num_classes: int) -> torch.Tensor:
    arr = np.asarray(list(y), dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    total = max(1, len(arr))
    weights = total / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Reproducibility / device
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - non-cuda builds
        pass


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg and device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _finite(x: float, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    return v if math.isfinite(v) else default


def compute_regression_metrics(y_true, y_pred) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    rmse = math.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pearson = stats.pearsonr(yt, yp)[0]
    except Exception:
        pearson = 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spearman = stats.spearmanr(yt, yp)[0]
    except Exception:
        spearman = 0.0
    try:
        r2 = r2_score(yt, yp)
    except Exception:
        r2 = 0.0
    return {
        "rmse": _finite(rmse),
        "mae": _finite(mae),
        "pearson": _finite(pearson),
        "spearman": _finite(spearman),
        "r2": _finite(r2),
    }


def compute_classification_metrics(
    y_true, y_pred, num_classes: int
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(num_classes))
    acc = accuracy_score(yt, yp)
    macro_f1 = f1_score(yt, yp, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)
    bacc = balanced_accuracy_score(yt, yp)
    try:
        qwk = cohen_kappa_score(yt, yp, labels=labels, weights="quadratic")
    except Exception:
        qwk = 0.0
    mae = mean_absolute_error(yt, yp)
    return {
        "accuracy": _finite(acc),
        "macro_f1": _finite(macro_f1),
        "weighted_f1": _finite(weighted_f1),
        "qwk": _finite(qwk),
        "balanced_accuracy": _finite(bacc),
        "ordinal_mae": _finite(mae),
    }


def map_scores_to_levels(scores, thresholds: Sequence[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if thresholds is None or len(thresholds) == 0:
        return arr.astype(np.int64)
    return np.digitize(arr, np.asarray(thresholds, dtype=np.float64)).astype(np.int64)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_python(obj):
    if isinstance(obj, dict):
        return {str(k): _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return _to_python(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    return obj


def _temp_sibling(path: Path) -> Path:
    p = Path(path)
    return p.with_name(f".{p.name}.{os.getpid()}.tmp")


def _atomic_write(path, writer, retries: int = 3) -> None:
    """Write via a sibling temp file and os.replace (atomic on same filesystem).

    This protects existing checkpoints/results if training is interrupted or
    killed mid-write.  Stale temp files from killed processes are cleaned up.
    """
    p = Path(path)
    ensure_dir(p.parent)
    last_err: Optional[Exception] = None
    for attempt in range(max(1, int(retries))):
        tmp = _temp_sibling(p)
        try:
            writer(tmp)
            if not tmp.exists():
                raise IOError(f"writer did not create temp file {tmp}")
            try:
                with open(tmp, "r+b") as fh:
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                pass
            os.replace(tmp, p)
            # Remove temp leftovers from previous interrupted writers (never the final file).
            for old in p.parent.glob(f".{p.name}.*.tmp"):
                try:
                    old.unlink()
                except OSError:
                    pass
            return
        except Exception as e:  # noqa: BLE001 - retry transient IO errors
            last_err = e
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt + 1 < retries:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Atomic write failed for {p}: {last_err}")


def atomic_write_text(text: str, path, encoding: str = "utf-8", retries: int = 3) -> None:
    _atomic_write(path, lambda tmp: Path(tmp).write_text(text, encoding=encoding), retries=retries)


def atomic_write_dataframe(df, path, retries: int = 3, **to_csv_kwargs) -> None:
    kwargs = {"index": False, "encoding": "utf-8"}
    kwargs.update(to_csv_kwargs)
    _atomic_write(path, lambda tmp: df.to_csv(tmp, **kwargs), retries=retries)


def atomic_joblib_dump(obj, path, retries: int = 3) -> None:
    import joblib

    _atomic_write(path, lambda tmp: joblib.dump(obj, tmp), retries=retries)


def atomic_copy_file(src, dst, retries: int = 3) -> None:
    """Copy a file to ``dst`` atomically via a sibling temp file + os.replace."""
    src_path = Path(src)
    if not src_path.exists():
        return
    _atomic_write(dst, lambda tmp: shutil.copy2(src_path, tmp), retries=retries)


def write_json(obj, path) -> None:
    data = json.dumps(_to_python(obj), ensure_ascii=False, indent=2)
    atomic_write_text(data, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_run_complete(run_dir) -> bool:
    """Return True only when a run has finished all outputs (or has legacy complete files).

    New runs write ``_SUCCESS.json`` last (after metrics/predictions/model card).
    Completed runs must never be retrained; interrupted runs must not be mistaken
    for completed ones.
    """
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return False
    success_path = run_dir / "_SUCCESS.json"
    if success_path.exists():
        try:
            status = read_json(success_path)
            if isinstance(status, dict) and status.get("status") == "completed":
                return True
        except Exception:
            pass
    # Legacy fallback (runs created before _SUCCESS.json existed) / corrupt-marker check
    try:
        metrics = read_json(metrics_path)
        cfg = read_json(run_dir / "config.json")
    except Exception:
        return False
    for fname in ["config.json", "model_card.json", "predictions_test.csv"]:
        if not (run_dir / fname).exists():
            return False
    artifact = metrics.get("artifact")
    if artifact and not (run_dir / str(artifact)).exists():
        return False
    baseline_artifact = cfg.get("baseline_artifact_file")
    if baseline_artifact and not (run_dir / str(baseline_artifact)).exists():
        return False
    return True


def ensure_success_marker(run_dir) -> bool:
    """Backfill ``_SUCCESS.json`` for legacy/edge-complete runs missing the marker."""
    run_dir = Path(run_dir)
    marker = run_dir / "_SUCCESS.json"
    if marker.exists():
        return False
    if not is_run_complete(run_dir):
        return False
    try:
        metrics = read_json(run_dir / "metrics.json")
        payload = {
            "status": "completed",
            "finished_at": timestamp(),
            "backfilled": True,
            "dataset": metrics.get("dataset"),
            "model": metrics.get("model"),
            "task": metrics.get("task"),
            "input_mode": metrics.get("input_mode"),
            "seed": metrics.get("seed"),
            "artifact": metrics.get("artifact"),
            "loadable_in_app": metrics.get("loadable_in_app"),
            "test_metrics": metrics.get("test_metrics") or {},
        }
        write_json(payload, marker)
        return True
    except Exception:
        return False


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only argument
        return torch.load(path, map_location=map_location)


def save_checkpoint(obj, path) -> None:
    _atomic_write(path, lambda tmp: torch.save(obj, tmp), retries=3)


def make_linear_scheduler(optimizer, total_steps: int, warmup_ratio: float = 0.1):
    """Linear warmup + linear decay LambdaLR (no dependency on transformers)."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        remaining = max(1, total_steps - warmup_steps)
        progress = float(current_step - warmup_steps) / float(remaining)
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_cosine_scheduler(
    optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.05,
):
    """Linear warmup + cosine annealing decay LambdaLR."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        remaining = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(remaining)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_loss_curve(history: List[dict], path, title: Optional[str] = None) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.plot(epochs, train_loss, marker="o", label="Train loss")
    ax.plot(epochs, val_loss, marker="s", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = Path(path)
    try:
        _atomic_write(p, lambda tmp: fig.savefig(tmp, format="png"), retries=3)
    finally:
        plt.close(fig)


def format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.2f}h"


def is_higher_better(metric: str) -> bool:
    if metric in {
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "qwk",
        "balanced_accuracy",
        "pearson",
        "spearman",
        "r2",
    }:
        return True
    return metric.endswith(("accuracy", "f1", "qwk", "pearson", "spearman", "r2"))


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
