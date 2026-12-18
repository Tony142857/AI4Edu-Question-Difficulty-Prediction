# -*- coding: utf-8 -*-
"""Unified training / evaluation entry point for Question Difficulty Prediction.

Examples
--------
Smoke test on the synthetic sample:
    python train.py --dataset sample --model bilstm_attn --task regression --epochs 3

Real experiment (after data preparation):
    python train.py --dataset dtqdc --model bilstm_attn --task regression --seed 42 \
        --out_dir results/runs/dtqdc_bilstm_attn_reg_qo_seed42
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Import utils first so that cache directories are redirected into the project.
import utils  # noqa: F401
from utils import (
    ROOT,
    build_vocab,
    collate_lstm,
    compute_class_weights,
    compute_classification_metrics,
    compute_regression_metrics,
    encode_text,
    ensure_dir,
    format_seconds,
    get_device,
    atomic_joblib_dump,
    atomic_write_dataframe,
    is_higher_better,
    is_run_complete,
    make_linear_scheduler,
    map_scores_to_levels,
    plot_loss_curve,
    read_json,
    save_checkpoint,
    set_seed,
    tfidf_analyzer,
    timestamp,
    tokenize_text,
    torch_load,
    write_json,
)
from data_pipeline import build_input_text, get_dataset_config, load_dataset_bundle
from models import (
    ALL_MODELS,
    CoralLoss,
    build_model,
    coral_predict,
    coral_probs_np,
)

TASK_LABELS_ZH = {
    "regression": "回归 0–1",
    "classification": "分类",
    "ordinal": "有序分类",
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate question difficulty models.")
    parser.add_argument("--dataset", required=True, choices=["dtqdc", "racepp", "qdiff", "sample"])
    parser.add_argument("--model", required=True, choices=ALL_MODELS)
    parser.add_argument("--task", choices=["regression", "classification", "ordinal"], default=None)
    parser.add_argument("--input_mode", choices=["q", "qo", "qc", "qoc"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--encoder_name", type=str, default=None)
    parser.add_argument("--min_freq", type=int, default=None)
    parser.add_argument("--max_vocab", type=int, default=30000)
    parser.add_argument("--max_samples", type=int, default=None, help="Cap each split (for smoke tests).")
    parser.add_argument("--balance_train", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--reg_loss", choices=["mse", "bce", "huber"], default="mse")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--monitor", type=str, default=None)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_full_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--keep_final_checkpoint", action=argparse.BooleanOptionalAction, default=False,
        help="Keep the (large) optimizer checkpoint.pt of a Transformer run after it has fully completed. "
             "By default it is removed once _SUCCESS.json is written, to save local disk space; "
             "unfinished/interrupted runs always keep their checkpoint for resume.",
    )
    parser.add_argument("--backup_dir", type=str, default=None)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _env_info(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        try:
            info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            info["gpu"] = "cuda"
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    return info


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _limit_df(df: pd.DataFrame, max_samples: Optional[int], seed: int) -> pd.DataFrame:
    if not max_samples or len(df) <= max_samples:
        return df.reset_index(drop=True)
    n = int(max_samples)
    k = int(df["class_label"].nunique())
    if k > 1 and n >= k * 2:
        rng = np.random.RandomState(seed)
        parts = []
        for _, group in df.groupby("class_label"):
            take = max(1, int(round(n * len(group) / len(df))))
            take = min(take, len(group))
            parts.append(group.sample(n=take, random_state=int(rng.randint(0, 2**31 - 1))))
        out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        if len(out) > n:
            out = out.sample(n=n, random_state=seed).reset_index(drop=True)
        return out
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def _balance_df(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    counts = df["class_label"].value_counts()
    if len(counts) < 2:
        return df.reset_index(drop=True)
    min_count = int(counts.min())
    parts = []
    for cls, group in df.groupby("class_label"):
        parts.append(group.sample(n=min_count, random_state=seed + int(cls)))
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def _make_texts(df: pd.DataFrame, input_mode: str) -> List[str]:
    return [
        build_input_text(q, o, c, input_mode)
        for q, o, c in zip(
            df["question"].astype(str).tolist(),
            df["options"].astype(str).tolist(),
            df["context"].astype(str).tolist(),
        )
    ]


def _targets(df: pd.DataFrame, task: str) -> np.ndarray:
    if task == "regression":
        return df["label"].astype(np.float32).values
    return df["class_label"].astype(np.int64).values


def _resolve(args: argparse.Namespace) -> dict:
    cfg = get_dataset_config(args.dataset)
    task = args.task or cfg["task"]
    if task not in cfg["supported_tasks"]:
        raise SystemExit(
            f"Task '{task}' is not supported for dataset '{args.dataset}'. "
            f"Supported: {cfg['supported_tasks']}"
        )
    input_mode = args.input_mode or cfg["default_input_mode"]
    if args.model == "tfidf_ridge" and task != "regression":
        raise SystemExit("tfidf_ridge only supports regression; use tfidf_logreg for classification/ordinal.")
    if args.model == "tfidf_logreg" and task == "regression":
        raise SystemExit("tfidf_logreg only supports classification/ordinal; use tfidf_ridge for regression.")
    if args.model == "mean" and task == "ordinal":
        pass  # majority class baseline is valid for ordinal as well

    meta, splits = load_dataset_bundle(args.dataset)
    num_classes = int(meta["num_classes"])

    if args.epochs is None:
        if args.model == "transformer":
            args.epochs = int(cfg.get("transformer_epochs", 4))
        else:
            args.epochs = int(cfg.get("default_epochs", 10))
    if args.max_len is None:
        args.max_len = int(cfg.get("default_max_len", 128))
    if args.batch_size is None:
        args.batch_size = 16 if args.model == "transformer" else 64
    if args.lr is None:
        args.lr = 2e-5 if args.model == "transformer" else 1e-3
    if args.weight_decay is None:
        args.weight_decay = 0.01 if args.model == "transformer" else 1e-4
    if args.dropout is None:
        args.dropout = 0.1 if args.model == "transformer" else 0.3
    if args.min_freq is None:
        args.min_freq = int(cfg.get("min_freq", 2))
    if args.encoder_name is None:
        args.encoder_name = cfg.get("default_encoder")
    if args.balance_train is None:
        args.balance_train = bool(cfg.get("balance_train_default", False))
    if args.monitor is None:
        args.monitor = "rmse" if task == "regression" else "macro_f1"

    args.task = task
    args.input_mode = input_mode
    args.num_classes = num_classes
    return {"args": args, "cfg": cfg, "meta": meta, "splits": splits}


def _decode_outputs(task: str, logits: np.ndarray, num_classes: int, thresholds, centers) -> dict:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits.reshape(-1, 1)
    if task == "regression":
        score = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -60, 60)))
        levels = map_scores_to_levels(score, thresholds) if thresholds else np.zeros(len(score), dtype=np.int64)
        levels = np.clip(levels, 0, num_classes - 1)
        return {"score": score, "levels": levels, "probs": None, "boundary": None}
    if task == "classification":
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        levels = np.argmax(probs, axis=1).astype(np.int64)
        if centers is not None and len(centers) == num_classes:
            score = probs @ np.asarray(centers, dtype=np.float64)
        else:
            score = levels.astype(np.float64) / max(1, num_classes - 1)
        return {"score": np.clip(score, 0, 1), "levels": levels, "probs": probs, "boundary": None}
    # ordinal / CORAL
    cum = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
    levels = np.sum(cum > 0.5, axis=1).astype(np.int64)
    levels = np.clip(levels, 0, num_classes - 1)
    probs = coral_probs_np(logits, num_classes=num_classes)
    if centers is not None and len(centers) == num_classes:
        score = probs @ np.asarray(centers, dtype=np.float64)
    else:
        score = levels.astype(np.float64) / max(1, num_classes - 1)
    return {"score": np.clip(score, 0, 1), "levels": levels, "probs": probs, "boundary": cum}


def _task_metrics(task: str, df: pd.DataFrame, pred: dict, meta: dict) -> Dict[str, float]:
    num_classes = int(meta["num_classes"])
    y_label = df["label"].astype(float).values
    y_class = df["class_label"].astype(int).values
    if task == "regression":
        metrics = compute_regression_metrics(y_label, pred["score"])
        thresholds = meta.get("label_thresholds") or []
        if thresholds:
            mapped = map_scores_to_levels(pred["score"], thresholds)
            lm = compute_classification_metrics(y_class, mapped, num_classes)
            for k, v in lm.items():
                metrics[f"level_{k}"] = float(v)
        return metrics
    metrics = compute_classification_metrics(y_class, pred["levels"], num_classes)
    reg = compute_regression_metrics(y_label, pred["score"])
    metrics["score_mae"] = float(reg["mae"])
    metrics["score_rmse"] = float(reg["rmse"])
    return metrics


def _prediction_frame(df: pd.DataFrame, pred: dict, meta: dict) -> pd.DataFrame:
    class_names = list(meta["class_names"])
    K = int(meta["num_classes"])
    levels = np.asarray(pred["levels"], dtype=int)
    names = [class_names[i] if 0 <= i < len(class_names) else str(i) for i in levels]
    out = pd.DataFrame(
        {
            "id": df["id"].astype(str).values,
            "y_true_label": df["label"].astype(float).values,
            "y_true_class": df["class_label"].astype(int).values,
            "y_pred_class": levels,
            "y_pred_name": names,
            "y_pred_score": np.asarray(pred["score"], dtype=float),
        }
    )
    if pred.get("probs") is not None:
        probs = np.asarray(pred["probs"], dtype=float)
        for k in range(min(K, probs.shape[1])):
            out[f"prob_{k}"] = probs[:, k]
    if pred.get("boundary") is not None:
        boundary = np.asarray(pred["boundary"], dtype=float)
        for k in range(boundary.shape[1]):
            out[f"boundary_{k}"] = boundary[:, k]
    return out


def _summary_base(args, meta: dict, device: Optional[torch.device] = None) -> dict:
    K = int(meta["num_classes"])
    return {
        "dataset": args.dataset,
        "dataset_display_name": meta.get("display_name", args.dataset),
        "language": meta.get("language", ""),
        "model": args.model,
        "task": args.task,
        "input_mode": args.input_mode,
        "seed": int(args.seed),
        "num_classes": K,
        "class_names": list(meta["class_names"]),
        "class_names_zh": list(meta.get("class_names_zh", meta["class_names"])),
        "created_at": timestamp(),
        "environment": _env_info(device) if device is not None else {},
    }


def _write_outputs(
    out_dir: Path,
    args,
    meta: dict,
    test_metrics: dict,
    pred_df: Optional[pd.DataFrame],
    extra_summary: dict,
    artifact: Optional[str],
    loadable_in_app: bool,
    config: dict,
    val_metrics: Optional[dict] = None,
) -> None:
    write_json(config, out_dir / "config.json")
    summary = _summary_base(args, meta)
    summary.update(extra_summary)
    summary["test_metrics"] = test_metrics
    if val_metrics is not None:
        summary["val_metrics"] = val_metrics
    summary["artifact"] = artifact
    summary["loadable_in_app"] = bool(loadable_in_app)
    write_json(summary, out_dir / "metrics.json")
    if pred_df is not None:
        atomic_write_dataframe(pred_df, out_dir / "predictions_test.csv", index=False, encoding="utf-8")
    card = {
        "display_name": (
            f"{meta.get('display_name', args.dataset)} · {args.model} · "
            f"{TASK_LABELS_ZH.get(args.task, args.task)} · {args.input_mode} · seed{args.seed}"
        ),
        "dataset": args.dataset,
        "dataset_display_name": meta.get("display_name", args.dataset),
        "language": meta.get("language", ""),
        "model": args.model,
        "task": args.task,
        "input_mode": args.input_mode,
        "seed": int(args.seed),
        "artifact": artifact,
        "loadable_in_app": bool(loadable_in_app),
        "num_classes": int(meta["num_classes"]),
        "class_names": list(meta["class_names"]),
        "class_names_zh": list(meta.get("class_names_zh", meta["class_names"])),
        "best_epoch": extra_summary.get("best_epoch"),
        "params": extra_summary.get("params"),
        "test_metrics": test_metrics,
        "encoder_name": config.get("encoder_name"),
        "created_at": timestamp(),
    }
    write_json(card, out_dir / "model_card.json")
    # Completion marker is written LAST, after every required artifact is safely on disk.
    # run_experiments/train treat a run as complete only when this marker (or a fully
    # validated legacy output set) exists, so an interrupted run is never skipped.
    write_json(
        {
            "status": "completed",
            "finished_at": timestamp(),
            "dataset": args.dataset,
            "model": args.model,
            "task": args.task,
            "input_mode": args.input_mode,
            "seed": int(args.seed),
            "artifact": artifact,
            "loadable_in_app": bool(loadable_in_app),
            "test_metrics": test_metrics,
        },
        out_dir / "_SUCCESS.json",
    )


def _build_config(args, meta: dict, device: Optional[torch.device], model_kwargs: dict, extra: dict) -> dict:
    cfg = _summary_base(args, meta, device)
    cfg.update(
        {
            "model_name": args.model,
            "input_mode": args.input_mode,
            "max_len": int(args.max_len),
            "class_score_centers": [float(x) for x in meta.get("class_score_centers", [])],
            "label_thresholds": [float(x) for x in meta.get("label_thresholds", [])],
            "model_kwargs": model_kwargs,
            "encoder_name": extra.get("encoder_name"),
            "tokenizer_name": extra.get("tokenizer_name"),
            "monitor": args.monitor,
            "resolved_hyperparams": {
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "lr": float(args.lr),
                "weight_decay": float(args.weight_decay),
                "dropout": float(args.dropout),
                "warmup_ratio": float(args.warmup_ratio),
                "grad_clip": float(args.grad_clip),
                "patience": int(args.patience),
                "reg_loss": args.reg_loss,
                "class_weight": bool(args.class_weight),
                "label_smoothing": float(args.label_smoothing),
                "seed": int(args.seed),
                "balance_train": bool(args.balance_train),
                "max_samples": args.max_samples,
                "use_amp": bool(args.amp),
            },
            "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
        }
    )
    cfg.update(extra.get("config_extra", {}))
    return cfg


# ---------------------------------------------------------------------------
# Baseline models
# ---------------------------------------------------------------------------
def _truncate_for_tfidf(text: str, max_len: Optional[int]) -> str:
    """Truncate a baseline input to the same token budget used by neural models.

    Bi-LSTM (``encode_text``) and Transformer (``tokenizer(truncation=True)``) both
    only see the first ``max_len`` tokens. Without this, TF-IDF on RACE++ would
    consume every article token (~330 tokens x 100k docs, plus bigrams) while the
    neural models are capped at 256 tokens: unfair comparison and a large memory /
    runtime/memory spike. Truncating makes the comparison consistent and safe.
    """
    toks = tokenize_text(text)
    if max_len is not None and int(max_len) > 0 and len(toks) > int(max_len):
        toks = toks[: int(max_len)]
    return " ".join(toks)


def _run_baseline(args, meta: dict, splits: dict, texts: Dict[str, List[str]], out_dir: Path) -> None:
    task = args.task
    K = int(meta["num_classes"])
    train_df, test_df = splits["train"], splits["test"]
    centers = [float(x) for x in meta.get("class_score_centers", [])]
    thresholds = [float(x) for x in meta.get("label_thresholds", [])]
    t0 = time.time()
    artifact_file = None
    save_payload = None
    if args.model == "mean":
        if task == "regression":
            constant = float(np.mean(train_df["label"].astype(float).values))
            raw_score = np.full(len(test_df), constant, dtype=float)
            pred = {
                "score": np.clip(raw_score, 0, 1),
                "levels": np.clip(map_scores_to_levels(raw_score, thresholds), 0, K - 1) if thresholds else np.zeros(len(raw_score), dtype=int),
                "probs": None,
                "boundary": None,
            }
            save_payload = {"kind": "mean", "task": task, "constant": constant}
        else:
            counts = train_df["class_label"].value_counts()
            const_cls = int(counts.idxmax())
            probs = np.zeros((len(test_df), K), dtype=float)
            probs[:, const_cls] = 1.0
            pred = {
                "score": np.full(len(test_df), centers[const_cls] if len(centers) == K else const_cls / max(1, K - 1)),
                "levels": np.full(len(test_df), const_cls, dtype=int),
                "probs": probs,
                "boundary": None,
            }
            save_payload = {"kind": "mean", "task": task, "constant_class": const_cls}
        if save_payload is not None:
            write_json(save_payload, out_dir / "baseline.json")
        artifact = None
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression, Ridge

        vec = TfidfVectorizer(
            analyzer=tfidf_analyzer,
            lowercase=False,
            min_df=1,
            max_features=int(args.max_vocab),
            sublinear_tf=True,
        )
        train_texts = [_truncate_for_tfidf(t, args.max_len) for t in texts["train"]]
        test_texts = [_truncate_for_tfidf(t, args.max_len) for t in texts["test"]]
        X_train = vec.fit_transform(train_texts)
        X_test = vec.transform(test_texts)
        if task == "regression":
            estimator = Ridge(alpha=1.0)
            estimator.fit(X_train, train_df["label"].astype(float).values)
            raw = np.clip(estimator.predict(X_test), 0.0, 1.0)
            pred = {
                "score": raw,
                "levels": np.clip(map_scores_to_levels(raw, thresholds), 0, K - 1) if thresholds else np.zeros(len(raw), dtype=int),
                "probs": None,
                "boundary": None,
            }
        else:
            estimator = LogisticRegression(
                max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs"
            )
            estimator.fit(X_train, train_df["class_label"].astype(int).values)
            raw_probs = estimator.predict_proba(X_test)
            probs = np.zeros((len(test_df), K), dtype=float)
            for j, cls in enumerate(estimator.classes_):
                if 0 <= int(cls) < K:
                    probs[:, int(cls)] = raw_probs[:, j]
            row_sum = probs.sum(axis=1, keepdims=True)
            probs = np.where(row_sum > 0, probs / np.maximum(row_sum, 1e-12), 1.0 / K)
            levels = np.argmax(probs, axis=1).astype(int)
            if len(centers) == K:
                score = probs @ np.asarray(centers, dtype=float)
            else:
                score = levels / max(1, K - 1)
            pred = {"score": np.clip(score, 0, 1), "levels": levels, "probs": probs, "boundary": None}
        artifact_file = "baseline_model.joblib"
        atomic_joblib_dump(
            {"vectorizer": vec, "estimator": estimator, "task": task, "model": args.model, "input_mode": args.input_mode},
            out_dir / artifact_file,
        )
        artifact = None  # baselines are not exposed in the neural Predictor dropdown
        save_payload = None

    test_metrics = _task_metrics(task, test_df, pred, meta)
    pred_df = _prediction_frame(test_df, pred, meta)
    elapsed = time.time() - t0
    config = _build_config(
        args,
        meta,
        None,
        {},
        {
            "encoder_name": None,
            "tokenizer_name": None,
            "config_extra": {"baseline_artifact_file": artifact_file, "split_sizes": {k: int(len(v)) for k, v in splits.items()}},
        },
    )
    extra = {
        "params": 0,
        "best_epoch": None,
        "best_val_metric": None,
        "monitor": args.monitor,
        "train_time_sec": float(elapsed),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "cache_note": "baseline (no loss curve)",
    }
    _write_outputs(
        out_dir,
        args,
        meta,
        test_metrics,
        pred_df,
        extra,
        artifact=artifact,
        loadable_in_app=False,
        config=config,
        val_metrics=None,
    )
    print(f"[baseline:{args.model}] test metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))
    print(f"[done] outputs -> {out_dir} ({format_seconds(elapsed)})")


# ---------------------------------------------------------------------------
# Neural training
# ---------------------------------------------------------------------------
def _autocast_ctx(enabled: bool):
    if enabled:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _make_grad_scaler(enabled: bool):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def _unpack_batch(batch, device: torch.device):
    if isinstance(batch, dict):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
    else:
        input_ids, attention_mask, labels = batch
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
    return input_ids, attention_mask, labels


def _resume_mismatch(old_cfg: dict, new_cfg: dict) -> List[str]:
    """Return mismatched keys that make a checkpoint incompatible with current args."""
    mismatches: List[str] = []
    for key in [
        "dataset", "model_name", "task", "input_mode", "seed",
        "max_len", "encoder_name", "tokenizer_name",
    ]:
        if str(old_cfg.get(key)) != str(new_cfg.get(key)):
            mismatches.append(key)
    # Older checkpoints did not store the monitored metric; only compare when present.
    if old_cfg.get("monitor") is not None and str(old_cfg.get("monitor")) != str(new_cfg.get("monitor")):
        mismatches.append("monitor")
    if old_cfg.get("model_kwargs") != new_cfg.get("model_kwargs"):
        mismatches.append("model_kwargs")
    old_h = old_cfg.get("resolved_hyperparams") or {}
    new_h = new_cfg.get("resolved_hyperparams") or {}
    # epochs / patience are allowed to differ (e.g. extending a run), training-critical
    # options must match for an exact resume; otherwise we restart the run cleanly.
    for key in [
        "batch_size", "lr", "weight_decay", "dropout", "warmup_ratio",
        "grad_clip", "reg_loss", "class_weight", "label_smoothing",
        "balance_train", "max_samples",
    ]:
        if key in old_h and key in new_h and old_h.get(key) != new_h.get(key):
            mismatches.append(f"resolved_hyperparams.{key}")
    return mismatches


def _discard_training_state(out_dir: Path) -> None:
    for fname in [
        "checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png",
        "config.json", "model_card.json", "metrics.json", "predictions_test.csv",
        "_SUCCESS.json", "baseline.json", "baseline_model.joblib",
    ]:
        p = out_dir / fname
        if p.exists():
            try:
                p.unlink()
            except OSError as e:
                print(f"[warn] could not remove {p}: {e}")


class _SigmoidLoss(nn.Module):
    """Apply sigmoid before a regression loss (MSE/Huber) so train/eval outputs match."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.base(torch.sigmoid(logits), targets)


def _calc_loss(task: str, criterion, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if task == "regression":
        return criterion(logits.squeeze(-1).float(), labels.float())
    if task == "classification":
        # Keep loss computation in float32 for numerical stability under autocast.
        return criterion(logits.float(), labels.long())
    return criterion(logits.float(), labels.long())


def _run_eval(model, loader, device, task, criterion, amp, meta) -> Tuple[float, dict, dict, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, labels = _unpack_batch(batch, device)
            with _autocast_ctx(amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = _calc_loss(task, criterion, logits, labels)
            bs = int(labels.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            logits_list.append(logits.detach().float().cpu().numpy())
            labels_list.append(labels.detach().float().cpu().numpy())
    logits = np.concatenate(logits_list, axis=0) if logits_list else np.zeros((0, 1))
    labels = np.concatenate(labels_list, axis=0) if labels_list else np.zeros((0,))
    pred = _decode_outputs(
        task, logits, int(meta["num_classes"]), meta.get("label_thresholds") or [], meta.get("class_score_centers") or []
    )
    return total_loss / max(1, total_n), pred


def _save_best(path: Path, model, config, vocab, epoch, val_metrics) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "model_state": state,
        "config": config,
        "vocab": vocab,
        "epoch": int(epoch),
        "val_metrics": val_metrics,
    }
    save_checkpoint(payload, path)


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def _restore_rng_state(state) -> None:
    if not isinstance(state, dict):
        return
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as e:  # e.g. resuming on a different device count
        print(f"[warn] could not restore RNG state (continuing): {e}")


def _save_full_checkpoint(path: Path, model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, history, val_metrics, config, vocab, monitor, patience_counter: int = 0, best_val_metrics: Optional[dict] = None) -> None:
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "monitor": monitor,
        "patience_counter": int(patience_counter),
        "rng_state": _capture_rng_state(),
        "history": history,
        "val_metrics": val_metrics,
        "config": config,
        "vocab": vocab,
    }
    save_checkpoint(payload, path)


def _copy_to_backup(out_dir: Path, backup_dir: Optional[str], files: List[str]) -> None:
    if not backup_dir:
        return
    import shutil

    bdir = ensure_dir(backup_dir)
    for name in files:
        src = out_dir / name
        if src.exists():
            try:
                shutil.copy2(src, bdir / name)
            except Exception as e:  # pragma: no cover - backup should never crash training
                print(f"[warn] backup failed for {name}: {e}")


def _run_neural(args, cfg: dict, meta: dict, splits: dict, texts: Dict[str, List[str]], out_dir: Path) -> None:
    task = args.task
    K = int(meta["num_classes"])
    device = get_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA 不可用：当前 PyTorch 是 CPU-only 构建（或 CUDA 驱动不可用）。\n"
            "本地 GPU 训练请先运行： .venv/Scripts/python.exe scripts/local_env.py --install_cuda\n"
            "或改用 CPU： --device cpu（Transformer 阶段会非常慢）。"
        )
    if device.type == "cuda":
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            print(
                f"[gpu] {torch.cuda.get_device_name(0)} | VRAM {total_b / 1e9:.1f} GB"
                f" | free {free_b / 1e9:.1f} GB | AMP={'on' if args.amp else 'off'}"
            )
        except Exception:
            pass
    set_seed(args.seed)
    amp = bool(args.amp and device.type == "cuda")

    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    y_train = _targets(train_df, task)
    y_val = _targets(val_df, task)
    y_test = _targets(test_df, task)

    model_kwargs: dict
    tokenizer_name = None
    encoder_name = None
    if args.model in ("bilstm", "bilstm_attn"):
        vocab = build_vocab(texts["train"], max_size=int(args.max_vocab), min_freq=int(args.min_freq))

        # Build (ids, label) pairs by split
        def make_pairs(txts, ys):
            return [(encode_text(t, vocab, max_len=int(args.max_len)), float(y)) for t, y in zip(txts, ys)]

        train_pairs = make_pairs(texts["train"], y_train)
        val_pairs = make_pairs(texts["val"], y_val)
        test_pairs = make_pairs(texts["test"], y_test)
        train_loader = DataLoader(
            train_pairs, batch_size=int(args.batch_size), shuffle=True,
            collate_fn=collate_lstm, num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_pairs, batch_size=int(args.batch_size), shuffle=False,
            collate_fn=collate_lstm, num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_pairs, batch_size=int(args.batch_size), shuffle=False,
            collate_fn=collate_lstm, num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
        )
        model_kwargs = {
            "vocab_size": len(vocab),
            "embed_dim": int(args.embed_dim),
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "num_classes": K,
            "task": task,
            "pad_id": 0,
            "use_attention": bool(args.model == "bilstm_attn"),
        }
    elif args.model == "transformer":
        from models.transformer_model import tokenize_texts

        vocab = None
        encoder_name = args.encoder_name
        tokenizer_name = encoder_name
        print(f"[tokenize] encoder={encoder_name} max_len={args.max_len} ...")
        t_tok = time.time()
        train_ids, train_mask = tokenize_texts(texts["train"], encoder_name, int(args.max_len))
        val_ids, val_mask = tokenize_texts(texts["val"], encoder_name, int(args.max_len))
        test_ids, test_mask = tokenize_texts(texts["test"], encoder_name, int(args.max_len))
        print(f"[tokenize] done in {format_seconds(time.time() - t_tok)}")
        label_dtype = torch.float32 if task == "regression" else torch.long
        train_ds = TensorDataset(train_ids, train_mask, torch.tensor(y_train, dtype=label_dtype))
        val_ds = TensorDataset(val_ids, val_mask, torch.tensor(y_val, dtype=label_dtype))
        test_ds = TensorDataset(test_ids, test_mask, torch.tensor(y_test, dtype=label_dtype))
        train_loader = DataLoader(
            train_ds, batch_size=int(args.batch_size), shuffle=True,
            num_workers=int(args.num_workers), pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_ds, batch_size=int(args.batch_size), shuffle=False,
            num_workers=int(args.num_workers), pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_ds, batch_size=int(args.batch_size), shuffle=False,
            num_workers=int(args.num_workers), pin_memory=device.type == "cuda",
        )
        model_kwargs = {
            "encoder_name": encoder_name,
            "num_classes": K,
            "task": task,
            "dropout": float(args.dropout),
        }
    else:
        raise ValueError(f"Unsupported neural model: {args.model}")

    if task == "regression":
        if args.reg_loss == "mse":
            criterion = _SigmoidLoss(nn.MSELoss())
        elif args.reg_loss == "bce":
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = _SigmoidLoss(nn.SmoothL1Loss(beta=0.1))
    elif task == "classification":
        weight = None
        if args.class_weight:
            weight = compute_class_weights(train_df["class_label"].astype(int).values, K).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=float(args.label_smoothing))
    else:
        criterion = CoralLoss(K)

    config = _build_config(
        args,
        meta,
        device,
        model_kwargs,
        {
            "encoder_name": encoder_name,
            "tokenizer_name": tokenizer_name,
            "config_extra": {
                "split_sizes": {k: int(len(v)) for k, v in splits.items()},
                "vocab_size": len(vocab) if vocab else None,
                "min_freq": int(args.min_freq),
                "balance_train": bool(args.balance_train),
                "reg_loss": args.reg_loss if task == "regression" else None,
                "class_weight": bool(args.class_weight),
                "label_smoothing": float(args.label_smoothing),
            },
        },
    )

    set_seed(args.seed)
    model = build_model(args.model, **model_kwargs).to(device)
    params = _count_params(model)
    print(
        f"[setup] dataset={args.dataset} model={args.model} task={task} input={args.input_mode} "
        f"seed={args.seed} device={device} params={params:,} "
        f"splits={ {k: len(v) for k, v in splits.items()} }"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = max(1, int(args.epochs) * len(train_loader))
    scheduler = make_linear_scheduler(optimizer, total_steps, warmup_ratio=float(args.warmup_ratio))
    scaler = _make_grad_scaler(amp)

    monitor = args.monitor
    higher_better = is_higher_better(monitor)
    history: List[dict] = []
    start_epoch = 1
    best_metric = None
    best_epoch = None
    best_val_metrics = None
    patience_counter = 0
    ckpt_path = out_dir / "checkpoint.pt"
    best_path = out_dir / "best_model.pt"
    if args.resume and ckpt_path.exists():
        ckpt = None
        try:
            ckpt = torch_load(ckpt_path, map_location="cpu")
            ckpt_cfg = ckpt.get("config", {}) or {}
            mismatches = _resume_mismatch(ckpt_cfg, config)
            if mismatches:
                print(
                    "[warn] resume checkpoint config mismatch ("
                    + ", ".join(mismatches)
                    + "); discarding old checkpoint and starting this run from scratch."
                )
                _discard_training_state(out_dir)
                ckpt = None
        except Exception as e:
            print(f"[warn] could not load checkpoint {ckpt_path} ({e}); "
                  "discarding old checkpoint and starting this run from scratch.")
            _discard_training_state(out_dir)
            ckpt = None
        if ckpt is not None:
            model.load_state_dict(ckpt["model_state"])
            if ckpt.get("optimizer_state"):
                optimizer.load_state_dict(ckpt["optimizer_state"])
                # Ensure optimizer state tensors live on the current device (CPU/GPU resume).
                for state in optimizer.state.values():
                    for key, value in list(state.items()):
                        if torch.is_tensor(value):
                            state[key] = value.to(device)
            if ckpt.get("scheduler_state") and scheduler is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            if scaler is not None and ckpt.get("scaler_state"):
                try:
                    scaler.load_state_dict(ckpt["scaler_state"])
                except Exception:
                    pass
            _restore_rng_state(ckpt.get("rng_state"))
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_metric = ckpt.get("best_metric")
            best_epoch = ckpt.get("best_epoch")
            history = ckpt.get("history", [])
            # ``val_metrics`` is the LAST epoch's validation metrics; the best epoch's
            # metrics are stored separately as ``best_val_metrics`` (fallback for old
            # checkpoints: they are overwritten from best_model.pt after training below).
            best_val_metrics = ckpt.get("best_val_metrics") or ckpt.get("val_metrics")
            patience_counter = int(ckpt.get("patience_counter", 0))
            print(f"[resume] from epoch {start_epoch - 1}; best_epoch={best_epoch} best_{monitor}={best_metric}")

    t_start = time.time()
    epochs_ran = 0
    for epoch in range(start_epoch, int(args.epochs) + 1):
        if args.patience and patience_counter >= int(args.patience):
            # Early stopping already ended training before the interruption. Do not
            # train extra epochs on resume (increase --patience to intentionally extend).
            print(f"[early stop] patience ({patience_counter}/{int(args.patience)}) already exhausted in checkpoint; "
                  "skipping remaining epochs and moving to test evaluation.")
            break
        t_epoch = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            input_ids, attention_mask, labels = _unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = _calc_loss(task, criterion, logits, labels)
            if amp and scaler is not None:
                scaler.scale(loss).backward()
                if args.grad_clip and args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            bs = int(labels.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs
        train_loss = running_loss / max(1, seen)

        val_loss, val_pred = _run_eval(model, val_loader, device, task, criterion, amp, meta)
        val_metrics = _task_metrics(task, val_df, val_pred, meta)
        if monitor not in val_metrics:
            raise SystemExit(f"Monitor metric '{monitor}' not found. Available: {sorted(val_metrics)}")
        val_metric = float(val_metrics[monitor])

        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "epoch_time_sec": float(time.time() - t_epoch),
        }
        for k, v in val_metrics.items():
            row[f"val_{k}"] = float(v)
        history.append(row)
        epochs_ran += 1

        improved = (
            best_metric is None
            or (higher_better and val_metric > float(best_metric) + 1e-12)
            or ((not higher_better) and val_metric < float(best_metric) - 1e-12)
        )
        if improved:
            best_metric = val_metric
            best_epoch = epoch
            best_val_metrics = val_metrics
            patience_counter = 0
            _save_best(best_path, model, config, vocab, epoch, val_metrics)
        else:
            patience_counter += 1

        atomic_write_dataframe(pd.DataFrame(history), out_dir / "history.csv", index=False, encoding="utf-8")
        plot_loss_curve(
            history,
            out_dir / "loss_curve.png",
            title=f"{args.dataset} / {args.model} / {task} / seed{args.seed}",
        )
        if args.save_full_checkpoint:
            _save_full_checkpoint(
                ckpt_path, model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch,
                history, val_metrics, config, vocab, monitor, patience_counter=patience_counter,
                best_val_metrics=best_val_metrics,
            )
        _copy_to_backup(
            out_dir,
            args.backup_dir,
            ["checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png"],
        )
        print(
            f"[epoch {epoch:02d}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_{monitor}={val_metric:.4f} lr={lr_now:.2e} time={format_seconds(time.time() - t_epoch)}"
            + (" *best*" if improved else "")
        )
        if args.patience and patience_counter >= int(args.patience):
            print(f"[early stop] no improvement in '{monitor}' for {patience_counter} epochs.")
            break

    # Restore the best checkpoint for test evaluation.
    best_loaded = False
    if best_path.exists():
        try:
            best_payload = torch_load(best_path, map_location="cpu")
            state = best_payload.get("model_state") if isinstance(best_payload, dict) else None
            if not isinstance(state, dict):
                raise ValueError("best_model.pt has no model_state")
            current_state = model.state_dict()
            if set(state.keys()) != set(current_state.keys()):
                raise ValueError("state_dict keys do not match current model")
            for key, value in state.items():
                if tuple(value.shape) != tuple(current_state[key].shape):
                    raise ValueError(f"shape mismatch for {key}")
            model.load_state_dict(state)
            best_loaded = True
            # Keep summary metadata consistent with the weights actually evaluated:
            # always take epoch / val_metrics from the loaded best_model.pt when available.
            payload_metrics = best_payload.get("val_metrics")
            if isinstance(payload_metrics, dict) and payload_metrics:
                best_val_metrics = payload_metrics
                if best_payload.get("epoch") is not None:
                    best_epoch = int(best_payload["epoch"])
                if monitor in best_val_metrics:
                    best_metric = float(best_val_metrics[monitor])
            elif best_val_metrics is None:
                best_val_metrics = payload_metrics
                best_epoch = best_payload.get("epoch", best_epoch)
        except Exception as e:
            print(f"[warn] could not load best_model.pt ({e}); using current model as fallback best.")
    if not best_loaded:
        # Defensive fallback: normally best_model.pt is saved on epoch 1, but if an
        # interrupted/corrupted run lost it, still write a loadable artifact for app/ensemble.
        fallback_epoch = int(best_epoch) if best_epoch is not None else max(1, start_epoch - 1)
        try:
            _save_best(best_path, model, config, vocab, fallback_epoch, best_val_metrics or {})
        except Exception as e:
            print(f"[warn] could not overwrite corrupted best_model.pt ({e}); continuing with current model.")
        if best_val_metrics is None:
            best_val_metrics = {}
        if best_epoch is None:
            best_epoch = fallback_epoch
    model.to(device)

    test_loss, test_pred = _run_eval(model, test_loader, device, task, criterion, amp, meta)
    test_metrics = _task_metrics(task, test_df, test_pred, meta)
    pred_df = _prediction_frame(test_df, test_pred, meta)
    eval_time = time.time() - t_start
    summary_extra = {
        "params": params,
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "monitor": monitor,
        "higher_is_better": higher_better,
        "train_time_sec": float(eval_time),
        "epochs_ran": int(epochs_ran),
        "test_loss": float(test_loss),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "checkpoint_saved": bool(ckpt_path.exists()),
        # Transformer runs remove the large optimizer checkpoint right after _SUCCESS.json
        # is written (unless --keep_final_checkpoint / --no-save_full_checkpoint).
        "checkpoint_removed_after_completion": bool(
            args.model == "transformer" and args.save_full_checkpoint and not args.keep_final_checkpoint
        ),
    }
    _write_outputs(
        out_dir,
        args,
        meta,
        test_metrics,
        pred_df,
        summary_extra,
        artifact="best_model.pt",
        loadable_in_app=True,
        config=config,
        val_metrics=best_val_metrics,
    )
    print(f"[test] " + ", ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))
    # A completed run (all outputs + _SUCCESS.json written) never needs the large optimizer
    # checkpoint for resume again. Removing it frees ~0.8-1.3 GB per Transformer run on
    # disk (9 runs would otherwise occupy ~10+ GB). Interrupted runs never reach here,
    # so their checkpoint.pt stays available for --resume.
    if (
        args.model == "transformer"
        and args.save_full_checkpoint
        and not args.keep_final_checkpoint
        and ckpt_path.exists()
        and (out_dir / "_SUCCESS.json").exists()
    ):
        try:
            ckpt_path.unlink()
            print(f"[cleanup] removed completed-run optimizer checkpoint to save disk space: {ckpt_path}")
        except OSError as e:
            print(f"[warn] could not remove completed-run checkpoint {ckpt_path}: {e}")
    print(f"[done] outputs -> {out_dir} ({format_seconds(eval_time)})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    set_seed(int(args.seed))
    resolved = _resolve(args)
    args, cfg, meta, splits = resolved["args"], resolved["cfg"], resolved["meta"], resolved["splits"]

    # Limit / balance data (balance only applies to the training split).
    if args.max_samples:
        splits = {s: _limit_df(df, int(args.max_samples), int(args.seed)) for s, df in splits.items()}
    else:
        splits = {s: df.reset_index(drop=True) for s, df in splits.items()}
    if args.balance_train and args.model not in ("mean", "tfidf_ridge", "tfidf_logreg"):
        splits["train"] = _balance_df(splits["train"], int(args.seed))
    elif args.balance_train:
        splits["train"] = _balance_df(splits["train"], int(args.seed))

    texts = {s: _make_texts(splits[s], args.input_mode) for s in splits}
    if "o" in args.input_mode and all(len(t) == 0 for t in texts["train"]):
        print(f"[warn] input_mode='{args.input_mode}' includes options but none are available for {args.dataset}.")

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        run_name = f"{args.model}_{args.task}_{args.input_mode}_seed{args.seed}"
        out_dir = ROOT / "saved_models" / args.dataset / run_name
    out_dir = ensure_dir(out_dir)

    print(f"[config] out_dir={out_dir} mode={args.input_mode} balance_train={args.balance_train} max_samples={args.max_samples}")

    # Completed runs must never be retrained (unless the user chooses a new out_dir or --force).
    if args.resume and is_run_complete(out_dir):
        print(f"[skip] {out_dir} already finished. Completed runs are not retrained.")
        return 0

    # Prepare the output directory for either an interrupted resume or a fresh run.
    resume_ckpt_exists = bool(args.resume and (out_dir / "checkpoint.pt").exists())
    if resume_ckpt_exists:
        # Keep checkpoint.pt / best_model.pt / history.csv / loss_curve.png for resuming;
        # only remove final outputs (they will be rewritten after test evaluation).
        stale_files = ["_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json"]
    else:
        # Fresh run (or resume without a checkpoint): remove all known outputs from any
        # previous attempt so a crash cannot leave a stale checkpoint/completion marker.
        stale_files = [
            "_SUCCESS.json", "metrics.json", "predictions_test.csv", "model_card.json",
            "checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png",
            "config.json", "baseline_model.joblib", "baseline.json",
        ]
    for fname in stale_files:
        stale_path = out_dir / fname
        if stale_path.exists():
            try:
                stale_path.unlink()
            except OSError as e:
                print(f"[warn] could not remove stale file {stale_path}: {e}")

    try:
        if args.model in ("mean", "tfidf_ridge", "tfidf_logreg"):
            _run_baseline(args, meta, splits, texts, out_dir)
        else:
            _run_neural(args, cfg, meta, splits, texts, out_dir)
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda error" in msg:
            print(
                "[hint] GPU 运行失败（显存不足或 CUDA 错误）：请降低 --batch_size（如 8 或 4）或 --max_len 后"
                "重新运行同一命令；未完成的 run 会按新配置自动从 epoch 1 重新开始，其余已完成 run 不受影响。"
            )
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
