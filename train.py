# -*- coding: utf-8 -*-
"""Unified training / evaluation entry point for Question Difficulty Prediction.

Examples
--------
Smoke test on the synthetic sample:
    python train.py --dataset sample --model ms_attn_net --task regression --epochs 3

Real experiment (after data preparation):
    python train.py --dataset dtqdc --model qdp_transformer --task regression --seed 42 \
        --out_dir results/runs/dtqdc_qdp_transformer_regression_qo_seed42
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

# Import utils first so that cache directories are redirected into the project.
import utils  # noqa: F401
from utils import (
    ROOT,
    atomic_copy_file,
    atomic_joblib_dump,
    atomic_write_dataframe,
    build_vocab,
    collate_lstm,
    compute_class_weights,
    compute_classification_metrics,
    compute_regression_metrics,
    encode_text,
    ensure_dir,
    format_seconds,
    get_device,
    is_higher_better,
    is_run_complete,
    make_cosine_scheduler,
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
    BalancedOrdinalLoss,
    CoralLoss,
    DifficultyRegressionLoss,
    NUM_PSYCH_FEATURES,
    build_model,
    compute_ordinal_sample_class_weights,
    coral_probs_np,
)
from models.features import FeatureScaler, extract_psychometric_features_batch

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
    parser.add_argument("--file_path", type=str, help="Unified split CSV overriding the default files")
    parser.add_argument("--dataset", required=True, choices=["dtqdc", "racepp", "qdiff", "sample"])
    parser.add_argument("--model", required=True, choices=ALL_MODELS)
    parser.add_argument("--task", choices=["regression", "classification", "ordinal"], default=None)
    parser.add_argument("--input_mode", choices=["q", "qo", "qc", "qoc"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default=None)
    parser.add_argument("--llrd", type=float, default=None, help="Layer-wise LR decay for qdp_transformer.")
    parser.add_argument("--head_lr_mult", type=float, default=None, help="LR multiplier for task head / fusion.")
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--encoder_name", type=str, default=None)
    parser.add_argument("--min_freq", type=int, default=None)
    parser.add_argument("--max_vocab", type=int, default=30000)
    parser.add_argument("--max_samples", type=int, default=None, help="Cap each split (for smoke tests).")
    parser.add_argument("--balance_train", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--reg_loss", choices=["mse", "bce", "huber"], default=None)
    parser.add_argument("--use_psych_features", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rank_loss_weight", type=float, default=None)
    parser.add_argument("--aux_ordinal_weight", type=float, default=None)
    parser.add_argument("--drps_weight", type=float, default=None)
    parser.add_argument("--ordinal_balanced", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--grad_checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--monitor", type=str, default=None)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp_dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_full_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_every_minutes", type=float, default=10.0)
    parser.add_argument("--save_every_steps", type=int, default=0)
    parser.add_argument(
        "--keep_final_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the (large) optimizer checkpoint.pt of a Transformer run after it has fully completed. "
        "By default it is removed once _SUCCESS.json is written, to save disk space; "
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


def _extract_features_df(df: pd.DataFrame, input_mode: str) -> np.ndarray:
    return extract_psychometric_features_batch(
        df["question"].astype(str).tolist(),
        df["options"].astype(str).tolist(),
        df["context"].astype(str).tolist(),
        input_mode=input_mode,
    )


def _targets(df: pd.DataFrame, task: str) -> np.ndarray:
    if task == "regression":
        return df["label"].astype(np.float32).values
    return df["class_label"].astype(np.int64).values


def _default_qdp_encoder(dataset: str, cfg: dict) -> Optional[str]:
    if dataset == "dtqdc":
        return "hfl/chinese-roberta-wwm-ext"
    if dataset in ("racepp", "qdiff"):
        return "roberta-base"
    return cfg.get("default_encoder")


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

    meta, splits = load_dataset_bundle(args.dataset, file_path=args.file_path)
    num_classes = int(meta["num_classes"])

    is_transformer = args.model in ("transformer", "qdp_transformer")
    is_innovative = args.model in ("ms_attn_net", "qdp_transformer")

    if args.embed_dim is None:
        args.embed_dim = 192 if args.model == "ms_attn_net" else 128
    if args.hidden_dim is None:
        args.hidden_dim = 160 if args.model == "ms_attn_net" else 128
    if args.epochs is None:
        if is_transformer:
            args.epochs = int(cfg.get("transformer_epochs", 4))
        else:
            args.epochs = int(cfg.get("default_epochs", 10))
    if args.max_len is None:
        args.max_len = int(cfg.get("default_max_len", 128))
    if args.encoder_name is None:
        args.encoder_name = (
            _default_qdp_encoder(args.dataset, cfg)
            if args.model == "qdp_transformer"
            else cfg.get("default_encoder")
        )
    vram_gb = _gpu_total_vram_gb() if (torch.cuda.is_available() and args.device != "cpu") else 0.0
    is_deberta = "deberta" in str(args.encoder_name or "").lower()
    if args.batch_size is None:
        if args.model == "qdp_transformer" and not is_deberta and vram_gb >= 20.0:
            args.batch_size = 32
        elif args.model == "qdp_transformer" and is_deberta:
            args.batch_size = 16 if vram_gb >= 20.0 else 8
        elif args.model == "qdp_transformer" and args.dataset == "racepp":
            args.batch_size = 16
        elif is_transformer:
            args.batch_size = 32 if (vram_gb >= 20.0 and args.dataset != "racepp") else 16
        else:
            args.batch_size = 64
    if args.grad_accum_steps is None:
        if args.model == "qdp_transformer" and args.dataset == "racepp":
            args.grad_accum_steps = 1 if int(args.batch_size) >= 32 else 2
        else:
            args.grad_accum_steps = 1
    args.grad_accum_steps = max(1, int(args.grad_accum_steps))
    if args.lr is None:
        if is_transformer:
            eff_bs = int(args.batch_size) * int(args.grad_accum_steps)
            args.lr = 3e-5 if (args.model == "qdp_transformer" and (args.dataset == "qdiff" or eff_bs >= 32)) else 2e-5
        else:
            args.lr = 1e-3
    if args.weight_decay is None:
        if is_transformer:
            args.weight_decay = 0.01
        elif args.model == "ms_attn_net":
            args.weight_decay = 1e-3
        else:
            args.weight_decay = 1e-4
    if args.dropout is None:
        args.dropout = 0.1 if is_transformer else 0.3
    if args.min_freq is None:
        args.min_freq = int(cfg.get("min_freq", 2))
    if args.num_workers is None:
        args.num_workers = 2 if (torch.cuda.is_available() and args.device != "cpu" and platform.system() == "Linux") else 0
    if args.balance_train is None:
        args.balance_train = bool(cfg.get("balance_train_default", False))
    if args.monitor is None:
        args.monitor = "rmse" if task == "regression" else "macro_f1"
    if args.scheduler is None:
        args.scheduler = "cosine" if is_innovative else "linear"
    if args.llrd is None:
        args.llrd = 0.95 if args.model == "qdp_transformer" else 1.0
    if args.head_lr_mult is None:
        args.head_lr_mult = 2.5 if args.model == "qdp_transformer" else 1.0
    if args.reg_loss is None:
        args.reg_loss = "mse" if args.model == "qdp_transformer" else ("huber" if is_innovative else "mse")
    if args.use_psych_features is None:
        args.use_psych_features = bool(is_innovative)
    if args.rank_loss_weight is None:
        if args.model == "qdp_transformer" and task == "regression":
            args.rank_loss_weight = 0.03
        elif is_innovative and task == "regression":
            args.rank_loss_weight = 0.25
        else:
            args.rank_loss_weight = 0.0
    if args.aux_ordinal_weight is None:
        if args.model == "qdp_transformer" and task == "regression" and num_classes > 1:
            args.aux_ordinal_weight = 0.02
        elif is_innovative and task == "regression" and num_classes > 1:
            args.aux_ordinal_weight = 0.15
        else:
            args.aux_ordinal_weight = 0.0
    if args.drps_weight is None:
        if args.model == "qdp_transformer" and task == "ordinal":
            args.drps_weight = 0.2
        elif is_innovative and task == "ordinal":
            args.drps_weight = 0.3
        else:
            args.drps_weight = 0.0
    if args.ordinal_balanced is None:
        args.ordinal_balanced = bool(is_innovative and task == "ordinal")
    if args.grad_checkpointing is None:
        needs_gc = (
            args.model == "qdp_transformer"
            and (int(args.max_len) >= 256 or "deberta" in str(args.encoder_name or "").lower())
        )
        if needs_gc and torch.cuda.is_available():
            args.grad_checkpointing = bool(_gpu_total_vram_gb() < 20.0)
        else:
            args.grad_checkpointing = bool(needs_gc)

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
    # ordinal (CORAL / OrderedLogit)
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


def _norm_question(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _compute_unseen_test_metrics(
    task: str,
    train_questions: List[str],
    test_df: pd.DataFrame,
    test_pred: dict,
    meta: dict,
) -> Tuple[Optional[Dict[str, float]], int, int]:
    """Evaluate metrics on test questions not verbatim present in train split."""
    total_n = int(len(test_df))
    if total_n == 0:
        return None, 0, 0
    train_set = {_norm_question(q) for q in train_questions}
    mask = np.array([_norm_question(q) not in train_set for q in test_df["question"].astype(str).tolist()], dtype=bool)
    unseen_n = int(mask.sum())
    if unseen_n == 0:
        return None, 0, total_n
    sub_df = test_df.iloc[mask].reset_index(drop=True)
    sub_pred = {
        "score": np.asarray(test_pred["score"])[mask],
        "levels": np.asarray(test_pred["levels"])[mask],
        "probs": np.asarray(test_pred["probs"])[mask] if test_pred.get("probs") is not None else None,
        "boundary": np.asarray(test_pred["boundary"])[mask] if test_pred.get("boundary") is not None else None,
    }
    return _task_metrics(task, sub_df, sub_pred, meta), unseen_n, total_n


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


def _sync_backup(out_dir: Path, backup_dir: Optional[str], files: List[str]) -> None:
    if not backup_dir:
        return
    bdir = ensure_dir(backup_dir)
    for name in files:
        src = out_dir / name
        if src.exists():
            try:
                atomic_copy_file(src, bdir / name, retries=3)
            except Exception as e:  # pragma: no cover - backup should never crash training
                print(f"[warn] backup failed for {name}: {e}")


def _restore_from_backup(out_dir: Path, backup_dir: Optional[str]) -> None:
    if not backup_dir:
        return
    bdir = Path(backup_dir)
    if not bdir.exists():
        return
    b_ckpt = bdir / "checkpoint.pt"
    l_ckpt = out_dir / "checkpoint.pt"
    if not b_ckpt.exists():
        return
    if l_ckpt.exists() and b_ckpt.stat().st_mtime <= l_ckpt.stat().st_mtime + 1.0:
        return
    print(f"[resume] restoring newer checkpoint/state from backup_dir: {bdir}")
    for name in ["checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png", "config.json"]:
        src = bdir / name
        if src.exists():
            try:
                atomic_copy_file(src, out_dir / name, retries=3)
            except Exception as e:
                print(f"[warn] failed restoring {name} from backup_dir: {e}")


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
    val_pred_df: Optional[pd.DataFrame] = None,
    backup_dir: Optional[str] = None,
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
    if val_pred_df is not None:
        atomic_write_dataframe(val_pred_df, out_dir / "predictions_val.csv", index=False, encoding="utf-8")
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
    if backup_dir:
        _sync_backup(
            out_dir,
            backup_dir,
            [
                "config.json",
                "history.csv",
                "loss_curve.png",
                "best_model.pt",
                "baseline.json",
                "baseline_model.joblib",
                "metrics.json",
                "predictions_val.csv",
                "predictions_test.csv",
                "model_card.json",
                "_SUCCESS.json",
            ],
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
                "grad_accum_steps": int(args.grad_accum_steps),
                "lr": float(args.lr),
                "weight_decay": float(args.weight_decay),
                "dropout": float(args.dropout),
                "warmup_ratio": float(args.warmup_ratio),
                "scheduler": args.scheduler,
                "llrd": float(args.llrd),
                "head_lr_mult": float(args.head_lr_mult),
                "grad_clip": float(args.grad_clip),
                "patience": int(args.patience),
                "reg_loss": args.reg_loss,
                "class_weight": bool(args.class_weight),
                "label_smoothing": float(args.label_smoothing),
                "use_psych_features": bool(args.use_psych_features),
                "rank_loss_weight": float(args.rank_loss_weight),
                "aux_ordinal_weight": float(args.aux_ordinal_weight),
                "drps_weight": float(args.drps_weight),
                "ordinal_balanced": bool(args.ordinal_balanced),
                "grad_checkpointing": bool(args.grad_checkpointing),
                "seed": int(args.seed),
                "balance_train": bool(args.balance_train),
                "max_samples": args.max_samples,
                "use_amp": bool(args.amp),
                "amp_dtype": args.amp_dtype,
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
    """Truncate a baseline input to the same token budget used by neural models."""
    toks = tokenize_text(text)
    if max_len is not None and int(max_len) > 0 and len(toks) > int(max_len):
        toks = toks[: int(max_len)]
    return " ".join(toks)


def _run_baseline(
    args,
    meta: dict,
    splits: dict,
    texts: Dict[str, List[str]],
    out_dir: Path,
    raw_train_questions: List[str],
) -> None:
    task = args.task
    K = int(meta["num_classes"])
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    centers = [float(x) for x in meta.get("class_score_centers", [])]
    thresholds = [float(x) for x in meta.get("label_thresholds", [])]
    t0 = time.time()
    artifact_file = None

    def _predict_mean(n_rows: int) -> dict:
        if task == "regression":
            constant = float(np.mean(train_df["label"].astype(float).values))
            raw_score = np.full(n_rows, constant, dtype=float)
            return {
                "score": np.clip(raw_score, 0, 1),
                "levels": np.clip(map_scores_to_levels(raw_score, thresholds), 0, K - 1) if thresholds else np.zeros(n_rows, dtype=int),
                "probs": None,
                "boundary": None,
                "_payload": {"kind": "mean", "task": task, "constant": constant},
            }
        counts = train_df["class_label"].value_counts()
        const_cls = int(counts.idxmax())
        probs = np.zeros((n_rows, K), dtype=float)
        probs[:, const_cls] = 1.0
        return {
            "score": np.full(n_rows, centers[const_cls] if len(centers) == K else const_cls / max(1, K - 1)),
            "levels": np.full(n_rows, const_cls, dtype=int),
            "probs": probs,
            "boundary": None,
            "_payload": {"kind": "mean", "task": task, "constant_class": const_cls},
        }

    if args.model == "mean":
        pred_val = _predict_mean(len(val_df))
        pred = _predict_mean(len(test_df))
        save_payload = pred.pop("_payload")
        pred_val.pop("_payload", None)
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
        val_texts = [_truncate_for_tfidf(t, args.max_len) for t in texts["val"]]
        test_texts = [_truncate_for_tfidf(t, args.max_len) for t in texts["test"]]
        X_train = vec.fit_transform(train_texts)
        X_val = vec.transform(val_texts)
        X_test = vec.transform(test_texts)
        if task == "regression":
            estimator = Ridge(alpha=1.0)
            estimator.fit(X_train, train_df["label"].astype(float).values)

            def _pred_reg(X_mat):
                raw = np.clip(estimator.predict(X_mat), 0.0, 1.0)
                return {
                    "score": raw,
                    "levels": np.clip(map_scores_to_levels(raw, thresholds), 0, K - 1) if thresholds else np.zeros(len(raw), dtype=int),
                    "probs": None,
                    "boundary": None,
                }

            pred_val = _pred_reg(X_val)
            pred = _pred_reg(X_test)
        else:
            estimator = LogisticRegression(
                max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs"
            )
            estimator.fit(X_train, train_df["class_label"].astype(int).values)

            def _pred_cls(X_mat, n_rows: int):
                raw_probs = estimator.predict_proba(X_mat)
                probs = np.zeros((n_rows, K), dtype=float)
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
                return {"score": np.clip(score, 0, 1), "levels": levels, "probs": probs, "boundary": None}

            pred_val = _pred_cls(X_val, len(val_df))
            pred = _pred_cls(X_test, len(test_df))

        artifact_file = "baseline_model.joblib"
        atomic_joblib_dump(
            {"vectorizer": vec, "estimator": estimator, "task": task, "model": args.model, "input_mode": args.input_mode},
            out_dir / artifact_file,
        )
        artifact = None

    val_metrics = _task_metrics(task, val_df, pred_val, meta)
    test_metrics = _task_metrics(task, test_df, pred, meta)
    unseen_metrics, unseen_n, total_test_n = _compute_unseen_test_metrics(
        task, raw_train_questions, test_df, pred, meta
    )
    val_pred_df = _prediction_frame(val_df, pred_val, meta)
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
        "test_metrics_unseen": unseen_metrics,
        "unseen_test_count": unseen_n,
        "total_test_count": total_test_n,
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
        val_metrics=val_metrics,
        val_pred_df=val_pred_df,
        backup_dir=args.backup_dir,
    )
    print(f"[baseline:{args.model}] test metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))
    print(f"[done] outputs -> {out_dir} ({format_seconds(elapsed)})")


# ---------------------------------------------------------------------------
# Neural training
# ---------------------------------------------------------------------------
class _TransformerDataset(Dataset):
    def __init__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        aux_labels: Optional[torch.Tensor] = None,
    ):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels
        self.features = features
        self.aux_labels = aux_labels

    def __len__(self) -> int:
        return int(self.input_ids.size(0))

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
        if self.features is not None:
            item["features"] = self.features[idx]
        if self.aux_labels is not None:
            item["aux_labels"] = self.aux_labels[idx]
        return item


def _collate_transformer(batch: List[dict]) -> dict:
    """Dynamically trim trailing all-padding positions to a multiple of 8 per batch."""
    input_ids = torch.stack([b["input_ids"] for b in batch], dim=0)
    attention_mask = torch.stack([b["attention_mask"] for b in batch], dim=0)
    labels = torch.stack([b["labels"] for b in batch], dim=0)
    seq_len = int(input_ids.size(1))
    if seq_len > 0:
        max_valid = int(attention_mask.sum(dim=1).max().item())
        padded = min(seq_len, max(8, ((max_valid + 7) // 8) * 8))
        input_ids = input_ids[:, :padded]
        attention_mask = attention_mask[:, :padded]
    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if "features" in batch[0]:
        out["features"] = torch.stack([b["features"] for b in batch], dim=0)
    if "aux_labels" in batch[0]:
        out["aux_labels"] = torch.stack([b["aux_labels"] for b in batch], dim=0)
    return out


def _make_length_bucketed_order(
    lengths: np.ndarray,
    batch_size: int,
    mega_mult: int = 50,
) -> List[int]:
    """Shuffle indices into megabatches sorted by length, then shuffle batch order.

    Reduces intra-batch padding waste significantly for dynamic padding while
    preserving stochastic gradient diversity across batches and remaining a plain
    index permutation compatible with exact mid-epoch checkpoint resume.
    """
    n = int(len(lengths))
    if n <= 1:
        return list(range(n))
    bs = max(1, int(batch_size))
    perm = np.random.permutation(n)
    mega = max(bs * max(1, int(mega_mult)), bs)
    chunks: List[np.ndarray] = []
    for start in range(0, n, mega):
        window = perm[start : start + mega]
        window_sorted = window[np.argsort(-lengths[window], kind="stable")]
        for b_start in range(0, len(window_sorted), bs):
            chunks.append(window_sorted[b_start : b_start + bs])
    chunk_perm = np.random.permutation(len(chunks))
    order: List[int] = []
    for ci in chunk_perm:
        order.extend(int(x) for x in chunks[int(ci)])
    return order


def _make_adamw(params_or_groups, device: torch.device, **kwargs) -> Tuple[torch.optim.Optimizer, bool]:
    """Use CUDA fused AdamW kernel when available for higher GPU utilization."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params_or_groups, fused=True, **kwargs), True
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params_or_groups, **kwargs), False


def _gpu_total_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    try:
        return float(torch.cuda.get_device_properties(0).total_memory) / 1e9
    except Exception:
        try:
            _, total_b = torch.cuda.mem_get_info()
            return float(total_b) / 1e9
        except Exception:
            return 0.0


def _configure_cuda_perf(device: torch.device) -> bool:
    """Enable TF32 on Ampere/Ada+ CUDA GPUs (L4/A100/RTX 30/40) for fast stable FP32 matmuls."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            return False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        return True
    except Exception:
        return False


def _state_dict_is_finite(state_dict: Optional[dict]) -> bool:
    if not isinstance(state_dict, dict):
        return False
    for val in state_dict.values():
        if torch.is_tensor(val) and val.is_floating_point():
            if not bool(torch.isfinite(val).all().item()):
                return False
    return True


def _native_bf16_supported() -> bool:
    """Return True only when the CUDA GPU supports hardware BF16 (sm_80+, not T4 emulation)."""
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            return False
    except Exception:
        pass
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _resolve_amp(device: torch.device, amp_enabled: bool, amp_dtype: str, encoder_name: Optional[str]):
    if not (amp_enabled and device.type == "cuda"):
        return False, torch.float32, False
    enc_low = str(encoder_name or "").lower()
    bf16_ok = _native_bf16_supported()

    if amp_dtype == "fp32":
        return False, torch.float32, False
    if amp_dtype == "bf16":
        if bf16_ok:
            return True, torch.bfloat16, False
        print("[warn] --amp_dtype bf16 requested but GPU lacks native BF16; falling back to fp16.")
        return True, torch.float16, True
    if amp_dtype == "fp16":
        return True, torch.float16, True
    # auto
    if "deberta" in enc_low:
        # DeBERTa-v3 in transformers 5.x can hit NaN under both FP16 (T4) and BF16 (L4);
        # FP32 (+ TF32 on sm_80+ GPUs) is numerically rock-solid and fast on Tensor Cores.
        return False, torch.float32, False
    if bf16_ok:
        return True, torch.bfloat16, False
    return True, torch.float16, True


def _autocast_ctx(enabled: bool, dtype: torch.dtype):
    if enabled and dtype in (torch.float16, torch.bfloat16):
        return torch.amp.autocast("cuda", dtype=dtype)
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
        features = batch["features"].to(device, non_blocking=True) if "features" in batch else None
        aux_labels = batch["aux_labels"].to(device, non_blocking=True) if "aux_labels" in batch else None
    else:
        input_ids, attention_mask, labels = batch
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        features = None
        aux_labels = None
    return input_ids, attention_mask, labels, features, aux_labels


def _forward_model(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, features: Optional[torch.Tensor]):
    if features is not None and hasattr(model, "use_psych_features"):
        return model(input_ids=input_ids, attention_mask=attention_mask, features=features)
    return model(input_ids=input_ids, attention_mask=attention_mask)


def _resume_mismatch(old_cfg: dict, new_cfg: dict) -> List[str]:
    """Return mismatched keys that make a checkpoint incompatible with current args."""
    mismatches: List[str] = []
    for key in [
        "dataset", "model_name", "task", "input_mode", "seed",
        "max_len", "encoder_name", "tokenizer_name",
    ]:
        if str(old_cfg.get(key)) != str(new_cfg.get(key)):
            mismatches.append(key)
    if old_cfg.get("monitor") is not None and str(old_cfg.get("monitor")) != str(new_cfg.get("monitor")):
        mismatches.append("monitor")
    old_mk = {k: v for k, v in (old_cfg.get("model_kwargs") or {}).items() if k != "grad_checkpointing"}
    new_mk = {k: v for k, v in (new_cfg.get("model_kwargs") or {}).items() if k != "grad_checkpointing"}
    if old_mk != new_mk:
        mismatches.append("model_kwargs")
    old_h = old_cfg.get("resolved_hyperparams") or {}
    new_h = new_cfg.get("resolved_hyperparams") or {}
    for key in [
        "batch_size", "grad_accum_steps", "lr", "weight_decay", "dropout",
        "warmup_ratio", "scheduler", "llrd", "head_lr_mult",
        "grad_clip", "reg_loss", "class_weight", "label_smoothing",
        "use_psych_features", "rank_loss_weight", "aux_ordinal_weight",
        "drps_weight", "ordinal_balanced",
        "balance_train", "max_samples",
    ]:
        if key in old_h and key in new_h and old_h.get(key) != new_h.get(key):
            mismatches.append(f"resolved_hyperparams.{key}")
    return mismatches


def _discard_training_state(out_dir: Path) -> None:
    for fname in [
        "checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png",
        "config.json", "model_card.json", "metrics.json",
        "predictions_val.csv", "predictions_test.csv",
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
        return criterion(logits.float(), labels.long())
    return criterion(logits.float(), labels.long())


def _run_eval(model, loader, device, task, criterion, amp, amp_dtype, meta) -> Tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    logits_list = []
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, labels, features, _ = _unpack_batch(batch, device)
            with _autocast_ctx(amp, amp_dtype):
                logits = _forward_model(model, input_ids, attention_mask, features)
                loss = _calc_loss(task, criterion, logits, labels)
            bs = int(labels.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            logits_list.append(logits.detach().float().cpu().numpy())
    logits_arr = np.concatenate(logits_list, axis=0) if logits_list else np.zeros((0, 1))
    pred = _decode_outputs(
        task, logits_arr, int(meta["num_classes"]),
        meta.get("label_thresholds") or [],
        meta.get("class_score_centers") or [],
    )
    return total_loss / max(1, total_n), pred


def _save_best(path: Path, model, config, vocab, epoch, val_metrics, feature_scaler_dict=None) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "model_state": state,
        "config": config,
        "vocab": vocab,
        "feature_scaler": feature_scaler_dict,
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
    except Exception as e:
        print(f"[warn] could not restore RNG state (continuing): {e}")


def _save_full_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_metric,
    best_epoch,
    history,
    val_metrics,
    config,
    vocab,
    monitor,
    patience_counter: int = 0,
    best_val_metrics: Optional[dict] = None,
    feature_scaler_dict: Optional[dict] = None,
    in_epoch: bool = False,
    epoch_order: Optional[List[int]] = None,
    epoch_samples_seen: int = 0,
    running_loss: float = 0.0,
    seen: int = 0,
    global_optim_step: int = 0,
) -> None:
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "in_epoch": bool(in_epoch),
        "epoch_order": list(epoch_order) if epoch_order is not None else None,
        "epoch_samples_seen": int(epoch_samples_seen),
        "running_loss": float(running_loss),
        "seen": int(seen),
        "global_optim_step": int(global_optim_step),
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
        "feature_scaler": feature_scaler_dict,
    }
    save_checkpoint(payload, path)


def _run_neural(
    args,
    cfg: dict,
    meta: dict,
    splits: dict,
    texts: Dict[str, List[str]],
    out_dir: Path,
    raw_train_questions: List[str],
) -> None:
    task = args.task
    K = int(meta["num_classes"])
    device = get_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA 不可用：当前 PyTorch 是 CPU-only 构建（或 CUDA 驱动不可用）。\n"
            "本地 GPU 训练请先运行： .venv/Scripts/python.exe scripts/local_env.py --install_cuda\n"
            "Colab 请在“代码执行程序 -> 更改运行时类型”选择 GPU；或改用 --device cpu。"
        )
    tf32_on = _configure_cuda_perf(device)
    amp, amp_dtype, use_scaler = _resolve_amp(device, bool(args.amp), args.amp_dtype, args.encoder_name)
    if device.type == "cuda":
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            dtype_label = str(amp_dtype).replace("torch.", "") if amp else "fp32"
            print(
                f"[gpu] {torch.cuda.get_device_name(0)} | VRAM {total_b / 1e9:.1f} GB"
                f" | free {free_b / 1e9:.1f} GB | AMP={dtype_label} | TF32={tf32_on} "
                f"| grad_accum={args.grad_accum_steps} | gc={bool(args.grad_checkpointing)}"
            )
        except Exception:
            pass
    set_seed(args.seed)

    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    y_train = _targets(train_df, task)
    y_val = _targets(val_df, task)
    y_test = _targets(test_df, task)

    use_psych = bool(args.use_psych_features and args.model in ("ms_attn_net", "qdp_transformer"))
    feature_scaler_dict: Optional[dict] = None
    feat_train = feat_val = feat_test = None
    if use_psych:
        t_feat = time.time()
        raw_train_f = _extract_features_df(train_df, args.input_mode)
        raw_val_f = _extract_features_df(val_df, args.input_mode)
        raw_test_f = _extract_features_df(test_df, args.input_mode)
        f_scaler = FeatureScaler().fit(raw_train_f)
        feat_train = f_scaler.transform(raw_train_f)
        feat_val = f_scaler.transform(raw_val_f)
        feat_test = f_scaler.transform(raw_test_f)
        feature_scaler_dict = f_scaler.to_dict()
        print(f"[features] extracted {feat_train.shape[1]} psychometric features in {format_seconds(time.time() - t_feat)}")

    use_aux_ordinal = bool(
        args.model in ("ms_attn_net", "qdp_transformer")
        and task == "regression"
        and K > 1
        and float(args.aux_ordinal_weight) > 0.0
    )
    aux_train = train_df["class_label"].astype(np.int64).values if use_aux_ordinal else None

    model_kwargs: dict
    tokenizer_name = None
    encoder_name = None
    train_collate = None
    train_seq_lengths: Optional[np.ndarray] = None
    if args.model in ("bilstm", "bilstm_attn", "ms_attn_net"):
        vocab = build_vocab(texts["train"], max_size=int(args.max_vocab), min_freq=int(args.min_freq))

        def make_pairs(txts, ys, feats=None, aux=None):
            out_pairs = []
            for i, (t, y) in enumerate(zip(txts, ys)):
                ids = encode_text(t, vocab, max_len=int(args.max_len))
                if feats is None and aux is None:
                    out_pairs.append((ids, float(y)))
                else:
                    f_i = feats[i] if feats is not None else None
                    a_i = int(aux[i]) if aux is not None else None
                    out_pairs.append((ids, float(y), f_i, a_i))
            return out_pairs

        train_ds = make_pairs(texts["train"], y_train, feat_train, aux_train)
        val_ds = make_pairs(texts["val"], y_val, feat_val, None)
        test_ds = make_pairs(texts["test"], y_test, feat_test, None)
        train_collate = collate_lstm
        val_loader = DataLoader(
            val_ds, batch_size=int(args.batch_size), shuffle=False,
            collate_fn=collate_lstm, num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_ds, batch_size=int(args.batch_size), shuffle=False,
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
        }
        if args.model in ("bilstm", "bilstm_attn"):
            model_kwargs["use_attention"] = bool(args.model == "bilstm_attn")
        else:
            model_kwargs["num_features"] = NUM_PSYCH_FEATURES if use_psych else 0
            model_kwargs["use_psych_features"] = use_psych
            model_kwargs["aux_ordinal"] = use_aux_ordinal
    elif args.model in ("transformer", "qdp_transformer"):
        from models.transformer_model import tokenize_texts

        vocab = None
        encoder_name = args.encoder_name
        tokenizer_name = encoder_name
        print(f"[tokenize] encoder={encoder_name} max_len={args.max_len} ...")
        t_tok = time.time()
        train_ids, train_mask = tokenize_texts(texts["train"], encoder_name, int(args.max_len))
        val_ids, val_mask = tokenize_texts(texts["val"], encoder_name, int(args.max_len))
        test_ids, test_mask = tokenize_texts(texts["test"], encoder_name, int(args.max_len))
        train_seq_lengths = train_mask.sum(dim=1).cpu().numpy()
        print(f"[tokenize] done in {format_seconds(time.time() - t_tok)}")
        label_dtype = torch.float32 if task == "regression" else torch.long
        train_ds = _TransformerDataset(
            train_ids,
            train_mask,
            torch.tensor(y_train, dtype=label_dtype),
            features=torch.from_numpy(feat_train) if feat_train is not None else None,
            aux_labels=torch.tensor(aux_train, dtype=torch.long) if aux_train is not None else None,
        )
        val_ds = _TransformerDataset(
            val_ids,
            val_mask,
            torch.tensor(y_val, dtype=label_dtype),
            features=torch.from_numpy(feat_val) if feat_val is not None else None,
        )
        test_ds = _TransformerDataset(
            test_ids,
            test_mask,
            torch.tensor(y_test, dtype=label_dtype),
            features=torch.from_numpy(feat_test) if feat_test is not None else None,
        )
        train_collate = _collate_transformer
        eval_batch_size = int(args.batch_size) * 2 if device.type == "cuda" else int(args.batch_size)
        val_loader = DataLoader(
            val_ds, batch_size=eval_batch_size, shuffle=False,
            num_workers=int(args.num_workers), pin_memory=device.type == "cuda",
            collate_fn=_collate_transformer,
        )
        test_loader = DataLoader(
            test_ds, batch_size=eval_batch_size, shuffle=False,
            num_workers=int(args.num_workers), pin_memory=device.type == "cuda",
            collate_fn=_collate_transformer,
        )
        model_kwargs = {
            "encoder_name": encoder_name,
            "num_classes": K,
            "task": task,
            "dropout": float(args.dropout),
        }
        if args.model == "qdp_transformer":
            model_kwargs["num_features"] = NUM_PSYCH_FEATURES if use_psych else 0
            model_kwargs["use_psych_features"] = use_psych
            model_kwargs["aux_ordinal"] = use_aux_ordinal
            model_kwargs["grad_checkpointing"] = bool(args.grad_checkpointing and device.type == "cuda")
            model_kwargs["residual_pool"] = True
    else:
        raise ValueError(f"Unsupported neural model: {args.model}")

    # Primary & auxiliary losses
    aux_criterion = None
    if task == "regression":
        if float(args.rank_loss_weight) > 0.0:
            criterion = DifficultyRegressionLoss(
                reg_loss=args.reg_loss, rank_loss_weight=float(args.rank_loss_weight)
            )
        elif args.reg_loss == "mse":
            criterion = _SigmoidLoss(nn.MSELoss())
        elif args.reg_loss == "bce":
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = _SigmoidLoss(nn.SmoothL1Loss(beta=0.08))
        if use_aux_ordinal:
            cls_w_aux = compute_ordinal_sample_class_weights(train_df["class_label"].astype(int).values, K)
            aux_criterion = BalancedOrdinalLoss(K, class_weight=cls_w_aux, drps_weight=0.2)
    elif task == "classification":
        weight = None
        if args.class_weight:
            weight = compute_class_weights(train_df["class_label"].astype(int).values, K).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=float(args.label_smoothing))
    else:
        if args.ordinal_balanced or float(args.drps_weight) > 0.0:
            cls_w = (
                compute_ordinal_sample_class_weights(train_df["class_label"].astype(int).values, K)
                if args.ordinal_balanced
                else None
            )
            criterion = BalancedOrdinalLoss(K, class_weight=cls_w, drps_weight=float(args.drps_weight))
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
                "use_psych_features": use_psych,
            },
        },
    )

    set_seed(args.seed)
    model = build_model(args.model, **model_kwargs).to(device)
    params = _count_params(model)
    if args.model == "qdp_transformer" and hasattr(model, "get_llrd_param_groups"):
        param_groups = model.get_llrd_param_groups(
            base_lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            llrd=float(args.llrd),
            head_lr_mult=float(args.head_lr_mult),
        )
        optimizer, fused_opt = _make_adamw(param_groups, device)
    else:
        optimizer, fused_opt = _make_adamw(
            model.parameters(), device, lr=float(args.lr), weight_decay=float(args.weight_decay)
        )
    print(
        f"[setup] dataset={args.dataset} model={args.model} task={task} input={args.input_mode} "
        f"seed={args.seed} device={device} params={params:,} "
        f"bs={args.batch_size}x{args.grad_accum_steps} lr={args.lr:.2e} "
        f"workers={args.num_workers} fused_opt={fused_opt} "
        f"splits={ {k: len(v) for k, v in splits.items()} }"
    )

    accum_steps = max(1, int(args.grad_accum_steps))
    batches_per_epoch = max(1, math.ceil(len(train_ds) / int(args.batch_size)))
    optim_steps_per_epoch = max(1, math.ceil(batches_per_epoch / accum_steps))
    total_steps = max(1, int(args.epochs) * optim_steps_per_epoch)
    if args.scheduler == "cosine":
        scheduler = make_cosine_scheduler(optimizer, total_steps, warmup_ratio=float(args.warmup_ratio))
    else:
        scheduler = make_linear_scheduler(optimizer, total_steps, warmup_ratio=float(args.warmup_ratio))
    scaler = _make_grad_scaler(use_scaler)

    monitor = args.monitor
    higher_better = is_higher_better(monitor)
    history: List[dict] = []
    start_epoch = 1
    best_metric = None
    best_epoch = None
    best_val_metrics = None
    patience_counter = 0
    resume_mid_epoch = False
    resume_epoch_order: Optional[List[int]] = None
    resume_epoch_samples_seen = 0
    resume_running_loss = 0.0
    resume_seen = 0
    global_optim_step = 0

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
            elif (not _state_dict_is_finite(ckpt.get("model_state"))) or (
                bool(ckpt.get("in_epoch", False)) and not math.isfinite(float(ckpt.get("running_loss", 0.0)))
            ):
                print(
                    "[warn] resume checkpoint contains non-finite weights/loss; "
                    "discarding corrupted checkpoint and starting this run from scratch."
                )
                _discard_training_state(out_dir)
                if args.backup_dir:
                    b_ckpt = Path(args.backup_dir) / "checkpoint.pt"
                    if b_ckpt.exists():
                        try:
                            b_ckpt.unlink()
                            print(f"[cleanup] removed corrupted backup checkpoint: {b_ckpt}")
                        except OSError as e:
                            print(f"[warn] could not remove corrupted backup checkpoint {b_ckpt}: {e}")
                ckpt = None
        except Exception as e:
            print(
                f"[warn] could not load checkpoint {ckpt_path} ({e}); "
                "discarding old checkpoint and starting this run from scratch."
            )
            _discard_training_state(out_dir)
            ckpt = None
        if ckpt is not None:
            model.load_state_dict(ckpt["model_state"])
            if ckpt.get("optimizer_state"):
                optimizer.load_state_dict(ckpt["optimizer_state"])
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
            in_epoch = bool(ckpt.get("in_epoch", False))
            if in_epoch and ckpt.get("epoch_order") is not None:
                start_epoch = int(ckpt.get("epoch", 1))
                resume_mid_epoch = True
                resume_epoch_order = list(ckpt["epoch_order"])
                resume_epoch_samples_seen = int(ckpt.get("epoch_samples_seen", 0))
                resume_running_loss = float(ckpt.get("running_loss", 0.0))
                resume_seen = int(ckpt.get("seen", 0))
            else:
                start_epoch = int(ckpt.get("epoch", 0)) + 1
            global_optim_step = int(ckpt.get("global_optim_step", 0))
            best_metric = ckpt.get("best_metric")
            best_epoch = ckpt.get("best_epoch")
            history = ckpt.get("history", [])
            best_val_metrics = ckpt.get("best_val_metrics") or ckpt.get("val_metrics")
            patience_counter = int(ckpt.get("patience_counter", 0))
            if ckpt.get("feature_scaler") is not None:
                feature_scaler_dict = ckpt.get("feature_scaler")
            if resume_mid_epoch:
                print(
                    f"[resume] mid-epoch at epoch {start_epoch} ({resume_epoch_samples_seen}/{len(train_ds)} samples); "
                    f"best_epoch={best_epoch} best_{monitor}={best_metric}"
                )
            else:
                print(f"[resume] from epoch {start_epoch - 1}; best_epoch={best_epoch} best_{monitor}={best_metric}")

    # Graceful preemption handler (Colab SIGTERM / Ctrl+C saves mid-epoch checkpoint before exiting)
    stop_requested = False
    prev_sigterm = None
    prev_sigint = None

    def _on_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[signal] received signal {signum}; will checkpoint cleanly at next step and exit.")

    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception:
        prev_sigterm = None
    try:
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _on_signal)
    except Exception:
        prev_sigint = None

    t_start = time.time()
    last_save_ts = time.time()
    epochs_ran = 0
    try:
        for epoch in range(start_epoch, int(args.epochs) + 1):
            if args.patience and patience_counter >= int(args.patience):
                print(
                    f"[early stop] patience ({patience_counter}/{int(args.patience)}) already exhausted in checkpoint; "
                    "skipping remaining epochs and moving to test evaluation."
                )
                break
            t_epoch = time.time()
            model.train()

            if resume_mid_epoch and resume_epoch_order is not None and len(resume_epoch_order) == len(train_ds):
                epoch_order = resume_epoch_order
                start_sample_idx = min(resume_epoch_samples_seen, len(train_ds))
                running_loss = resume_running_loss
                seen = resume_seen
                resume_mid_epoch = False
            else:
                if train_seq_lengths is not None:
                    epoch_order = _make_length_bucketed_order(train_seq_lengths, int(args.batch_size))
                else:
                    epoch_order = np.random.permutation(len(train_ds)).tolist()
                start_sample_idx = 0
                running_loss = 0.0
                seen = 0

            remaining_indices = epoch_order[start_sample_idx:]
            if remaining_indices:
                epoch_ds = Subset(train_ds, remaining_indices)
                loader_kwargs = {
                    "batch_size": int(args.batch_size),
                    "shuffle": False,
                    "num_workers": int(args.num_workers),
                    "pin_memory": device.type == "cuda",
                }
                if train_collate is not None:
                    loader_kwargs["collate_fn"] = train_collate
                epoch_loader = DataLoader(epoch_ds, **loader_kwargs)
                n_batches = len(epoch_loader)
                optimizer.zero_grad(set_to_none=True)
                epoch_loop_t0 = time.time()
                last_log_ts = epoch_loop_t0
                samples_this_pass = 0
                nonfinite_streak = 0
                accum_invalid = False

                for b_idx, batch in enumerate(epoch_loader):
                    input_ids, attention_mask, labels, features, aux_labels = _unpack_batch(batch, device)
                    with _autocast_ctx(amp, amp_dtype):
                        logits = _forward_model(model, input_ids, attention_mask, features)
                        loss = _calc_loss(task, criterion, logits, labels)
                        if aux_criterion is not None and aux_labels is not None:
                            aux_logits = getattr(model, "last_aux_logits", None)
                            if aux_logits is not None:
                                loss = loss + float(args.aux_ordinal_weight) * aux_criterion(aux_logits, aux_labels)
                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        nonfinite_streak += 1
                        accum_invalid = True
                        optimizer.zero_grad(set_to_none=True)
                        print(
                            f"[warn] non-finite loss ({loss_val}) at epoch {epoch} batch {b_idx + 1}/{n_batches} "
                            f"(streak={nonfinite_streak}); skipping update.",
                            flush=True,
                        )
                        if nonfinite_streak >= 5:
                            raise RuntimeError(
                                f"Aborting run due to {nonfinite_streak} consecutive non-finite loss/gradient steps."
                            )
                        continue
                    loss_scaled = loss / float(accum_steps)
                    if amp and scaler is not None:
                        scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()

                    bs = int(labels.shape[0])
                    running_loss += loss_val * bs
                    seen += bs
                    samples_this_pass += bs
                    now_ts = time.time()
                    if (now_ts - last_log_ts) >= 25.0 and (b_idx + 1) < n_batches:
                        elapsed_ep = max(1e-6, now_ts - epoch_loop_t0)
                        rate = samples_this_pass / elapsed_ep
                        rem_samples = max(0, len(train_ds) - seen)
                        eta_sec = rem_samples / max(1e-6, rate)
                        pct = 100.0 * seen / max(1, len(train_ds))
                        print(
                            f"[epoch {epoch:02d}/{args.epochs}] {seen}/{len(train_ds)} ({pct:.1f}%) "
                            f"loss={running_loss / max(1, seen):.4f} speed={rate:.1f} samples/s "
                            f"eta={format_seconds(eta_sec)}",
                            flush=True,
                        )
                        last_log_ts = now_ts

                    is_last_batch = (b_idx + 1) == n_batches
                    is_accum_boundary = ((b_idx + 1) % accum_steps == 0) or is_last_batch
                    if is_accum_boundary:
                        optim_stepped = True
                        if accum_invalid:
                            accum_invalid = False
                            optim_stepped = False
                            optimizer.zero_grad(set_to_none=True)
                        elif amp and scaler is not None:
                            if args.grad_clip and args.grad_clip > 0:
                                scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                            scale_before = scaler.get_scale()
                            scaler.step(optimizer)
                            scaler.update()
                            optim_stepped = scaler.get_scale() >= scale_before
                            if optim_stepped:
                                nonfinite_streak = 0
                        else:
                            if args.grad_clip and args.grad_clip > 0:
                                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                                grad_ok = bool(torch.isfinite(grad_norm).all().item())
                            else:
                                grad_ok = all(
                                    bool(torch.isfinite(p.grad).all().item())
                                    for p in model.parameters()
                                    if p.grad is not None
                                )
                            if grad_ok:
                                optimizer.step()
                                nonfinite_streak = 0
                            else:
                                optim_stepped = False
                                nonfinite_streak += 1
                                print(
                                    f"[warn] non-finite gradient at epoch {epoch} batch {b_idx + 1}/{n_batches} "
                                    f"(streak={nonfinite_streak}); skipping optimizer step.",
                                    flush=True,
                                )
                                optimizer.zero_grad(set_to_none=True)
                                if nonfinite_streak >= 5:
                                    raise RuntimeError(
                                        f"Aborting run due to {nonfinite_streak} consecutive non-finite loss/gradient steps."
                                    )
                        optimizer.zero_grad(set_to_none=True)
                        if scheduler is not None and optim_stepped:
                            scheduler.step()
                        global_optim_step += 1

                        if not is_last_batch:
                            step_due = args.save_every_steps > 0 and (global_optim_step % int(args.save_every_steps) == 0)
                            time_due = args.save_every_minutes > 0 and ((time.time() - last_save_ts) >= float(args.save_every_minutes) * 60.0)
                            if stop_requested or step_due or time_due:
                                if args.save_full_checkpoint:
                                    if math.isfinite(running_loss) and _state_dict_is_finite(model.state_dict()):
                                        _save_full_checkpoint(
                                            ckpt_path,
                                            model,
                                            optimizer,
                                            scheduler,
                                            scaler,
                                            epoch=epoch,
                                            best_metric=best_metric,
                                            best_epoch=best_epoch,
                                            history=history,
                                            val_metrics=best_val_metrics,
                                            config=config,
                                            vocab=vocab,
                                            monitor=monitor,
                                            patience_counter=patience_counter,
                                            best_val_metrics=best_val_metrics,
                                            feature_scaler_dict=feature_scaler_dict,
                                            in_epoch=True,
                                            epoch_order=epoch_order,
                                            epoch_samples_seen=seen,
                                            running_loss=running_loss,
                                            seen=seen,
                                            global_optim_step=global_optim_step,
                                        )
                                        _sync_backup(out_dir, args.backup_dir, ["checkpoint.pt", "config.json"])
                                        print(
                                            f"[checkpoint] mid-epoch saved: epoch={epoch} samples={seen}/{len(train_ds)} "
                                            f"step={global_optim_step}"
                                        )
                                    else:
                                        print("[warn] skipping mid-epoch checkpoint save because loss or weights are non-finite.")
                                last_save_ts = time.time()
                                if stop_requested:
                                    raise SystemExit(130)

            train_loss = running_loss / max(1, seen)
            val_loss, val_pred = _run_eval(model, val_loader, device, task, criterion, amp, amp_dtype, meta)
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
                _save_best(
                    best_path, model, config, vocab, epoch, val_metrics,
                    feature_scaler_dict=feature_scaler_dict,
                )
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
                    ckpt_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch=epoch,
                    best_metric=best_metric,
                    best_epoch=best_epoch,
                    history=history,
                    val_metrics=val_metrics,
                    config=config,
                    vocab=vocab,
                    monitor=monitor,
                    patience_counter=patience_counter,
                    best_val_metrics=best_val_metrics,
                    feature_scaler_dict=feature_scaler_dict,
                    in_epoch=False,
                    epoch_order=None,
                    epoch_samples_seen=0,
                    running_loss=0.0,
                    seen=0,
                    global_optim_step=global_optim_step,
                )
            _sync_backup(
                out_dir,
                args.backup_dir,
                ["checkpoint.pt", "best_model.pt", "history.csv", "loss_curve.png", "config.json"],
            )
            last_save_ts = time.time()
            print(
                f"[epoch {epoch:02d}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_{monitor}={val_metric:.4f} lr={lr_now:.2e} time={format_seconds(time.time() - t_epoch)}"
                + (" *best*" if improved else "")
            )
            if stop_requested:
                print(f"[signal] stopping cleanly after completing epoch {epoch}.")
                raise SystemExit(130)
            if args.patience and patience_counter >= int(args.patience):
                print(f"[early stop] no improvement in '{monitor}' for {patience_counter} epochs.")
                break
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except Exception:
                pass

    # Restore the best checkpoint for val & test evaluation.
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
        fallback_epoch = int(best_epoch) if best_epoch is not None else max(1, start_epoch - 1)
        try:
            _save_best(
                best_path, model, config, vocab, fallback_epoch, best_val_metrics or {},
                feature_scaler_dict=feature_scaler_dict,
            )
        except Exception as e:
            print(f"[warn] could not overwrite corrupted best_model.pt ({e}); continuing with current model.")
        if best_val_metrics is None:
            best_val_metrics = {}
        if best_epoch is None:
            best_epoch = fallback_epoch
    model.to(device)

    _, val_pred_final = _run_eval(model, val_loader, device, task, criterion, amp, amp_dtype, meta)
    val_pred_df = _prediction_frame(val_df, val_pred_final, meta)

    test_loss, test_pred = _run_eval(model, test_loader, device, task, criterion, amp, amp_dtype, meta)
    test_metrics = _task_metrics(task, test_df, test_pred, meta)
    unseen_metrics, unseen_n, total_test_n = _compute_unseen_test_metrics(
        task, raw_train_questions, test_df, test_pred, meta
    )
    pred_df = _prediction_frame(test_df, test_pred, meta)
    eval_time = time.time() - t_start
    is_tf = args.model in ("transformer", "qdp_transformer")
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
        "test_metrics_unseen": unseen_metrics,
        "unseen_test_count": unseen_n,
        "total_test_count": total_test_n,
        "checkpoint_saved": bool(ckpt_path.exists()),
        "checkpoint_removed_after_completion": bool(
            is_tf and args.save_full_checkpoint and not args.keep_final_checkpoint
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
        val_pred_df=val_pred_df,
        backup_dir=args.backup_dir,
    )
    print(f"[test] " + ", ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))
    if unseen_metrics is not None and unseen_n < total_test_n:
        print(
            f"[test:unseen {unseen_n}/{total_test_n}] "
            + ", ".join(f"{k}={v:.4f}" for k, v in unseen_metrics.items())
        )

    # Remove completed-run large optimizer checkpoints for Transformers (both local & backup).
    if (
        is_tf
        and args.save_full_checkpoint
        and not args.keep_final_checkpoint
        and (out_dir / "_SUCCESS.json").exists()
    ):
        for target_ckpt in [ckpt_path] + ([Path(args.backup_dir) / "checkpoint.pt"] if args.backup_dir else []):
            if target_ckpt.exists():
                try:
                    target_ckpt.unlink()
                    print(f"[cleanup] removed completed-run optimizer checkpoint: {target_ckpt}")
                except OSError as e:
                    print(f"[warn] could not remove completed-run checkpoint {target_ckpt}: {e}")
    print(f"[done] outputs -> {out_dir} ({format_seconds(eval_time)})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    set_seed(int(args.seed))
    resolved = _resolve(args)
    args, cfg, meta, splits = resolved["args"], resolved["cfg"], resolved["meta"], resolved["splits"]

    if args.max_samples:
        splits = {s: _limit_df(df, int(args.max_samples), int(args.seed)) for s, df in splits.items()}
    else:
        splits = {s: df.reset_index(drop=True) for s, df in splits.items()}
    raw_train_questions = splits["train"]["question"].astype(str).tolist()
    if args.balance_train:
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

    print(
        f"[config] out_dir={out_dir} mode={args.input_mode} balance_train={args.balance_train} "
        f"max_samples={args.max_samples} backup_dir={args.backup_dir}"
    )

    if args.resume:
        if is_run_complete(out_dir):
            print(f"[skip] {out_dir} already finished. Completed runs are not retrained.")
            return 0
        if args.backup_dir and is_run_complete(Path(args.backup_dir)):
            print(f"[skip] backup_dir {args.backup_dir} already finished. Completed runs are not retrained.")
            return 0
        _restore_from_backup(out_dir, args.backup_dir)

    resume_ckpt_exists = bool(args.resume and (out_dir / "checkpoint.pt").exists())
    if resume_ckpt_exists:
        stale_files = ["_SUCCESS.json", "metrics.json", "predictions_val.csv", "predictions_test.csv", "model_card.json"]
    else:
        stale_files = [
            "_SUCCESS.json", "metrics.json", "predictions_val.csv", "predictions_test.csv", "model_card.json",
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
            _run_baseline(args, meta, splits, texts, out_dir, raw_train_questions)
        else:
            _run_neural(args, cfg, meta, splits, texts, out_dir, raw_train_questions)
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda error" in msg:
            print(
                "[hint] GPU 运行失败（显存不足或 CUDA 错误）：请降低 --batch_size（如 8 或 4）、增加 --grad_accum_steps "
                "或减小 --max_len 后重新运行同一命令；未完成的 run 会按新配置自动重跑，其余已完成 run 自动跳过。"
            )
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
