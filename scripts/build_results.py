# -*- coding: utf-8 -*-
"""Aggregate run metrics into tables/figures and optionally update README markers."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils  # noqa: E402,F401
from utils import (  # noqa: E402
    atomic_write_dataframe,
    atomic_write_text,
    compute_classification_metrics,
    compute_regression_metrics,
    is_run_complete,
    map_scores_to_levels,
    read_json,
)
from models.ordinal import coral_probs_from_boundary  # noqa: E402

DATASET_ORDER = ["dtqdc", "racepp", "qdiff", "sample"]
TASK_ORDER = ["regression", "classification", "ordinal"]
MODEL_ORDER = [
    "mean",
    "tfidf_ridge",
    "tfidf_logreg",
    "bilstm",
    "bilstm_attn",
    "ms_attn_net_nopsych",
    "ms_attn_net_nomtl",
    "ms_attn_net",
    "transformer",
    "qdp_transformer_nopsych",
    "qdp_transformer_nomtl",
    "qdp_transformer",
]

REG_COLS = ["rmse", "mae", "pearson", "spearman", "r2", "level_accuracy", "level_macro_f1", "level_qwk"]
CLS_COLS = ["accuracy", "macro_f1", "weighted_f1", "qwk", "balanced_accuracy", "ordinal_mae", "score_mae", "score_rmse"]
METRIC_COLS = list(dict.fromkeys(REG_COLS + CLS_COLS))


def _fmt(value, std=None) -> str:
    try:
        v = float(value)
    except Exception:
        return "-"
    if not np.isfinite(v):
        return "-"
    if std is None or not np.isfinite(float(std)) or float(std) <= 1e-12:
        return f"{v:.4f}"
    return f"{v:.4f} ± {float(std):.4f}"


def _sort_key(row):
    ds = row["dataset"]
    dsi = DATASET_ORDER.index(ds) if ds in DATASET_ORDER else len(DATASET_ORDER)
    tk = row["task"]
    tki = TASK_ORDER.index(tk) if tk in TASK_ORDER else len(TASK_ORDER)
    md = row["model"]
    mdi = MODEL_ORDER.index(md) if md in MODEL_ORDER else len(MODEL_ORDER)
    return (dsi, tki, mdi, str(row.get("input_mode", "")))


def _resolve_model_variant(base_model: str, run_name: str, cfg: dict) -> tuple[str, bool]:
    """Separate ablation variants (nopsych / nomtl) from full base model rows."""
    base = str(base_model or "")
    run_lower = f"_{str(run_name or '').lower()}_"
    tags: List[str] = []
    mkw = cfg.get("model_kwargs") if isinstance(cfg, dict) else None
    if "_nopsych_" in run_lower or (
        base in ("ms_attn_net", "qdp_transformer")
        and isinstance(mkw, dict)
        and mkw.get("use_psych_features") is False
    ):
        tags.append("nopsych")
    if "_nomtl_" in run_lower:
        tags.append("nomtl")
    if tags:
        return f"{base}_{'_'.join(tags)}", True
    return base, False


def _iter_metrics_paths(runs_dir: Path) -> List[Path]:
    """Walk runs_dir without descending into hidden dirs or inside run leaf folders."""
    found: List[Path] = []
    if not runs_dir.exists():
        return found
    for dirpath, dirnames, filenames in os.walk(runs_dir):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if "metrics.json" in filenames:
            found.append(Path(dirpath) / "metrics.json")
            dirnames.clear()
    found.sort()
    return found


def load_runs(runs_dir: Path) -> List[dict]:
    runs = []
    if not runs_dir.exists():
        return runs
    metrics_paths = _iter_metrics_paths(runs_dir)
    for metrics_path in metrics_paths:
        run_dir = metrics_path.parent
        if not is_run_complete(run_dir):
            print(f"[skip] incomplete run (needs resume): {run_dir}")
            continue
        try:
            m = read_json(metrics_path)
        except Exception as e:
            print(f"[warn] cannot read {metrics_path}: {e}")
            continue
        cfg: dict = {}
        cfg_path = run_dir / "config.json"
        if cfg_path.exists():
            try:
                cfg = read_json(cfg_path)
            except Exception:
                cfg = {}
        base_model = m.get("model")
        variant_model, is_ablation = _resolve_model_variant(str(base_model or ""), run_dir.name, cfg)
        rec = {
            "run": run_dir.name,
            "run_dir": str(run_dir),
            "dataset": m.get("dataset"),
            "task": m.get("task"),
            "model": variant_model,
            "base_model": base_model,
            "_is_ablation": is_ablation,
            "input_mode": m.get("input_mode"),
            "seed": m.get("seed"),
            "params": m.get("params"),
            "best_epoch": m.get("best_epoch"),
            "best_val_metric": m.get("best_val_metric"),
            "train_time_sec": m.get("train_time_sec"),
            "test_metrics_unseen": m.get("test_metrics_unseen"),
            "unseen_test_count": m.get("unseen_test_count"),
            "total_test_count": m.get("total_test_count"),
            "_config": cfg,
        }
        metrics = m.get("test_metrics") or {}
        for k, v in metrics.items():
            rec[k] = v
        runs.append(rec)
    return runs


def aggregate(runs: List[dict]):
    if not runs:
        return pd.DataFrame(), pd.DataFrame()
    flat_cols = [
        "dataset", "task", "model", "input_mode", "seed", "params",
        "best_epoch", "best_val_metric", "train_time_sec",
    ]
    records = []
    for r in runs:
        row = {k: r.get(k) for k in flat_cols}
        for k in METRIC_COLS:
            if k in r:
                row[k] = r[k]
        records.append(row)
    df_all = pd.DataFrame(records)
    for c in ["dataset", "task", "model", "input_mode"]:
        df_all[c] = df_all[c].astype(str)
    df_all["run"] = [r["run"] for r in runs]
    df_all["run_dir"] = [r["run_dir"] for r in runs]
    df_all = df_all.sort_values(["dataset", "task", "model", "input_mode", "seed"]).reset_index(drop=True)

    groups = []
    group_cols = ["dataset", "task", "model", "input_mode"]
    for keys, g in df_all.groupby(group_cols, dropna=False):
        ds, task, model, mode = keys
        row = {"dataset": ds, "task": task, "model": model, "input_mode": mode}
        row["n_seeds"] = int(g["seed"].nunique())
        row["seeds"] = ",".join(str(x) for x in sorted(g["seed"].dropna().astype(int).unique()))
        row["params"] = float(g["params"].dropna().iloc[0]) if g["params"].notna().any() else None
        for m in METRIC_COLS:
            if m in g.columns:
                vals = pd.to_numeric(g[m], errors="coerce").dropna()
                if len(vals) > 0:
                    mean_v = float(vals.mean())
                    std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    if not np.isfinite(std_v):
                        std_v = 0.0
                    row[f"{m}_mean"] = mean_v
                    row[f"{m}_std"] = std_v
                    row[f"{m}_n"] = int(len(vals))
        groups.append(row)
    df_mean = pd.DataFrame(groups)
    if not df_mean.empty:
        df_mean["_k"] = df_mean.apply(_sort_key, axis=1)
        df_mean = df_mean.sort_values("_k").drop(columns=["_k"]).reset_index(drop=True)
    return df_all, df_mean


def aggregate_unseen(runs: List[dict]) -> Optional[pd.DataFrame]:
    """Aggregate strict unseen-test metrics across seeds when recorded."""
    records = []
    for r in runs:
        um = r.get("test_metrics_unseen")
        if not isinstance(um, dict) or not um:
            continue
        row = {
            "dataset": r.get("dataset"),
            "task": r.get("task"),
            "model": r.get("model"),
            "input_mode": r.get("input_mode"),
            "seed": r.get("seed"),
            "unseen_test_count": r.get("unseen_test_count"),
            "total_test_count": r.get("total_test_count"),
        }
        for k, v in um.items():
            row[k] = v
        records.append(row)
    if not records:
        return None
    df = pd.DataFrame(records)
    groups = []
    for (ds, task, model, mode), g in df.groupby(["dataset", "task", "model", "input_mode"], dropna=False):
        row = {
            "dataset": ds,
            "task": task,
            "model": model,
            "input_mode": mode,
            "n_seeds": int(g["seed"].nunique()),
            "unseen_test_count": int(g["unseen_test_count"].dropna().iloc[0]) if g["unseen_test_count"].notna().any() else None,
            "total_test_count": int(g["total_test_count"].dropna().iloc[0]) if g["total_test_count"].notna().any() else None,
        }
        for m in METRIC_COLS:
            if m in g.columns:
                vals = pd.to_numeric(g[m], errors="coerce").dropna()
                if len(vals) > 0:
                    row[f"{m}_mean"] = float(vals.mean())
                    row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        groups.append(row)
    out = pd.DataFrame(groups)
    out["_k"] = out.apply(_sort_key, axis=1)
    return out.sort_values("_k").drop(columns=["_k"]).reset_index(drop=True)


def _primary_md(df_mean: pd.DataFrame) -> str:
    if df_mean.empty:
        return "（暂无实验结果：请先运行 `scripts/run_colab.py` 或 `scripts/run_experiments.py` 生成结果。）"
    lines = []
    for (ds, task), g in df_mean.groupby(["dataset", "task"], sort=False):
        lines.append(f"### {ds} · {task}")
        if task == "regression":
            cols = [("rmse", "RMSE↓"), ("mae", "MAE↓"), ("pearson", "Pearson↑"), ("spearman", "Spearman↑"), ("r2", "R²↑"), ("level_macro_f1", "Level-MacroF1↑")]
        else:
            cols = [("accuracy", "Acc↑"), ("macro_f1", "MacroF1↑"), ("qwk", "QWK↑"), ("ordinal_mae", "Ord-MAE↓"), ("score_mae", "Score-MAE↓")]
        header = "| 模型 | 输入 | Seeds | " + " | ".join(name for _, name in cols) + " |"
        sep = "|---|---|---|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in g.iterrows():
            cells = []
            for metric, _ in cols:
                if f"{metric}_mean" in r and pd.notna(r.get(f"{metric}_mean")):
                    cells.append(_fmt(r[f"{metric}_mean"], r.get(f"{metric}_std")))
                else:
                    cells.append("-")
            lines.append(f"| {r['model']} | {r['input_mode']} | {int(r['n_seeds'])} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _load_sorted_preds(
    items: List[dict],
    fname: str,
    pred_cache: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
) -> Optional[List[pd.DataFrame]]:
    dfs = []
    for item in sorted(items, key=lambda x: x.get("seed", 0)):
        p = Path(item["run_dir"]) / fname
        key = str(p)
        if pred_cache is not None and key in pred_cache:
            cached = pred_cache[key]
            if cached is None:
                return None
            dfs.append(cached)
            continue
        if not p.exists():
            if pred_cache is not None:
                pred_cache[key] = None
            return None
        try:
            df = pd.read_csv(p, dtype={"id": str})
        except Exception:
            if pred_cache is not None:
                pred_cache[key] = None
            return None
        if "id" not in df.columns or "y_true_label" not in df.columns or "y_true_class" not in df.columns:
            if pred_cache is not None:
                pred_cache[key] = None
            return None
        sorted_df = df.sort_values("id").reset_index(drop=True)
        if pred_cache is not None:
            pred_cache[key] = sorted_df
        dfs.append(sorted_df)
    if not dfs:
        return None
    ids0 = dfs[0]["id"].tolist()
    if any(df["id"].tolist() != ids0 for df in dfs[1:]):
        return None
    return dfs


def _fast_ord_objective_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    qwk_weights: Optional[np.ndarray] = None,
) -> tuple[float, float, float]:
    """Vectorized NumPy (macro_f1, qwk, ordinal_mae) matching compute_classification_metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    K = int(num_classes)
    if yt.size == 0 or K <= 0:
        return 0.0, 0.0, 0.0
    cm = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K).astype(np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    pred_cnt = cm.sum(axis=0)
    denom = support + pred_cnt
    f1_per_cls = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    macro_f1 = float(f1_per_cls.mean())
    if K > 1:
        if qwk_weights is None:
            idx = np.arange(K, dtype=np.float64)
            W = ((idx[:, None] - idx[None, :]) ** 2) / float((K - 1) ** 2)
        else:
            W = qwk_weights
        total = cm.sum()
        expected = np.outer(support, pred_cnt) / max(total, 1.0)
        denom_q = float((W * expected).sum())
        qwk = (1.0 - float((W * cm).sum()) / denom_q) if denom_q > 1e-12 else 0.0
    else:
        qwk = 0.0
    ordinal_mae = float(np.abs(yt - yp).mean())
    return macro_f1, qwk, ordinal_mae


def _average_seed_predictions(dfs: List[pd.DataFrame], task: str, num_classes: int, centers: list) -> Optional[dict]:
    if task == "regression":
        arr = np.mean([df["y_pred_score"].astype(float).values for df in dfs], axis=0)
        return {"score": arr, "probs": None, "boundary": None}
    boundary_cols = [f"boundary_{k}" for k in range(num_classes - 1)]
    if task == "ordinal" and boundary_cols and all(c in dfs[0].columns for c in boundary_cols):
        boundary = np.mean(
            [np.stack([df[c].astype(float).values for c in boundary_cols], axis=1) for df in dfs],
            axis=0,
        )
        cum = np.minimum.accumulate(np.clip(boundary, 0.0, 1.0), axis=1)
        probs = coral_probs_from_boundary(cum)
        return {"score": None, "probs": probs, "boundary": cum}
    prob_cols = [f"prob_{k}" for k in range(num_classes)]
    if all(c in dfs[0].columns for c in prob_cols):
        probs = np.mean(
            [np.stack([df[c].astype(float).values for c in prob_cols], axis=1) for df in dfs],
            axis=0,
        )
        return {"score": None, "probs": probs, "boundary": None}
    return None


def compute_ensembles(
    runs: List[dict],
    results_dir: Path,
    pred_cache: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
) -> Optional[pd.DataFrame]:
    """Average predictions of multiple seeds for the same config when available."""
    grouped: Dict[tuple, List[dict]] = {}
    for r in runs:
        key = (r["dataset"], r["task"], r["model"], r["input_mode"])
        grouped.setdefault(key, []).append(r)
    rows = []
    for (ds, task, model, mode), items in grouped.items():
        if len(items) < 2:
            continue
        dfs = _load_sorted_preds(items, "predictions_test.csv", pred_cache=pred_cache)
        if not dfs or len(dfs) < 2:
            continue
        cfg = items[0].get("_config") or {}
        if not cfg:
            cfg_path = Path(items[0]["run_dir"]) / "config.json"
            if cfg_path.exists():
                cfg = read_json(cfg_path)
        num_classes = int(cfg.get("num_classes", 3))
        centers = cfg.get("class_score_centers") or []
        thresholds = cfg.get("label_thresholds") or []
        y_label = dfs[0]["y_true_label"].astype(float).values
        y_class = dfs[0]["y_true_class"].astype(int).values
        try:
            avg = _average_seed_predictions(dfs, task, num_classes, centers)
            if avg is None:
                continue
            if task == "regression":
                score = avg["score"]
                metrics = compute_regression_metrics(y_label, score)
                if thresholds:
                    lv = map_scores_to_levels(score, thresholds)
                    lm = compute_classification_metrics(y_class, lv, num_classes)
                    for k, v in lm.items():
                        metrics[f"level_{k}"] = float(v)
                method = "mean_score"
            else:
                K = num_classes
                if avg["boundary"] is not None:
                    cum = avg["boundary"]
                    levels = np.sum(cum > 0.5, axis=1).astype(int)
                    probs = avg["probs"]
                    method = "mean_boundary_threshold"
                else:
                    probs = avg["probs"]
                    levels = np.argmax(probs, axis=1).astype(int)
                    method = "mean_prob_argmax"
                if len(centers) == K:
                    score = probs @ np.asarray(centers, dtype=float)
                else:
                    score = levels.astype(float) / max(1, K - 1)
                score = np.clip(score, 0, 1)
                metrics = compute_classification_metrics(y_class, levels, K)
                reg = compute_regression_metrics(y_label, score)
                metrics["score_mae"] = float(reg["mae"])
                metrics["score_rmse"] = float(reg["rmse"])
        except Exception as e:
            print(f"[warn] ensemble failed for {ds}/{task}/{model}/{mode}: {e}")
            continue
        row = {
            "dataset": ds,
            "task": task,
            "model": f"{model}+ensemble",
            "input_mode": mode,
            "n_seeds": len(dfs),
            "seeds": ",".join(str(x) for x in sorted(item.get("seed", 0) for item in items)),
            "method": method,
        }
        row.update({k: float(v) for k, v in metrics.items()})
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["_k"] = df.apply(_sort_key, axis=1)
    df = df.sort_values("_k").drop(columns=["_k"]).reset_index(drop=True)
    return df


def compute_cross_model_ensembles(
    runs: List[dict],
    results_dir: Path,
    pred_cache: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
) -> Optional[pd.DataFrame]:
    """Build cross-architecture validation-weighted ensembles evaluated strictly on test.

    For each ``(dataset, task)`` having >=2 model families with both
    ``predictions_val.csv`` and ``predictions_test.csv``, optimizes simplex
    blending weights on validation predictions only and evaluates once on test.
    """
    by_ds_task: Dict[tuple, Dict[tuple, List[dict]]] = {}
    for r in runs:
        if r.get("model") == "mean":
            continue
        if r.get("_is_ablation") or str(r.get("model", "")).endswith(("_nopsych", "_nomtl")):
            continue
        dt_key = (r["dataset"], r["task"])
        fam_key = (r["model"], r["input_mode"])
        by_ds_task.setdefault(dt_key, {}).setdefault(fam_key, []).append(r)

    rows = []
    rng = np.random.RandomState(42)
    for (ds, task), fam_map in sorted(by_ds_task.items()):
        t_dt = time.time()
        print(f"      -> stacking {ds} / {task} ({len(fam_map)} model families) ...")
        # Aggregate per-family val & test predictions across seeds
        families = []
        val_ref_df = None
        test_ref_df = None
        cfg0 = None
        for fam_key, items in sorted(fam_map.items()):
            v_dfs = _load_sorted_preds(items, "predictions_val.csv", pred_cache=pred_cache)
            t_dfs = _load_sorted_preds(items, "predictions_test.csv", pred_cache=pred_cache)
            if not v_dfs or not t_dfs:
                continue
            if cfg0 is None:
                cfg0 = items[0].get("_config") or None
                if not cfg0:
                    cfg_path = Path(items[0]["run_dir"]) / "config.json"
                    if cfg_path.exists():
                        cfg0 = read_json(cfg_path)
            num_classes = int((cfg0 or {}).get("num_classes", 3))
            centers = (cfg0 or {}).get("class_score_centers") or []
            v_avg = _average_seed_predictions(v_dfs, task, num_classes, centers)
            t_avg = _average_seed_predictions(t_dfs, task, num_classes, centers)
            if v_avg is None or t_avg is None:
                continue
            if val_ref_df is None:
                val_ref_df = v_dfs[0]
                test_ref_df = t_dfs[0]
            else:
                if v_dfs[0]["id"].tolist() != val_ref_df["id"].tolist():
                    continue
                if t_dfs[0]["id"].tolist() != test_ref_df["id"].tolist():
                    continue
            families.append(
                {
                    "label": f"{fam_key[0]}({fam_key[1]})",
                    "val": v_avg,
                    "test": t_avg,
                }
            )
        if len(families) < 2 or val_ref_df is None or test_ref_df is None:
            continue

        cfg0 = cfg0 or {}
        num_classes = int(cfg0.get("num_classes", 3))
        centers = cfg0.get("class_score_centers") or []
        thresholds = cfg0.get("label_thresholds") or []
        y_val_label = val_ref_df["y_true_label"].astype(float).values
        y_val_class = val_ref_df["y_true_class"].astype(int).values
        y_test_label = test_ref_df["y_true_label"].astype(float).values
        y_test_class = test_ref_df["y_true_class"].astype(int).values

        m_cnt = len(families)
        candidates: List[np.ndarray] = [np.full(m_cnt, 1.0 / m_cnt, dtype=float)]
        for i in range(m_cnt):
            e = np.zeros(m_cnt, dtype=float)
            e[i] = 1.0
            candidates.append(e)
        if m_cnt == 2:
            for a in np.linspace(0.05, 0.95, 19):
                candidates.append(np.array([a, 1.0 - a], dtype=float))
        for _ in range(500):
            candidates.append(rng.dirichlet(np.ones(m_cnt)))

        use_boundary_val = (task == "ordinal") and all(f["val"]["boundary"] is not None for f in families)
        if task == "regression":
            val_stack = np.stack([f["val"]["score"] for f in families], axis=0)
            qwk_weights = None
        elif use_boundary_val:
            val_stack = np.stack([f["val"]["boundary"] for f in families], axis=0)
            idx = np.arange(num_classes, dtype=np.float64)
            qwk_weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2) if num_classes > 1 else None
        else:
            val_stack = np.stack([f["val"]["probs"] for f in families], axis=0)
            idx = np.arange(num_classes, dtype=np.float64)
            qwk_weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2) if num_classes > 1 else None

        def _val_objective(w: np.ndarray) -> float:
            if task == "regression":
                blend = np.tensordot(w, val_stack, axes=1)
                return float(np.sqrt(np.mean((blend - y_val_label) ** 2)))
            if use_boundary_val:
                b_blend = np.tensordot(w, val_stack, axes=1)
                cum = np.minimum.accumulate(np.clip(b_blend, 0.0, 1.0), axis=1)
                lv = np.sum(cum > 0.5, axis=1).astype(np.int64)
            else:
                p_blend = np.tensordot(w, val_stack, axes=1)
                lv = np.argmax(p_blend, axis=1).astype(np.int64)
            macro_f1, qwk, ordinal_mae = _fast_ord_objective_metrics(
                y_val_class, lv, num_classes, qwk_weights=qwk_weights
            )
            return -(macro_f1 + 0.5 * qwk - 0.05 * ordinal_mae)

        best_w = candidates[0]
        best_obj = _val_objective(best_w)
        for w in candidates[1:]:
            val_obj = _val_objective(w)
            if val_obj < best_obj - 1e-12:
                best_obj = val_obj
                best_w = w
        print(f"         done {ds} / {task} in {time.time() - t_dt:.1f}s ({len(families)} families)")

        # Evaluate chosen weights strictly once on test
        if task == "regression":
            score_test = np.clip(sum(best_w[i] * families[i]["test"]["score"] for i in range(m_cnt)), 0.0, 1.0)
            metrics = compute_regression_metrics(y_test_label, score_test)
            if thresholds:
                lv_t = map_scores_to_levels(score_test, thresholds)
                lm_t = compute_classification_metrics(y_test_class, lv_t, num_classes)
                for k, v in lm_t.items():
                    metrics[f"level_{k}"] = float(v)
        else:
            if task == "ordinal" and all(f["test"]["boundary"] is not None for f in families):
                b_test = sum(best_w[i] * families[i]["test"]["boundary"] for i in range(m_cnt))
                cum_t = np.minimum.accumulate(np.clip(b_test, 0.0, 1.0), axis=1)
                lv_t = np.sum(cum_t > 0.5, axis=1).astype(int)
                probs_t = coral_probs_from_boundary(cum_t)
            else:
                probs_t = sum(best_w[i] * families[i]["test"]["probs"] for i in range(m_cnt))
                lv_t = np.argmax(probs_t, axis=1).astype(int)
            if len(centers) == num_classes:
                score_test = probs_t @ np.asarray(centers, dtype=float)
            else:
                score_test = lv_t.astype(float) / max(1, num_classes - 1)
            score_test = np.clip(score_test, 0.0, 1.0)
            metrics = compute_classification_metrics(y_test_class, lv_t, num_classes)
            reg_t = compute_regression_metrics(y_test_label, score_test)
            metrics["score_mae"] = float(reg_t["mae"])
            metrics["score_rmse"] = float(reg_t["rmse"])

        weight_desc = ", ".join(
            f"{families[i]['label']}:{best_w[i]:.3f}" for i in range(m_cnt) if best_w[i] >= 0.01
        )
        row = {
            "dataset": ds,
            "task": task,
            "n_models": m_cnt,
            "weights": weight_desc,
            "val_objective": float(-best_obj if task != "regression" else best_obj),
        }
        row.update({k: float(v) for k, v in metrics.items()})
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return df.sort_values(["dataset", "task"]).reset_index(drop=True)


def _ensemble_md(df_ens: Optional[pd.DataFrame], df_cross: Optional[pd.DataFrame] = None) -> str:
    parts = []
    if df_ens is not None and not df_ens.empty:
        lines = ["### 同模型 Seed 集成（多种子预测平均）", ""]
        lines.append("| 数据集 | 任务 | 模型 | 输入 | Seeds | 方法 | 主指标 |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in df_ens.iterrows():
            if r["task"] == "regression":
                main = f"RMSE={r.get('rmse', float('nan')):.4f}, MAE={r.get('mae', float('nan')):.4f}, R²={r.get('r2', float('nan')):.4f}"
            else:
                main = f"Acc={r.get('accuracy', float('nan')):.4f}, MacroF1={r.get('macro_f1', float('nan')):.4f}, QWK={r.get('qwk', float('nan')):.4f}"
            lines.append(f"| {r['dataset']} | {r['task']} | {r['model']} | {r['input_mode']} | {int(r['n_seeds'])} | {r['method']} | {main} |")
        lines.append("")
        parts.append("\n".join(lines))
    if df_cross is not None and not df_cross.empty:
        lines = ["### 跨架构 Stacking 集成（验证集寻优权重 + 测试集评估）", ""]
        lines.append("| 数据集 | 任务 | 参与架构数 | 验证集最优权重配比 | 测试集主指标 |")
        lines.append("|---|---|---|---|---|")
        for _, r in df_cross.iterrows():
            if r["task"] == "regression":
                main = f"RMSE={r.get('rmse', float('nan')):.4f}, MAE={r.get('mae', float('nan')):.4f}, R²={r.get('r2', float('nan')):.4f}"
            else:
                main = f"Acc={r.get('accuracy', float('nan')):.4f}, MacroF1={r.get('macro_f1', float('nan')):.4f}, QWK={r.get('qwk', float('nan')):.4f}"
            lines.append(f"| {r['dataset']} | {r['task']} | {int(r['n_models'])} | {r['weights']} | {main} |")
        lines.append("")
        parts.append("\n".join(lines))
    return "\n".join(parts)


def copy_figures(runs: List[dict], results_dir: Path) -> List[dict]:
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    used = set()
    copied = 0
    reused = 0
    total = len(runs)
    for idx, r in enumerate(runs, 1):
        src = Path(r["run_dir"]) / "loss_curve.png"
        if not src.exists():
            continue
        name = r["run"]
        if name in used:
            name = f"{Path(r['run_dir']).parent.name}_{name}"
            if name in used:
                i = 2
                while f"{name}_{i}" in used:
                    i += 1
                name = f"{name}_{i}"
        used.add(name)
        dst = fig_dir / f"{name}.png"
        try:
            src_st = src.stat()
            if dst.exists():
                dst_st = dst.stat()
                if dst_st.st_size == src_st.st_size and dst_st.st_mtime >= src_st.st_mtime - 1.0:
                    reused += 1
                else:
                    shutil.copy2(src, dst)
                    copied += 1
            else:
                shutil.copy2(src, dst)
                copied += 1
            entries.append({"run": r["run"], "path": f"results/figures/{dst.name}", "dataset": r["dataset"], "task": r["task"], "model": r["model"], "seed": r.get("seed")})
        except Exception as e:
            print(f"[warn] copy figure failed {src}: {e}")
        if (copied + reused) > 0 and (copied + reused) % 20 == 0:
            print(f"      -> figures progress: {copied + reused} processed ({copied} copied, {reused} reused, scan {idx}/{total})")
    print(f"      -> figures done: {len(entries)} total ({copied} copied, {reused} reused)")
    if entries:
        atomic_write_dataframe(pd.DataFrame(entries), results_dir / "figures_index.csv", index=False, encoding="utf-8")
    return entries


def _select_figures(entries: List[dict], max_per_dataset: int = 3) -> List[dict]:
    task_pref = {
        "dtqdc": ["regression", "ordinal"],
        "racepp": ["classification", "ordinal"],
        "qdiff": ["classification", "ordinal"],
    }
    model_pref = ["qdp_transformer", "ms_attn_net", "transformer", "bilstm_attn", "bilstm"]
    selected = []
    for ds in DATASET_ORDER:
        cand = [e for e in entries if e["dataset"] == ds and e["model"] in model_pref]

        def _key(e):
            tlist = task_pref.get(ds, [])
            ti = tlist.index(e["task"]) if e["task"] in tlist else len(tlist)
            mi = model_pref.index(e["model"]) if e["model"] in model_pref else len(model_pref)
            return (0 if e.get("seed") == 42 else 1, ti, mi, e["run"])

        cand.sort(key=_key)
        picked = []
        seen = set()
        for e in cand:
            combo = (e["model"], e["task"])
            if combo in seen:
                continue
            picked.append(e)
            seen.add(combo)
            if len(picked) >= max_per_dataset:
                break
        selected.extend(picked)
    return selected


def update_readme(readme_path: Path, results_dir: Path, table_md: str, ens_md: str, fig_entries: List[dict]) -> None:
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    table_block = (
        "> 下表由 `scripts/build_results.py` 根据 `results/runs/*/metrics.json` 自动生成；"
        "多 seed 报告 mean ± std，完整数值见 `results/summary_mean_std.csv` 与 `results/summary_table.md`。\n\n"
        + table_md
        + ("\n" + ens_md if ens_md else "")
    )
    if "<!-- RESULTS_TABLE_START -->" in text and "<!-- RESULTS_TABLE_END -->" in text:
        a = text.index("<!-- RESULTS_TABLE_START -->") + len("<!-- RESULTS_TABLE_START -->")
        b = text.index("<!-- RESULTS_TABLE_END -->")
        text = text[:a] + "\n" + table_block + "\n" + text[b:]
    figs = _select_figures(fig_entries)
    if "<!-- LOSS_FIGURES_START -->" in text and "<!-- LOSS_FIGURES_END -->" in text:
        if figs:
            blocks = []
            for e in figs:
                title = f"{e['dataset']} / {e['model']} / {e['task']} / seed{e['seed']}"
                blocks.append(f"**{title}**\n\n![{title}]({e['path']})\n")
            fig_block = "\n".join(blocks)
        else:
            fig_block = "（暂无 Loss 曲线：运行实验后由 `scripts/build_results.py` 自动加入 `results/figures/`。）"
        a = text.index("<!-- LOSS_FIGURES_START -->") + len("<!-- LOSS_FIGURES_START -->")
        b = text.index("<!-- LOSS_FIGURES_END -->")
        text = text[:a] + "\n" + fig_block + "\n" + text[b:]
    atomic_write_text(text, readme_path)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Aggregate QDP experiment results.")
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--results_dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--update_readme", action="store_true")
    parser.add_argument("--readme", type=str, default=str(ROOT / "README.md"))
    args = parser.parse_args(argv)

    t0 = time.time()
    runs_dir = Path(args.runs_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Scanning completed runs in {runs_dir} ...")
    runs = load_runs(runs_dir)
    if not runs:
        print(f"[info] no runs found under {runs_dir}. Nothing to aggregate.")
        return 0
    print(f"[1/5] Loaded {len(runs)} completed runs in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[2/5] Writing summary tables ...")
    df_all, df_mean = aggregate(runs)
    atomic_write_dataframe(df_all, results_dir / "summary_all_runs.csv", index=False, encoding="utf-8")
    atomic_write_dataframe(df_mean, results_dir / "summary_mean_std.csv", index=False, encoding="utf-8")
    table_md = _primary_md(df_mean)
    atomic_write_text("# 实验结果汇总\n\n" + table_md + "\n", results_dir / "summary_table.md")

    df_unseen = aggregate_unseen(runs)
    if df_unseen is not None:
        atomic_write_dataframe(df_unseen, results_dir / "summary_unseen.csv", index=False, encoding="utf-8")
    print(f"[2/5] Summary tables written in {time.time() - t1:.1f}s")

    pred_cache: Dict[str, Optional[pd.DataFrame]] = {}
    t2 = time.time()
    print("[3/5] Computing same-model multi-seed ensembles ...")
    df_ens = compute_ensembles(runs, results_dir, pred_cache=pred_cache)
    if df_ens is not None:
        atomic_write_dataframe(df_ens, results_dir / "ensemble_metrics.csv", index=False, encoding="utf-8")
    print(f"[3/5] Seed ensembles done in {time.time() - t2:.1f}s ({len(df_ens) if df_ens is not None else 0} groups)")

    t3 = time.time()
    print("[4/5] Computing cross-architecture stacking ensembles ...")
    df_cross = compute_cross_model_ensembles(runs, results_dir, pred_cache=pred_cache)
    if df_cross is not None:
        atomic_write_dataframe(df_cross, results_dir / "cross_ensemble_metrics.csv", index=False, encoding="utf-8")
    ens_md = _ensemble_md(df_ens, df_cross)
    if ens_md:
        atomic_write_text("# 集成结果汇总\n\n" + ens_md + "\n", results_dir / "ensemble_table.md")
    print(f"[4/5] Cross-model stacking done in {time.time() - t3:.1f}s ({len(df_cross) if df_cross is not None else 0} tasks)")

    t4 = time.time()
    print("[5/5] Copying loss curve figures ...")
    fig_entries = copy_figures(runs, results_dir)
    print(f"[5/5] Figures step done in {time.time() - t4:.1f}s")

    if args.update_readme:
        update_readme(Path(args.readme), results_dir, table_md, ens_md, fig_entries)
        print(f"[ok] updated README markers in {args.readme}")
    print(f"[ok] aggregated {len(runs)} runs -> {results_dir} (total {time.time() - t0:.1f}s)")
    print("     - summary_all_runs.csv / summary_mean_std.csv / summary_table.md")
    if df_unseen is not None:
        print("     - summary_unseen.csv")
    if df_ens is not None:
        print(f"     - ensemble_metrics.csv ({len(df_ens)} seed ensembles)")
    if df_cross is not None:
        print(f"     - cross_ensemble_metrics.csv ({len(df_cross)} cross-model ensembles)")
    if fig_entries:
        print(f"     - figures/ ({len(fig_entries)} loss curves)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
