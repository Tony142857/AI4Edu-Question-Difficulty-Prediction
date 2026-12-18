# -*- coding: utf-8 -*-
"""Aggregate run metrics into tables/figures and optionally update README markers."""

from __future__ import annotations

import argparse
import shutil
import sys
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
    write_json,
)
from models.ordinal import coral_probs_from_boundary  # noqa: E402

DATASET_ORDER = ["dtqdc", "racepp", "qdiff", "sample"]
TASK_ORDER = ["regression", "classification", "ordinal"]
MODEL_ORDER = ["mean", "tfidf_ridge", "tfidf_logreg", "bilstm", "bilstm_attn", "transformer"]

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


def load_runs(runs_dir: Path) -> List[dict]:
    runs = []
    if not runs_dir.exists():
        return runs
    for metrics_path in sorted(runs_dir.rglob("metrics.json")):
        run_dir = metrics_path.parent
        if not is_run_complete(run_dir):
            print(f"[skip] incomplete run (needs resume via run_experiments/run_local): {run_dir}")
            continue
        try:
            m = read_json(metrics_path)
        except Exception as e:
            print(f"[warn] cannot read {metrics_path}: {e}")
            continue
        rec = {
            "run": run_dir.name,
            "run_dir": str(run_dir),
            "dataset": m.get("dataset"),
            "task": m.get("task"),
            "model": m.get("model"),
            "input_mode": m.get("input_mode"),
            "seed": m.get("seed"),
            "params": m.get("params"),
            "best_epoch": m.get("best_epoch"),
            "best_val_metric": m.get("best_val_metric"),
            "train_time_sec": m.get("train_time_sec"),
        }
        metrics = m.get("test_metrics") or {}
        for k, v in metrics.items():
            rec[k] = v
        cfg_path = run_dir / "config.json"
        if cfg_path.exists():
            try:
                rec["_config"] = read_json(cfg_path)
            except Exception:
                rec["_config"] = {}
        runs.append(rec)
    return runs


def aggregate(runs: List[dict]) -> pd.DataFrame:
    if not runs:
        return pd.DataFrame()
    # flatten for aggregation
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
        drop_cols = [c for c in df_mean.columns if c.endswith("_n") and c.replace("_n", "_mean") in df_mean.columns]
        # keep _n columns for transparency? keep them in CSV, but hide in markdown
    return df_all, df_mean


def _primary_md(df_mean: pd.DataFrame) -> str:
    if df_mean.empty:
        return "（暂无实验结果：请先运行 `scripts/run_local.py` 或 `scripts/run_experiments.py` 生成 `results/runs/`。）"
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


def compute_ensembles(runs: List[dict], results_dir: Path) -> Optional[pd.DataFrame]:
    """Average predictions of multiple seeds for the same config when available."""
    grouped: Dict[tuple, List[dict]] = {}
    for r in runs:
        pred_path = Path(r["run_dir"]) / "predictions_test.csv"
        if not pred_path.exists():
            continue
        key = (r["dataset"], r["task"], r["model"], r["input_mode"])
        grouped.setdefault(key, []).append(r)
    rows = []
    for (ds, task, model, mode), items in grouped.items():
        if len(items) < 2:
            continue
        dfs = []
        ok = True
        for item in sorted(items, key=lambda x: x.get("seed", 0)):
            p = Path(item["run_dir"]) / "predictions_test.csv"
            try:
                df = pd.read_csv(p, dtype={"id": str})
            except Exception:
                ok = False
                break
            if "id" not in df.columns or "y_true_label" not in df.columns or "y_true_class" not in df.columns:
                ok = False
                break
            dfs.append(df.sort_values("id").reset_index(drop=True))
        if not ok or len(dfs) < 2:
            continue
        ids0 = dfs[0]["id"].tolist()
        if any(df["id"].tolist() != ids0 for df in dfs[1:]):
            continue
        cfg = {}
        cfg_path = Path(items[0]["run_dir"]) / "config.json"
        if cfg_path.exists():
            cfg = read_json(cfg_path)
        num_classes = int(cfg.get("num_classes", 3))
        centers = cfg.get("class_score_centers") or []
        thresholds = cfg.get("label_thresholds") or []
        y_label = dfs[0]["y_true_label"].astype(float).values
        y_class = dfs[0]["y_true_class"].astype(int).values
        try:
            if task == "regression":
                score = np.mean([df["y_pred_score"].astype(float).values for df in dfs], axis=0)
                metrics = compute_regression_metrics(y_label, score)
                if thresholds:
                    lv = map_scores_to_levels(score, thresholds)
                    lm = compute_classification_metrics(y_class, lv, num_classes)
                    for k, v in lm.items():
                        metrics[f"level_{k}"] = float(v)
                method = "mean_score"
            else:
                K = num_classes
                probs = None
                levels = None
                method = "mean_prob_argmax"
                boundary_cols = [f"boundary_{k}" for k in range(K - 1)]
                if task == "ordinal" and all(c in dfs[0].columns for c in boundary_cols):
                    boundary = np.mean(
                        [np.stack([df[c].astype(float).values for c in boundary_cols], axis=1) for df in dfs],
                        axis=0,
                    )
                    cum = np.minimum.accumulate(np.clip(boundary, 0.0, 1.0), axis=1)
                    levels = np.sum(cum > 0.5, axis=1).astype(int)
                    probs = coral_probs_from_boundary(cum)
                    method = "mean_boundary_threshold"
                else:
                    prob_cols = [f"prob_{k}" for k in range(K)]
                    if not all(c in dfs[0].columns for c in prob_cols):
                        continue
                    probs = np.mean(
                        [np.stack([df[c].astype(float).values for c in prob_cols], axis=1) for df in dfs],
                        axis=0,
                    )
                    levels = np.argmax(probs, axis=1).astype(int)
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


def _ensemble_md(df_ens: Optional[pd.DataFrame]) -> str:
    if df_ens is None or df_ens.empty:
        return ""
    lines = ["### Seed 集成（多种子预测平均）", ""]
    lines.append("| 数据集 | 任务 | 模型 | 输入 | Seeds | 方法 | 主指标 |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in df_ens.iterrows():
        if r["task"] == "regression":
            main = f"RMSE={r.get('rmse', float('nan')):.4f}, MAE={r.get('mae', float('nan')):.4f}, R²={r.get('r2', float('nan')):.4f}"
        else:
            main = f"Acc={r.get('accuracy', float('nan')):.4f}, MacroF1={r.get('macro_f1', float('nan')):.4f}, QWK={r.get('qwk', float('nan')):.4f}"
        lines.append(f"| {r['dataset']} | {r['task']} | {r['model']} | {r['input_mode']} | {int(r['n_seeds'])} | {r['method']} | {main} |")
    lines.append("")
    return "\n".join(lines)


def copy_figures(runs: List[dict], results_dir: Path) -> List[dict]:
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    used = set()
    for r in runs:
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
            shutil.copy2(src, dst)
            entries.append({"run": r["run"], "path": f"results/figures/{dst.name}", "dataset": r["dataset"], "task": r["task"], "model": r["model"], "seed": r.get("seed")})
        except Exception as e:
            print(f"[warn] copy figure failed {src}: {e}")
    if entries:
        atomic_write_dataframe(pd.DataFrame(entries), results_dir / "figures_index.csv", index=False, encoding="utf-8")
    return entries


def _select_figures(entries: List[dict], max_per_dataset: int = 3) -> List[dict]:
    task_pref = {
        "dtqdc": ["regression", "ordinal"],
        "racepp": ["classification", "ordinal"],
        "qdiff": ["classification", "ordinal"],
    }
    model_pref = ["bilstm_attn", "transformer", "bilstm"]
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
            # prefer seed 42 for each (model, task) combo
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
    parser = argparse.ArgumentParser(description="Aggregate QDP experiment results.")
    parser.add_argument("--runs_dir", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--results_dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--update_readme", action="store_true")
    parser.add_argument("--readme", type=str, default=str(ROOT / "README.md"))
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    if not runs:
        print(f"[info] no runs found under {runs_dir}. Nothing to aggregate.")
        return 0
    df_all, df_mean = aggregate(runs)
    atomic_write_dataframe(df_all, results_dir / "summary_all_runs.csv", index=False, encoding="utf-8")
    atomic_write_dataframe(df_mean, results_dir / "summary_mean_std.csv", index=False, encoding="utf-8")
    table_md = _primary_md(df_mean)
    atomic_write_text("# 实验结果汇总\n\n" + table_md + "\n", results_dir / "summary_table.md")

    df_ens = compute_ensembles(runs, results_dir)
    ens_md = ""
    if df_ens is not None:
        atomic_write_dataframe(df_ens, results_dir / "ensemble_metrics.csv", index=False, encoding="utf-8")
        ens_md = _ensemble_md(df_ens)
        atomic_write_text("# Seed 集成结果\n\n" + ens_md + "\n", results_dir / "ensemble_table.md")

    fig_entries = copy_figures(runs, results_dir)
    if args.update_readme:
        update_readme(Path(args.readme), results_dir, table_md, ens_md, fig_entries)
        print(f"[ok] updated README markers in {args.readme}")
    print(f"[ok] aggregated {len(runs)} runs -> {results_dir}")
    print(f"     - summary_all_runs.csv / summary_mean_std.csv / summary_table.md")
    if df_ens is not None:
        print(f"     - ensemble_metrics.csv / ensemble_table.md ({len(df_ens)} ensembles)")
    if fig_entries:
        print(f"     - figures/ ({len(fig_entries)} loss curves)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
