# -*- coding: utf-8 -*-
"""Quick exploratory data analysis for the prepared datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils  # noqa: E402,F401
from data_pipeline import build_input_text, list_datasets, load_dataset_bundle  # noqa: E402
from utils import tokenize_text  # noqa: E402


def _input_keys(df: pd.DataFrame, input_mode: str) -> pd.Series:
    q = df["question"].fillna("").astype(str).tolist()
    o = df["options"].fillna("").astype(str).tolist()
    c = df["context"].fillna("").astype(str).tolist()
    texts = [build_input_text(qi, oi, ci, input_mode) for qi, oi, ci in zip(q, o, c)]
    return pd.Series([" ".join(str(t).strip().lower().split()) for t in texts])


def _lengths(texts):
    toks = [len(tokenize_text(t)) for t in texts]
    chars = [len(str(t)) for t in texts]
    return (
        float(np.mean(toks)) if toks else 0.0,
        float(np.percentile(toks, 95)) if toks else 0.0,
        float(np.mean(chars)) if chars else 0.0,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "eda_report.md"))
    args = parser.parse_args(argv)
    lines = ["# 数据集探索性分析（EDA）", ""]
    lines.append("| 数据集 | 语言 | 划分 (train/val/test) | 标签类型 | 类别 | 题干均长 (tokens) | 选项覆盖率 |")
    lines.append("|---|---|---|---|---|---|---|")
    sections = []
    for name in list_datasets(include_sample=True):
        try:
            meta, splits = load_dataset_bundle(name, auto_prepare=True)
        except Exception as e:
            print(f"[warn] skip {name}: {e}")
            continue
        train = splits["train"]
        counts = "/".join(str(len(splits[s])) for s in ["train", "val", "test"])
        ctoks, cp95, cchars = _lengths(train["question"].astype(str).tolist())
        opt_cov = float((train["options"].astype(str).str.len() > 0).mean()) if len(train) else 0.0
        ctx_cov = float((train["context"].astype(str).str.len() > 0).mean()) if len(train) else 0.0
        classes = ", ".join(f"{n}:{int((train['class_label']==i).sum())}" for i, n in enumerate(meta["class_names"]))
        lines.append(
            f"| {meta.get('display_name', name)} | {meta.get('language','')} | {counts} | {meta.get('task','')} | {classes} | {ctoks:.1f} (P95={cp95:.0f}) | {opt_cov:.0%} |"
        )
        sec = [f"## {meta.get('display_name', name)} (`{name}`)", ""]
        sec.append(f"- 任务（默认）：{meta.get('task')}；支持任务：{meta.get('supported_tasks')}")
        sec.append(f"- 输入模式默认值：`{meta.get('default_input_mode')}`；最大长度默认：{meta.get('default_max_len')}")
        sec.append(f"- 难度分箱中心（train）：{meta.get('class_score_centers')}；阈值：{meta.get('label_thresholds')}")
        sec.append(f"- 选项覆盖率：{opt_cov:.1%}；上下文/答案覆盖率：{ctx_cov:.1%}")
        for split in ["train", "val", "test"]:
            df = splits[split]
            st = meta["split_stats"][split]
            sec.append(
                f"- {split}: {len(df)} 条，label 均值 {st['label_mean']:.4f}，标准差 {st['label_std']:.4f}，"
                f"类别分布 {st['class_counts']}"
            )
        mode = meta.get("default_input_mode", "q")
        keys = {s: _input_keys(splits[s], mode) for s in ["train", "val", "test"]}
        k_train, k_val, k_test = set(keys["train"]), set(keys["val"]), set(keys["test"])
        dup_train = int(keys["train"].duplicated().sum())
        ov_vt = int(keys["val"].isin(k_train).sum())
        ov_tt = int(keys["test"].isin(k_train).sum())
        ov_tv = int(keys["test"].isin(k_val).sum())
        sec.append(
            f"- 重复输入检查（默认输入模式 `{mode}`）：train 内部重复 {dup_train} 条；"
            f"val 中与 train 完全相同的输入 {ov_vt}/{len(splits['val'])}；"
            f"test 中与 train 完全相同的输入 {ov_tt}/{len(splits['test'])}；"
            f"test 中与 val 完全相同的输入 {ov_tv}/{len(splits['test'])}。"
        )
        if dup_train > 0 or ov_tt > 0:
            sec.append(
                "- 数据质量提示：官方划分存在重复/重叠输入（尤其 QDIFF QA-data、DT-QDC），"
                "本仓库保持官方划分报告结果；这些重叠属于原始数据固有噪声，解读指标时需注意。"
            )
        sec.append(f"- 许可说明：{meta.get('license','')}")
        sec.append("")
        sections.append("\n".join(sec))
    content = "\n".join(lines + [""] + sections)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print(f"[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
