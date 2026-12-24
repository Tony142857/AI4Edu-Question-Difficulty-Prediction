# -*- coding: utf-8 -*-
"""Download, clean and convert the datasets into the unified CSV schema."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import requests

from .registry import DATASETS, DATASET_ORDER, get_dataset_config

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

UNIFIED_COLUMNS = [
    "id",
    "question",
    "options",
    "context",
    "label",
    "class_label",
    "class_name",
    "split",
    "source",
]

SPLITS = ["train", "val", "test"]

_OPTION_SEP = " || "


# ---------------------------------------------------------------------------
# Text construction helpers
# ---------------------------------------------------------------------------
def parse_options(options) -> List[str]:
    """Parse the ``options`` field into a list of non-empty option strings."""
    if options is None:
        return []
    if isinstance(options, float) and pd.isna(options):
        return []
    if isinstance(options, (list, tuple)):
        return [str(x).strip() for x in options if str(x).strip()]
    text = str(options).strip()
    if not text:
        return []
    if _OPTION_SEP in text:
        parts = text.split(_OPTION_SEP)
    else:
        parts = text.split("\n")
    return [p.strip() for p in parts if p.strip()]


def format_options(options) -> str:
    """Format options for storage in the unified CSV."""
    return _OPTION_SEP.join(parse_options(options))


def build_input_text(
    question: str,
    options="",
    context: str = "",
    input_mode: str = "qo",
    sep: str = " [SEP] ",
) -> str:
    """Build the model input text according to ``input_mode``.

    ``input_mode`` characters: ``q`` question, ``o`` options, ``c`` context.
    Examples: ``"q"``, ``"qo"``, ``"qoc"``, ``"qc"``.
    """
    if not input_mode:
        input_mode = "q"
    unknown = set(input_mode) - {"q", "o", "c"}
    if unknown:
        raise ValueError(f"Unsupported input_mode '{input_mode}' (unknown chars: {unknown})")
    parts: List[str] = []
    q = ("" if question is None else str(question)).strip()
    if "q" in input_mode and q:
        parts.append(q)
    if "o" in input_mode:
        opts = parse_options(options)
        if opts:
            if not ("q" in input_mode and q):
                parts.extend(opts)
            else:
                parts.append(sep.join(opts))
    if "c" in input_mode:
        c = ("" if context is None else str(context)).strip()
        if c:
            parts.append(c)
    return sep.join(parts) if parts else q


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _dedup(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _download_file(urls: List[str], dest: Path, force: bool = False) -> Path:
    """Download ``urls`` to ``dest`` (trying candidates in order)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.name} already exists ({_human_size(dest.stat().st_size)})")
        return dest
    last_err: Optional[Exception] = None
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, 4):
            try:
                print(f"[download] {dest.name} <- {url} (attempt {attempt})")
                with requests.get(url, stream=True, timeout=(20, 120)) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("Content-Length") or 0)
                    done = 0
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                done += len(chunk)
                    if total and done < total:
                        raise IOError(f"incomplete download: {done}/{total} bytes")
                if tmp.stat().st_size == 0:
                    raise IOError("empty file downloaded")
                if dest.exists():
                    dest.unlink()
                tmp.replace(dest)
                print(f"[ok] {dest.name} ({_human_size(dest.stat().st_size)})")
                return dest
            except Exception as e:  # noqa: BLE001 - retry network errors
                last_err = e
                if tmp.exists():
                    tmp.unlink()
                time.sleep(1.0 * attempt)
        print(f"[warn] failed from {url}: {last_err}")
    raise RuntimeError(f"Could not download {dest.name}. Last error: {last_err}")


def _human_size(num: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if num < 1024 or unit == "GB":
            return f"{num:.1f}{unit}"
        num /= 1024
    return f"{num:.1f}GB"


def _hf_urls(repo: str, path: str, hf_endpoint: Optional[str] = None) -> List[str]:
    endpoints = []
    if hf_endpoint:
        endpoints.append(hf_endpoint.rstrip("/"))
    env_ep = os.environ.get("HF_ENDPOINT")
    if env_ep:
        endpoints.append(env_ep.rstrip("/"))
    endpoints += ["https://huggingface.co", "https://hf-mirror.com"]
    return _dedup(f"{ep}/datasets/{repo}/resolve/main/{path}" for ep in endpoints)


def download_dataset(
    name: str,
    raw_dir: Optional[Path] = None,
    force: bool = False,
    hf_endpoint: Optional[str] = None,
) -> Path:
    """Download raw files for a dataset into ``data/raw/<name>/``."""
    cfg = get_dataset_config(name)
    out_dir = Path(raw_dir) if raw_dir else RAW_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if name == "sample":
        sample_path = ROOT / "data" / "sample.csv"
        if not sample_path.exists():
            raise FileNotFoundError(
                "data/sample.csv not found. Run `python scripts/make_sample.py` first."
            )
        print(f"[skip] sample dataset uses {sample_path}")
        return out_dir

    if name == "dtqdc":
        base = "https://raw.githubusercontent.com/wusj18/DT-QDC/master/DifClassify_data"
        files = {"train.json": "train.json", "val.json": "val.json", "test.json": "test.json"}
        for local_name, remote_name in files.items():
            _download_file([f"{base}/{remote_name}"], out_dir / local_name, force=force)
    elif name == "racepp":
        for local_name, (repo, remote_path) in cfg["race_files"].items():
            _download_file(
                _hf_urls(repo, remote_path, hf_endpoint=hf_endpoint),
                out_dir / local_name,
                force=force,
            )
    elif name == "qdiff":
        base = "https://raw.githubusercontent.com/VenkteshV/QDIFF_AIED_2022/master"
        files = {
            "train_qdiff_dataset_2.csv": "train_qdiff_dataset_2.csv",
            "val_qdiff_dataset_2.csv": "val_qdiff_dataset_2.csv",
            "test_qdiff_dataset_2.csv": "test_qdiff_dataset_2.csv",
        }
        for local_name, remote_name in files.items():
            _download_file([f"{base}/{remote_name}"], out_dir / local_name, force=force)
    else:
        raise KeyError(f"Unsupported dataset: {name}")
    return out_dir


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------
def _clean_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _as_option_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _make_rows(rows: List[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)
    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[UNIFIED_COLUMNS].copy()
    df["question"] = df["question"].map(_clean_text)
    df["options"] = df["options"].map(_clean_text)
    df["context"] = df["context"].map(_clean_text)
    df["id"] = df["id"].astype(str)
    df["source"] = df["source"].astype(str)
    df["class_name"] = df["class_name"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["class_label"] = pd.to_numeric(df["class_label"], errors="coerce")
    df = df.dropna(subset=["label", "class_label"])
    df["class_label"] = df["class_label"].astype(int)
    df["label"] = df["label"].astype(float)
    df = df[df["question"].str.len() > 0].reset_index(drop=True)
    return df


def _build_dtqdc(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    cfg = get_dataset_config("dtqdc")
    class_names = cfg["class_names"]
    out = {}
    for split, fname in [("train", "train.json"), ("val", "val.json"), ("test", "test.json")]:
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}. Run scripts/download_data.py first.")
        records = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for i, r in enumerate(records):
            q = _clean_text(r.get("question"))
            if not q:
                continue
            wrong = r.get("wrongRate")
            diff = r.get("difficulty")
            if wrong is None or diff is None:
                continue
            cls = int(diff) - 1
            if cls < 0 or cls >= cfg["num_classes"]:
                continue
            label = float(wrong)
            label = min(1.0, max(0.0, label))
            opts = r.get("options") or []
            rows.append(
                {
                    "id": f"dtqdc_{split}_{r.get('id', i)}",
                    "question": q,
                    "options": format_options(opts),
                    "context": "",  # do not use explanation / statistics (leakage & license)
                    "label": label,
                    "class_label": cls,
                    "class_name": class_names[cls],
                    "split": split,
                    "source": "dtqdc",
                }
            )
        out[split] = _make_rows(rows)
    return out


def _read_jsonl(path: Path) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _build_racepp(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    cfg = get_dataset_config("racepp")
    class_names = cfg["class_names"]
    split_files = {
        "train": ["race_middle_train.parquet", "race_high_train.parquet", "race_c_train.jsonl"],
        "val": ["race_middle_validation.parquet", "race_high_validation.parquet", "race_c_dev.jsonl"],
        "test": ["race_middle_test.parquet", "race_high_test.parquet", "race_c_test.jsonl"],
    }
    level_cls = {"middle": 0, "high": 1}
    out = {}
    for split, fnames in split_files.items():
        rows = []
        for fname in fnames:
            path = raw_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"Missing raw file: {path}. Run scripts/download_data.py first.")
            if fname.endswith(".parquet"):
                level = "middle" if "middle" in fname else "high"
                cls = level_cls[level]
                df = pd.read_parquet(path)
                for i, r in df.iterrows():
                    q = _clean_text(r.get("question"))
                    if not q:
                        continue
                    article = _clean_text(r.get("article"))
                    opts = _as_option_list(r.get("options"))
                    rows.append(
                        {
                            "id": f"race_{level}_{split}_{i}_{r.get('example_id', i)}",
                            "question": q,
                            "options": format_options(opts),
                            "context": article,
                            "label": cls / (cfg["num_classes"] - 1),
                            "class_label": cls,
                            "class_name": class_names[cls],
                            "split": split,
                            "source": "racepp",
                        }
                    )
            else:
                cls = 2
                recs = _read_jsonl(path)
                for i, r in enumerate(recs):
                    q = _clean_text(r.get("question"))
                    if not q:
                        continue
                    article = _clean_text(r.get("article"))
                    opts = _as_option_list(r.get("option") if r.get("option") is not None else r.get("options"))
                    rows.append(
                        {
                            "id": f"racec_{split}_{i}_{r.get('id', i)}",
                            "question": q,
                            "options": format_options(opts),
                            "context": article,
                            "label": cls / (cfg["num_classes"] - 1),
                            "class_label": cls,
                            "class_name": class_names[cls],
                            "split": split,
                            "source": "racepp",
                        }
                    )
        out[split] = _make_rows(rows)
    return out


def _build_qdiff(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    cfg = get_dataset_config("qdiff")
    class_names = cfg["class_names"]
    name_to_cls = {"easy": 0, "medium": 1, "hard": 2}
    files = {"train": "train_qdiff_dataset_2.csv", "val": "val_qdiff_dataset_2.csv", "test": "test_qdiff_dataset_2.csv"}
    out = {}
    for split, fname in files.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}. Run scripts/download_data.py first.")
        df = pd.read_csv(path)
        rows = []
        for i, r in df.iterrows():
            q = _clean_text(r.get("Question"))
            if not q:
                continue
            # DifficultyFromAnswerer has no missing values and is used in the paper.
            raw_label = _clean_text(r.get("DifficultyFromAnswerer")).lower()
            cls = name_to_cls.get(raw_label)
            if cls is None:
                continue
            rows.append(
                {
                    "id": f"qdiff_{split}_{i}",
                    "question": q,
                    "options": "",
                    "context": _clean_text(r.get("Answer")),  # optional auxiliary text (ablation)
                    "label": cls / (cfg["num_classes"] - 1),
                    "class_label": cls,
                    "class_name": class_names[cls],
                    "split": split,
                    "source": "qdiff",
                }
            )
        out[split] = _make_rows(rows)
    return out


def _build_sample(processed_name: str = "sample") -> Dict[str, pd.DataFrame]:
    sample_path = ROOT / "data" / "sample.csv"
    if not sample_path.exists():
        raise FileNotFoundError(
            "data/sample.csv not found. Run `python scripts/make_sample.py` first."
        )
    df = pd.read_csv(sample_path)
    missing = [c for c in UNIFIED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"data/sample.csv is missing columns: {missing}")
    out = {}
    for split in SPLITS:
        part = df[df["split"].astype(str).str.strip() == split].copy()
        out[split] = _make_rows(part.to_dict(orient="records"))
    return out


def _compute_meta(name: str, frames: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    train = frames["train"]
    num_classes = cfg["num_classes"]
    class_names = cfg["class_names"]
    centers = []
    for k in range(num_classes):
        subset = train[train["class_label"] == k]
        if len(subset) > 0:
            centers.append(float(subset["label"].mean()))
        else:
            centers.append(float(k) / max(1, num_classes - 1))
    thresholds = [float((centers[i] + centers[i + 1]) / 2.0) for i in range(num_classes - 1)]
    split_stats = {}
    for split, df in frames.items():
        split_stats[split] = {
            "rows": int(len(df)),
            "class_counts": {class_names[k]: int((df["class_label"] == k).sum()) for k in range(num_classes)},
            "label_mean": float(df["label"].mean()) if len(df) else 0.0,
            "label_std": float(df["label"].std()) if len(df) > 1 else 0.0,
        }
    meta = {
        "dataset": name,
        "display_name": cfg["display_name"],
        "language": cfg["language"],
        "task": cfg["task"],
        "supported_tasks": cfg["supported_tasks"],
        "num_classes": num_classes,
        "class_names": class_names,
        "class_names_zh": cfg.get("class_names_zh", class_names),
        "class_score_centers": [round(c, 6) for c in centers],
        "label_thresholds": [round(t, 6) for t in thresholds],
        "default_input_mode": cfg["default_input_mode"],
        "default_max_len": cfg["default_max_len"],
        "default_epochs": cfg["default_epochs"],
        "balance_train_default": cfg["balance_train_default"],
        "min_freq": cfg["min_freq"],
        "default_encoder": cfg.get("default_encoder"),
        "homepage": cfg.get("homepage", ""),
        "paper": cfg.get("paper", ""),
        "license": cfg.get("license", ""),
        "citation": cfg.get("citation", ""),
        "description": cfg.get("description", ""),
        "sources": cfg.get("sources", []),
        "split_stats": split_stats,
    }
    return meta


def prepare_dataset(
    name: str,
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Convert raw files into unified CSV splits and write ``meta.json``."""
    cfg = get_dataset_config(name)
    proc_root = Path(processed_dir) if processed_dir else PROCESSED_DIR
    out_dir = proc_root / name
    meta_path = out_dir / "meta.json"
    if not force and meta_path.exists() and all((out_dir / f"{s}.csv").exists() for s in SPLITS):
        print(f"[skip] processed dataset '{name}' already exists at {out_dir}")
        return out_dir

    if name == "sample":
        frames = _build_sample()
    else:
        raw = Path(raw_dir) if raw_dir else RAW_DIR / name
        if name == "dtqdc":
            frames = _build_dtqdc(raw)
        elif name == "racepp":
            frames = _build_racepp(raw)
        elif name == "qdiff":
            frames = _build_qdiff(raw)
        else:
            raise KeyError(f"Unsupported dataset: {name}")

    for split in SPLITS:
        if split not in frames or frames[split].empty:
            raise RuntimeError(f"Dataset '{name}' has empty split '{split}' after preprocessing.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        frames[split].to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8")
    meta = _compute_meta(name, frames, cfg)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = " / ".join(f"{s}={len(frames[s])}" for s in SPLITS)
    print(f"[prepared] {name}: {counts} -> {out_dir}")
    return out_dir


def prepare_all(
    names: Optional[List[str]] = None,
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Path]:
    names = names or DATASET_ORDER
    results = {}
    for name in names:
        results[name] = prepare_dataset(name, raw_dir=raw_dir, processed_dir=processed_dir, force=force)
    return results


def load_dataset_bundle(
    name: str,
    processed_dir: Optional[Path] = None,
    auto_prepare: bool = True,
    file_path: Optional[Path] = None,
) -> tuple:
    """Load ``meta.json`` and the three unified splits for training/inference."""
    cfg = get_dataset_config(name)
    if file_path is not None:
        # A user-supplied CSV must use the selected dataset's label semantics.
        df = pd.read_csv(file_path, dtype={"id": str}, keep_default_na=False)
        missing = set(UNIFIED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if (df.id.duplicated().any() or df.id.str.strip().eq("").any()
                or df.question.astype(str).str.strip().eq("").any()
                or set(df.split) != set(SPLITS)):
            raise ValueError("Require unique IDs, nonempty questions and train/val/test splits")
        df["label"] = pd.to_numeric(df.label)
        if not df.label.between(0, 1).all() or not df.class_label.isin(range(cfg["num_classes"])).all():
            raise ValueError("Invalid label or class_label for dataset")
        frames = {s: df[df.split == s].copy().reset_index(drop=True) for s in SPLITS}
        return _compute_meta(name, frames, cfg), frames
    proc_root = Path(processed_dir) if processed_dir else PROCESSED_DIR
    out_dir = proc_root / name
    meta_path = out_dir / "meta.json"
    split_paths = [out_dir / f"{s}.csv" for s in SPLITS]
    if not (meta_path.exists() and all(p.exists() for p in split_paths)):
        if not auto_prepare:
            raise FileNotFoundError(
                f"Processed dataset '{name}' not found at {out_dir}. "
                f"Run `python scripts/download_data.py --datasets {name}` first."
            )
        if name == "sample":
            prepare_dataset(name, processed_dir=proc_root)
        else:
            raw_candidates = [RAW_DIR / name]
            has_raw = any(any(p.iterdir()) for p in raw_candidates if p.exists())
            if not has_raw:
                raise FileNotFoundError(
                    f"Raw data for '{name}' not found. Run "
                    f"`python scripts/download_data.py --datasets {name}` first."
                )
            prepare_dataset(name, processed_dir=proc_root)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    splits = {}
    for split in SPLITS:
        df = pd.read_csv(out_dir / f"{split}.csv", dtype={"id": str})
        for col in ["question", "options", "context", "class_name", "source"]:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)
        df["class_label"] = df["class_label"].astype(int)
        df["label"] = df["label"].astype(float)
        splits[split] = df
    return meta, splits


if __name__ == "__main__":
    # Allow `python -m data_pipeline.preprocess --datasets ...`
    import argparse

    parser = argparse.ArgumentParser(description="Prepare unified CSV datasets from raw files.")
    parser.add_argument("--datasets", nargs="+", default=DATASET_ORDER, choices=DATASET_ORDER)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_all(names=args.datasets, force=args.force)
