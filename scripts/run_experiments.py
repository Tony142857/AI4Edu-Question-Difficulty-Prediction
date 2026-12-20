# -*- coding: utf-8 -*-
"""Run the predefined experiment matrix locally or on Colab + Google Drive.

Completed runs (``_SUCCESS.json`` verified in ``output_root`` or ``backup_root``)
are skipped automatically; incomplete runs with a ``checkpoint.pt`` are resumed
(including exact mid-epoch resume). Re-running after a disconnect is safe.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ensure_success_marker, is_run_complete, read_json, timestamp  # noqa: E402

STAGES = [
    "core",
    "improved",
    "innovative_rnn",
    "transformer",
    "innovative_transformer",
    "ablation",
]
SEEDS = [42, 43, 44]


def build_experiments(stages: List[str]) -> List[dict]:
    stages = list(stages)
    if "all" in stages:
        stages = STAGES
    experiments: List[dict] = []

    def add(dataset, model, task, input_mode, seeds, name_suffix="", **extra):
        for seed in seeds:
            suf = f"_{name_suffix}" if name_suffix else ""
            experiments.append(
                {
                    "name": f"{dataset}_{model}_{task}_{input_mode}{suf}_seed{seed}",
                    "dataset": dataset,
                    "model": model,
                    "task": task,
                    "input_mode": input_mode,
                    "seed": seed,
                    "extra": dict(extra),
                }
            )

    if "core" in stages:
        add("dtqdc", "mean", "regression", "qo", [42])
        add("dtqdc", "tfidf_ridge", "regression", "qo", [42])
        add("dtqdc", "bilstm", "regression", "qo", [42])
        add("dtqdc", "bilstm_attn", "regression", "qo", SEEDS)

        add("racepp", "mean", "classification", "qoc", [42])
        add("racepp", "tfidf_logreg", "classification", "qoc", [42])
        add("racepp", "bilstm", "classification", "qoc", [42])
        add("racepp", "bilstm_attn", "classification", "qoc", SEEDS)

        add("qdiff", "mean", "classification", "q", [42])
        add("qdiff", "tfidf_logreg", "classification", "q", [42])
        add("qdiff", "bilstm", "classification", "q", [42])
        add("qdiff", "bilstm_attn", "classification", "q", SEEDS)

    if "improved" in stages:
        add("dtqdc", "tfidf_logreg", "ordinal", "qo", [42])
        add("dtqdc", "bilstm_attn", "ordinal", "qo", SEEDS)
        add("racepp", "bilstm_attn", "ordinal", "qoc", SEEDS)
        add("qdiff", "bilstm_attn", "ordinal", "q", SEEDS)

    if "innovative_rnn" in stages:
        add("dtqdc", "ms_attn_net", "regression", "qo", SEEDS)
        add("dtqdc", "ms_attn_net", "ordinal", "qo", SEEDS)
        add("racepp", "ms_attn_net", "ordinal", "qoc", SEEDS)
        add("qdiff", "ms_attn_net", "ordinal", "q", SEEDS)

    if "transformer" in stages:
        add("dtqdc", "transformer", "regression", "qo", [42, 43], encoder="bert-base-chinese")
        add("dtqdc", "transformer", "ordinal", "qo", [42], encoder="bert-base-chinese")
        add("racepp", "transformer", "classification", "qoc", [42], encoder="distilbert-base-uncased")
        add("racepp", "transformer", "ordinal", "qoc", [42, 43], encoder="distilbert-base-uncased")
        add("qdiff", "transformer", "classification", "q", [42, 43], encoder="distilbert-base-uncased")
        add("qdiff", "transformer", "ordinal", "q", [42], encoder="distilbert-base-uncased")

    if "innovative_transformer" in stages:
        add(
            "dtqdc", "qdp_transformer", "regression", "qo", SEEDS,
            encoder="hfl/chinese-roberta-wwm-ext", max_len=160,
        )
        add(
            "dtqdc", "qdp_transformer", "ordinal", "qo", [42, 43],
            encoder="hfl/chinese-roberta-wwm-ext", max_len=160,
        )
        add(
            "racepp", "qdp_transformer", "ordinal", "qoc", SEEDS,
            encoder="roberta-base", max_len=320,
        )
        add(
            "racepp", "qdp_transformer", "classification", "qoc", [42],
            encoder="roberta-base", max_len=320,
        )
        add(
            "qdiff", "qdp_transformer", "ordinal", "q", [42, 43],
            encoder="roberta-base", max_len=128,
        )
        add(
            "qdiff", "qdp_transformer", "classification", "q", [42],
            encoder="roberta-base", max_len=128,
        )

    if "ablation" in stages:
        # Input-mode ablations
        add("dtqdc", "bilstm_attn", "regression", "q", [42])
        add("racepp", "bilstm_attn", "ordinal", "q", [42])
        add("racepp", "bilstm_attn", "ordinal", "qo", [42])
        add("qdiff", "bilstm_attn", "classification", "qc", [42])
        # Innovation component ablations
        add(
            "dtqdc", "ms_attn_net", "regression", "qo", [42],
            name_suffix="nopsych", extra_args=["--no-use_psych_features"],
        )
        add(
            "dtqdc", "ms_attn_net", "regression", "qo", [42],
            name_suffix="nomtl", extra_args=["--rank_loss_weight", "0", "--aux_ordinal_weight", "0"],
        )
        add(
            "racepp", "ms_attn_net", "ordinal", "qoc", [42],
            name_suffix="nopsych", extra_args=["--no-use_psych_features"],
        )

    seen = set()
    unique = []
    for exp in experiments:
        if exp["name"] not in seen:
            seen.add(exp["name"])
            unique.append(exp)
    return unique


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = argparse.ArgumentParser(description="Run predefined QDP experiments.")
    parser.add_argument(
        "--stage", nargs="+", default=["all"], choices=STAGES + ["all"],
        help="Stages to run (default: all).",
    )
    parser.add_argument("--datasets", nargs="+", default=None, choices=["dtqdc", "racepp", "qdiff"])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--output_root", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--backup_root", type=str, default=None, help="Optional Google Drive backup root for runs.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max_samples", type=int, default=None, help="Passed to train.py for smoke runs.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for every run (smoke).")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size for every run.")
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--save_every_minutes", type=float, default=10.0)
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    parser.add_argument("--list", action="store_true", help="List runs and exit.")
    parser.add_argument("--force", action="store_true", help="Re-run completed runs (overwrite outputs).")
    parser.add_argument(
        "--fail_fast", action="store_true",
        help="Stop at the first failed run. By default a failed run is recorded and the remaining runs still execute.",
    )
    parser.add_argument(
        "--no_transformer_checkpoint", action="store_true",
        help="Disable per-epoch full checkpoint for transformer runs (NOT recommended).",
    )
    parser.add_argument(
        "--keep_final_checkpoint", action="store_true",
        help="Keep optimizer checkpoint.pt of completed Transformer runs (default: removed after _SUCCESS.json).",
    )
    args = parser.parse_args(argv)

    if (args.max_samples or args.epochs) and not args.dry_run:
        print(
            "[warn] --max_samples / --epochs overrides are intended for smoke tests: "
            "these runs will be written and marked complete with the overridden settings."
        )

    stages = STAGES if "all" in args.stage else list(dict.fromkeys(args.stage))
    experiments = build_experiments(stages)
    if args.datasets:
        experiments = [e for e in experiments if e["dataset"] in args.datasets]
    if args.models:
        experiments = [e for e in experiments if e["model"] in args.models]

    if args.list or args.dry_run:
        if not experiments:
            print("[info] no experiments match the filters.")
        for i, exp in enumerate(experiments, 1):
            b_dir = (Path(args.backup_root) / exp["name"]) if args.backup_root else None
            cmd = build_command(exp, args, Path(args.output_root) / exp["name"], backup_dir=b_dir)
            print(f"{i:02d}. {exp['name']}")
            if args.dry_run:
                print("    " + " ".join(cmd))
        if args.list and not args.dry_run:
            print(f"[total] {len(experiments)} experiments")
        return 0

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    backup_root = Path(args.backup_root) if args.backup_root else None
    if backup_root:
        backup_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "run_log.txt"
    total = len(experiments)
    done = skipped = failed = 0
    failed_runs: List[str] = []
    print(f"[plan] {total} experiments, stages={stages}, output_root={output_root}, backup_root={backup_root}")

    for i, exp in enumerate(experiments, 1):
        out_dir = output_root / exp["name"]
        b_dir = (backup_root / exp["name"]) if backup_root else None
        local_done = is_run_complete(out_dir)
        backup_done = bool(b_dir and is_run_complete(b_dir))
        expected_enc = (exp.get("extra") or {}).get("encoder")
        encoder_mismatch = False
        if (local_done or backup_done) and not args.force:
            done_dir = out_dir if local_done else b_dir
            if done_dir is not None and not _completed_encoder_matches(done_dir, expected_enc):
                old_enc = _read_run_encoder(done_dir)
                print(
                    f"[{i}/{total}] RERUN (encoder changed: {old_enc} -> {expected_enc}) {exp['name']}"
                )
                encoder_mismatch = True
            else:
                if local_done and not (out_dir / "_SUCCESS.json").exists():
                    ensure_success_marker(out_dir)
                if backup_done and b_dir is not None and not (b_dir / "_SUCCESS.json").exists():
                    ensure_success_marker(b_dir)
                where = "backup+local" if (local_done and backup_done) else ("backup" if backup_done else "local")
                print(f"[{i}/{total}] SKIP (completed: {where}) {exp['name']}")
                skipped += 1
                continue
        cmd = build_command(exp, args, out_dir, backup_dir=b_dir, force_fresh=encoder_mismatch)
        print(f"\n===== [{i}/{total}] {exp['name']} =====")
        print("$ " + " ".join(cmd))
        sys.stdout.flush()
        t0 = time.time()
        try:
            subprocess.run(cmd, check=True)
            done += 1
            status = "OK"
        except subprocess.CalledProcessError as e:
            failed += 1
            failed_runs.append(exp["name"])
            status = f"FAIL({e.returncode})"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{timestamp()}] {status} {exp['name']}\n")
            print(f"[error] run failed: {exp['name']}. Completed runs are skipped on retry; fix and re-run this stage.")
            if args.fail_fast:
                print("[error] --fail_fast: stopping the remaining runs.")
                break
            continue
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp()}] {status} {exp['name']} ({time.time() - t0:.1f}s)\n")

    completed_now = 0
    check_root = backup_root if backup_root else output_root
    try:
        seen_dirs = set()
        for metrics_path in check_root.rglob("metrics.json"):
            run_dir = metrics_path.parent
            if run_dir in seen_dirs:
                continue
            seen_dirs.add(run_dir)
            if is_run_complete(run_dir):
                completed_now += 1
    except Exception:
        pass
    if failed_runs:
        print("[failed runs] " + ", ".join(failed_runs))
        print("[hint] Re-run the same stage later: completed runs are skipped, failed/interrupted runs resume automatically.")
    print(f"\n[summary] done={done} skipped={skipped} failed={failed} total={total} | completed runs in {check_root}: {completed_now}")
    return 1 if failed else 0


def _read_run_encoder(run_dir: Path) -> Optional[str]:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = read_json(cfg_path)
    except Exception:
        return None
    val = cfg.get("encoder_name")
    return str(val) if val is not None else None


def _completed_encoder_matches(run_dir: Path, expected_encoder: Optional[str]) -> bool:
    if not expected_encoder:
        return True
    actual = _read_run_encoder(run_dir)
    if actual is None:
        return True
    return actual == str(expected_encoder)


def build_command(
    exp: dict,
    args,
    out_dir: Path,
    backup_dir: Optional[Path] = None,
    force_fresh: bool = False,
) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "train.py"),
        "--dataset", exp["dataset"],
        "--model", exp["model"],
        "--task", exp["task"],
        "--input_mode", exp["input_mode"],
        "--seed", str(exp["seed"]),
        "--out_dir", str(out_dir),
        "--device", args.device,
    ]
    extra = exp.get("extra") or {}
    if extra.get("encoder"):
        cmd += ["--encoder_name", extra["encoder"]]
    if extra.get("max_len"):
        cmd += ["--max_len", str(extra["max_len"])]
    if extra.get("grad_accum_steps"):
        cmd += ["--grad_accum_steps", str(extra["grad_accum_steps"])]

    eff_batch = getattr(args, "batch_size", None) or extra.get("batch_size")
    if eff_batch:
        cmd += ["--batch_size", str(eff_batch)]

    if getattr(args, "amp_dtype", None) and args.amp_dtype != "auto":
        cmd += ["--amp_dtype", args.amp_dtype]
    if getattr(args, "save_every_minutes", None) is not None:
        cmd += ["--save_every_minutes", str(args.save_every_minutes)]

    if backup_dir is not None:
        cmd += ["--backup_dir", str(backup_dir)]

    is_tf = exp["model"] in ("transformer", "qdp_transformer")
    if is_tf and getattr(args, "no_transformer_checkpoint", False):
        cmd += ["--no-save_full_checkpoint"]
    if is_tf and getattr(args, "keep_final_checkpoint", False):
        cmd += ["--keep_final_checkpoint"]
    if getattr(args, "max_samples", None):
        cmd += ["--max_samples", str(args.max_samples)]
    if getattr(args, "epochs", None):
        cmd += ["--epochs", str(args.epochs)]

    if extra.get("extra_args"):
        cmd += list(extra["extra_args"])

    has_ckpt = (out_dir / "checkpoint.pt").exists() or (
        backup_dir is not None and (backup_dir / "checkpoint.pt").exists()
    )
    if has_ckpt and not getattr(args, "force", False) and not force_fresh:
        cmd += ["--resume"]
    return cmd


if __name__ == "__main__":
    raise SystemExit(main())
