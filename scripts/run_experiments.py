# -*- coding: utf-8 -*-
"""Run the predefined experiment matrix locally (GPU/CPU).

Completed runs (``_SUCCESS.json`` verified) are skipped automatically; incomplete
runs with a ``checkpoint.pt`` are resumed. Re-running this script is therefore
safe after an interruption (Ctrl+C, reboot, crash, etc.).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ensure_success_marker, is_run_complete, timestamp  # noqa: E402

STAGES = ["core", "improved", "transformer", "ablation"]
SEEDS = [42, 43, 44]


def build_experiments(stages: List[str]) -> List[dict]:
    stages = list(stages)
    if "all" in stages:
        stages = STAGES
    experiments: List[dict] = []

    def add(dataset, model, task, input_mode, seeds, **extra):
        for seed in seeds:
            experiments.append(
                {
                    "name": f"{dataset}_{model}_{task}_{input_mode}_seed{seed}",
                    "dataset": dataset,
                    "model": model,
                    "task": task,
                    "input_mode": input_mode,
                    "seed": seed,
                    "extra": dict(extra),
                }
            )

    if "core" in stages:
        # DT-QDC: regression 0-1 (native)
        add("dtqdc", "mean", "regression", "qo", [42])
        add("dtqdc", "tfidf_ridge", "regression", "qo", [42])
        add("dtqdc", "bilstm", "regression", "qo", [42])
        add("dtqdc", "bilstm_attn", "regression", "qo", SEEDS)
        # RACE++: 3-level classification (native task used in core)
        add("racepp", "mean", "classification", "qoc", [42])
        add("racepp", "tfidf_logreg", "classification", "qoc", [42])
        add("racepp", "bilstm", "classification", "qoc", [42])
        add("racepp", "bilstm_attn", "classification", "qoc", SEEDS)
        # QDIFF Science QA: 3-level classification
        add("qdiff", "mean", "classification", "q", [42])
        add("qdiff", "tfidf_logreg", "classification", "q", [42])
        add("qdiff", "bilstm", "classification", "q", [42])
        add("qdiff", "bilstm_attn", "classification", "q", SEEDS)

    if "improved" in stages:
        # Ordinal (CORAL) improvement for level datasets; DT-QDC as 5-level ordinal task
        add("dtqdc", "tfidf_logreg", "ordinal", "qo", [42])
        add("dtqdc", "bilstm_attn", "ordinal", "qo", SEEDS)
        add("racepp", "bilstm_attn", "ordinal", "qoc", SEEDS)
        add("qdiff", "bilstm_attn", "ordinal", "q", SEEDS)

    if "transformer" in stages:
        add(
            "dtqdc", "transformer", "regression", "qo", [42, 43],
            encoder="bert-base-chinese",
        )
        add(
            "dtqdc", "transformer", "ordinal", "qo", [42],
            encoder="bert-base-chinese",
        )
        add(
            "racepp", "transformer", "classification", "qoc", [42],
            encoder="distilbert-base-uncased",
        )
        add(
            "racepp", "transformer", "ordinal", "qoc", [42, 43],
            encoder="distilbert-base-uncased",
        )
        add(
            "qdiff", "transformer", "classification", "q", [42, 43],
            encoder="distilbert-base-uncased",
        )
        add(
            "qdiff", "transformer", "ordinal", "q", [42],
            encoder="distilbert-base-uncased",
        )

    if "ablation" in stages:
        # Input-mode ablations (unigram baseline is in core/improved)
        add("dtqdc", "bilstm_attn", "regression", "q", [42])
        add("racepp", "bilstm_attn", "ordinal", "q", [42])
        add("racepp", "bilstm_attn", "ordinal", "qo", [42])
        add("qdiff", "bilstm_attn", "classification", "qc", [42])

    # De-duplicate while keeping order
    seen = set()
    unique = []
    for exp in experiments:
        if exp["name"] not in seen:
            seen.add(exp["name"])
            unique.append(exp)
    return unique


def main(argv=None) -> int:
    # Make progress visible live (stdout is block-buffered when piped otherwise).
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
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max_samples", type=int, default=None, help="Passed to train.py for smoke runs.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for every run (smoke).")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size for every run (e.g. 8 if GPU OOM).")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    parser.add_argument("--list", action="store_true", help="List runs and exit.")
    parser.add_argument("--force", action="store_true", help="Re-run completed runs (overwrite outputs).")
    parser.add_argument(
        "--fail_fast", action="store_true",
        help="Stop at the first failed run. By default a failed run is recorded and the remaining runs still execute.",
    )
    parser.add_argument(
        "--no_transformer_checkpoint", action="store_true",
        help="Disable per-epoch full checkpoint for transformer runs (NOT recommended: disconnects will restart the run).",
    )
    parser.add_argument(
        "--keep_final_checkpoint", action="store_true",
        help="Keep the large optimizer checkpoint.pt of completed Transformer runs (default: removed after _SUCCESS.json to save disk space).",
    )
    args = parser.parse_args(argv)

    if (args.max_samples or args.epochs) and not args.dry_run:
        print(
            "[warn] --max_samples / --epochs overrides are intended for smoke tests: "
            "these runs will be written and marked complete with the overridden settings. "
            "Use a separate --output_root (or delete those run directories) before the real experiments."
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
            cmd = build_command(exp, args, Path(args.output_root) / exp["name"])
            print(f"{i:02d}. {exp['name']}")
            if args.dry_run:
                print("    " + " ".join(cmd))
        if args.list and not args.dry_run:
            print(f"[total] {len(experiments)} experiments")
        return 0

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "run_log.txt"
    total = len(experiments)
    done = skipped = failed = 0
    failed_runs: List[str] = []
    print(f"[plan] {total} experiments, stages={stages}, output_root={output_root}")

    for i, exp in enumerate(experiments, 1):
        out_dir = output_root / exp["name"]
        if is_run_complete(out_dir) and not args.force:
            if not (out_dir / "_SUCCESS.json").exists():
                ensure_success_marker(out_dir)
            print(f"[{i}/{total}] SKIP (completed) {exp['name']}")
            skipped += 1
            continue
        cmd = build_command(exp, args, out_dir)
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
            print(f"[error] run failed: {exp['name']}. Completed runs are skipped on retry; fix the error and re-run this stage.")
            if args.fail_fast:
                print("[error] --fail_fast: stopping the remaining runs.")
                break
            # Keep going: a single failed run (e.g. transient HF download error or
            # OOM) must not block the other experiments in a long local stage.
            continue
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp()}] {status} {exp['name']} ({time.time() - t0:.1f}s)\n")
    completed_now = 0
    try:
        seen_dirs = set()
        for metrics_path in output_root.rglob("metrics.json"):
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
    print(f"\n[summary] done={done} skipped={skipped} failed={failed} total={total} | completed runs in output_root: {completed_now}")
    return 1 if failed else 0


def build_command(exp: dict, args, out_dir: Path) -> List[str]:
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
    encoder = exp["extra"].get("encoder")
    if encoder:
        cmd += ["--encoder_name", encoder]
    if exp["model"] == "transformer" and getattr(args, "no_transformer_checkpoint", False):
        cmd += ["--no-save_full_checkpoint"]
    if exp["model"] == "transformer" and getattr(args, "keep_final_checkpoint", False):
        cmd += ["--keep_final_checkpoint"]
    if args.max_samples:
        cmd += ["--max_samples", str(args.max_samples)]
    if args.epochs:
        cmd += ["--epochs", str(args.epochs)]
    if getattr(args, "batch_size", None):
        cmd += ["--batch_size", str(args.batch_size)]
    # Resume incomplete runs automatically unless --force
    if (out_dir / "checkpoint.pt").exists() and not args.force:
        cmd += ["--resume"]
    return cmd


if __name__ == "__main__":
    raise SystemExit(main())
