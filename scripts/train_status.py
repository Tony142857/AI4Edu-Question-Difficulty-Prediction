# -*- coding: utf-8 -*-
"""Read-only progress overview for the local experiment matrix.

Usage:
    python scripts/train_status.py
    python scripts/train_status.py --runs_dir results/runs --verbose

Shows, per stage, how many runs are completed (``_SUCCESS.json`` verified),
in progress (checkpoint/history exists but final outputs are incomplete) or
still pending. Safe to run at any time; it only reads/backfills completion
markers and never trains or deletes anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils import ensure_success_marker, is_run_complete  # noqa: E402
from run_experiments import STAGES, build_experiments  # noqa: E402


def _classify(run_dir: Path) -> str:
    if is_run_complete(run_dir):
        if not (run_dir / "_SUCCESS.json").exists():
            ensure_success_marker(run_dir)
        return "completed"
    if (run_dir / "checkpoint.pt").exists() or (run_dir / "history.csv").exists() or (run_dir / "metrics.json").exists():
        return "in_progress"
    return "pending"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Show local QDP experiment progress.")
    parser.add_argument(
        "--runs_dir",
        type=str,
        default=str(ROOT / "results" / "runs"),
        help="Directory containing one sub-directory per run (default: results/runs).",
    )
    parser.add_argument("--verbose", action="store_true", help="List pending run names as well.")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    print(f"[status] runs_dir = {runs_dir}")
    if not runs_dir.exists():
        print("[status] directory does not exist yet (no run has started).")
        return 0

    all_names = []
    total_completed = 0
    in_progress_all = []
    for stage in STAGES:
        exps = build_experiments([stage])
        completed = in_progress = 0
        pending_names = []
        for exp in exps:
            name = exp["name"]
            all_names.append(name)
            run_dir = runs_dir / name
            state = _classify(run_dir)
            if state == "completed":
                completed += 1
            elif state == "in_progress":
                in_progress += 1
                in_progress_all.append(name)
            else:
                pending_names.append(name)
        total_completed += completed
        print(
            f"[stage] {stage:<11} completed={completed}/{len(exps)} "
            f"in_progress={in_progress} pending={len(pending_names)}"
        )
        if args.verbose and pending_names:
            for name in pending_names:
                print(f"         pending: {name}")

    # Runs that are not part of the predefined matrix (e.g. custom smoke runs).
    extra_completed = 0
    try:
        known = set(all_names)
        for metrics_path in runs_dir.rglob("metrics.json"):
            run_dir = metrics_path.parent
            if run_dir.name not in known and is_run_complete(run_dir):
                extra_completed += 1
    except Exception:
        pass

    print(
        f"[status] matrix completed={total_completed}/{len(all_names)} "
        f"| in_progress={len(in_progress_all)} | other completed runs in runs_dir={extra_completed}"
    )
    if in_progress_all:
        print("[status] in-progress runs (will resume from checkpoint on next stage run):")
        for name in in_progress_all:
            print(f"         {name}")
    print(
        "[status] next step: run the stage containing any pending/in-progress run "
        "(completed runs are skipped automatically)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
