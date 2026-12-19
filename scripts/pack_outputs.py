# -*- coding: utf-8 -*-
"""Pack completed run outputs into a lightweight zip (for backup / submission).

Included per run: metrics/config/model_card/history/loss_curve/predictions/baseline files,
plus ``best_model.pt`` only when its size is below ``--max_model_mb`` (Bi-LSTM/TF-IDF are
small; large Transformer checkpoints are skipped by default). Full checkpoints with optimizer
states are never included. Extract the zip into the project root so paths are ``results/...``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import ensure_success_marker, is_run_complete  # noqa: E402

ALWAYS_FILES = [
    "_SUCCESS.json",
    "metrics.json",
    "config.json",
    "model_card.json",
    "history.csv",
    "loss_curve.png",
    "predictions_val.csv",
    "predictions_test.csv",
    "baseline.json",
    "baseline_model.joblib",
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pack experiment outputs for transfer.")
    parser.add_argument("--runs_dir", type=str, required=True, help="Directory containing run subdirectories.")
    parser.add_argument("--out_zip", type=str, required=True)
    parser.add_argument("--results_dir", type=str, default=None, help="Optional aggregated results dir (summary tables) to include.")
    parser.add_argument("--max_model_mb", type=float, default=90.0)
    parser.add_argument("--include_transformer_models", action="store_true", help="Also include large transformer best_model.pt files.")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    run_dirs = [p.parent for p in sorted(runs_dir.rglob("metrics.json")) if is_run_complete(p.parent)]
    if not run_dirs:
        print(f"[error] no completed run directories under {runs_dir}")
        return 1
    for run_dir in run_dirs:
        ensure_success_marker(run_dir)
    max_bytes = args.max_model_mb * 1024 * 1024
    n_files = 0
    n_models = 0
    tmp_zip = out_zip.with_name(f".{out_zip.name}.{os.getpid()}.tmp")
    try:
        if tmp_zip.exists():
            tmp_zip.unlink()
    except OSError:
        pass
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for run_dir in run_dirs:
            rel = run_dir.relative_to(runs_dir)
            arc_base = Path("results") / "runs" / rel
            for fname in ALWAYS_FILES:
                src = run_dir / fname
                if src.exists():
                    zf.write(src, str(arc_base / fname))
                    n_files += 1
            model_path = run_dir / "best_model.pt"
            if model_path.exists():
                size = model_path.stat().st_size
                include = size <= max_bytes
                if not include and args.include_transformer_models:
                    include = True
                if not include:
                    # detect transformer from model_card if possible
                    is_tf = False
                    try:
                        card = json.loads((run_dir / "model_card.json").read_text(encoding="utf-8"))
                        is_tf = card.get("model") in ("transformer", "qdp_transformer")
                    except Exception:
                        pass
                    if not is_tf:
                        include = True  # always include small Bi-LSTM weights
                if include:
                    zf.write(model_path, str(arc_base / "best_model.pt"))
                    n_files += 1
                    n_models += 1
        # include aggregated summary files when provided
        if args.results_dir:
            rdir = Path(args.results_dir)
            for fname in [
                "summary_all_runs.csv", "summary_mean_std.csv", "summary_table.md",
                "summary_unseen.csv", "ensemble_metrics.csv", "cross_ensemble_metrics.csv",
                "ensemble_table.md", "figures_index.csv", "eda_report.md",
            ]:
                src = rdir / fname
                if src.exists():
                    zf.write(src, str(Path("results") / fname))
                    n_files += 1
        # include a small manifest
        manifest = {
            "runs": [str(d.relative_to(runs_dir)) for d in run_dirs],
            "notes": "Extract this zip into the project root; then run scripts/build_results.py.",
        }
        zf.writestr("results/RUN_OUTPUTS_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(tmp_zip, out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[ok] packed {len(run_dirs)} runs, {n_files} files ({n_models} model checkpoints) -> {out_zip} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
