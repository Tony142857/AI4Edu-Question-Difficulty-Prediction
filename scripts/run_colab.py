# -*- coding: utf-8 -*-
"""One-command Google Colab + Google Drive training launcher with bulletproof resume.

Features:
- Syncs ``data/processed/`` with Google Drive (auto-downloads on first run and caches).
- Redirects Hugging Face model cache to Google Drive so pretrained encoders persist.
- Trains on fast Colab local disk (``output_root``) while atomically mirroring checkpoints,
  best weights, curves, and ``_SUCCESS.json`` to ``<drive_root>/outputs/runs`` every epoch
  and every ``--save_every_minutes`` minutes mid-epoch (plus SIGTERM preemption handling).
- Streams live logs directly to ``<drive_root>/outputs/logs/``.
- With ``--finalize``, aggregates summary tables, cross-architecture stacking ensembles,
  unseen-test metrics, Loss curves, and a ready-to-download zip into ``<drive_root>/outputs/results/``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_experiments import STAGES  # noqa: E402

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/QDP_AI_For_Edu"
DATASETS = ["dtqdc", "racepp", "qdiff"]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QDP experiments on Google Colab with Google Drive sync.")
    parser.add_argument("--drive_root", type=str, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--stage", nargs="+", default=["all"], choices=STAGES + ["all"])
    parser.add_argument("--datasets", nargs="+", default=None, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--output_root", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--save_every_minutes", type=float, default=10.0)
    parser.add_argument("--hf_endpoint", type=str, default=None)
    parser.add_argument("--hf_mirror", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail_fast", action="store_true")
    parser.add_argument("--keep_final_checkpoint", action="store_true")
    parser.add_argument("--no_transformer_checkpoint", action="store_true")
    parser.add_argument("--skip_data_sync", action="store_true")
    parser.add_argument("--finalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args(argv)


def _is_processed_ready(base: Path, ds: str) -> bool:
    d = base / ds
    return (d / "meta.json").exists() and all((d / f"{s}.csv").exists() for s in ("train", "val", "test"))


def _copy_dir_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def sync_datasets(needed: List[str], drive_root: Path, env: dict) -> bool:
    local_proc = ROOT / "data" / "processed"
    drive_proc = drive_root / "data" / "processed"
    local_proc.mkdir(parents=True, exist_ok=True)
    drive_proc.mkdir(parents=True, exist_ok=True)

    targets = list(dict.fromkeys(list(needed) + ["sample"]))
    still_missing: List[str] = []

    for ds in targets:
        if not _is_processed_ready(local_proc, ds):
            if _is_processed_ready(drive_proc, ds):
                print(f"[data] restoring '{ds}' from Drive cache -> {local_proc / ds}")
                _copy_dir_tree(drive_proc / ds, local_proc / ds)
            else:
                still_missing.append(ds)

    if still_missing:
        print(f"[data] downloading/preparing missing datasets: {still_missing}")
        dl_targets = [d for d in still_missing if d != "sample"]
        if dl_targets:
            rc = subprocess.run(
                [sys.executable, "-u", str(SCRIPTS / "download_data.py"), "--datasets", *dl_targets],
                cwd=str(ROOT), env=env,
            ).returncode
            if rc != 0:
                print("[error] dataset download failed.")
                return False
        if "sample" in still_missing:
            rc_s = subprocess.run(
                [sys.executable, "-u", str(SCRIPTS / "prepare_data.py"), "--datasets", "sample"],
                cwd=str(ROOT), env=env,
            ).returncode
            if rc_s != 0:
                return False

    # Mirror processed datasets back to Drive for instant future Colab restores
    for ds in targets:
        if _is_processed_ready(local_proc, ds) and not _is_processed_ready(drive_proc, ds):
            print(f"[data] caching '{ds}' to Drive -> {drive_proc / ds}")
            _copy_dir_tree(local_proc / ds, drive_proc / ds)
    return True


def _run_streaming(cmd: List[str], log_path: Path, env: dict) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as logf:
        header = "$ " + " ".join(cmd) + "\n"
        logf.write(header)
        logf.flush()
        sys.stdout.write(header)
        sys.stdout.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
            rc = proc.wait()
        except KeyboardInterrupt:
            try:
                msg = "\n[run_colab] 收到中断信号，等待子进程保存断点并安全退出 (最多 30s) ...\n"
                sys.stdout.write(msg)
                sys.stdout.flush()
                logf.write(msg)
                logf.flush()
                try:
                    rc = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        rc = proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = 130
                if rc == 0:
                    rc = 130
            except KeyboardInterrupt:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                rc = 130
        logf.write(f"[exit] {rc}\n\n")
        logf.flush()
    return rc


def build_stage_command(args: argparse.Namespace, stage: str, backup_runs: Path) -> List[str]:
    cmd = [
        sys.executable, "-u", str(SCRIPTS / "run_experiments.py"),
        "--stage", stage,
        "--output_root", str(args.output_root),
        "--backup_root", str(backup_runs),
        "--device", args.device,
        "--amp_dtype", args.amp_dtype,
        "--save_every_minutes", str(args.save_every_minutes),
    ]
    if args.datasets:
        cmd += ["--datasets", *args.datasets]
    if args.models:
        cmd += ["--models", *args.models]
    if args.batch_size:
        cmd += ["--batch_size", str(args.batch_size)]
    if args.epochs:
        cmd += ["--epochs", str(args.epochs)]
    if args.max_samples:
        cmd += ["--max_samples", str(args.max_samples)]
    if args.force:
        cmd += ["--force"]
    if args.fail_fast:
        cmd += ["--fail_fast"]
    if args.keep_final_checkpoint:
        cmd += ["--keep_final_checkpoint"]
    if args.no_transformer_checkpoint:
        cmd += ["--no_transformer_checkpoint"]
    return cmd


def get_hf_cache_dir() -> Path:
    """Keep Hugging Face cache on local ext4 SSD (never on Drive FUSE, which breaks safetensors mmap/symlinks)."""
    if Path("/content").exists():
        return Path("/content/.hf_cache")
    return ROOT / ".cache" / "huggingface"


def main(argv=None) -> int:
    args = parse_args(argv)
    drive_root = Path(args.drive_root)

    if args.list:
        cmd = [sys.executable, "-u", str(SCRIPTS / "run_experiments.py"), "--stage", "all", "--list"]
        if args.datasets:
            cmd += ["--datasets", *args.datasets]
        if args.models:
            cmd += ["--models", *args.models]
        return subprocess.run(cmd, cwd=str(ROOT)).returncode

    if str(drive_root).startswith("/content/drive") and not args.dry_run:
        if not Path("/content/drive/MyDrive").exists():
            print("[error] Google Drive is not mounted at /content/drive/MyDrive.")
            print("        Run: from google.colab import drive; drive.mount('/content/drive')")
            return 1

    backup_runs = drive_root / "outputs" / "runs"
    drive_logs = drive_root / "outputs" / "logs"
    drive_results = drive_root / "outputs" / "results"
    local_hf_cache = get_hf_cache_dir()

    if not args.dry_run:
        for d in (drive_root, backup_runs, drive_logs, drive_results, local_hf_cache):
            d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(local_hf_cache)
    env["HF_HUB_CACHE"] = str(local_hf_cache / "hub")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.hf_endpoint:
        env["HF_ENDPOINT"] = args.hf_endpoint
    elif args.hf_mirror:
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    print("=" * 68)
    print(f"[run_colab] workspace    : {ROOT}")
    print(f"[run_colab] drive_root   : {drive_root}")
    print(f"[run_colab] output_root  : {args.output_root} (local fast SSD)")
    print(f"[run_colab] backup_root  : {backup_runs} (persistent Drive)")
    print(f"[run_colab] hf_cache     : {local_hf_cache} (local SSD)")
    print(f"[run_colab] save_every   : {args.save_every_minutes} min | amp_dtype={args.amp_dtype}")
    print("=" * 68)

    try:
        import torch
        if torch.cuda.is_available():
            major = 0
            try:
                major, _ = torch.cuda.get_device_capability(0)
            except Exception:
                pass
            try:
                bf16_raw = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                bf16_raw = bool(torch.cuda.is_bf16_supported())
            bf16 = bool(major >= 8 and bf16_raw)
            tf32 = bool(major >= 8)
            free_b, total_b = torch.cuda.mem_get_info()
            print(
                f"[gpu] {torch.cuda.get_device_name(0)} | VRAM {total_b / 1e9:.1f} GB "
                f"(free {free_b / 1e9:.1f} GB) | BF16(native)={bf16} | TF32={tf32}"
            )
        else:
            print("[warn] CUDA is not available! In Colab go to Runtime -> Change runtime type -> GPU.")
    except Exception as e:
        print(f"[warn] GPU check warning: {e}")

    stages = STAGES if "all" in args.stage else list(dict.fromkeys(args.stage))
    if not args.dry_run and not args.skip_data_sync:
        if not sync_datasets(args.datasets or DATASETS, drive_root, env):
            return 1

    log_path = drive_logs / f"colab_{time.strftime('%Y%m%d_%H%M%S')}.log"
    failed_stages = []
    t_all = time.time()

    for stage in stages:
        print(f"\n{'=' * 68}\n[run_colab] stage: {stage}\n{'=' * 68}")
        cmd = build_stage_command(args, stage, backup_runs)
        if args.dry_run:
            cmd.append("--dry_run")
            subprocess.run(cmd, cwd=str(ROOT), env=env)
            continue
        rc = _run_streaming(cmd, log_path, env)
        if rc != 0:
            failed_stages.append((stage, rc))
            if args.fail_fast:
                break

    if not args.dry_run:
        print(f"\n{'=' * 68}\n[run_colab] Drive progress summary\n{'=' * 68}")
        _run_streaming(
            [sys.executable, "-u", str(SCRIPTS / "train_status.py"), "--runs_dir", str(backup_runs)],
            log_path, env,
        )
        interrupted = any(rc == 130 for _, rc in failed_stages)
        if interrupted:
            print("\n[run_colab] 检测到手动中断 (exit=130)，跳过自动汇总与打包；重跑本阶段即可自动续训。")
        elif args.finalize:
            print("\n[run_colab] Aggregating results & packing Drive bundle ...")
            rc_agg = _run_streaming(
                [
                    sys.executable, "-u", str(SCRIPTS / "build_results.py"),
                    "--runs_dir", str(backup_runs),
                    "--results_dir", str(drive_results),
                ],
                log_path, env,
            )
            if rc_agg == 0:
                out_zip = drive_results / "qdp_colab_outputs.zip"
                _run_streaming(
                    [
                        sys.executable, "-u", str(SCRIPTS / "pack_outputs.py"),
                        "--runs_dir", str(backup_runs),
                        "--results_dir", str(drive_results),
                        "--out_zip", str(out_zip),
                    ],
                    log_path, env,
                )

    elapsed = time.time() - t_all
    print(f"\n[run_colab] finished in {elapsed / 60.0:.1f} min | log: {log_path}")
    return 1 if failed_stages else 0


if __name__ == "__main__":
    raise SystemExit(main())
