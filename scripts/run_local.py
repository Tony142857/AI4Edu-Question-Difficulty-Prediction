# -*- coding: utf-8 -*-
"""One-command local GPU/CPU training runner with logging, resume and status.

Examples
--------
先检查环境（推荐）:
    .venv/Scripts/python.exe scripts/local_env.py

分阶段训练（推荐顺序，可随时 Ctrl+C / 关机后重跑同一命令自动续训）:
    .venv/Scripts/python.exe scripts/run_local.py --stage core
    .venv/Scripts/python.exe scripts/run_local.py --stage improved
    .venv/Scripts/python.exe scripts/run_local.py --stage transformer
    .venv/Scripts/python.exe scripts/run_local.py --stage ablation

一键全部 / 只跑子集 / 先看命令:
    .venv/Scripts/python.exe scripts/run_local.py --stage all
    .venv/Scripts/python.exe scripts/run_local.py --stage transformer --datasets dtqdc --batch_size 8
    .venv/Scripts/python.exe scripts/run_local.py --stage all --dry_run

查看进度:
    .venv/Scripts/python.exe scripts/train_status.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_experiments import STAGES  # noqa: E402

DATASETS = ["dtqdc", "racepp", "qdiff"]
RAW_REQUIRED = {
    "dtqdc": ["data/raw/dtqdc/train.json", "data/raw/dtqdc/val.json", "data/raw/dtqdc/test.json"],
    "racepp": [
        "data/raw/racepp/race_middle_train.parquet", "data/raw/racepp/race_middle_validation.parquet",
        "data/raw/racepp/race_middle_test.parquet", "data/raw/racepp/race_high_train.parquet",
        "data/raw/racepp/race_high_validation.parquet", "data/raw/racepp/race_high_test.parquet",
        "data/raw/racepp/race_c_train.jsonl", "data/raw/racepp/race_c_dev.jsonl", "data/raw/racepp/race_c_test.jsonl",
    ],
    "qdiff": [
        "data/raw/qdiff/train_qdiff_dataset_2.csv",
        "data/raw/qdiff/val_qdiff_dataset_2.csv",
        "data/raw/qdiff/test_qdiff_dataset_2.csv",
    ],
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QDP experiments locally on GPU/CPU with logging and resume.")
    parser.add_argument(
        "--stage", nargs="+", default=["all"], choices=STAGES + ["all"],
        help="要运行的阶段：core / improved / transformer / ablation / all（可多个）。",
    )
    parser.add_argument("--datasets", nargs="+", default=None, choices=DATASETS, help="只跑指定数据集。")
    parser.add_argument("--models", nargs="+", default=None, help="只跑指定模型（如 bilstm_attn transformer）。")
    parser.add_argument("--device", type=str, default="auto", help="auto（默认：有 CUDA 用 GPU，否则 CPU）/ cuda / cpu。")
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖 batch size（显存不足时用，如 8）。")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖 epochs（仅冒烟用；会写入并标记完成，正式实验勿用）。")
    parser.add_argument("--max_samples", type=int, default=None, help="截断各 split 样本数（仅冒烟用；正式实验勿用）。")
    parser.add_argument("--output_root", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--log_dir", type=str, default=str(ROOT / "results" / "logs"))
    parser.add_argument("--hf_endpoint", type=str, default=None, help="Hugging Face 端点，如 https://hf-mirror.com 。")
    parser.add_argument("--hf_mirror", action="store_true", help="等同 --hf_endpoint https://hf-mirror.com 。")
    parser.add_argument("--force", action="store_true", help="重跑已完成 run（谨慎使用）。")
    parser.add_argument("--fail_fast", action="store_true", help="阶段内首个失败即停止（默认继续其余 run）。")
    parser.add_argument("--keep_final_checkpoint", action="store_true",
                        help="保留已完成的 Transformer run 的大 checkpoint（默认完成后自动删除以节省磁盘）。")
    parser.add_argument("--no_transformer_checkpoint", action="store_true",
                        help="不为 Transformer 保存每 epoch checkpoint（不推荐：中断需重跑）。")
    parser.add_argument("--keep_awake", action=argparse.BooleanOptionalAction, default=True,
                        help="Windows 下训练期间阻止系统休眠（默认开启）。")
    parser.add_argument("--finalize", action=argparse.BooleanOptionalAction, default=False,
                        help="全部阶段结束后自动运行 build_results.py --update_readme 更新结果表与 README。")
    parser.add_argument("--dry_run", action="store_true", help="只打印每个阶段将执行的命令/run，不训练。")
    parser.add_argument("--list", action="store_true", help="列出全部预定义 run 后退出。")
    return parser.parse_args(argv)


def build_stage_command(args: argparse.Namespace, stage: str) -> list:
    cmd = [
        sys.executable, "-u", str(SCRIPTS / "run_experiments.py"),
        "--stage", stage,
        "--output_root", str(args.output_root),
        "--device", args.device,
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


def _emit(text: str) -> None:
    """Print text safely on Windows consoles with legacy encodings."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        sys.stdout.buffer.write(text.encode(enc, errors="replace"))
        sys.stdout.flush()


def _run_streaming(cmd: list, log_path: Path, env: dict) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as logf:
        header = "$ " + " ".join(cmd) + "\n"
        logf.write(header)
        logf.flush()
        _emit(header)
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            _emit(line)
            logf.write(line)
            logf.flush()
        rc = proc.wait()
        logf.write(f"[exit] {rc}\n\n")
        logf.flush()
    return rc


def _prevent_sleep() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
        return True
    except Exception:
        return False


def _allow_sleep() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except Exception:
        pass


def _ensure_processed_data(datasets=None) -> bool:
    """Make sure data/processed exists for the needed datasets (fast skip when ready)."""
    needed = list(datasets or DATASETS)
    missing = []
    for ds in needed:
        d = ROOT / "data" / "processed" / ds
        if not all((d / f"{s}.csv").exists() for s in ("train", "val", "test")):
            missing.append(ds)
    if not missing:
        return True
    print(f"[data] data/processed 缺少 {missing}，尝试从 data/raw 生成 ...")
    missing_raw = [p for ds in missing for p in RAW_REQUIRED[ds] if not (ROOT / p).exists()]
    if missing_raw:
        print("[data] data/raw 缺少以下文件：")
        for p in missing_raw:
            print("   -", p)
        print("[data] 请先运行：.venv/Scripts/python.exe scripts/download_data.py --datasets " + " ".join(missing))
        return False
    cmd = [sys.executable, "-u", str(SCRIPTS / "prepare_data.py"), "--datasets", *missing, "sample"]
    return subprocess.run(cmd, cwd=str(ROOT)).returncode == 0


def main(argv=None) -> int:
    args = parse_args(argv)
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    log_dir = Path(args.log_dir)
    if not log_dir.is_absolute():
        log_dir = ROOT / log_dir
    args.output_root = str(output_root)
    args.log_dir = str(log_dir)

    if args.list:
        cmd = [sys.executable, "-u", str(SCRIPTS / "run_experiments.py"), "--stage", "all", "--list"]
        if args.datasets:
            cmd += ["--datasets", *args.datasets]
        if args.models:
            cmd += ["--models", *args.models]
        return subprocess.run(cmd, cwd=str(ROOT)).returncode

    try:
        from local_env import gather_env, print_report
        info = gather_env()
        print_report(info)
        cuda_ok = bool(info.get("cuda_available"))
    except Exception as e:  # pragma: no cover - env check should never block training
        print(f"[warn] 环境检查失败（忽略继续）: {e}")
        cuda_ok = False

    if args.device == "cuda" and not cuda_ok:
        print("[error] 指定了 --device cuda，但当前 PyTorch 无法使用 CUDA（CPU-only 构建或驱动不可用）。")
        print("        请先运行： .venv/Scripts/python.exe scripts/local_env.py --install_cuda")
        print("        或改用： --device auto（无 CUDA 自动用 CPU）/ --device cpu")
        return 1
    if args.device == "cpu":
        cuda_ok = False
    stages = STAGES if "all" in args.stage else list(dict.fromkeys(args.stage))
    if not args.dry_run and not _ensure_processed_data(args.datasets):
        return 1

    env = os.environ.copy()
    if args.hf_endpoint:
        env["HF_ENDPOINT"] = args.hf_endpoint
    elif args.hf_mirror:
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if env.get("HF_ENDPOINT"):
        print(f"[env] HF_ENDPOINT = {env['HF_ENDPOINT']}")

    if "transformer" in stages and not cuda_ok and args.device != "cpu":
        print("[warn] 未检测到可用 CUDA：Transformer 阶段在 CPU 上会非常慢（可能需要数十小时）。")
        print("       强烈建议先运行 `scripts/local_env.py --install_cuda` 安装 CUDA 版 PyTorch，或只跑 core/improved/ablation。")

    log_path = log_dir / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[run_local] {time.strftime('%Y-%m-%d %H:%M:%S')} stages={stages} device={args.device} "
                f"output_root={output_root} cuda={cuda_ok}\n")
    print(f"[run_local] stages={stages} device={args.device} log={log_path}")

    awake = args.keep_awake and _prevent_sleep()
    if args.keep_awake:
        print("[run_local] Windows 防休眠：已开启" if awake else "[run_local] 防休眠：未启用（非 Windows 或调用失败）")

    failed_stages = []
    t_all = time.time()
    try:
        for stage in stages:
            print("\n" + "=" * 64)
            print(f"[run_local] stage: {stage}")
            print("=" * 64)
            cmd = build_stage_command(args, stage)
            if args.dry_run:
                cmd = cmd + ["--dry_run"]
            rc = _run_streaming(cmd, log_path, env)
            if rc != 0:
                failed_stages.append((stage, rc))
                print(f"[run_local] stage {stage} 返回码 {rc}")
                if args.fail_fast:
                    break
            else:
                print(f"[run_local] stage {stage} {'dry-run 完成' if args.dry_run else '完成'}")

        print("\n" + "=" * 64)
        print("[run_local] 当前训练进度")
        print("=" * 64)
        _run_streaming(
            [sys.executable, "-u", str(SCRIPTS / "train_status.py"), "--runs_dir", str(output_root)],
            log_path, env,
        )
        if args.finalize and not args.dry_run:
            print("\n[run_local] 汇总结果并更新 README ...")
            rc_fin = _run_streaming(
                [sys.executable, "-u", str(SCRIPTS / "build_results.py"),
                 "--runs_dir", str(output_root), "--update_readme"],
                log_path, env,
            )
            if rc_fin != 0:
                failed_stages.append(("finalize", rc_fin))
    finally:
        if awake:
            _allow_sleep()

    elapsed = time.time() - t_all
    print("\n" + "=" * 64)
    if args.dry_run:
        print("[run_local] dry-run 完成（未执行训练）。去掉 --dry_run 即可开始训练。")
    elif failed_stages:
        print("[run_local] 完成但有失败阶段：" + ", ".join(f"{s}(rc={rc})" for s, rc in failed_stages))
        print("[run_local] 修复问题后重新运行相同命令即可：已完成 run 自动跳过，未完成 run 自动续训。")
    else:
        print("[run_local] 全部请求的阶段均已成功执行完成。")
    print(f"[run_local] 总耗时: {elapsed / 60.0:.1f} 分钟 | 日志: {log_path}")
    print("[run_local] 查看/导出结果: .venv/Scripts/python.exe scripts/build_results.py --update_readme")
    print("=" * 64)
    return 1 if failed_stages else 0


if __name__ == "__main__":
    raise SystemExit(main())
