# -*- coding: utf-8 -*-
"""Local training environment check + optional project-local CUDA PyTorch installer.

Examples
--------
只检查（不修改环境）:
    .venv/Scripts/python.exe scripts/local_env.py

把 CUDA 版 PyTorch 安装到项目内 .venv（下载缓存/临时文件都放在项目 .cache 内）:
    .venv/Scripts/python.exe scripts/local_env.py --install_cuda

说明
----
* 所有安装都进入项目内 ``.venv``，不会修改全局 Python 环境；
* ``PIP_CACHE_DIR`` / ``TMP`` / ``TEMP`` 均指向项目 ``.cache/``，不污染用户目录；
* 当前环境默认安装的 torch 是 CPU 版（``+cpu``），必须用本脚本安装 CUDA 版才能在本地
  NVIDIA GPU 上训练。安装包约 2 GB，请保证项目所在磁盘有数 GB 空闲空间与网络连接。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 与本项目 .venv 当前版本匹配的 Windows / Python 3.10 CUDA 版（2026-12 可从官方 index 获取）。
# 如该版本已下架，可手动传入 --torch_spec "torch==2.11.0+cu128" --index_url https://download.pytorch.org/whl/cu128 。
DEFAULT_TORCH_SPEC = "torch==2.14.1+cu130"
DEFAULT_INDEX_URL = "https://download.pytorch.org/whl/cu130"

DATASETS = ["dtqdc", "racepp", "qdiff", "sample"]


def _memory_info_gb():
    """Return (total_ram_gb, available_ram_gb) or (None, None)."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1024**3, 1), round(st.ullAvailPhys / 1024**3, 1)
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            vals = {}
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    vals[parts[0][:-1]] = int(parts[1])
            total = vals.get("MemTotal")
            avail = vals.get("MemAvailable")
            if total:
                return round(total / 1024**2, 1), (round(avail / 1024**2, 1) if avail else None)
    except Exception:
        pass
    return None, None


def _data_status():
    status = {}
    for ds in DATASETS:
        d = ROOT / "data" / "processed" / ds
        meta_path = d / "meta.json"
        ok = all((d / f"{split}.csv").exists() for split in ("train", "val", "test")) and meta_path.exists()
        rows = None
        if ok:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                rows = {s: int(meta.get("split_stats", {}).get(s, {}).get("rows", 0)) for s in ("train", "val", "test")}
            except Exception:
                rows = None
        status[ds] = {"ready": bool(ok), "rows": rows}
    return status


def _hf_cache_status():
    hub = ROOT / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return []
    return sorted([p.name for p in hub.iterdir() if p.is_dir() and p.name.startswith("models--")])


def gather_env() -> dict:
    import torch

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_logical": os.cpu_count(),
        "ram_total_gb": None,
        "ram_available_gb": None,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": 0,
        "gpus": [],
        "disk_free_gb": None,
        "data": _data_status(),
        "hf_cache_models": _hf_cache_status(),
    }
    ram_total, ram_avail = _memory_info_gb()
    info["ram_total_gb"] = ram_total
    info["ram_available_gb"] = ram_avail
    try:
        usage = shutil.disk_usage(ROOT)
        info["disk_free_gb"] = round(usage.free / 1024**3, 1)
    except Exception:
        pass
    if info["cuda_available"]:
        try:
            info["device_count"] = int(torch.cuda.device_count())
            for i in range(info["device_count"]):
                free, total = torch.cuda.mem_get_info(i)
                info["gpus"].append(
                    {
                        "index": i,
                        "name": torch.cuda.get_device_name(i),
                        "capability": list(torch.cuda.get_device_capability(i)),
                        "vram_total_gb": round(total / 1024**3, 2),
                        "vram_free_gb": round(free / 1024**3, 2),
                    }
                )
        except Exception:
            pass
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    try:
        import pandas
        import sklearn

        info["pandas"] = pandas.__version__
        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    return info


def print_report(info: dict) -> None:
    print("=" * 64)
    print("本地训练环境检查（项目内 .venv）")
    print("=" * 64)
    print(f"Python           : {info['python']}  ({info['platform']})")
    cpu_line = f"CPU              : {info['cpu_logical']} 逻辑核心"
    if info.get("ram_total_gb") is not None:
        cpu_line += f" | 内存 {info['ram_total_gb']} GB（可用 {info['ram_available_gb']} GB）"
    print(cpu_line)
    print(f"PyTorch          : {info['torch']} | CUDA 编译版本: {info['torch_cuda_build']} | CUDA 可用: {info['cuda_available']}")
    if info["cuda_available"] and info["gpus"]:
        for g in info["gpus"]:
            print(
                f"GPU {g['index']}            : {g['name']} | 显存 {g['vram_total_gb']} GB"
                f"（可用 {g['vram_free_gb']} GB）| Compute Capability {g['capability']}"
            )
    elif info["cuda_available"]:
        print("GPU              : 检测到 CUDA，但读取 GPU 信息失败")
    else:
        print("GPU              : 当前 PyTorch 无法使用 CUDA（CPU-only 构建或驱动问题）")
        print("                   -> 如需本地 GPU 训练，请执行：")
        print("                      .venv/Scripts/python.exe scripts/local_env.py --install_cuda")
        print("                   -> 或改用 CPU 训练：run_local.py --device cpu（Transformer 阶段会非常慢）")
    if info.get("disk_free_gb") is not None:
        print(f"项目所在磁盘可用 : {info['disk_free_gb']} GB")
    print(f"transformers     : {info.get('transformers')} | pandas: {info.get('pandas')} | sklearn: {info.get('sklearn')}")
    print("data/processed   :")
    for ds in DATASETS:
        st = info["data"][ds]
        rows = st.get("rows")
        row_txt = f" train/val/test = {rows['train']}/{rows['val']}/{rows['test']}" if rows else ""
        print(f"  - {ds:<7} {'OK' if st['ready'] else '缺失'}{row_txt}")
    models = info.get("hf_cache_models") or []
    print(f"HF 本地缓存模型  : {', '.join(models) if models else '（无；首次 Transformer 阶段会下载 bert-base-chinese / distilbert-base-uncased）'}")
    print("=" * 64)


def install_cuda(torch_spec: str, index_url: str) -> int:
    """Install a CUDA-enabled PyTorch into the project venv with project-local caches."""
    cache_dir = ROOT / ".cache" / "pip"
    tmp_dir = ROOT / ".cache" / "tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Keep every download / temp file inside the project directory.
    env["PIP_CACHE_DIR"] = str(cache_dir)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--progress-bar", "on",
        torch_spec,
        "--index-url", index_url,
    ]
    print("[install] " + " ".join(cmd))
    print(f"[install] PIP_CACHE_DIR={cache_dir}")
    print(f"[install] TMP/TEMP={tmp_dir}")
    print("[install] 将下载约 2 GB 的 CUDA 版 PyTorch，安装到项目内 .venv；如中断可重新运行本命令续传。")
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    print(f"[install] pip 退出码 {rc}，耗时 {time.time() - t0:.0f}s")
    if rc != 0:
        print("[install] 安装失败：请检查网络（可尝试 --torch_spec \"torch==2.11.0+cu128\" --index_url https://download.pytorch.org/whl/cu128）后重试。")
        return rc
    # Verify CUDA in a fresh interpreter (the current process may have the old torch imported).
    check = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print("[install] 验证:", check.stdout.strip() or check.stderr.strip())
    if "True" not in check.stdout:
        print("[install] 警告：PyTorch 已安装，但 torch.cuda.is_available() 仍为 False。请检查 NVIDIA 驱动版本是否支持该 CUDA 版本。")
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check local GPU/CPU training environment or install CUDA PyTorch into project .venv.")
    parser.add_argument("--install_cuda", action="store_true", help="把 CUDA 版 PyTorch 安装到项目内 .venv（默认 torch==2.14.1+cu130）。")
    parser.add_argument("--torch_spec", type=str, default=DEFAULT_TORCH_SPEC, help="传给 pip 的 torch 安装规格。")
    parser.add_argument("--index_url", type=str, default=DEFAULT_INDEX_URL, help="PyTorch wheel index URL。")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出环境信息（便于脚本解析）。")
    args = parser.parse_args(argv)

    if args.install_cuda:
        rc = install_cuda(args.torch_spec, args.index_url)
        if rc != 0:
            return rc

    info = gather_env()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print_report(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
