# -*- coding: utf-8 -*-
"""Package clean project source code for uploading to Google Drive / Colab.

Excludes virtual environments, caches, raw/processed large datasets, local logs,
and heavy checkpoints so the resulting zip is lightweight (~150 KB) and fast
to upload/extract in Colab.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_ROOT_FILES = [
    ".editorconfig",
    ".gitattributes",
    ".gitignore",
    ".gitmessage",
    "AGENTS.md",
    "README.md",
    "app.py",
    "interface.css",
    "interface.py",
    "paper.py",
    "inference.py",
    "request.md",
    "requirements.txt",
    "requirements-colab.txt",
    "train.py",
    "utils.py",
    ".streamlit/config.toml",
    "data/sample.csv",
]

INCLUDE_DIRS = [
    "colab",
    "data_pipeline",
    "docs",
    "models",
    "scripts",
    "tests",
]

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".venv",
    "venv",
    ".cache",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "upload_bundle",
}

EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".pyd", ".tmp", ".part", ".log")


def collect_bundle_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    seen = set()

    for rel in INCLUDE_ROOT_FILES:
        p = root / rel
        if p.is_file() and p not in seen:
            files.append(p)
            seen.add(p)

    for folder in INCLUDE_DIRS:
        base = root / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(root).parts
            if any(part in EXCLUDE_DIR_NAMES for part in rel_parts):
                continue
            if p.name.endswith(EXCLUDE_SUFFIXES):
                continue
            if p not in seen:
                files.append(p)
                seen.add(p)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def build_bundle(out_zip: Path, root: Path = ROOT) -> tuple[int, float]:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = collect_bundle_files(root)
    tmp_zip = out_zip.with_name(f".{out_zip.name}.{os.getpid()}.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = p.relative_to(root).as_posix()
            zf.write(p, arcname)
    os.replace(tmp_zip, out_zip)
    size_kb = out_zip.stat().st_size / 1024.0
    return len(files), size_kb


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create clean Colab code bundle zip.")
    parser.add_argument(
        "--out_zip",
        type=str,
        default=str(ROOT / "upload_bundle" / "qdp_code_bundle.zip"),
    )
    args = parser.parse_args(argv)
    out_zip = Path(args.out_zip)
    n_files, size_kb = build_bundle(out_zip, ROOT)
    print(f"[ok] packed {n_files} clean source files -> {out_zip} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
