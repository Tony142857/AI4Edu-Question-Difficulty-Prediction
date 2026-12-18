# -*- coding: utf-8 -*-
"""Download raw datasets into ``data/raw/`` and optionally prepare them.

All downloaded files stay inside the project directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline import DATASET_ORDER, download_dataset, prepare_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download datasets for the QDP project.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[d for d in DATASET_ORDER if d != "sample"],
        choices=DATASET_ORDER,
        help="Datasets to download (default: dtqdc racepp qdiff).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--skip_prepare", action="store_true", help="Only download raw files.")
    parser.add_argument("--hf_endpoint", default=None, help="Optional Hugging Face endpoint, e.g. https://hf-mirror.com")
    args = parser.parse_args()

    for name in args.datasets:
        print(f"\n=== download: {name} ===")
        download_dataset(name, force=args.force, hf_endpoint=args.hf_endpoint)
    if not args.skip_prepare:
        prepare_all(names=list(args.datasets), force=args.force)
    print("\n[done] data pipeline finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
