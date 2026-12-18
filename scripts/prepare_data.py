# -*- coding: utf-8 -*-
"""Convert downloaded raw files into unified CSV splits under ``data/processed/``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline import DATASET_ORDER, prepare_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare unified CSV datasets.")
    parser.add_argument("--datasets", nargs="+", default=["dtqdc", "racepp", "qdiff", "sample"], choices=DATASET_ORDER)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_all(names=args.datasets, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
