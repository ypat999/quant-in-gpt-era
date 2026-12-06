"""Download auditable historical CSRC industry snapshots into artifacts/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.data.industry import download_industry_history  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "industry"))
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-date", default="2026-12-04")
    args = parser.parse_args()
    download_industry_history(args.output_dir, args.start_year, args.end_date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
