# -*- coding: utf-8 -*-
"""Compatibility entry for the original multi-factor system."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "strategies" / "legacy" / "multi_factor_strategy.py"), run_name="__main__")
