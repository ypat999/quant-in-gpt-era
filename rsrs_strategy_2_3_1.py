# -*- coding: utf-8 -*-
"""Compatibility re-export for the archived RSRS strategy."""
from pathlib import Path
import runpy
import sys

_ROOT = Path(__file__).resolve().parent
for _path in (str(_ROOT), str(_ROOT / "src"), str(_ROOT / "strategies" / "legacy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from strategies.legacy.rsrs_strategy_2_3_1 import RSRSStrategy

__all__ = ["RSRSStrategy"]

if __name__ == "__main__":
    runpy.run_path(str(_ROOT / "strategies" / "legacy" / "rsrs_strategy_2_3_1.py"), run_name="__main__")
