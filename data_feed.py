"""Compatibility wrapper for older strategy scripts.

New code should use ``quant_lab.data.stock.StockData`` or
``quant_lab.data.panels.load_local_history``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_lab.data.stock import StockData

StockDataOld = StockData

__all__ = ["StockData", "StockDataOld"]

if __name__ == "__main__":
    StockData().batch_update_daily_hybrid()
