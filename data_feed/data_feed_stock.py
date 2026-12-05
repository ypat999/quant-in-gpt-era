"""Compatibility wrapper; implementation moved to ``quant_lab.data.stock``."""
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_lab.data.stock import StockData

__all__ = ["StockData"]
