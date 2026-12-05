"""Compatibility wrapper; implementation moved to ``quant_lab.data.fund``."""
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_lab.data.fund import FundData

__all__ = ["FundData"]
