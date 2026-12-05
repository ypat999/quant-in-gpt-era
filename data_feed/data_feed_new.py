"""Compatibility wrapper for the data update entry point."""
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from quant_lab.data.update import FinanceData

__all__ = ["FinanceData"]

if __name__ == "__main__":
    FinanceData().update_all_data()
