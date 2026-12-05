# -*- coding: utf-8 -*-
"""Compatibility re-export for the archived CNN model."""
from pathlib import Path
import runpy
import sys

_ROOT = Path(__file__).resolve().parent
for _path in (str(_ROOT), str(_ROOT / "src"), str(_ROOT / "strategies" / "ml")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    from strategies.ml.stock_cnn import CNNModel
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    CNNModel = None

__all__ = ["CNNModel"]

if __name__ == "__main__":
    runpy.run_path(str(_ROOT / "strategies" / "ml" / "stock_cnn.py"), run_name="__main__")
