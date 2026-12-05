"""Path helpers for archived optional ML scripts."""
from __future__ import annotations

import os
from pathlib import Path


def model_dir() -> str:
    path = Path(os.getenv("QUANT_LAB_MODEL_DIR", "D:/work/quant/stock_data"))
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def model_path(filename: str) -> str:
    return os.path.join(model_dir(), filename)
