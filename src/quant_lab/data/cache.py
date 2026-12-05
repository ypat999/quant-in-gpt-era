from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


class CsvRepository:
    """Shared CSV cache semantics for stock and fund data."""

    def __init__(self, data_dir: str | Path, encoding: str = "utf-8-sig"):
        self.data_dir = str(data_dir)
        self.encoding = encoding
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)

    def _path(self, filename: str) -> str:
        return os.path.join(self.data_dir, filename)

    def save_to_csv(self, data, filename: str, verbose: bool = False) -> bool:
        try:
            pd.DataFrame(data).to_csv(self._path(filename), index=False, encoding=self.encoding)
            if verbose:
                print(f"数据已保存到: {os.path.abspath(self._path(filename))}")
            return True
        except Exception as exc:
            print(f"保存数据失败 - {filename}: {exc}")
            return False

    def load_from_csv(self, filename: str, verbose: bool = False):
        path = self._path(filename)
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_csv(path, encoding=self.encoding, dtype=str)
            if verbose:
                print(f"加载数据: {os.path.abspath(path)}")
            return df.to_dict(orient="records")
        except Exception as exc:
            print(f"读取文件出错 {filename}: {exc}")
            return None

    def is_daily_cache_fresh(self, filename: str, now: datetime | None = None):
        path = self._path(filename)
        if not os.path.exists(path):
            return False, path
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(path))
            now = now or datetime.now()
            today_cutoff = now.replace(hour=15, minute=0, second=0, microsecond=0)
            cutoff = today_cutoff if now >= today_cutoff else (now - timedelta(days=1)).replace(
                hour=15, minute=0, second=0, microsecond=0
            )
            return mtime >= cutoff, path
        except OSError:
            return False, path
