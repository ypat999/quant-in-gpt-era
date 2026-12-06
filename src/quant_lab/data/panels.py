from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_PRICE_COLUMNS = ("open", "high", "low", "close", "volume")


def normalize_code(code: str | int) -> str:
    value = str(code).strip().lower()
    if "." in value:
        left, right = value.split(".", 1)
        if left in {"sh", "sz", "bj"}:
            value = right
        elif right in {"sh", "sz", "bj"}:
            value = left
        else:
            # Unknown vendor suffix: preserve the historical left-hand side.
            value = left
    if value.startswith(("sh", "sz", "bj")):
        value = value[2:]
    return value.zfill(6) if value.isdigit() and len(value) < 6 else value


def normalize_ohlcv(df: pd.DataFrame, code: str | None = None) -> pd.DataFrame:
    """Return a sorted, de-duplicated OHLCV frame indexed by timezone-free date."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    rename = {
        "日期": "date", "开盘": "open", "最高": "high", "最低": "low",
        "收盘": "close", "成交量": "volume", "成交额": "amount",
        "换手率": "turnover", "股票代码": "code",
    }
    out = out.rename(columns=rename)
    if "date" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index()
            out = out.rename(columns={out.columns[0]: "date"})
        else:
            raise ValueError("OHLCV data must contain a date column or DatetimeIndex")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    for column in ("open", "high", "low", "close", "volume", "amount", "turnover"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    missing = [c for c in REQUIRED_PRICE_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"{code or 'market data'} missing columns: {missing}")
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=list(REQUIRED_PRICE_COLUMNS))
    out = out[out["close"] > 0]
    out = out.drop_duplicates(subset=["date"], keep="last")
    out = out.sort_values("date").set_index("date")
    if code is not None:
        out["code"] = normalize_code(code)
    return out


def load_local_history(
    data_dir: str | Path,
    code: str,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    prefix: str = "daily_",
) -> pd.DataFrame:
    normalized = normalize_code(code)
    path = Path(data_dir) / f"{prefix}{normalized}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df = normalize_ohlcv(df, normalized)
    if start is not None:
        df = df.loc[pd.Timestamp(start):]
    if end is not None:
        df = df.loc[:pd.Timestamp(end)]
    return df


def panel_from_history(history: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    series = {}
    for code, df in history.items():
        if field in df.columns and not df.empty:
            series[normalize_code(code)] = df[field]
    if not series:
        return pd.DataFrame()
    panel = pd.DataFrame(series).sort_index()
    return panel[~panel.index.duplicated(keep="last")]


def load_panel(
    data_dir: str | Path,
    codes: Iterable[str],
    fields: Iterable[str] = REQUIRED_PRICE_COLUMNS,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load each requested field as a date x code panel."""
    history = {}
    optional = set()
    for code in codes:
        df = load_local_history(data_dir, code, start, end)
        if not df.empty:
            history[normalize_code(code)] = df
            optional.update({"amount", "turnover", "outstanding_share"} & set(df.columns))
    selected_fields = tuple(dict.fromkeys(tuple(fields) + tuple(sorted(optional)) + ("close",)))
    return {field: panel_from_history(history, field) for field in selected_fields}
