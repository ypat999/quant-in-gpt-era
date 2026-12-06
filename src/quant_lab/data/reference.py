"""Official/security-reference downloads and historical daily-price limits.

The existing ``daily_*.csv`` cache is forward-adjusted and must not be used to
reconstruct actual limit prices across corporate actions.  This module keeps
unadjusted BaoStock bars separate from that cache.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .panels import normalize_code

BAOSTOCK_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"


def _bs_code(code: str) -> str:
    value = normalize_code(code)
    if value.startswith("6"):
        return f"sh.{value}"
    if value.startswith(("0", "3")):
        return f"sz.{value}"
    if value.startswith(("4", "8", "9")):
        return f"bj.{value}"
    raise ValueError(f"cannot infer exchange for {code}")


def fetch_stock_basic(code: str, max_retries: int = 3) -> pd.DataFrame:
    import baostock as bs
    last_error = None
    for attempt in range(max_retries):
        login = bs.login()
        if login.error_code != "0":
            last_error = RuntimeError(login.error_msg)
            time.sleep(attempt + 1)
            continue
        try:
            result = bs.query_stock_basic(code=_bs_code(code))
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            return pd.DataFrame(rows, columns=result.fields)
        finally:
            bs.logout()
    raise RuntimeError(f"stock basic failed for {code}: {last_error}")


def fetch_unadjusted_daily(code: str, start: str, end: str,
                           max_retries: int = 3) -> pd.DataFrame:
    import baostock as bs
    last_error = None
    for attempt in range(max_retries):
        login = bs.login()
        if login.error_code != "0":
            last_error = RuntimeError(login.error_msg)
            time.sleep(attempt + 1)
            continue
        try:
            result = bs.query_history_k_data_plus(
                _bs_code(code), BAOSTOCK_FIELDS,
                start_date=pd.Timestamp(start).strftime("%Y-%m-%d"),
                end_date=pd.Timestamp(end).strftime("%Y-%m-%d"),
                frequency="d", adjustflag="3",  # 3 = unadjusted
            )
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            frame = pd.DataFrame(rows, columns=result.fields)
            if frame.empty:
                return frame
            numeric = [c for c in frame.columns if c not in {"date", "code"}]
            for column in numeric:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame["date"] = pd.to_datetime(frame.date, errors="coerce")
            return frame.dropna(subset=["date"]).sort_values("date")
        except Exception as exc:
            last_error = exc
            time.sleep(attempt + 1)
        finally:
            bs.logout()
    raise RuntimeError(f"unadjusted daily failed for {code}: {last_error}")


def historical_limit_rate(code: str, dates: pd.DatetimeIndex,
                          is_st: pd.Series | None = None) -> pd.Series:
    """Approximate official daily limit ratio by board and ST regime.

    Rules implemented for A shares: main board 10% (ST 5% before 2020-08-24;
    10% from the 2020-08-24 ChiNext reform does not apply to main-board ST),
    ChiNext 20% after 2020-08-24, STAR 20% from its first trading day, BSE 30%.
    IPO no-limit days are NOT inferred here; callers must set those to NaN from
    listing/trading rules or official limit-price data.  This approximation is
    only as good as the supplied historical ``isST`` series.
    """
    dates = pd.DatetimeIndex(dates)
    code6 = normalize_code(code)
    if code6.startswith(("4", "8")):
        rate = pd.Series(0.30, index=dates)
    elif code6.startswith("688"):
        rate = pd.Series(0.20, index=dates)
    elif code6.startswith(("300", "301")):
        rate = pd.Series(np.where(dates >= "2020-08-24", 0.20, 0.10), index=dates)
    else:
        rate = pd.Series(0.10, index=dates)
        if is_st is not None:
            st = is_st.reindex(dates).fillna(0).astype(bool)
            # Main-board ST remained 5% through the covered historical period;
            # ST status must still be supplied as-of each trading date.
            rate = rate.mask(st, 0.05)
    return rate


def infer_limit_prices(unadjusted: pd.DataFrame, code: str,
                       listing_date: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Infer reference upper/lower limits from unadjusted previous close.

    Exchange rounding is to the nearest 0.01 yuan.  Rows with missing preclose,
    suspended/no-trade rows and the first five post-listing days for boards
    without early limits are left NaN.  This is a research approximation; for
    production audit against exchange-published limit prices.
    """
    required = {"date", "preclose", "close", "high", "low"}
    missing = sorted(required - set(unadjusted.columns))
    if missing:
        raise ValueError(f"unadjusted daily missing fields: {missing}")
    frame = unadjusted.copy().sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(frame.date)
    st = frame["isST"] if "isST" in frame else pd.Series(0, index=frame.index)
    rate = historical_limit_rate(code, dates, pd.Series(st.to_numpy(), index=dates))
    preclose = pd.to_numeric(frame.preclose, errors="coerce")
    rate_values = rate.to_numpy(dtype=float)
    frame["upper_limit"] = (preclose.to_numpy(dtype=float) * (1 + rate_values)).round(2)
    frame["lower_limit"] = (preclose.to_numpy(dtype=float) * (1 - rate_values)).round(2)
    frame["limit_rate"] = rate.to_numpy()
    frame["limit_status"] = "inferred_board_st_rule"
    if listing_date is not None:
        listed_at = pd.Timestamp(listing_date)
        # Natural-day age avoids treating the first row of a later downloaded
        # history excerpt as the IPO row.  Main-board first five trading days
        # have no limit; STAR/BSE have their own no-limit conventions.
        early = (dates - listed_at).days.to_numpy() <= 10
        no_limit = early & ~normalize_code(code).startswith(("688", "4", "8"))
        frame.iloc[np.flatnonzero(no_limit), frame.columns.get_indexer(["upper_limit", "lower_limit"])] = np.nan
    return frame


def save_reference_frame(frame: pd.DataFrame, path: str | Path, metadata: dict) -> None:
    """Atomically replace a reference CSV only after a successful fetch."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig", lineterminator="\n")
    temporary.replace(target)
    audit = target.with_suffix(".json")
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        **metadata,
    }
    audit.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
