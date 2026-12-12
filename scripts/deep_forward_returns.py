"""Build aligned local forward-return labels for new-factor screens.

The local files are unadjusted and mostly end on 2026-12-08.  Missing ending
prices remain missing; no last-price date is silently replaced by 12/10.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"D:\work\quant\stock_data\csv")
OUT = ROOT / "artifacts/deep_factor_discovery"
SIGNAL = pd.Timestamp("2026-09-10")
END = pd.Timestamp("2026-12-10")
REFERENCE_PATH = OUT / "external_reference_20260910.csv"
ST_CODES: set[str] = set()
if REFERENCE_PATH.exists():
    reference = pd.read_csv(REFERENCE_PATH, dtype=str)
    ST_CODES = {
        str(code).split(".")[-1]
        for code, name in zip(reference.code, reference.code_name)
        if "ST" in str(name).upper()
    }


def code_of(path: Path) -> str:
    match = re.fullmatch(r"daily_(\d{6})\.csv", path.name)
    return match.group(1) if match else ""


def read_label(path: Path) -> dict | None:
    code = code_of(path)
    try:
        header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
        fields = [c for c in ("date", "open", "high", "low", "close") if c in header.columns]
        if not {"date", "open", "close"}.issubset(fields):
            return None
        frame = pd.read_csv(path, usecols=fields, encoding="utf-8-sig")
        frame["date"] = pd.to_datetime(frame.date.astype(str).str.slice(0, 10), errors="coerce")
        frame = frame.dropna(subset=["date", "open", "close"])
        frame = frame[(frame.date >= "2026-08-01") & (frame.date <= END)]
        frame = frame[frame.date.dt.weekday < 5].drop_duplicates("date", keep="last").sort_values("date")
        if frame.empty:
            return None
        before = frame[frame.date <= SIGNAL]
        after = frame[frame.date > SIGNAL]
        if before.empty or after.empty:
            return {"code": code, "has_0910": not before.empty, "has_post": not after.empty}
        signal_row = before.iloc[-1]
        entry = after.iloc[0]
        last = after.iloc[-1]
        for col in ("open", "high", "low", "close"):
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        signal_close = float(signal_row.close)
        entry_open = float(entry.open)
        last_close = float(last.close)
        if not (np.isfinite(signal_close) and np.isfinite(entry_open) and np.isfinite(last_close)):
            return {"code": code, "last_date": str(last.date.date())}
        is_st = code in ST_CODES
        pct = 0.05 if is_st else (0.20 if code.startswith(("30", "68")) else 0.10)
        limit = np.floor(signal_close * (1 + pct) * 100 + 0.5) / 100
        open_at_limit = bool(entry_open >= limit - 1e-8)
        low = float(entry.low) if "low" in entry and pd.notna(entry.low) else np.nan
        high = float(entry.high) if "high" in entry and pd.notna(entry.high) else np.nan
        one_word = bool(open_at_limit and np.isfinite(low) and low >= limit - 1e-8 and
                        np.isfinite(high) and high >= limit - 1e-8)
        post = after.copy()
        prev_close = pd.concat([before[["date", "close"]].tail(1), after[["date", "close"]]])
        prev_close = prev_close.close.shift(1).reindex(post.index)
        gaps = post.open / prev_close - 1
        return {
            "code": code,
            "has_0910": True,
            "has_post": True,
            "signal_date_used": str(signal_row.date.date()),
            "entry_date": str(entry.date.date()),
            "last_date_local": str(last.date.date()),
            "signal_close_raw": signal_close,
            "entry_open_raw": entry_open,
            "last_close_raw": last_close,
            "raw_ret_0910close_to_last": last_close / signal_close - 1,
            "raw_ret_0911open_to_last": last_close / entry_open - 1,
            "entry_open_gap": entry_open / signal_close - 1,
            "entry_limit_pct_assumed": pct,
            "is_st_20260910": is_st,
            "entry_open_at_limit_approx": open_at_limit,
            "entry_one_word_limit_approx": one_word,
            "post_max_abs_gap_raw": float(gaps.abs().max()) if gaps.notna().any() else np.nan,
            "post_company_action_gap_flag": bool((gaps.abs() > 0.35).any()),
            "post_bars": int(len(after)),
        }
    except Exception as exc:
        return {"code": code, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    files = [p for p in DATA.glob("daily_*.csv")
             if (c := code_of(p)) and c.startswith(("00", "30", "60", "68"))]
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(read_label, path) for path in files]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result:
                rows.append(result)
            if i % 1000 == 0:
                print("read", i, flush=True)
    frame = pd.DataFrame(rows).drop_duplicates("code", keep="last")
    if "raw_ret_0911open_to_last" in frame:
        frame["raw_ret_first_available_open_to_last"] = frame["raw_ret_0911open_to_last"]
        # The fixed-date label is NaN for suspended stocks; it must not use a
        # later resumption open while still calling itself a 09/11 entry.
        if "entry_date" in frame:
            late = frame.entry_date.notna() & frame.entry_date.ne("2026-09-11")
            frame.loc[late, "raw_ret_0911open_to_last"] = np.nan
    frame.to_csv(OUT / "forward_returns_local.csv", index=False, encoding="utf-8-sig")
    usable = frame.get("raw_ret_0911open_to_last", pd.Series(dtype=float))
    print("rows", len(frame), "usable open labels", usable.notna().sum())
    if "last_date_local" in frame:
        print(frame.last_date_local.value_counts().head(10).to_string())
    if "error" in frame:
        print("errors", frame.error.notna().sum())


if __name__ == "__main__":
    main()
