"""Point-in-time industry snapshots from BaoStock's CSRC classification.

Raw downloads are intentionally cached outside Git.  Only the normalized table
and audit metadata should be used by research code.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_RE = re.compile(r"^(?:sh|sz|bj)?\.?(\d{6})$", re.I)
INDUSTRY_RE = re.compile(r"^([A-Z]\d{2})")


def normalize_industry_code(code: object) -> str:
    text = str(code or "").strip().lower()
    match = CODE_RE.match(text)
    if not match:
        return ""
    return match.group(1)


def extract_industry_group(industry: object) -> str:
    text = str(industry or "").strip().upper()
    match = INDUSTRY_RE.match(text)
    return match.group(1) if match else ""


def fetch_industry_snapshot(date: str, max_retries: int = 3) -> pd.DataFrame:
    """Fetch one historical snapshot; BaoStock is imported lazily."""
    try:
        import baostock as bs
    except ImportError as exc:
        raise RuntimeError("baostock is required for industry downloads; install baostock==0.9.4") from exc
    last_error = None
    for attempt in range(1, max_retries + 1):
        login = bs.login()
        if login.error_code != "0":
            last_error = RuntimeError(f"login failed: {login.error_code} {login.error_msg}")
            time.sleep(attempt)
            continue
        try:
            result = bs.query_stock_industry(date=date)
            if result.error_code != "0":
                raise RuntimeError(f"query failed: {result.error_code} {result.error_msg}")
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            frame = pd.DataFrame(rows, columns=result.fields)
            if frame.empty:
                raise RuntimeError(f"empty industry snapshot for {date}")
            frame.insert(0, "request_date", date)
            return frame
        except Exception as exc:  # network/query errors are retried
            last_error = exc
            time.sleep(attempt)
        finally:
            bs.logout()
    raise RuntimeError(f"industry snapshot {date} failed after {max_retries}: {last_error}")


def download_industry_history(output_dir: str | Path, start_year: int = 2018,
                             end_date: str = "2026-12-04") -> pd.DataFrame:
    """Download quarter-end snapshots and save each raw file for resumability."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(end_date)
    quarter_ends = pd.date_range(f"{start_year}-03-31", end, freq="QE")
    if len(quarter_ends) == 0 or quarter_ends[-1] < end - pd.Timedelta(days=45):
        quarter_ends = quarter_ends.append(pd.DatetimeIndex([end]))
    frames = []
    audit = []
    for requested in quarter_ends:
        date = requested.strftime("%Y-%m-%d")
        path = root / f"industry_{date}.csv"
        if path.exists():
            frame = pd.read_csv(path, dtype=str)
        else:
            frame = fetch_industry_snapshot(date)
            frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        frames.append(frame)
        groups = frame.get("industry", pd.Series(dtype=str)).map(extract_industry_group)
        audit.append({
            "request_date": date, "rows": len(frame),
            "update_dates": sorted(frame.get("updateDate", pd.Series(dtype=str)).dropna().unique().tolist()),
            "industry_nonempty": int((groups != "").sum()),
            "classification": frame.get("industryClassification", pd.Series(dtype=str)).value_counts().to_dict(),
        })
        print(f"[industry] {date}: rows={len(frame)} nonempty={(groups != '').sum()}", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    normalized = normalize_industry_snapshots(raw)
    normalized.to_csv(root / "industry_history_normalized.csv", index=False,
                      encoding="utf-8", lineterminator="\n")
    (root / "industry_download_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return normalized


def normalize_industry_snapshots(raw: pd.DataFrame) -> pd.DataFrame:
    columns = set(raw.columns)
    if not (({"code", "industry"} <= columns or {"code6", "industry"} <= columns) and
            ({"updateDate", "update_date"} & columns) and
            ({"request_date", "requestDate"} & columns)):
        raise ValueError(f"industry raw missing date/code/industry columns: {sorted(columns)}")
    frame = raw.copy()
    if "updateDate" in frame.columns:
        frame["update_date"] = pd.to_datetime(frame.updateDate, errors="coerce")
    else:
        frame["update_date"] = pd.to_datetime(frame.update_date, errors="coerce")
    if "requestDate" in frame.columns and "request_date" not in frame.columns:
        frame = frame.rename(columns={"requestDate": "request_date"})
    frame["request_date"] = pd.to_datetime(frame.request_date, errors="coerce")
    if "code" in frame.columns:
        frame["code6"] = frame.code.map(normalize_industry_code)
    else:
        frame["code6"] = frame.code6.map(normalize_industry_code)
    if "industry_group" not in frame.columns or frame["industry_group"].isna().all():
        frame["industry_group"] = frame.industry.map(extract_industry_group)
    else:
        frame["industry_group"] = frame.industry_group.fillna(frame.industry.map(extract_industry_group))
    frame = frame[(frame.code6 != "") & frame.update_date.notna()].copy()
    frame = frame.sort_values(["code6", "update_date", "request_date"])
    # Multiple quarterly requests can repeat one updateDate.  The latest request
    # is authoritative; collapse before alignment so stale labels cannot win.
    frame = frame.drop_duplicates(["code6", "update_date"], keep="last")
    return frame[["request_date", "update_date", "code6", "industry_group",
                  "industry", "industryClassification"]].reset_index(drop=True)


def align_industry_to_trading_dates(
    snapshots: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return date x code industry groups, effective only after updateDate.

    An update dated day D becomes usable on the first trading day strictly after
    D.  This conservative rule prevents same-day publication look-ahead.
    """
    dates = pd.DatetimeIndex(trading_dates).sort_values().unique()
    if snapshots.empty or len(dates) == 0:
        return pd.DataFrame(index=dates)
    updates = snapshots.sort_values(["code6", "update_date", "request_date"]).drop_duplicates(
        ["code6", "update_date"], keep="last").copy()
    positions = dates.searchsorted(updates.update_date.to_numpy(), side="right")
    updates["effective_date"] = [dates[pos] if pos < len(dates) else pd.NaT for pos in positions]
    updates = updates[updates.effective_date.notna()]
    if updates.empty:
        return pd.DataFrame(index=dates)
    # One event per stock/effective date; later update rows overwrite older on
    # the same row.  Unlisted dates stay missing until their first effective event.
    events = updates[["code6", "effective_date", "industry_group"]].drop_duplicates(
        ["code6", "effective_date"], keep="last")
    event_frame = events.pivot(index="effective_date", columns="code6", values="industry_group")
    event_frame = event_frame.reindex(event_frame.index.union(dates)).sort_index()
    aligned = event_frame.ffill().reindex(dates)
    aligned.columns.name = "code6"
    return aligned


def industry_coverage(industry: pd.DataFrame, valid: pd.DataFrame | None = None) -> dict:
    if valid is None:
        valid = pd.DataFrame(True, index=industry.index, columns=industry.columns)
    # The valid universe defines the denominator: codes absent from the industry
    # panel are missing classifications (and become UNKNOWN in regression), not
    # silently dropped from coverage statistics.
    total = valid.reindex(index=industry.index).eq(True)
    aligned = industry.reindex(index=total.index, columns=total.columns)
    known = aligned.notna() & aligned.astype(str).ne("") & total
    denominator = int(total.to_numpy().sum())
    return {
        "valid_stock_days": denominator,
        "known_industry_stock_days": int(known.to_numpy().sum()),
        "known_ratio": float(known.to_numpy().sum() / denominator) if denominator else 0.0,
    }
