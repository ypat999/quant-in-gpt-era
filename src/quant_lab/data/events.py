"""Point-in-time event alignment for stock research.

Event rows must carry a public availability date (or an explicitly approved
statutory-deadline approximation).  A record published on day D becomes
effective on the first trading day strictly after D, matching the industry
panel convention.  This module never sorts by report period and backfills a
whole quarter from its period end.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .panels import normalize_code

DATE_COLUMNS = ("available_date", "pub_date", "pubDate", "announcement_date", "update_date")


def normalize_events(
    events: pd.DataFrame,
    code_column: str = "code",
    available_column: str = "available_date",
    value_columns: Iterable[str] | None = None,
    version_column: str | None = None,
) -> pd.DataFrame:
    if events is None or events.empty:
        raise ValueError("events must be non-empty")
    frame = events.copy()
    if code_column not in frame.columns:
        raise ValueError(f"missing event code column: {code_column}")
    if available_column not in frame.columns:
        raise ValueError(f"missing public availability column: {available_column}")
    frame["code6"] = frame[code_column].map(normalize_code)
    frame["available_date"] = pd.to_datetime(frame[available_column], errors="coerce")
    frame = frame[frame.code6.ne("") & frame.available_date.notna()].copy()
    if frame.empty:
        raise ValueError("no valid event codes and availability dates")
    if version_column and version_column in frame:
        frame["_version_date"] = pd.to_datetime(frame[version_column], errors="coerce")
    else:
        frame["_version_date"] = frame["available_date"]
    if value_columns is None:
        excluded = {code_column, available_column, version_column, "code", "code6",
                    "stat_date", "statDate", "request_date", "effective_date"}
        value_columns = [c for c in frame.columns if c not in excluded and not c.startswith("_")]
    values = list(dict.fromkeys(value_columns))
    if not values:
        raise ValueError("at least one event value column is required")
    for column in values:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["code6", "available_date", "_version_date"])


def align_events(
    events: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    columns: pd.Index | None = None,
    code_column: str = "code",
    available_column: str = "available_date",
    value_columns: Iterable[str] | None = None,
    version_column: str | None = None,
    method: str = "ffill",
) -> dict[str, pd.DataFrame]:
    """Align event values to date x code panels without same-day publication.

    ``method='ffill'`` keeps the latest visible observation until replaced;
    ``method='event'`` exposes a value only on its effective trading date.  For
    duplicate code/effective dates, the latest version (then original row order)
    wins.  Missing events remain NaN and are never converted to zero here.
    """
    if method not in {"ffill", "event"}:
        raise ValueError("method must be 'ffill' or 'event'")
    dates = pd.DatetimeIndex(trading_dates).sort_values().unique()
    frame = normalize_events(events, code_column, available_column, value_columns, version_column)
    values = list(value_columns) if value_columns is not None else [
        c for c in frame.columns if c not in {
            code_column, available_column, version_column, "code6", "available_date",
            "_version_date", "stat_date", "statDate", "request_date", "effective_date",
        } and not c.startswith("_")
    ]
    # With side='right', the returned insertion position is the index of the
    # first trading date strictly greater than the publication timestamp/date.
    positions = dates.searchsorted(frame.available_date.to_numpy(), side="right")
    frame["effective_date"] = [dates[p] if p < len(dates) else pd.NaT for p in positions]
    frame = frame[frame.effective_date.notna()].copy()
    if columns is None:
        columns = pd.Index(sorted(frame.code6.unique()))
    columns = pd.Index(columns)
    output: dict[str, pd.DataFrame] = {}
    if frame.empty:
        for column in values:
            output[column] = pd.DataFrame(np.nan, index=dates, columns=columns, dtype=float)
        return output
    # Stable order makes the final row the latest vendor/request version for a
    # code and effective date.  A later publication always has a later key.
    frame = frame.sort_values(["code6", "effective_date", "_version_date"], kind="stable")
    for column in values:
        if column not in frame:
            continue
        events_on_date = frame[["effective_date", "code6", column]].dropna(subset=[column])
        events_on_date = events_on_date.drop_duplicates(["effective_date", "code6"], keep="last")
        pivot = events_on_date.pivot(index="effective_date", columns="code6", values=column)
        pivot = pivot.reindex(pivot.index.union(dates)).sort_index()
        if method == "ffill":
            pivot = pivot.ffill()
        aligned = pivot.reindex(index=dates, columns=columns).astype(float)
        aligned.index = dates
        aligned.columns.name = "code6"
        output[column] = aligned
    return output


def statutory_financial_availability(stat_date: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Conservative latest legal report deadline, NOT actual publication.

    Annual reports: next Apr 30; Q1: Apr 30; half-year: Aug 31; Q3: Oct 31.
    This is suitable only for explicitly labelled ``statutory_lag_approx``
    research.  It cannot remove restatement/vintage bias in current snapshots.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(stat_date, errors="coerce"))
    result = []
    for date in dates:
        if pd.isna(date):
            result.append(pd.NaT)
        elif date.month == 12:
            result.append(pd.Timestamp(date.year + 1, 4, 30))
        elif date.month == 3:
            result.append(pd.Timestamp(date.year, 4, 30))
        elif date.month == 6:
            result.append(pd.Timestamp(date.year, 8, 31))
        elif date.month == 9:
            result.append(pd.Timestamp(date.year, 10, 31))
        else:
            result.append(pd.NaT)
    return pd.DatetimeIndex(result)


def load_events_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    return normalize_events(frame, **kwargs)


def event_decay(
    values: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    half_life: int | None = None,
    window: int | None = None,
) -> pd.DataFrame:
    """Carry the latest effective event for at most ``window`` trading days.

    ``values`` is already effective-date aligned and NaN means no event.  If
    ``half_life`` is supplied without ``window``, the event expires after
    ``ceil(2 * half_life)`` days and is exponentially weighted by event age.
    """
    if half_life is not None and half_life <= 0:
        raise ValueError("half_life must be positive")
    if window is not None and window <= 0:
        raise ValueError("window must be positive")
    dates = pd.DatetimeIndex(trading_dates).sort_values().unique()
    frame = values.reindex(dates).sort_index()
    if window is None and half_life is None:
        return frame.ffill()
    limit = int(window) if window is not None else max(1, int(np.ceil(2 * half_life)))
    decay = np.log(2.0) / half_life if half_life is not None else 0.0
    positions = np.arange(len(dates))
    output = pd.DataFrame(np.nan, index=dates, columns=frame.columns, dtype=float)
    for j, code in enumerate(frame.columns):
        series = frame.iloc[:, j]
        event_positions = np.flatnonzero(series.notna().to_numpy())
        if len(event_positions) == 0:
            continue
        event_values = series.iloc[event_positions].to_numpy(dtype=float)
        latest = np.searchsorted(event_positions, positions, side="right") - 1
        safe_latest = np.maximum(latest, 0)
        age = positions - event_positions[safe_latest]
        valid = (latest >= 0) & (age < limit)
        selected = event_values[safe_latest] * np.exp(-decay * age)
        output.iloc[:, j] = np.where(valid, selected, np.nan)
    return output


def event_value_with_age(events: pd.DataFrame, trading_dates: pd.DatetimeIndex,
                         columns: pd.Index, window: int, value_column: str,
                         decay: float = 0.0) -> pd.DataFrame:
    """Align one raw event value and apply finite-window age decay."""
    aligned = align_events(
        events, trading_dates, columns=columns, method="event",
        value_columns=[value_column],
    )
    return event_decay(aligned[value_column], trading_dates, window=window,
                       half_life=np.log(2.0) / decay if decay > 0 else None)
