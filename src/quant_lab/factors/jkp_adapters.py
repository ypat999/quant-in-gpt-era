"""Optional adapters for point-in-time fundamentals and JKP factor returns."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_point_in_time_fundamentals(path: str | Path, date_column: str = "announcement_date") -> pd.DataFrame:
    """Load a long table with code, announcement/available date and field values.

    The caller is responsible for licensed-source compliance and for ensuring
    ``announcement_date`` is actually available at the desired trading timestamp.
    """
    frame = pd.read_csv(path)
    required = {"code", date_column, "field", "value"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"fundamental input missing columns: {sorted(missing)}")
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    if frame[date_column].isna().any():
        raise ValueError("invalid announcement dates in point-in-time input")
    return frame


def pivot_fundamentals(frame: pd.DataFrame, field: str, date_column: str = "announcement_date") -> pd.Series:
    selected = frame[frame["field"] == field].copy()
    if selected.empty:
        return pd.Series(dtype=float)
    return selected.set_index([date_column, "code"])["value"].sort_index()


def load_precomputed_factor_returns(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    """Read downloaded JKP portfolio/factor returns without contacting WRDS."""
    frame = pd.read_csv(path)
    if date_column not in frame.columns:
        raise ValueError(f"factor-return file missing {date_column}")
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame.dropna(subset=[date_column]).set_index(date_column).sort_index()
    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("factor-return file has no numeric return columns")
    return numeric


def industry_neutralize(factor: pd.DataFrame, industries: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Demean each date within industry groups; industry labels must be PIT.

    ``industries`` is a Series indexed by code for static labels, or a DataFrame
    indexed by date with code columns for time-varying membership.
    """
    if isinstance(industries, pd.Series):
        labels = pd.DataFrame({date: industries.reindex(factor.columns) for date in factor.index}, index=factor.columns).T
    else:
        labels = industries.reindex(index=factor.index, columns=factor.columns)
    result = factor.astype(float).copy()
    for date in factor.index:
        values = factor.loc[date]
        groups = labels.loc[date]
        valid = values.notna() & groups.notna()
        if valid.any():
            means = values[valid].groupby(groups[valid]).transform("mean")
            result.loc[date, valid] = values[valid] - means
    return result
