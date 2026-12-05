from __future__ import annotations

import numpy as np
import pandas as pd


def forward_returns(close: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    close = close.replace(0, np.nan)
    return close.shift(-horizon) / close - 1.0


def winsorize_cross_section(series: pd.Series, n_sigma: float = 3.0) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    median = series.median()
    mad = (series - median).abs().median()
    if not np.isfinite(mad) or mad <= 0:
        return series
    scale = 1.4826 * mad
    return series.clip(median - n_sigma * scale, median + n_sigma * scale)


def zscore_cross_section(series: pd.Series) -> pd.Series:
    series = winsorize_cross_section(series)
    std = series.std()
    if not np.isfinite(std) or std <= 1e-12:
        return series * 0.0
    return (series - series.mean()) / std


def preprocess_cross_section(factor_df: pd.DataFrame) -> pd.DataFrame:
    result = factor_df.replace([np.inf, -np.inf], np.nan).copy()
    for column in result.columns:
        result[column] = zscore_cross_section(result[column])
    return result


def daily_ic(factor: pd.DataFrame, future: pd.DataFrame, min_samples: int = 10) -> pd.Series:
    """Vectorized cross-sectional Spearman rank IC over common dates."""
    dates = factor.index.intersection(future.index)
    if len(dates) == 0:
        return pd.Series(dtype=float)
    x = factor.loc[dates].astype(float).replace([np.inf, -np.inf], np.nan)
    y = future.reindex(dates)[x.columns.intersection(future.columns)].astype(float)
    x, y = x.align(y, join="inner", axis=1)
    valid = x.notna() & y.notna()
    counts = valid.sum(axis=1)
    xr = x.where(valid).rank(axis=1, method="average")
    yr = y.where(valid).rank(axis=1, method="average")
    xr = xr.sub(xr.mean(axis=1), axis=0)
    yr = yr.sub(yr.mean(axis=1), axis=0)
    numerator = (xr * yr).sum(axis=1)
    denominator = np.sqrt((xr ** 2).sum(axis=1) * (yr ** 2).sum(axis=1))
    corr = numerator / denominator.replace(0, np.nan)
    corr = corr.where(counts >= min_samples).replace([np.inf, -np.inf], np.nan).dropna()
    return corr.sort_index()


def evaluate_factors(
    panels: dict[str, pd.DataFrame],
    future: pd.DataFrame,
    min_samples: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    ic_series = {}
    for name, panel in panels.items():
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            continue
        ic = daily_ic(panel, future, min_samples=min_samples)
        if ic.empty:
            rows.append({"factor": name, "ic_mean": np.nan, "ic_std": np.nan,
                         "icir": np.nan, "positive_ratio": np.nan, "ic_days": 0})
            continue
        std = ic.std()
        rows.append({
            "factor": name,
            "ic_mean": ic.mean(),
            "ic_std": std,
            "icir": ic.mean() / std if std and std > 1e-12 else np.nan,
            "positive_ratio": (ic > 0).mean(),
            "ic_days": len(ic),
        })
        ic_series[name] = ic
    columns = ["factor", "ic_mean", "ic_std", "icir", "positive_ratio", "ic_days"]
    summary = pd.DataFrame(rows, columns=columns)
    if not summary.empty:
        summary = summary.sort_values("ic_mean", ascending=False, na_position="last")
    details = pd.DataFrame(ic_series)
    return summary, details


def time_split(
    dates: pd.DatetimeIndex,
    train_ratio: float = 0.7,
    purge_days: int = 0,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    ordered = pd.DatetimeIndex(sorted(dates))
    cut = int(len(ordered) * train_ratio)
    train = ordered[:cut]
    test = ordered[cut:]
    if purge_days > 0 and len(train):
        cutoff = train[-1]
        train = train[train <= cutoff - pd.Timedelta(days=purge_days)]
    return train, test
