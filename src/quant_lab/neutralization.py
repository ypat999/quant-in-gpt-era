"""Cross-sectional size neutralization using estimated float market value."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import winsorize_cross_section


def estimate_log_float_mcap(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Estimate log(float market value) without mixing adjusted close and raw VWAP.

    The cached amount is in yuan and volume in shares for the inspected Sina
    files. ``amount / volume`` is therefore an unadjusted execution-price proxy.
    Outstanding shares may be inferred from volume/turnover, so the result is an
    estimate, not an audited free-float market cap.
    """
    close = data["close"]
    if "amount" not in data or "volume" not in data or "outstanding_share" not in data:
        missing = [name for name in ("amount", "volume", "outstanding_share") if name not in data]
        raise ValueError(f"size neutralization missing inputs: {','.join(missing)}")
    volume = data["volume"].reindex_like(close)
    amount = data["amount"].reindex_like(close)
    shares = data["outstanding_share"].reindex_like(close)
    vwap = amount / volume.where(volume > 0)
    market_value = vwap * shares.where(shares > 0)
    market_value = market_value.where(np.isfinite(market_value) & (market_value > 0))
    return np.log(market_value)


def standardize_cross_section(series: pd.Series, min_samples: int = 10) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = values.dropna()
    if len(valid) < min_samples:
        return series * np.nan
    clipped = winsorize_cross_section(values)
    std = clipped.std()
    if not np.isfinite(std) or std <= 1e-12:
        return clipped * 0.0
    return (clipped - clipped.mean()) / std


def neutralize_size_cross_section(
    factor: pd.DataFrame,
    log_mcap: pd.DataFrame,
    *,
    min_samples: int = 30,
    standardize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residualize each date's factor on intercept and log market value.

    Returns ``(residual, diagnostics)``. Dates with too few valid observations
    remain NaN. The regression uses only same-day, already-known inputs.
    """
    x = factor.astype(float).replace([np.inf, -np.inf], np.nan)
    size = log_mcap.reindex_like(x).astype(float).replace([np.inf, -np.inf], np.nan)
    residual = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    records = []
    for date in x.index:
        row = x.loc[date]
        z = size.loc[date]
        valid = row.notna() & z.notna()
        n = int(valid.sum())
        if n < min_samples:
            records.append({"date": date, "n": n, "beta": np.nan, "r2": np.nan})
            continue
        y = row[valid].to_numpy(float)
        s = z[valid].to_numpy(float)
        s_centered = s - s.mean()
        denominator = float(np.dot(s_centered, s_centered))
        if denominator <= 1e-14:
            beta = 0.0
            fitted = np.full(n, y.mean())
        else:
            beta = float(np.dot(s_centered, y - y.mean()) / denominator)
            fitted = y.mean() + beta * s_centered
        eps = y - fitted
        residual.loc[date, valid] = eps
        total = float(np.dot(y - y.mean(), y - y.mean()))
        r2 = 1.0 - float(np.dot(eps, eps)) / total if total > 1e-14 else np.nan
        records.append({"date": date, "n": n, "beta": beta, "r2": r2})
    diagnostics = pd.DataFrame(records).set_index("date") if records else pd.DataFrame()
    if standardize:
        residual = residual.apply(standardize_cross_section, axis=1, result_type="broadcast")
    return residual, diagnostics


def standardize_rows(frame: pd.DataFrame, min_samples: int = 30) -> pd.DataFrame:
    """Vectorized row-wise MAD winsorization and zscore for date x code panels."""
    x = frame.astype(float).replace([np.inf, -np.inf], np.nan)
    count = x.notna().sum(axis=1)
    median = x.median(axis=1)
    mad = (x.sub(median, axis=0)).abs().median(axis=1) * 1.4826
    safe_mad = mad.where(mad > 1e-14)
    lower = median - 3 * safe_mad
    upper = median + 3 * safe_mad
    clipped = x.clip(lower=lower, upper=upper, axis=0)
    mean = clipped.mean(axis=1)
    std = clipped.std(axis=1)
    safe_std = std.where(std > 1e-12)
    z = clipped.sub(mean, axis=0).div(safe_std, axis=0)
    z = z.where(count >= min_samples)
    constant = (std <= 1e-12) & (count >= min_samples)
    if constant.any():
        z.loc[constant] = clipped.loc[constant] * 0.0
    return z


def neutralize_size_rows(factor: pd.DataFrame, log_mcap: pd.DataFrame,
                          min_samples: int = 30) -> pd.DataFrame:
    """Vectorized per-date OLS residualization for a single factor panel."""
    y = factor.astype(float)
    x = log_mcap.reindex_like(y).astype(float)
    valid = y.notna() & x.notna()
    count = valid.sum(axis=1)
    y_filled = y.where(valid, 0.0).fillna(0.0)
    x_filled = x.where(valid, 0.0).fillna(0.0)
    n = count.replace(0, np.nan)
    x_mean = x_filled.sum(axis=1) / n
    y_mean = y_filled.sum(axis=1) / n
    xc = x_filled.sub(x_mean, axis=0).where(valid, 0.0).fillna(0.0)
    yc = y_filled.sub(y_mean, axis=0).where(valid, 0.0).fillna(0.0)
    denominator = (xc * xc).sum(axis=1)
    beta = (xc * yc).sum(axis=1) / denominator.where(denominator > 1e-14)
    beta = beta.fillna(0.0)
    residual = yc.sub(xc.mul(beta, axis=0))
    enough = pd.DataFrame(
        np.broadcast_to((count >= min_samples).to_numpy()[:, None], y.shape),
        index=y.index, columns=y.columns,
    )
    residual = residual.where(valid & enough)
    return residual


def neutralize_industry_size_rows(
    factor: pd.DataFrame,
    log_mcap: pd.DataFrame,
    industry: pd.DataFrame,
    min_samples: int = 30,
) -> pd.DataFrame:
    """Industry fixed effects plus one common log-size beta, vectorized by date.

    Equivalent to regressing on industry dummies and log size after within-industry
    demeaning.  Missing industry labels form an explicit UNKNOWN group.
    """
    y = factor.astype(float)
    x = log_mcap.reindex_like(y).astype(float)
    groups = industry.reindex_like(y).fillna("UNKNOWN").astype(str).replace("", "UNKNOWN")
    valid = y.notna() & x.notna()
    result = pd.DataFrame(np.nan, index=y.index, columns=y.columns)
    for date in y.index:
        valid_row = valid.loc[date]
        n = int(valid_row.sum())
        if n < min_samples:
            continue
        yv = y.loc[date].where(valid_row)
        xv = x.loc[date].where(valid_row)
        gv = groups.loc[date].where(valid_row)
        # Within-group means; singleton groups contribute zero demeaned values.
        df = pd.DataFrame({"y": yv, "x": xv, "g": gv})
        group_means = df.groupby("g")[["y", "x"]].transform("mean")
        yc = (yv - group_means["y"]).fillna(0.0)
        xc = (xv - group_means["x"]).fillna(0.0)
        denominator = float((xc * xc).sum())
        beta = float((xc * yc).sum() / denominator) if denominator > 1e-14 else 0.0
        residual = yc - beta * xc
        result.loc[date, valid_row] = residual[valid_row].to_numpy()
    return result


def common_universe_mask(factor: pd.DataFrame, log_mcap: pd.DataFrame,
                         volume: pd.DataFrame | None = None) -> pd.DataFrame:
    mask = factor.notna() & log_mcap.reindex_like(factor).notna()
    if volume is not None:
        mask &= volume.reindex_like(factor) > 0
    return mask
