"""Statistical helpers for factor research without look-ahead labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

DEVELOPMENT_END = pd.Timestamp("2024-12-31")
OOS_START = pd.Timestamp("2025-01-01")


def open_to_open_returns(open_prices: pd.DataFrame, horizon: int,
                         volume: pd.DataFrame | None = None) -> pd.DataFrame:
    """Entry at T+1 open, exit at T+1+h open, with no fill on missing/zero volume.

    If the signal row is at positional i, entry is i+1 and exit i+1+h. Thus
    horizon=1 means the next-open to the following-open return. This does not
    claim that limit-up/limit-down orders would fill.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    opens = open_prices.replace(0, np.nan)
    entry = opens.shift(-1)
    exit_ = opens.shift(-(horizon + 1))
    if volume is not None:
        tradable = volume.reindex_like(opens) > 0
        entry = entry.where(tradable.shift(-1))
        exit_ = exit_.where(tradable.shift(-(horizon + 1)))
    return exit_ / entry - 1.0


def period_masks(index: pd.DatetimeIndex, development_end=DEVELOPMENT_END,
                 oos_start=OOS_START) -> dict[str, pd.Series]:
    dates = pd.DatetimeIndex(index)
    return {
        "development": pd.Series(dates <= development_end, index=dates),
        "oos": pd.Series(dates >= oos_start, index=dates),
        "all": pd.Series(True, index=dates),
    }


def newey_west_mean(ic: pd.Series, lag: int) -> dict[str, float]:
    """HAC t-test for the mean of an IC series using Bartlett weights."""
    values = pd.to_numeric(ic, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    n = len(values)
    if n < 3:
        return {"n": n, "mean": np.nan, "t_stat": np.nan, "p_value": np.nan, "se": np.nan}
    mean = float(values.mean())
    demeaned = values - mean
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    long_run_variance = gamma0
    for order in range(1, min(lag, n - 1) + 1):
        gamma = float(np.dot(demeaned[order:], demeaned[:-order]) / n)
        weight = 1.0 - order / (lag + 1.0)
        long_run_variance += 2.0 * weight * gamma
    if not np.isfinite(long_run_variance) or long_run_variance <= 1e-18:
        # A zero/negative numerical estimate cannot support a valid t-test.
        return {"n": n, "mean": mean, "t_stat": np.nan, "p_value": np.nan, "se": np.nan}
    standard_error = float(np.sqrt(long_run_variance / n))
    t_stat = mean / standard_error
    return {
        "n": n, "mean": mean, "t_stat": t_stat,
        "p_value": float(2.0 * norm.sf(abs(t_stat))), "se": standard_error,
    }


def benjamini_hochberg(p_values) -> np.ndarray:
    """BH adjusted q-values; NaN p-values remain NaN."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return q
    original = np.flatnonzero(valid)
    values = np.clip(p[valid], 0.0, 1.0)
    m = len(values)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted = ranked * m / np.arange(1, m + 1, dtype=float)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    result = np.empty(m, dtype=float)
    result[order] = adjusted
    q[original] = result
    return q


def annotate_bh(records: list[dict], group_keys=("horizon", "period")) -> None:
    """Add ``q_value`` in place within each horizon/period family."""
    groups: dict[tuple, list[dict]] = {}
    for row in records:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    for rows in groups.values():
        q = benjamini_hochberg([row.get("p_value", np.nan) for row in rows])
        for row, value in zip(rows, q):
            row["q_value"] = float(value) if np.isfinite(value) else np.nan


def quantile_forward_returns(
    factor: pd.DataFrame,
    future: pd.DataFrame,
    quantiles: int = 5,
    min_samples: int = 30,
) -> pd.DataFrame:
    """Mean forward return by cross-sectional rank groups for each date.

    Ranks are average ranks among pairwise-valid factor/return names. Ties may
    be split at group boundaries, so group portfolios are diagnostic approximations.
    """
    dates = factor.index.intersection(future.index)
    x = factor.loc[dates].astype(float).replace([np.inf, -np.inf], np.nan)
    y = future.reindex(dates).reindex(columns=x.columns).astype(float)
    # Groups are determined at T using only T-known factor values. Whether the
    # future return exists must not change a stock's rank or group membership.
    valid = x.notna()
    return_valid = x.notna() & y.notna()
    counts = valid.sum(axis=1)
    ranks = x.where(valid).rank(axis=1, method="average")
    group_index = np.floor((ranks.sub(1).div(counts.replace(0, np.nan), axis=0) * quantiles))
    group_index = group_index.clip(lower=0, upper=quantiles - 1)
    rows = []
    for date in dates:
        n = int(counts.loc[date])
        if n < min_samples:
            continue
        row = {"date": date, "n": n, "n_with_return": int(return_valid.loc[date].sum())}
        for q in range(quantiles):
            selected = group_index.loc[date].eq(q)
            value = y.loc[date].where(selected & return_valid.loc[date]).mean()
            row[f"q{q + 1}"] = value
        row["q_high_minus_low"] = row[f"q{quantiles}"] - row["q1"]
        row["equal_weight"] = y.loc[date].where(return_valid.loc[date]).mean()
        row["q_high_excess"] = row[f"q{quantiles}"] - row["equal_weight"]
        row["q_low_excess"] = row["q1"] - row["equal_weight"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def summarize_quantiles(daily: pd.DataFrame, frozen_direction: int) -> dict:
    if daily.empty:
        return {"quantile_applicable": False,
                "quantile_inapplicable_reason": "no dates with enough cross-sectional samples"}
    result = {}
    for q in range(1, 6):
        result[f"q{q}_mean"] = float(daily[f"q{q}"].mean())
    required = [f"q{q}_mean" for q in range(1, 6)]
    missing_groups = [key for key in required if not np.isfinite(result[key])]
    spread = result["q5_mean"] - result["q1_mean"]
    applicable = not missing_groups and np.isfinite(spread)
    result.update({
        "q_high_minus_low_mean": float(daily["q_high_minus_low"].mean()),
        "q_high_excess_mean": float(daily["q_high_excess"].mean()),
        "q_low_excess_mean": float(daily["q_low_excess"].mean()),
        "equal_weight_mean": float(daily["equal_weight"].mean()),
        "quantile_days": int(len(daily)),
        "quantile_applicable": applicable,
        "quantile_inapplicable_reason": "" if applicable else "discrete/tied factor produced empty mean groups: " + ",".join(missing_groups),
    })
    if not applicable:
        result["directed_long_mean"] = np.nan
        result["directed_long_excess_mean"] = np.nan
    elif frozen_direction > 0:
        result["directed_long_mean"] = result["q5_mean"]
        result["directed_long_excess_mean"] = result["q_high_excess_mean"]
    elif frozen_direction < 0:
        result["directed_long_mean"] = result["q1_mean"]
        result["directed_long_excess_mean"] = result["q_low_excess_mean"]
    else:
        result["directed_long_mean"] = np.nan
        result["directed_long_excess_mean"] = np.nan
    return result


def classify_factor(dev: dict, oos: dict, coverage_ratio: float,
                    min_dev_days: int = 60, min_oos_days: int = 40) -> tuple[str, str]:
    """Classify using the pre-registered primary-horizon decision rules."""
    if (dev.get("n", 0) < min_dev_days or oos.get("n", 0) < min_oos_days
            or not np.isfinite(coverage_ratio) or coverage_ratio <= 0.0):
        return "insufficient_data", f"dev_days={dev.get('n', 0)}, oos_days={oos.get('n', 0)}, coverage={coverage_ratio:.4f}"
    dev_t = dev.get("t_stat", np.nan)
    if not np.isfinite(dev_t) or abs(dev_t) < 1.0 or dev.get("mean", 0) == 0:
        return "direction_unstable", "development |HAC t| < 1 or zero IC mean"
    direction = 1 if dev["mean"] > 0 else -1
    oos_mean = oos.get("mean", np.nan)
    oos_t = oos.get("t_stat", np.nan)
    if np.isfinite(oos_mean) and oos_mean * direction < 0 and oos.get("q_value", np.nan) < 0.05:
        return "oos_reversal", "opposite OOS sign with BH q<0.05"
    if (np.isfinite(oos_t) and oos_t * direction > 0 and oos.get("q_value", np.nan) < 0.05):
        return "pass_oos", "same OOS direction and BH q<0.05"
    if dev.get("q_value", np.nan) < 0.05:
        return "dev_only", "development BH q<0.05 but OOS acceptance failed"
    return "failed", "no development/OOS significance acceptance threshold met"
