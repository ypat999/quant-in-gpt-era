"""Walk-forward ETF return prediction and execution-aligned labels.

The model deliberately uses a small, fixed set of price/volume features.  It
does not search hundreds of factors and then select the best test-period
combination.  Features are cross-sectional ranks and labels are open-to-open
returns between consecutive rebalance executions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "mom20",
    "mom60",
    "mom120",
    "mom5_20_skip5",
    "ma_gap20",
    "vol20",
    "range20",
    "amount_ratio20",
)


def adjust_fund_events(
    open_prices: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    gap_threshold: float = 0.25,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Approximately remove fund split/conversion gaps from OHLC history.

    Local fund files do not include reliable official adjustment factors.  A
    large overnight open gap beyond possible ordinary ETF daily limits is
    treated as a corporate-action event.  The event-implied ratio adjusts all
    earlier OHLC values, leaving the latest prices equal to raw prices.  This
    is a research approximation, not a verified total-return series.
    """
    opens = open_prices.astype(float)
    closes = close.astype(float)
    previous_close = closes.ffill().shift(1)
    ratio = opens / previous_close
    event_mask = ((ratio < 1 - gap_threshold) | (ratio > 1 + gap_threshold)) & np.isfinite(ratio)
    factors = pd.DataFrame(1.0, index=opens.index, columns=opens.columns)
    records: list[dict] = []
    for code in opens.columns:
        events = event_mask[code].fillna(False)
        for date in opens.index[events]:
            q = float(ratio.loc[date, code])
            if not np.isfinite(q) or q <= 0:
                continue
            factors.loc[factors.index < date, code] *= q
            records.append({
                "date": date,
                "code": code,
                "previous_close": float(previous_close.loc[date, code]),
                "open": float(opens.loc[date, code]),
                "event_ratio": q,
                "method": "event_open_previous_close_ratio_approx",
            })
    adjusted = {}
    for name, frame in (("open", opens), ("high", high.astype(float)),
                        ("low", low.astype(float)), ("close", closes)):
        adjusted[name] = frame * factors
    audit = pd.DataFrame(records, columns=[
        "date", "code", "previous_close", "open", "event_ratio", "method"])
    return adjusted, audit


def build_feature_panels(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute fixed features from event-adjusted OHLC and raw turnover."""
    raw_close = data["close"].astype(float)
    close = raw_close.ffill()
    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    amount = data.get("amount", pd.DataFrame(np.nan, index=close.index, columns=close.columns))
    returns = close.pct_change(fill_method=None).where(raw_close.notna())
    moving_average20 = close.rolling(20, min_periods=15).mean()
    amount20 = amount.rolling(20, min_periods=15).mean()
    amount60 = amount.rolling(60, min_periods=40).mean()
    features = {
        "mom20": close / close.shift(20) - 1,
        "mom60": close / close.shift(60) - 1,
        "mom120": close / close.shift(120) - 1,
        "mom5_20_skip5": close.shift(5) / close.shift(20) - 1,
        "ma_gap20": close / moving_average20 - 1,
        "vol20": returns.rolling(20, min_periods=15).std() * np.sqrt(252),
        "range20": ((high - low) / close.replace(0, np.nan)).rolling(20, min_periods=15).mean(),
        "amount_ratio20": np.log(amount20 / amount60.replace(0, np.nan)),
    }
    # A shared eligibility mask prevents newly listed and illiquid funds from
    # entering the cross-section.  It uses information available at signal t.
    history_count = raw_close.notna().rolling(252, min_periods=120).sum()
    eligible = ((history_count >= 120) & (amount20 >= 5_000_000) &
                (raw_close > 0) & (open_ > 0))
    ranked = {}
    for name in FEATURE_NAMES:
        piece = features[name].replace([np.inf, -np.inf], np.nan).where(eligible)
        ranked[name] = piece.rank(axis=1, pct=True, method="average") - 0.5
    ranked["eligible"] = eligible
    return ranked


@dataclass(frozen=True)
class ExecutionLabels:
    forward: pd.DataFrame
    relative: pd.DataFrame
    exit_dates: pd.Series


def weekly_signal_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last available trading day of each ISO week (usually Friday)."""
    frame = pd.DataFrame(index=pd.DatetimeIndex(dates))
    frame["year_week"] = frame.index.strftime("%G-W%V")
    return pd.DatetimeIndex(frame.groupby("year_week").tail(1).index)


def execution_aligned_labels(
    open_prices: pd.DataFrame,
    dates: pd.DatetimeIndex,
    signal_dates: pd.DatetimeIndex | None = None,
) -> ExecutionLabels:
    """Label one executable holding period between consecutive signals.

    For signal t, entry is the first open after t.  For the next signal u,
    exit is the first open after u.  This remains exact around holidays and
    never uses a close-to-close target that cannot be traded at the stated
    execution time.
    """
    opens = open_prices.reindex(dates).astype(float)
    slots = (weekly_signal_dates(dates) if signal_dates is None
             else pd.DatetimeIndex(signal_dates).intersection(dates))
    forward = pd.DataFrame(np.nan, index=dates, columns=opens.columns)
    exit_dates = pd.Series(pd.NaT, index=dates, dtype="datetime64[ns]")
    for signal, next_signal in zip(slots[:-1], slots[1:]):
        entry_i = int(dates.get_loc(signal)) + 1
        exit_i = int(dates.get_loc(next_signal)) + 1
        if entry_i >= len(dates) or exit_i >= len(dates) or exit_i <= entry_i:
            continue
        entry = opens.iloc[entry_i]
        exit_ = opens.iloc[exit_i]
        valid = entry.gt(0) & exit_.gt(0)
        forward.loc[signal] = (exit_ / entry.where(valid) - 1).where(valid)
        exit_dates.loc[signal] = dates[exit_i]
    relative = forward.sub(forward.mean(axis=1), axis=0)
    return ExecutionLabels(forward=forward, relative=relative, exit_dates=exit_dates)


def fit_ridge_pooled(
    features: dict[str, pd.DataFrame],
    labels: ExecutionLabels,
    signal_dates: pd.DatetimeIndex,
    alpha: float = 100.0,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
    min_valid: int | None = None,
    fill_missing: float | None = None,
):
    """Fit pooled ridge with equal total weight per signal date.

    ``fill_missing=0`` is intended for cross-sectional rank features where zero
    is the neutral median.  Rows with fewer than ``min_valid`` observed factors
    are discarded before imputation; completely missing rows never become
    apparently informative neutral training examples.
    """
    from sklearn.linear_model import Ridge

    rows: list[np.ndarray] = []
    targets: list[float] = []
    weights: list[float] = []
    for date in signal_dates:
        if date not in labels.relative.index or pd.isna(labels.exit_dates.get(date, pd.NaT)):
            continue
        matrix = np.column_stack([
            features[name].loc[date].to_numpy(dtype=float) for name in feature_names
        ])
        y = labels.relative.loc[date].to_numpy(dtype=float)
        observed = np.isfinite(matrix).sum(axis=1)
        required_valid = matrix.shape[1] // 3 if min_valid is None else min_valid
        valid = (observed >= required_valid) & np.isfinite(y)
        if valid.sum() < 6:
            continue
        if fill_missing is not None:
            matrix = np.where(np.isfinite(matrix), matrix, fill_missing)
        elif not np.isfinite(matrix[valid]).all():
            complete = np.isfinite(matrix[valid]).all(axis=1)
            valid_indices = np.flatnonzero(valid)
            valid[valid_indices[~complete]] = False
        rows.append(matrix[valid])
        targets.append(y[valid])
        weights.extend([1.0 / valid.sum()] * int(valid.sum()))
    if not rows:
        raise ValueError("no valid training samples")
    x = np.vstack(rows)
    y = np.concatenate(targets)
    model = Ridge(alpha=alpha)
    model.fit(x, y, sample_weight=np.asarray(weights))
    return model


def predict_slots(
    model,
    features: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
    min_valid: int | None = None,
    fill_missing: float | None = None,
) -> pd.DataFrame:
    """Return predictions only on rows with a complete feature vector.

    Sparse alternative-data factors make a "complete vector" rule too strict;
    callers modeling those factors should use ensemble predictions or impute
    only within the training-fitted pipeline.
    """
    columns = next(iter(features.values())).columns
    prediction = pd.DataFrame(np.nan, index=dates, columns=columns)
    for date in dates:
        matrix = np.column_stack([
            features[name].loc[date].to_numpy(dtype=float) for name in feature_names
        ])
        observed = np.isfinite(matrix).sum(axis=1)
        required_valid = matrix.shape[1] if min_valid is None else min_valid
        valid = observed >= required_valid
        if fill_missing is None:
            valid &= np.isfinite(matrix).all(axis=1)
        if valid.sum() < 2:
            continue
        inference = matrix[valid]
        if fill_missing is not None:
            inference = np.where(np.isfinite(inference), inference, fill_missing)
        values = np.full(matrix.shape[0], np.nan)
        values[valid] = model.predict(inference)
        prediction.loc[date] = values
    return prediction


def risk_exposure(
    index_close: pd.Series,
    calendar: pd.DatetimeIndex,
    train_end: str = "2021-12-31",
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Fixed, train-only risk states mapped to gross exposure limits.

    This is a risk overlay, not a next-day index forecast.  The exposures
    (1.0/0.6/0.3) are preset research choices, not optimized on test data.
    """
    close = pd.to_numeric(index_close, errors="coerce").sort_index().reindex(calendar).ffill()
    returns = close.pct_change(fill_method=None)
    features = pd.DataFrame(index=calendar)
    features["ret20"] = close / close.shift(20) - 1
    features["vol20"] = returns.rolling(20, min_periods=15).std() * np.sqrt(252)
    features["drawdown60"] = close / close.rolling(60, min_periods=40).max() - 1
    features["above_ma200"] = (close > close.rolling(200, min_periods=120).mean()).astype(float)
    train = calendar[calendar <= pd.Timestamp(train_end)]
    threshold = float(features.loc[train, "vol20"].quantile(0.70))
    risk_on = ((features.above_ma200 > 0.5) & (features.ret20 > 0) &
               (features.vol20 <= threshold))
    risk_off = ((features.drawdown60 <= -0.10) |
                ((features.above_ma200 < 0.5) & (features.ret20 < 0)))
    state = pd.Series("range", index=calendar, dtype=object)
    state[risk_on] = "risk_on"
    state[risk_off] = "risk_off"
    exposure_map = {"risk_on": 1.0, "range": 0.6, "risk_off": 0.3}
    exposure = state.map(exposure_map).astype(float)
    rules = {
        "vol20_train_q70": threshold,
        "exposure_by_state": exposure_map,
        "definition": "risk_on=aboveMA200 & ret20>0 & vol20<=train_q70; "
                       "risk_off=dd60<=-10% or (belowMA200 & ret20<0); else range",
    }
    return exposure, features.assign(state=state), rules
