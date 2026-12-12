"""Research adapters for published return-prediction methods.

These are simplified, execution-aligned implementations for the local daily
A-share/ETF panel.  Each catalog row must distinguish an original-paper
reproduction from a mechanism-inspired approximation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cs_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True) - 0.5


def residual_momentum(returns: pd.DataFrame, market: pd.Series,
                      formation: int = 126, skip: int = 21,
                      window: int = 60) -> pd.DataFrame:
    """Residual cumulative momentum with rolling market beta.

    At signal t, beta uses returns through t-skip.  The residual formation
    window ends at t-skip, so recent one-month reversal is excluded.
    """
    market = pd.to_numeric(market, errors="coerce").reindex(returns.index)
    cov = returns.rolling(window, min_periods=40).cov(market)
    var = market.rolling(window, min_periods=40).var()
    beta = cov.div(var.replace(0, np.nan), axis=0)
    residual = returns.sub(beta.shift(skip).mul(market, axis=0), axis=0)
    return (np.log1p(residual).rolling(formation, min_periods=max(20, int(formation * 0.67))).sum()
            .shift(skip))


def trailing_factor_weights(factor_returns: pd.DataFrame, lookback: int = 12,
                            skip: int = 1) -> pd.DataFrame:
    """Positive/negative factor timing weights from trailing factor IC returns."""
    shifted = factor_returns.shift(skip)
    score = shifted.rolling(lookback, min_periods=6).mean() / (
        shifted.rolling(lookback, min_periods=6).std().replace(0, np.nan))
    return score.clip(-2, 2).fillna(0.0)


def combine_factor_momentum(scores: dict[str, pd.DataFrame],
                            weights: pd.Series) -> pd.DataFrame:
    numerator = None
    denominator = None
    for name, panel in scores.items():
        weight = float(weights.get(name, 0.0))
        if not np.isfinite(weight) or weight == 0:
            continue
        piece = panel * weight
        numerator = piece if numerator is None else numerator.add(piece, fill_value=0)
        valid = panel.notna().astype(float) * abs(weight)
        denominator = valid if denominator is None else denominator.add(valid, fill_value=0)
    if numerator is None:
        return pd.DataFrame(np.nan, index=next(iter(scores.values())).index,
                            columns=next(iter(scores.values())).columns)
    return numerator / denominator.replace(0, np.nan)


def stability_momentum(close: pd.DataFrame, returns: pd.DataFrame,
                       turnover: pd.DataFrame | None = None,
                       formation: int = 20) -> dict[str, pd.DataFrame]:
    """Return stability and turnover-stability enhancements.

    Approximates the price-curve smoothness and turnover-stability ideas in
    Zhang/Chen/Xu (2025).  Higher trend R2 and lower turnover variability are
    treated as positive quality scalars; signs are tested, not assumed.
    """
    x = np.arange(formation, dtype=float)
    x = x - x.mean()
    denom = float((x ** 2).sum())

    def rolling_r2(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        if len(values) < max(10, formation // 2):
            return np.nan
        y = np.log(values)
        y = y[-formation:]
        xx = x[-len(y):]
        xx = xx - xx.mean()
        dy = y - y.mean()
        ss_tot = float((dy ** 2).sum())
        if ss_tot <= 1e-12 or float((xx ** 2).sum()) <= 0:
            return np.nan
        slope = float((xx * dy).sum() / (xx ** 2).sum())
        predicted = y.mean() + slope * xx
        return 1 - float(((y - predicted) ** 2).sum()) / ss_tot

    momentum = close / close.shift(formation) - 1
    r2 = close.rolling(formation, min_periods=15).apply(rolling_r2, raw=True)
    result = {"stable_mom": cs_rank(momentum) * cs_rank(r2),
              "price_r2": r2}
    if turnover is not None:
        mean = turnover.rolling(20, min_periods=15).mean()
        std = turnover.rolling(20, min_periods=15).std()
        result["turnover_stability"] = -(std / mean.replace(0, np.nan))
        result["stable_turnover_mom"] = (cs_rank(momentum) *
                                          cs_rank(result["turnover_stability"]))
    return result


def max_lottery(returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """MAX effect: mean of the largest daily returns (Bali et al. proxy)."""
    return returns.rolling(window, min_periods=15).max()


def downside_volatility(returns: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    downside = returns.clip(upper=0)
    return downside.rolling(window, min_periods=40).std()


def volatility_scaled_momentum(momentum: pd.DataFrame,
                               volatility: pd.DataFrame) -> pd.DataFrame:
    return momentum / volatility.replace(0, np.nan)


def amihud_illiquidity(returns: pd.DataFrame, amount: pd.DataFrame,
                       window: int = 20) -> pd.DataFrame:
    return (returns.abs() / amount.replace(0, np.nan)).rolling(
        window, min_periods=15).mean()


def weekly_residual_reversal(returns: pd.DataFrame, market: pd.Series,
                             window: int = 20) -> pd.DataFrame:
    beta = returns.rolling(60, min_periods=40).cov(market).div(
        market.rolling(60, min_periods=40).var().replace(0, np.nan), axis=0)
    residual = returns.sub(beta.mul(market, axis=0), axis=0)
    return -residual.rolling(window, min_periods=15).sum()


def build_research_features(data: dict[str, pd.DataFrame],
                            market: pd.Series) -> dict[str, pd.DataFrame]:
    close = data["close"].ffill()
    returns = close.pct_change(fill_method=None).where(data["close"].notna())
    amount = data["amount"]
    turnover = data.get("turnover")
    features = {
        "mom20": close / close.shift(20) - 1,
        "mom60": close / close.shift(60) - 1,
        "mom120_20": close.shift(20) / close.shift(120) - 1,
        "rev5": -(close / close.shift(5) - 1),
        "max21": -max_lottery(returns),
        "downside_vol60": -downside_volatility(returns),
        "amihud20": amihud_illiquidity(returns, amount),
        "residual_mom": residual_momentum(returns, market),
        "residual_rev20": weekly_residual_reversal(returns, market),
        "vol_scaled_mom": volatility_scaled_momentum(
            close.shift(20) / close.shift(120) - 1,
            returns.rolling(60, min_periods=40).std() * np.sqrt(252)),
    }
    features.update(stability_momentum(close, returns, turnover))
    # Convert all to current-cross-section percentile ranks.  Eligibility is
    # handled by the runner using actual tradability and history coverage.
    return {name: cs_rank(frame.replace([np.inf, -np.inf], np.nan))
            for name, frame in features.items()}
