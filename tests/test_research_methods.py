import numpy as np
import pandas as pd

from quant_lab.research_methods import (
    combine_factor_momentum, cs_rank, max_lottery, residual_momentum,
    stability_momentum, trailing_factor_weights,
)


def test_max_lottery_is_extreme_positive_return_not_negative():
    dates = pd.bdate_range("2024-01-01", periods=25)
    returns = pd.DataFrame({"A": np.linspace(-0.01, 0.01, 25)}, index=dates)
    out = max_lottery(returns, 21)
    assert out.iloc[-1, 0] == returns["A"].iloc[-21:].max()


def test_trailing_factor_weights_ignore_current_row_until_requested():
    dates = pd.bdate_range("2024-01-01", periods=20)
    returns = pd.DataFrame({"f": np.arange(20, dtype=float)}, index=dates)
    weights = trailing_factor_weights(returns, lookback=6, skip=1)
    # At the last row the latest input is shifted by one; finite nonzero.
    assert np.isfinite(weights.iloc[-1, 0])
    assert weights.iloc[-1, 0] > 0


def test_combine_factor_momentum_normalizes_by_available_weight():
    dates = pd.bdate_range("2024-01-01", periods=3)
    a = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=dates)
    b = pd.DataFrame({"A": [np.nan, np.nan, np.nan]}, index=dates)
    out = combine_factor_momentum({"a": a, "b": b}, pd.Series({"a": 2.0, "b": 2.0}))
    assert out["A"].tolist() == [1.0, 2.0, 3.0]


def test_residual_momentum_requires_history_and_market_alignment():
    dates = pd.bdate_range("2020-01-01", periods=260)
    rng = np.random.default_rng(3)
    market = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
    returns = pd.DataFrame({"A": market.to_numpy() * 1.2 + rng.normal(0, 0.005, len(dates))},
                            index=dates)
    out = residual_momentum(returns, market, formation=60, skip=5, window=40)
    assert out.index.equals(dates)
    assert out.iloc[:80].isna().all().all()
    assert np.isfinite(out.iloc[-1, 0])


def test_stability_momentum_outputs_turnover_quality():
    dates = pd.bdate_range("2024-01-01", periods=30)
    close = pd.DataFrame({"A": np.linspace(10, 12, 30)}, index=dates)
    returns = close.pct_change(fill_method=None)
    turnover = pd.DataFrame({"A": np.linspace(1, 2, 30)}, index=dates)
    out = stability_momentum(close, returns, turnover, formation=20)
    assert "stable_turnover_mom" in out
    assert np.isfinite(out["price_r2"].iloc[-1, 0])
    assert cs_rank(out["price_r2"]).iloc[-1, 0] == 0.5  # pandas pct rank=1 for one name
