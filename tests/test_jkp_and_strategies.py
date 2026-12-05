import numpy as np
import pandas as pd

from quant_lab.factors.base import MissingInputsError
from quant_lab.factors.jkp import compute_fundamental_adapter, compute_jkp_local, jkp_catalog
from quant_lab.strategies.library_151 import (
    coverage_frame, momentum_signal, mean_reversion_signal, moving_average_signal,
    option_spread_payoff, pairs_zscore, portfolio_weights, calendar_spread_pnl,
)


def price_panel(rows=300, codes=3):
    dates = pd.bdate_range("2023-01-01", periods=rows)
    columns = [f"{i:06d}" for i in range(codes)]
    rng = np.random.default_rng(3)
    close = pd.DataFrame(100 + np.cumsum(rng.normal(0, 0.2, (rows, codes)), axis=0), index=dates, columns=columns)
    volume = pd.DataFrame(rng.integers(1000, 10000, (rows, codes)), index=dates, columns=columns, dtype=float)
    return {"close": close, "high": close + 1, "low": close - 1,
            "volume": volume, "amount": close * volume}


def test_jkp_153_and_local_computation():
    catalog = jkp_catalog()
    assert len(catalog) == 153
    assert catalog["name"].nunique() == 153
    assert set(catalog["theme"].dropna()) == {
        "Accruals", "Debt Issuance", "Investment", "Low Leverage", "Low Risk",
        "Momentum", "Profit Growth", "Profitability", "Quality", "Seasonality",
        "Short-Term Reversal", "Size", "Value",
    }
    data = price_panel()
    result = compute_jkp_local(data, ["ret_12_1", "rvol_21d", "ami_126d", "dolvol_126d", "prc"])
    assert set(result) == {"ret_12_1", "rvol_21d", "ami_126d", "dolvol_126d", "prc"}
    assert result["rvol_21d"].iloc[-1].notna().all()


def test_jkp_missing_turnover_is_explicit():
    data = price_panel()
    try:
        compute_jkp_local(data, ["turnover_126d"])
    except MissingInputsError as exc:
        assert "turnover_or_outstanding_share" in str(exc)
    else:
        raise AssertionError("missing turnover must not produce fabricated values")


def test_fundamental_adapter_requires_explicit_pit_flag():
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    inputs = {
        "book_equity": pd.DataFrame({"A": [100.0]}, index=dates),
        "market_equity": pd.DataFrame({"A": [1000.0]}, index=dates),
    }
    try:
        compute_fundamental_adapter("be_me", inputs)
    except MissingInputsError as exc:
        assert "point_in_time_flag" in str(exc)
    else:
        raise AssertionError("missing PIT flag must not be treated as verified")


def test_all_ten_fundamental_adapters():
    from quant_lab.factors.jkp import FUNDAMENTAL_FORMULAS
    dates = pd.date_range("2024-01-31", periods=1, freq="ME")
    columns = ["A"]
    for name, (numerator, denominator, _) in FUNDAMENTAL_FORMULAS.items():
        inputs = {
            numerator: pd.DataFrame({"A": [20.0]}, index=dates),
            denominator: pd.DataFrame({"A": [100.0]}, index=dates),
            "point_in_time_flag": pd.DataFrame(True, index=dates, columns=columns),
        }
        out = compute_fundamental_adapter(name, inputs)
        assert out.iloc[0, 0] == 0.2


def test_jkp_fundamental_adapter_and_pit_flag():
    dates = pd.date_range("2024-01-31", periods=2, freq="ME")
    columns = ["A"]
    inputs = {
        "book_equity": pd.DataFrame({"A": [100.0, 120.0]}, index=dates),
        "market_equity": pd.DataFrame({"A": [1000.0, 1200.0]}, index=dates),
        "point_in_time_flag": pd.DataFrame(True, index=dates, columns=columns),
    }
    out = compute_fundamental_adapter("be_me", inputs)
    assert out.iloc[0, 0] == 0.1


def test_jkp_precomputed_returns_and_industry_neutralization(tmp_path):
    from quant_lab.factors.jkp_adapters import industry_neutralize, load_precomputed_factor_returns
    path = tmp_path / "returns.csv"
    pd.DataFrame({"date": ["2024-01-31", "2024-02-29"], "value": [0.01, -0.02]}).to_csv(path, index=False)
    returns = load_precomputed_factor_returns(path)
    assert returns.shape == (2, 1)
    factor = pd.DataFrame({"A": [1.0], "B": [3.0], "C": [10.0]}, index=pd.date_range("2024-01-31", periods=1))
    industries = pd.Series({"A": "tech", "B": "tech", "C": "finance"})
    neutral = industry_neutralize(factor, industries)
    assert neutral.loc[factor.index[0], "A"] == -1
    assert neutral.loc[factor.index[0], "B"] == 1
    assert neutral.loc[factor.index[0], "C"] == 0


def test_151_catalog_count_and_statuses():
    frame = coverage_frame()
    assert len(frame) == 151
    assert frame["section"].nunique() == 151
    assert set(frame["status"]) <= {"implemented_synthetic", "adapter_ready", "blocked_data"}
    assert (frame["category"] == "Options").sum() == 56
    assert (frame["category"] == "Stocks").sum() == 20


def test_blocked_strategy_requires_explicit_inputs():
    from quant_lab.strategies.library_151 import check_inputs
    from quant_lab.factors.base import MissingInputsError
    try:
        check_inputs("2.2", {"open", "close"})
    except MissingInputsError as exc:
        assert "option_chain" in str(exc)
    else:
        raise AssertionError("option strategy must reject spot-only inputs")


def test_representative_stock_signals():
    close = price_panel(80, 2)["close"]
    assert momentum_signal(close, 20).iloc[-1].notna().all()
    assert mean_reversion_signal(close, 20).iloc[-1].notna().all()
    assert moving_average_signal(close).iloc[-1].notna().all()
    spread = pd.Series([1, 2, 1.5, 0.5, -0.2, 0.1, 0.4, 0.2, -0.1, 0.3] * 3)
    z = pairs_zscore(spread, 5)
    assert np.isfinite(z.iloc[-1])


def test_option_and_fixed_income_scenario_adapters():
    legs = [{"side": 1, "quantity": 1, "strike": 100, "type": "call"},
            {"side": -1, "quantity": 2, "strike": 110, "type": "call"}]
    assert option_spread_payoff(legs, 120) == 0
    assert option_spread_payoff(legs, 105) == 5
    pnl = calendar_spread_pnl(10, 12, 9, 12.5, quantity=2)
    assert pnl == 3.0


def test_twelve_cross_market_scenarios():
    from quant_lab.strategies.scenarios import SCENARIOS, run_scenario
    assert len(SCENARIOS) == 12
    for name in SCENARIOS:
        result = run_scenario(name)
        assert np.isfinite(result["value"])
        assert abs(result["value"] - result["expected"]) < 1e-10, name


def test_portfolio_weights_sum_to_one():
    returns = pd.DataFrame(np.random.default_rng(5).normal(0, 0.01, (100, 3)))
    weights = portfolio_weights(returns)
    assert abs(weights.sum() - 1) < 1e-8
