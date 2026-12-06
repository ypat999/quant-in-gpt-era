from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_lab.factors.registry import compute_named_factors, validate_factor_names


def _prices(days=330, stocks=4):
    dates = pd.bdate_range("2023-01-02", periods=days)
    rng = np.random.default_rng(71)
    returns = rng.normal(0.0005, 0.012, (days, stocks))
    close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=dates,
                          columns=[f"{i:06d}" for i in range(1, stocks + 1)])
    volume = pd.DataFrame(1e6, index=dates, columns=close.columns)
    return {"close": close, "volume": volume, "amount": close * volume,
            "high": close * 1.01, "low": close * 0.99,
            "open": close.shift(1).fillna(close),
            "turnover": volume / 1e8}


def test_registry_rejects_unknown_and_blocked_with_specific_fields():
    with pytest.raises(KeyError, match="unknown factors"):
        validate_factor_names(["not_a_factor"])
    executable, blocked = validate_factor_names(["at_gr1"])
    assert executable == [] and "at_gr1" in blocked
    with pytest.raises(Exception, match="at"):
        validate_factor_names(["at_gr1"], strict=True)


def test_explicit_age_market_equity_and_risk_compute_without_legacy():
    data = _prices()
    dates = data["close"].index
    data["listing_age_days"] = pd.DataFrame(1000.0, index=dates, columns=data["close"].columns)
    data["total_share"] = pd.DataFrame(1e8, index=dates, columns=data["close"].columns)
    data["unadjusted_close"] = data["close"]
    market = pd.Series(np.random.default_rng(72).normal(0.0003, 0.01, len(dates)), index=dates)
    data["market_return"] = pd.DataFrame({"MARKET": market})
    names = ["age", "market_equity", "rskew_21d", "iskew_capm_21d",
             "ivol_capm_21d", "ivol_capm_252d", "betadown_252d", "beta_dimson_21d"]
    output, errors = compute_named_factors(data, names)
    assert not errors
    assert set(output) == set(names)
    assert output["age"].notna().any().any()
    assert output["market_equity"].notna().any().any()
    for name in names[2:]:
        assert output[name].notna().sum().sum() > 0, name
        assert not np.isinf(output[name].to_numpy(dtype=float)).any()


def test_capm_requires_market_and_is_isolated_per_name():
    data = _prices(40)
    output, errors = compute_named_factors(data, ["rskew_21d", "ivol_capm_21d"])
    assert "rskew_21d" in output
    assert "ivol_capm_21d" not in output
    assert "market_return" in errors["ivol_capm_21d"]
    with pytest.raises(Exception, match="market_return"):
        compute_named_factors(data, ["ivol_capm_21d"], strict=True)


def test_ten_fundamental_adapters_formula_pit_and_zero_denominator():
    from quant_lab.factors.jkp import FUNDAMENTAL_FORMULAS, compute_fundamental_adapter
    dates = pd.bdate_range("2024-01-02", periods=4)
    fields = {
        "book_equity": 20.0, "market_equity": 100.0, "assets": 200.0,
        "sales": 80.0, "net_income": 10.0, "operating_cash_flow": 12.0,
        "net_income_ttm": 40.0, "operating_cash_flow_ttm": 48.0,
        "gross_profit": 30.0, "interest_bearing_debt": 40.0,
        "cash_and_equivalents": 25.0, "ebit": 18.0,
    }
    inputs = {}
    for key, value in fields.items():
        frame = pd.DataFrame(value, index=dates, columns=["000001"])
        if key not in {"market_equity", "market_cap"}:
            frame.iloc[0, 0] = np.nan
        inputs[key] = frame
    inputs["point_in_time_flag"] = pd.DataFrame(
        [[False], [True], [True], [True]], index=dates, columns=["000001"])
    for name, (numerator, denominator, _) in FUNDAMENTAL_FORMULAS.items():
        result = compute_fundamental_adapter(name, inputs)
        expected = fields[numerator] / fields[denominator]
        assert result.iloc[1, 0] == pytest.approx(expected), name
        assert result.iloc[0, 0] != result.iloc[0, 0]  # no financial values before availability
    missing = dict(inputs)
    del missing["assets"]
    with pytest.raises(Exception, match="assets"):
        compute_fundamental_adapter("at_me", missing)
    bad_pit = {key: value.copy() for key, value in inputs.items()}
    bad_pit["book_equity"].iloc[0, 0] = 20
    with pytest.raises(ValueError, match="point-in-time"):
        compute_fundamental_adapter("be_me", bad_pit)


def test_beta_60m_allows_36_valid_months_without_negative_slice():
    from quant_lab.factors.jkp import _beta_60m
    dates = pd.bdate_range("2021-01-04", "2024-12-31")
    monthly_ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    ret = pd.DataFrame(0.001, index=dates, columns=["000001"])
    market = pd.Series(0.002, index=dates)
    # Alternating market returns avoid zero variance while preserving 48 months.
    for position, date in enumerate(dates):
        market.iloc[position] = 0.01 if position % 2 else -0.005
    result = _beta_60m(ret, market)
    first_public = dates[dates > monthly_ends.index[36].to_timestamp(how="end")][0]
    monthly_ret = (1 + ret).resample("ME").apply(lambda x: np.prod(x) - 1)["000001"]
    monthly_market = (1 + market).resample("ME").apply(lambda x: np.prod(x) - 1)
    xs = monthly_market.iloc[:37].to_numpy()
    ys = monthly_ret.iloc[:37].to_numpy()
    expected = np.dot(xs - xs.mean(), ys - ys.mean()) / np.dot(xs - xs.mean(), xs - xs.mean())
    assert np.isfinite(result.loc[first_public, "000001"])
    assert result.loc[first_public, "000001"] == pytest.approx(expected)


def test_seasonality_uses_source_lags_and_no_future_month():
    from quant_lab.factors.jkp import _seasonality
    dates = pd.bdate_range("2005-01-03", periods=240 * 21)
    monthly_dates = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max().to_numpy()
    # Convert monthly observations to a daily return panel only at month-ends.
    daily = pd.DataFrame(0.001, index=dates, columns=["000001"])
    positions = dates.get_indexer(pd.DatetimeIndex(monthly_dates))
    daily.iloc[positions[positions >= 0]] = 0.01
    result = _seasonality(daily, "seas_1_1an")
    assert result.notna().any().any()
    changed = daily.copy()
    changed.iloc[-1] = 0.5
    result_changed = _seasonality(changed, "seas_1_1an")
    # Latest incomplete month cannot alter already published historical values.
    common = result.index[:-22]
    np.testing.assert_allclose(result.loc[common, "000001"].to_numpy(),
                               result_changed.loc[common, "000001"].to_numpy(),
                               equal_nan=True)


def test_dimson_lead_does_not_leak_into_same_day_value():
    from quant_lab.factors.jkp import _dimson_beta
    data = _prices(45)
    market = data["close"].pct_change(fill_method=None).mean(axis=1)
    first = _dimson_beta(data["close"].pct_change(fill_method=None), market)
    changed = market.copy()
    changed.iloc[-1] += 0.2
    second = _dimson_beta(data["close"].pct_change(fill_method=None), changed)
    common = first.index[:-2]
    pd.testing.assert_frame_equal(first.loc[common], second.loc[common])
