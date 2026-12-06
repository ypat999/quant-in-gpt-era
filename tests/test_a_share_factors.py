import json

import numpy as np
import pandas as pd
import pytest

from quant_lab.factors.a_share import (
    FACTOR_NAMES,
    FACTOR_SPECS,
    THEME_COUNTS,
    a_share_catalog,
    compute_a_share_50,
    validate_definitions,
)


def make_panel(n_dates=130, n_codes=8, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    returns = rng.normal(0.0004, 0.012, (n_dates, n_codes))
    close = pd.DataFrame(10 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=codes)
    open_ = close.shift(1).fillna(close) * np.exp(rng.normal(0, 0.003, close.shape))
    high = np.maximum(close, open_) * (1 + rng.uniform(0, 0.01, close.shape))
    low = np.minimum(close, open_) * (1 - rng.uniform(0, 0.01, close.shape))
    volume = pd.DataFrame(rng.lognormal(14, 0.4, close.shape), index=dates, columns=codes)
    amount = close * volume
    return {
        "close": close, "open": open_, "high": high, "low": low,
        "volume": volume, "amount": amount,
    }


def test_exactly_50_traceable_and_nonduplicate_definitions():
    validate_definitions()
    frame = a_share_catalog()
    assert len(frame) == 50
    assert frame["name"].nunique() == 50
    assert frame["formula"].str.len().gt(0).all()
    assert frame["source_ids"].str.len().gt(0).all()
    assert frame["required_inputs"].str.len().gt(0).all()
    assert frame["theme"].value_counts().to_dict() == THEME_COUNTS
    old_names = set()
    for path in ("catalog/alpha101.csv", "catalog/alpha158.csv", "catalog/jkp_153.csv"):
        old_names.update(pd.read_csv(path)["name"].astype(str))
    assert not (set(frame["name"]) & old_names)
    sources = json.loads((__import__("pathlib").Path(__file__).resolve().parents[1] /
                          "catalog/a_share_sources.json").read_text(encoding="utf-8"))
    source_ids = {row["id"] for row in sources["sources"]}
    used = {item for value in frame["source_ids"] for item in value.split(",")}
    assert len(sources["sources"]) >= 8
    assert len([s for s in sources["sources"] if s["source_tier"].startswith("P0")]) >= 4
    assert used <= source_ids


def test_all_factors_shape_finite_and_safe_with_zero_volume():
    data = make_panel()
    data["volume"].iloc[25, 0] = 0.0
    data["high"].iloc[30, 1] = data["low"].iloc[30, 1]
    result = compute_a_share_50(data, strict=True)
    assert set(result) == set(FACTOR_NAMES)
    for name, panel in result.items():
        assert panel.shape == data["close"].shape, name
        assert panel.index.equals(data["close"].index), name
        assert panel.columns.equals(data["close"].columns), name
        assert not np.isinf(panel.to_numpy()).any(), name


def test_missing_amount_diagnostics_and_other_factors_continue():
    data = make_panel(90)
    data.pop("amount")
    errors = {}
    with pytest.warns(RuntimeWarning):
        result = compute_a_share_50(data, errors=errors)
    amount_names = {
        name for name, spec in FACTOR_SPECS.items() if "amount" in spec.required_inputs
    }
    assert amount_names
    assert set(errors) == amount_names
    assert all("amount" in message for message in errors.values())
    assert not (set(result) & amount_names)
    assert set(result) == set(FACTOR_NAMES) - amount_names
    with pytest.raises(Exception, match="amount"):
        compute_a_share_50(data, ["ash_signed_amount_flow20"], strict=True)


def test_independent_numeric_formulas():
    data = make_panel(90, 3)
    c, o, h, low, v, amount = (data[k] for k in ("close", "open", "high", "low", "volume", "amount"))
    prev_c = c.shift(1)
    r = c / prev_c - 1
    on = np.log(o / prev_c)
    intraday = np.log(c / o)
    result = compute_a_share_50(data, [
        "ash_overnight_reversal_5d", "ash_intraday_reversal_5d",
        "ash_downside_semivariance20", "ash_parkinson_vol20",
        "ash_path_efficiency20", "ash_close_location20",
        "ash_close_location_change5_20", "ash_true_range_expansion_5_60",
        "ash_amount_concentration20",
    ], strict=True)

    expected = {
        "ash_overnight_reversal_5d": -on.rolling(5, min_periods=5).sum(),
        "ash_intraday_reversal_5d": -intraday.rolling(5, min_periods=5).sum(),
        "ash_downside_semivariance20": r.clip(upper=0).pow(2).rolling(20, min_periods=10).mean(),
        "ash_parkinson_vol20": np.sqrt(
            np.log(h / low).pow(2).rolling(20, min_periods=10).mean() / (4 * np.log(2))
        ),
        "ash_path_efficiency20": (c / c.shift(20) - 1).abs() / r.abs().rolling(20, min_periods=20).sum(),
        "ash_close_location20": ((2 * c - h - low) / (h - low).replace(0, np.nan)).rolling(20, min_periods=10).mean(),
        "ash_close_location_change5_20": (
            ((2 * c - h - low) / (h - low).replace(0, np.nan)).rolling(5, min_periods=5).mean()
            - ((2 * c - h - low) / (h - low).replace(0, np.nan)).rolling(20, min_periods=10).mean()
        ),
        "ash_amount_concentration20": (amount ** 2).rolling(20, min_periods=20).sum() / amount.rolling(20, min_periods=20).sum() ** 2,
    }
    tr = pd.DataFrame(
        np.maximum.reduce([
            (h - low).to_numpy(), (h - prev_c).abs().to_numpy(), (low - prev_c).abs().to_numpy()
        ]), index=c.index, columns=c.columns,
    ) / prev_c
    expected["ash_true_range_expansion_5_60"] = tr.rolling(5, min_periods=5).mean() / tr.rolling(60, min_periods=30).mean()
    for name, want in expected.items():
        got = result[name]
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=1e-8, atol=1e-10, equal_nan=True, err_msg=name)


def test_limit_counts_respect_board_thresholds():
    data = make_panel(40, 4)
    codes = ["000001", "300001", "302001", "688001"]
    for field in ("close", "open", "high", "low", "volume", "amount"):
        data[field].columns = codes
    close = data["close"]
    # Replace returns with exact target limit moves at the final date.
    previous = close.iloc[-2]
    close.iloc[-1] = previous * np.array([1.10, 1.20, 1.20, 1.20])
    data["close"] = close
    result = compute_a_share_50(data, ["ash_limit_up_count20", "ash_limit_down_count20"], strict=True)
    up = result["ash_limit_up_count20"].iloc[-1]
    assert up["000001"] == 1
    assert up["300001"] == 1
    assert up["302001"] == 1
    assert up["688001"] == 1


def test_future_mutation_does_not_change_history():
    data = make_panel(130, 5)
    cut = 90
    baseline = compute_a_share_50(data, strict=True)
    changed = {key: value.copy() for key, value in data.items()}
    rng = np.random.default_rng(99)
    for field in changed:
        values = changed[field].iloc[cut + 1:].to_numpy()
        changed[field].iloc[cut + 1:] = values * rng.uniform(0.8, 1.2, values.shape)
    changed_close = changed["close"]
    changed["high"] = np.maximum(changed["high"], changed_close)
    changed["low"] = np.minimum(changed["low"], changed_close)
    after = compute_a_share_50(changed, strict=True)
    for name in FACTOR_NAMES:
        np.testing.assert_allclose(
            baseline[name].iloc[:cut + 1].to_numpy(),
            after[name].iloc[:cut + 1].to_numpy(),
            rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=name,
        )
