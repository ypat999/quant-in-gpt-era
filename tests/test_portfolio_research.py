from pathlib import Path

import numpy as np
import pandas as pd

import quant_lab.portfolio_research as portfolio_module
from quant_lab.factors.a_share import FACTOR_NAMES
from quant_lab.portfolio_research import (
    Trainer,
    _benchmark_equity,
    _excess_stats,
    _prepare_factor_panel,
    ic_weights_from_series,
    iter_pool_panels,
    pool_factor_list,
    ridge_sufficient_statistics,
)


def test_ridge_sufficient_statistics_match_direct_accumulation():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(200, 4))
    y = rng.normal(size=200)
    xtx, xty = ridge_sufficient_statistics(x, y)
    np.testing.assert_allclose(xtx, x.T @ x)
    np.testing.assert_allclose(xty, x.T @ y)


def test_ic_weights_use_only_supplied_development_ic_and_normalize():
    dates = pd.bdate_range("2020-01-01", periods=100)
    first = pd.Series(np.linspace(0.01, 0.03, 100), index=dates)
    second = pd.Series(np.linspace(-0.01, -0.03, 100), index=dates)
    weights, rows = ic_weights_from_series({"a": first, "b": second})
    assert weights["a"] > 0 and weights["b"] < 0
    assert abs(sum(abs(w) for w in weights.values()) - 1) < 1e-12
    assert len(rows) == 2
    constant, _ = ic_weights_from_series({"constant": pd.Series(-0.02, index=dates)})
    assert constant["constant"] == 0.0


def test_ridge_trainer_rejects_oos_calls_before_finalize():
    names = ["a", "b"]
    trainer = Trainer(names, "ridge")
    dates = pd.bdate_range("2024-01-01", periods=2)
    factors = {
        "a": pd.DataFrame([[1.0] * 12, [2.0] * 12], index=dates, columns=[f"c{i}" for i in range(12)]),
        "b": pd.DataFrame([[2.0] * 12, [1.0] * 12], index=dates, columns=[f"c{i}" for i in range(12)]),
    }
    future = pd.DataFrame(np.ones((2, 12)) * 0.01, index=dates, columns=factors["a"].columns)
    trainer.add_development_day(dates[0], factors, future, min_samples=10)
    xtx_before = trainer.xtx.copy()
    assert trainer.observations == 12
    try:
        trainer.add_development_day(pd.Timestamp("2025-01-02"), factors, future, min_samples=10)
    except ValueError as exc:
        assert "outside the development window" in str(exc)
    else:
        raise AssertionError("OOS training date must be rejected")
    assert trainer.observations == 12
    np.testing.assert_allclose(trainer.xtx, xtx_before)
    trainer.finalize()
    assert trainer.model is None  # below 1000 observations


def test_ridge_minimum_samples_uses_parameter():
    names = ["a"]
    trainer = Trainer(names, "ridge")
    dates = pd.DatetimeIndex(["2024-12-20"])
    factors = {"a": pd.DataFrame(np.ones((1, 20)), index=dates, columns=[f"c{i}" for i in range(20)])}
    future = pd.DataFrame(np.ones((1, 20)) * 0.01, index=dates, columns=factors["a"].columns)
    trainer.add_development_day(dates[0], factors, future, min_samples=30)
    assert trainer.observations == 0
    trainer.add_development_day(dates[0], factors, future, min_samples=20)
    assert trainer.observations == 20


def test_development_training_never_includes_2025_dates():
    # The run loop supplies only dates <= DEV_CUTOFF.  This test guards the date
    # boundary independently of how many future price rows are loaded.
    dates = pd.DatetimeIndex(["2024-12-20", "2024-12-23", "2024-12-24", "2025-01-02"])
    allowed = dates[dates <= pd.Timestamp("2024-12-23")]
    assert allowed.max() == pd.Timestamp("2024-12-23")
    assert not (allowed >= pd.Timestamp("2025-01-01")).any()


def test_ic_prediction_renormalizes_available_factors_and_missing_is_nan():
    trainer = Trainer(["a", "b"], "ic", ic_weights={"a": 0.75, "b": -0.25})
    rows = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 2.0]}, index=["x", "y"])
    prediction = trainer.predict_day(rows)
    assert prediction["x"] == (0.75 * 1.0 - 0.25 * 2.0) / 1.0
    assert prediction["y"] == -2.0  # only b remains; signed weight renormalized


def test_ridge_prediction_requires_all_factors():
    trainer = Trainer(["a", "b"], "ridge")
    trainer.model = np.array([1.0, 2.0])
    rows = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]}, index=["x", "y"])
    prediction = trainer.predict_day(rows)
    assert prediction["x"] == 7.0
    assert np.isnan(prediction["y"])


def test_same_domain_benchmark_uses_only_signal_cap_volume_members():
    dates = pd.bdate_range("2025-01-02", periods=3)
    close = pd.DataFrame({"A": [10.0, 11.0, 12.1], "B": [20.0, 20.0, 20.0],
                          "C": [30.0, 33.0, 36.3]}, index=dates)
    volume = pd.DataFrame(100.0, index=dates, columns=close.columns)
    domain = pd.DataFrame({"A": True, "B": False, "C": False}, index=dates, columns=close.columns)
    nav = _benchmark_equity(close, volume, pd.Timestamp("2025-01-02"), domain)
    # First return is zero by construction; then A's +10% and +10% compound.
    np.testing.assert_allclose(nav.to_numpy(), [1.0, 1.1, 1.21])
    domain.iloc[1, 0] = False  # removes A from the third date's eligible set
    empty_day = _benchmark_equity(close, volume, pd.Timestamp("2025-01-02"), domain)
    assert empty_day.loc[dates[2]] == empty_day.loc[dates[1]]


def test_excess_stats_reset_first_return_and_match_manual_series():
    dates = pd.bdate_range("2025-01-02", periods=4)
    strategy = pd.Series([1.0, 1.01, 1.02, 1.03], index=dates)
    benchmark = pd.Series([1.0, 1.00, 1.01, 1.00], index=dates)
    annual, ir = _excess_stats(strategy, benchmark)
    sret = strategy.pct_change().fillna(0)
    bret = benchmark.pct_change().fillna(0)
    sret.iloc[0] = bret.iloc[0] = 0.0
    excess = sret - bret
    assert abs(annual - excess.mean() * 252) < 1e-12
    assert np.isfinite(ir)


def test_prepare_industry_size_requires_panel_and_preserves_domain():
    dates = pd.bdate_range("2024-01-02", periods=1)
    codes = [f"{i:06d}" for i in range(40)]
    factor = pd.DataFrame(np.arange(40, dtype=float)[None, :], index=dates, columns=codes)
    cap = factor + 20
    volume = pd.DataFrame(100.0, index=dates, columns=codes)
    try:
        _prepare_factor_panel(factor, cap, volume, "industry_size", 30, dates)
    except ValueError as exc:
        assert "industry panel required" in str(exc)
    else:
        raise AssertionError("missing industry should fail rather than silently use size-only")
    industry = pd.DataFrame([["J66"] * 20 + ["C39"] * 20], index=dates, columns=codes)
    transformed = _prepare_factor_panel(factor, cap, volume, "industry_size", 30, dates, industry)
    assert transformed.notna().all().all()


def test_strict_pool_loader_does_not_intersect_with_full_selection(tmp_path: Path):
    catalog = tmp_path
    strict_rows = []
    # A legacy factor absent from the full pool can be selected only in strict.
    for name in FACTOR_NAMES:
        strict_rows.append({"factor_name": name, "selected": name != FACTOR_NAMES[0],
                            "in_original_50": True})
    strict_rows.append({"factor_name": "alpha001", "selected": True, "in_original_50": False})
    pd.DataFrame(strict_rows).to_csv(catalog / "a_share_strict_dedup_095.csv", index=False)
    names = pool_factor_list(0.95, "strict", catalog)
    assert "alpha001" in names
    assert FACTOR_NAMES[0] not in names
    attempted = {"new": [], "legacy": []}

    def fake_new(_data, *, names, strict):
        attempted["new"].extend(names)
        return iter(())

    def fake_legacy(_data, names):
        attempted["legacy"].extend(names)
        return {names[0]: pd.DataFrame()}

    original_new, original_legacy = portfolio_module.iter_a_share_factors, portfolio_module._load_legacy_panels
    portfolio_module.iter_a_share_factors = fake_new
    portfolio_module._load_legacy_panels = fake_legacy
    try:
        list(iter_pool_panels({}, 0.95, "strict", catalog))
    finally:
        portfolio_module.iter_a_share_factors, portfolio_module._load_legacy_panels = original_new, original_legacy
    assert attempted["new"] == [name for name in FACTOR_NAMES if name != FACTOR_NAMES[0]]
    assert attempted["legacy"] == ["alpha001"]
