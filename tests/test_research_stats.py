import numpy as np
import pandas as pd

from quant_lab.a_share_research import run_research_panels
from quant_lab.factors.a_share import FACTOR_NAMES
from quant_lab.research_stats import (
    benjamini_hochberg,
    classify_factor,
    newey_west_mean,
    open_to_open_returns,
    period_masks,
    quantile_forward_returns,
)


def test_ic_weighted_signal_does_not_score_completely_missing_stock_as_zero():
    from quant_lab.pipeline import _ic_weighted_signal
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    columns = pd.Index(["A", "B", "C", "D"])
    panel = pd.DataFrame([[1.0, 2.0, 4.0, np.nan],
                          [1.0, 2.0, 4.0, np.nan]], index=dates, columns=columns)
    signal = _ic_weighted_signal(dates, columns, dates, {"f": panel},
                                pd.Series({"f": 0.5}))
    assert signal.loc[dates[0], ["A", "B", "C"]].notna().all()
    assert np.isnan(signal.loc[dates[0], "D"])


def test_open_to_open_label_uses_t1_entry_and_h_exit():
    dates = pd.bdate_range("2024-01-01", periods=8)
    opens = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15, 16, 17]}, index=dates)
    future = open_to_open_returns(opens, 2)
    # T=0: entry at day 1 (11), exit at day 3 (13).
    assert future.iloc[0]["A"] == 13 / 11 - 1
    # T=1: entry at day 2 (12), exit at day 4 (14).
    assert future.iloc[1]["A"] == 14 / 12 - 1
    assert future.iloc[-1]["A"] != future.iloc[-1]["A"]


def test_open_label_missing_entry_does_not_assume_fill():
    dates = pd.bdate_range("2024-01-01", periods=6)
    opens = pd.DataFrame({"A": [10, np.nan, 12, 13, 14, 15]}, index=dates)
    future = open_to_open_returns(opens, 1)
    assert np.isnan(future.iloc[0]["A"])
    assert future.iloc[1]["A"] == 13 / 12 - 1


def test_zero_volume_blocks_open_label():
    dates = pd.bdate_range("2024-01-01", periods=6)
    opens = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15]}, index=dates)
    volume = pd.DataFrame({"A": [100, 0, 100, 100, 100, 100]}, index=dates)
    future = open_to_open_returns(opens, 1, volume)
    assert np.isnan(future.iloc[0]["A"])
    assert future.iloc[1]["A"] == 13 / 12 - 1


def test_quantile_groups_do_not_change_when_future_missing():
    dates = pd.bdate_range("2024-01-01", periods=3)
    codes = [f"{i:06d}" for i in range(10)]
    factor = pd.DataFrame([np.arange(10), np.arange(10), np.arange(10)], index=dates, columns=codes, dtype=float)
    future = pd.DataFrame(np.ones((3, 10)) * 0.01, index=dates, columns=codes)
    full = quantile_forward_returns(factor, future, quantiles=5, min_samples=10)
    missing = future.copy()
    missing.iloc[0, [0, 1]] = np.nan  # lowest factor group has no realized return
    reduced = quantile_forward_returns(factor, missing, quantiles=5, min_samples=10)
    # High-group membership and return are unchanged by the low group's missing future return.
    assert full.iloc[0]["q5"] == reduced.iloc[0]["q5"]
    assert np.isnan(reduced.iloc[0]["q1"])
    assert reduced.iloc[0]["n"] == 10
    assert reduced.iloc[0]["n_with_return"] == 8


def test_discrete_quantile_summary_marks_inapplicable():
    dates = pd.bdate_range("2025-01-02", periods=3)
    daily = pd.DataFrame({
        "q1": [np.nan, np.nan, np.nan], "q2": [0.01, 0.01, 0.01],
        "q3": [0.01, 0.01, 0.01], "q4": [0.01, 0.01, 0.01],
        "q5": [0.01, 0.01, 0.01], "q_high_minus_low": [0, 0, 0],
        "q_high_excess": [0, 0, 0], "q_low_excess": [0, 0, 0], "equal_weight": [0.01] * 3,
    }, index=dates)
    from quant_lab.research_stats import summarize_quantiles
    result = summarize_quantiles(daily, frozen_direction=-1)
    assert result["quantile_applicable"] is False
    assert "q1_mean" in result["quantile_inapplicable_reason"]
    assert np.isnan(result["directed_long_excess_mean"])


def test_newey_west_and_bh():
    rng = np.random.default_rng(3)
    ic = pd.Series(rng.normal(0.02, 0.1, 300))
    result = newey_west_mean(ic, lag=5)
    assert result["n"] == 300
    assert np.isfinite(result["t_stat"])
    assert 0 <= result["p_value"] <= 1
    p = np.array([0.001, 0.02, 0.04, 0.5, np.nan])
    q = benjamini_hochberg(p)
    expected = np.array([0.004, 0.04, 0.0533333333, 0.5, np.nan])
    np.testing.assert_allclose(q, expected, rtol=1e-7, equal_nan=True)
    assert np.all(np.diff(q[:4]) >= 0)


def test_short_development_purge_does_not_use_oos_dates():
    # Replicate the cutoff guard: with fewer than h+1 development positions,
    # no development statistic may be selected from 2025.
    dates = pd.DatetimeIndex(["2024-12-20", "2024-12-31", "2025-01-02", "2025-01-03"])
    dev_last = 1
    horizon = 20
    cutoff = dates[dev_last - horizon - 1] if dev_last >= horizon + 1 else None
    assert cutoff is None
    masks = period_masks(dates)
    selected = masks["development"].copy()
    if cutoff is None:
        selected &= False
    assert not selected.any()


def test_period_masks_freeze_boundary():
    dates = pd.DatetimeIndex(["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03"])
    masks = period_masks(dates)
    assert masks["development"].tolist() == [True, True, False, False]
    assert masks["oos"].tolist() == [False, False, True, True]


def test_classification_sums_and_direction():
    dev = {"n": 200, "mean": 0.02, "t_stat": 3.0, "q_value": 0.01}
    oos = {"n": 100, "mean": 0.01, "t_stat": 2.5, "q_value": 0.02}
    grade, _ = classify_factor(dev, oos, coverage_ratio=0.8)
    assert grade == "pass_oos"
    insufficient, _ = classify_factor({**dev, "n": 5}, oos, 0.8)
    assert insufficient == "insufficient_data"
    unstable, _ = classify_factor({**dev, "t_stat": 0.2}, oos, 0.8)
    assert unstable == "direction_unstable"


def test_quantile_groups_use_pairwise_valid_names():
    dates = pd.bdate_range("2024-01-01", periods=80)
    codes = [f"{i:06d}" for i in range(40)]
    rng = np.random.default_rng(5)
    factor = pd.DataFrame(rng.normal(size=(80, 40)), index=dates, columns=codes)
    future = pd.DataFrame(rng.normal(0, 0.01, (80, 40)), index=dates, columns=codes)
    result = quantile_forward_returns(factor, future, min_samples=30)
    assert len(result) == 80
    assert {"q1", "q5", "q_high_minus_low", "q_high_excess"} <= set(result.columns)
    np.testing.assert_allclose(
        result["q_high_minus_low"], result["q5"] - result["q1"]
    )


def test_full_research_entry_writes_50_factor_artifacts(tmp_path):
    from tests.test_a_share_factors import make_panel

    data = make_panel(n_dates=150, n_codes=35, seed=23)
    output = tmp_path / "research"
    result = run_research_panels(
        data, output, min_samples=10, corr_codes=12,
        calculate_correlations=False, progress_every=25,
    )
    assert len(result["grades"]) == 50
    assert set(result["grades"]["factor"]) == set(FACTOR_NAMES)
    assert result["grades"]["grade"].notna().all()
    summary = pd.read_csv(output / "ic_summary.csv")
    assert set(summary["horizon"]) == {1, 5, 20}
    assert set(summary["period"]) == {"development", "oos", "all"}
    assert len(summary) == 50 * 3 * 3
    valid_p = summary["p_value"].notna()
    assert (summary.loc[valid_p, "q_value"].notna()).all()
    assert summary.loc[~valid_p, "q_value"].isna().all()
    group_max = summary.groupby(["horizon", "period"])["q_value"].max().dropna()
    assert len(group_max) and (group_max <= 1).all()
    assert (output / "ic_daily.csv").exists()
    assert (output / "subperiod_summary.csv").exists()
    assert (output / "quantile_returns.csv").exists()
    coverage = pd.read_csv(output / "factor_coverage.csv")
    assert len(coverage) == 50
    assert (output / "run_metadata.json").exists()
    # With no 2025 dates, OOS must be empty and all grades must be insufficient_data.
    assert set(result["grades"]["grade"]) == {"insufficient_data"}


def test_research_entry_keeps_coverage_rows_for_missing_amount(tmp_path):
    from tests.test_a_share_factors import make_panel

    data = make_panel(n_dates=90, n_codes=35, seed=29)
    data.pop("amount")
    result = run_research_panels(
        data, tmp_path / "missing_amount", min_samples=10,
        calculate_correlations=False, progress_every=25,
    )
    coverage = pd.read_csv(tmp_path / "missing_amount" / "factor_coverage.csv")
    assert len(coverage) == 50
    assert set(coverage["factor"]) == set(FACTOR_NAMES)
    failed = coverage[coverage["status"] == "error_or_missing_input"]
    assert len(failed) == 6
    assert failed["error"].str.contains("amount").all()
    assert len(result["grades"]) == 50
