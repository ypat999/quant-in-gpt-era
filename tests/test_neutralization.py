import numpy as np
import pandas as pd

from quant_lab.neutralization import (
    common_universe_mask,
    estimate_log_float_mcap,
    neutralize_industry_size_rows,
    neutralize_size_cross_section,
    neutralize_size_rows,
    standardize_cross_section,
    standardize_rows,
)


def test_estimated_mcap_uses_unadjusted_vwap_and_blocks_bad_inputs():
    dates = pd.bdate_range("2024-01-01", periods=2)
    codes = ["A", "B"]
    close = pd.DataFrame([[10.0, 20.0], [10.0, 20.0]], index=dates, columns=codes)
    amount = pd.DataFrame([[1000.0, 0.0], [2000.0, 3000.0]], index=dates, columns=codes)
    volume = pd.DataFrame([[100.0, 100.0], [200.0, 0.0]], index=dates, columns=codes)
    shares = pd.DataFrame([[50.0, 80.0], [50.0, 80.0]], index=dates, columns=codes)
    data = {"close": close, "amount": amount, "volume": volume, "outstanding_share": shares}
    size = estimate_log_float_mcap(data)
    assert size.iloc[0]["A"] == np.log(10 * 50)
    assert np.isnan(size.iloc[0]["B"])  # zero amount
    assert size.iloc[1]["A"] == np.log(10 * 50)
    assert np.isnan(size.iloc[1]["B"])  # zero volume


def test_size_residual_is_orthogonal_to_log_mcap_and_standardized():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2024-01-01", periods=2)
    codes = [f"{i:06d}" for i in range(80)]
    log_cap = pd.DataFrame(rng.normal(20, 1.5, (2, 80)), index=dates, columns=codes)
    true_beta = 0.7
    factor = 1.2 + true_beta * log_cap + pd.DataFrame(rng.normal(0, 0.2, (2, 80)), index=dates, columns=codes)
    residual, diagnostics = neutralize_size_cross_section(factor, log_cap, min_samples=30, standardize=False)
    for date in dates:
        valid = residual.loc[date].notna()
        x = log_cap.loc[date, valid].to_numpy()
        y = residual.loc[date, valid].to_numpy()
        assert abs(np.cov(x, y, ddof=0)[0, 1]) < 1e-10
        assert abs(y.mean()) < 1e-10
    assert np.allclose(diagnostics.beta, true_beta, atol=0.05)
    standardized, _ = neutralize_size_cross_section(factor, log_cap, min_samples=30)
    assert abs(standardized.loc[dates[0]].mean()) < 1e-10


def test_raw_and_neutral_share_common_valid_universe():
    dates = pd.bdate_range("2024-01-01", periods=1)
    factor = pd.DataFrame([[1.0, 2.0, np.nan, 4.0]], index=dates, columns=list("ABCD"))
    cap = pd.DataFrame([[20.0, 21.0, 22.0, np.nan]], index=dates, columns=list("ABCD"))
    volume = pd.DataFrame([[100.0, 0.0, 100.0, 100.0]], index=dates, columns=list("ABCD"))
    mask = common_universe_mask(factor, cap, volume)
    assert mask.loc[dates[0]].tolist() == [True, False, False, False]


def test_vectorized_rows_match_single_date_implementation():
    rng = np.random.default_rng(14)
    dates = pd.bdate_range("2024-01-01", periods=4)
    codes = [f"{i:06d}" for i in range(50)]
    cap = pd.DataFrame(rng.normal(20, 1, (4, 50)), index=dates, columns=codes)
    factor = cap * 0.4 + pd.DataFrame(rng.normal(0, 1, (4, 50)), index=dates, columns=codes)
    factor.iloc[1, 0] = np.nan
    expected, _ = neutralize_size_cross_section(factor, cap, min_samples=30, standardize=False)
    actual = neutralize_size_rows(factor, cap, min_samples=30)
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)
    expected_z = factor.apply(standardize_cross_section, axis=1, result_type="broadcast")
    actual_z = standardize_rows(factor, min_samples=30)
    np.testing.assert_allclose(actual_z.to_numpy(), expected_z.to_numpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_industry_size_neutralization_removes_industry_and_size_effects():
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2024-01-02", periods=1)
    codes = [f"{i:06d}" for i in range(90)]
    cap = pd.DataFrame(rng.normal(20, 1, (1, 90)), index=dates, columns=codes)
    groups = np.array(["J66"] * 30 + ["C39"] * 30 + ["UNKNOWN"] * 30)
    industry = pd.DataFrame([groups], index=dates, columns=codes)
    industry.iloc[0, -1] = np.nan
    industry_effect = np.array([0.8] * 30 + [-0.4] * 30 + [0.0] * 30)
    factor = 0.6 * cap + pd.DataFrame(industry_effect[None, :], index=dates, columns=codes)
    residual = neutralize_industry_size_rows(factor, cap, industry, min_samples=30)
    frame = pd.DataFrame({"r": residual.iloc[0], "x": cap.iloc[0], "g": groups})
    assert frame.r.notna().all()
    assert abs(np.cov(frame.r, frame.x)[0, 1]) < 1e-8
    for _, part in frame.groupby("g"):
        assert abs(part.r.mean()) < 1e-8


def test_standardize_requires_minimum_samples_and_handles_constant():
    values = pd.Series([1.0, 2.0, 3.0])
    assert standardize_cross_section(values, min_samples=10).isna().all()
    constant = standardize_cross_section(pd.Series([2.0] * 20), min_samples=10)
    assert (constant == 0).all()
