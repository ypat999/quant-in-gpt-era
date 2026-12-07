import numpy as np
import pandas as pd

from quant_lab.factors.alpha101 import alpha101_catalog, compute_alpha101


def panel(rows=320, codes=4):
    dates = pd.bdate_range("2023-01-02", periods=rows)
    columns = [f"{i:06d}" for i in range(codes)]
    rng = np.random.default_rng(42)
    close = pd.DataFrame(100 + np.cumsum(rng.normal(0, 0.2, (rows, codes)), axis=0), index=dates, columns=columns)
    volume = pd.DataFrame(rng.integers(1000, 10000, (rows, codes)), index=dates, columns=columns, dtype=float)
    return {
        "close": close, "open": close.shift(1).fillna(close),
        "high": close + 1, "low": close - 1, "volume": volume,
        "amount": close * volume * 100,
    }


def test_catalog_has_exactly_101_unique_items():
    catalog = alpha101_catalog()
    assert len(catalog) == 101
    assert catalog["name"].nunique() == 101
    assert catalog["name"].iloc[0] == "alpha001"
    assert catalog["name"].iloc[-1] == "alpha101"
    assert set(catalog["status"]) <= {"implemented_pandas", "blocked_definition"}


def test_all_upstream_expressions_execute():
    data = panel()
    result = compute_alpha101(data)
    assert len(result) == 82
    assert all(frame.shape == data["close"].shape for frame in result.values())
    assert all(np.isfinite(frame.to_numpy()[~np.isnan(frame.to_numpy())]).all() for frame in result.values())


def test_nullable_panels_and_zero_denominator_do_not_break_expressions():
    data = panel(80, 3)
    data["volume"] = data["volume"].astype("Int64")
    data["volume"].iloc[3:6, 1] = pd.NA
    data["amount"] = data["amount"].astype("Float64")
    data["amount"].iloc[8:11, 2] = pd.NA
    result = compute_alpha101(data, names=["alpha005", "alpha032", "alpha066"])
    assert set(result) == {"alpha005", "alpha032", "alpha066"}
    for frame in result.values():
        values = frame.to_numpy(dtype=float)
        assert not np.isinf(values[np.isfinite(values)]).any()


def test_alpha012_exact_sign_delta_case():
    dates = pd.bdate_range("2024-01-01", periods=4)
    columns = ["A"]
    close = pd.DataFrame({"A": [10, 11, 12, 11]}, index=dates)
    volume = pd.DataFrame({"A": [100, 120, 90, 130]}, index=dates)
    data = {"close": close, "open": close, "high": close + 1, "low": close - 1,
            "volume": volume, "amount": close * volume}
    out = compute_alpha101(data, names=["alpha012"])["alpha012"]["A"]
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == -1  # sign(+20) * -delta(close=+1)
    assert out.iloc[2] == 1   # sign(-30) * -delta(close=+1)
    assert out.iloc[3] == 1   # sign(+40) * -delta(close=-1)


def test_alpha001_and_101_invariants():
    data = panel(320, 4)
    result = compute_alpha101(data, names=["alpha001", "alpha101"])
    for name, frame in result.items():
        values = frame.to_numpy()
        finite = values[np.isfinite(values)]
        assert finite.size > 0
        assert np.isfinite(finite).all()
        assert frame.shape == data["close"].shape
    # Cross-sectional rank output is in [0, 1] where defined.
    assert result["alpha001"].stack().between(0, 1).all()


def test_alpha041_and_054_exact_formula_case():
    dates = pd.bdate_range("2024-01-01", periods=2)
    columns = ["A"]
    open_ = pd.DataFrame({"A": [10, 11]}, index=dates)
    high = pd.DataFrame({"A": [12, 13]}, index=dates)
    low = pd.DataFrame({"A": [9, 10]}, index=dates)
    close = pd.DataFrame({"A": [11, 12]}, index=dates)
    volume = pd.DataFrame({"A": [100, 200]}, index=dates)
    amount = pd.DataFrame({"A": [1050, 2300]}, index=dates)
    data = {"open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount}
    result = compute_alpha101(data, names=["alpha041", "alpha054"])
    expected41 = np.sqrt(13 * 10) - 11.5
    assert abs(result["alpha041"]["A"].iloc[-1] - expected41) < 1e-10
    expected54 = -((10 - 12) * 11 ** 5) / ((10 - 13) * 12 ** 5)
    assert abs(result["alpha054"]["A"].iloc[-1] - expected54) < 1e-10
