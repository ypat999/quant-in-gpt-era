import numpy as np
import pandas as pd

from quant_lab.factors.alpha158 import alpha158_catalog, compute_alpha158


def test_alpha158_catalog_and_all_outputs():
    rows, codes = 140, 4
    dates = pd.bdate_range("2024-01-01", periods=rows)
    columns = [f"{i:06d}" for i in range(codes)]
    rng = np.random.default_rng(7)
    close = pd.DataFrame(100 + np.cumsum(rng.normal(0, 0.3, (rows, codes)), axis=0), index=dates, columns=columns)
    volume = pd.DataFrame(rng.integers(1000, 10000, (rows, codes)), index=dates, columns=columns, dtype=float)
    data = {"close": close, "open": close.shift(1).fillna(close), "high": close + 1,
            "low": close - 1, "volume": volume, "amount": close * volume}
    catalog = alpha158_catalog()
    # Fixed KunQuant default config: 9 kbar + 15 price + 5 volume + 145 rolling.
    assert len(catalog) == 174
    assert catalog["name"].nunique() == 174
    result = compute_alpha158(data)
    assert len(result) == 174
    assert set(result) == set(catalog["name"])
    assert all(frame.shape == close.shape for frame in result.values())


def test_kbar_and_roc_formula():
    dates = pd.bdate_range("2024-01-01", periods=6)
    close = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15]}, index=dates, dtype=float)
    open_ = close + 0.5
    high = close + 1
    low = close - 1
    volume = pd.DataFrame({"A": [100, 110, 120, 130, 140, 150]}, index=dates, dtype=float)
    data = {"close": close, "open": open_, "high": high, "low": low,
            "volume": volume, "amount": close * volume}
    out = compute_alpha158(data)
    assert abs(out["KMID"]["A"].iloc[-1] - (15 - 15.5) / 15.5) < 1e-12
    assert abs(out["ROC5"]["A"].iloc[-1] - 10 / 15) < 1e-12
    assert abs(out["MA5"]["A"].iloc[-1] - 13 / 15) < 1e-12
