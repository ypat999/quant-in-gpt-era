import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_lab.evaluation import daily_ic, evaluate_factors, time_split


def test_vectorized_ic_matches_scipy():
    dates = pd.date_range("2024-01-01", periods=3)
    codes = list("abcde")
    factor = pd.DataFrame(np.arange(15).reshape(3, 5), index=dates, columns=codes, dtype=float)
    future = pd.DataFrame(np.array([[5, 1, 4, 2, 3], [2, 5, 1, 4, 3], [1, 2, 3, 4, 5]]),
                          index=dates, columns=codes, dtype=float)
    factor.iloc[0, 0] = np.nan
    ic = daily_ic(factor, future, min_samples=3)
    expected = []
    for i in range(3):
        mask = factor.iloc[i].notna() & future.iloc[i].notna()
        expected.append(spearmanr(factor.iloc[i][mask], future.iloc[i][mask]).statistic)
    assert len(ic) == 3
    assert np.allclose(ic.to_numpy(), expected)


def test_evaluation_empty_and_split():
    future = pd.DataFrame({"A": [1, 2, np.nan]}, index=pd.date_range("2024-01-01", periods=3))
    summary, details = evaluate_factors({"empty": pd.DataFrame()}, future)
    assert summary.empty
    train, test = time_split(future.index, 2 / 3)
    assert len(train) == 2 and len(test) == 1
