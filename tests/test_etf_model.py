import numpy as np
import pandas as pd

from quant_lab.backtest import LongOnlyBacktest
from quant_lab.config import BacktestSettings
from quant_lab.etf_model import adjust_fund_events, execution_aligned_labels, weekly_signal_dates


def test_execution_labels_use_next_open_to_next_signal_open():
    dates = pd.date_range("2024-01-01", periods=8, freq="B")
    opens = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15, 16, 17]}, index=dates)
    slots = dates[[0, 3, 6]]
    labels = execution_aligned_labels(opens, dates, slots)
    assert labels.forward.loc[dates[0], "A"] == 14 / 11 - 1
    assert labels.forward.loc[dates[3], "A"] == 17 / 14 - 1
    assert pd.isna(labels.forward.loc[dates[6], "A"])
    assert labels.exit_dates.loc[dates[0]] == dates[4]


def test_weekly_slots_keep_last_actual_trading_day():
    dates = pd.DatetimeIndex(["2024-01-03", "2024-01-04", "2024-01-05",
                              "2024-01-09", "2024-01-10"])
    slots = weekly_signal_dates(dates)
    assert list(slots) == [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-10")]


def test_fund_split_gap_adjusts_only_prior_prices():
    index = pd.date_range("2024-01-01", periods=3, freq="B")
    opens = pd.DataFrame({"A": [2.0, 1.0, 1.0]}, index=index)
    closes = pd.DataFrame({"A": [2.0, 1.0, 1.0]}, index=index)
    adjusted, audit = adjust_fund_events(opens, opens, opens, closes)
    assert len(audit) == 1
    assert audit.iloc[0]["date"] == index[1]
    assert adjusted["open"].iloc[0, 0] == 1.0
    assert adjusted["open"].iloc[1, 0] == 1.0
    assert adjusted["close"].iloc[-1, 0] == 1.0


def test_risk_exposure_is_fixed_at_signal_not_execution_day():
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    opens = pd.DataFrame({"A": [10.0, 10.0, 10.0, 10.0]}, index=dates)
    signals = pd.DataFrame({"A": [1.0, np.nan, 1.0, np.nan]}, index=dates)
    # Signal t0 says zero exposure; execution day t1 would say 100% if the
    # implementation incorrectly read same-day exposure while executing.
    exposure = pd.Series([0.0, 1.0, 0.0, 1.0], index=dates)
    settings = BacktestSettings(initial_cash=100_000, commission_rate=0,
                                min_commission=0, stamp_tax_rate=0,
                                transfer_fee_rate=0, slippage_bps=0, lot_size=1)
    result = LongOnlyBacktest(settings, n_stocks=1, min_names=1).run(
        signals, opens, opens, exposure=exposure,
        signal_dates=pd.DatetimeIndex([dates[0], dates[2]]))
    assert result["trades"].empty
    assert result["equity"]["nav"].iloc[1] == 100_000
