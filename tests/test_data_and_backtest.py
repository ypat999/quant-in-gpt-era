from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd

from quant_lab.backtest import LongOnlyBacktest, compute_metrics
from quant_lab.config import BacktestSettings, DataSettings, Settings
from quant_lab.data.panels import load_local_history, normalize_code, normalize_ohlcv
from quant_lab.data.stock import StockData
from quant_lab.evaluation import forward_returns, time_split


def make_settings(tmp_path) -> Settings:
    return Settings(data=DataSettings(dir=tmp_path, max_attempts=3), artifacts_dir=tmp_path)


def test_code_and_ohlcv_normalization():
    assert normalize_code("sh600519.SH") == "600519"
    raw = pd.DataFrame({
        "日期": ["2024-01-03", "2024-01-02", "2024-01-02"],
        "开盘": [11, 10, 10], "最高": [12, 11, 11], "最低": [10, 9, 9],
        "收盘": [11, 10, 10], "成交量": [100, 90, 90],
    })
    out = normalize_ohlcv(raw, "600519")
    assert list(out.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]
    assert out["code"].iloc[0] == "600519"


def test_local_only_always_filters_dates(tmp_path):
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    frame = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": 1, "high": 1,
                          "low": 1, "close": 1, "volume": 100})
    frame.to_csv(tmp_path / "daily_000001.csv", index=False, encoding="utf-8-sig")
    settings = make_settings(tmp_path)
    stock = StockData(settings=settings)
    stock.min_request_interval = timedelta(0)
    stock.last_request_time = datetime.now() - timedelta(days=1)
    out = stock.get_history_data("000001", "2020-01-02", "2020-01-02", local_only=True)
    assert len(out) == 1
    assert out.index[0] == pd.Timestamp("2020-01-02")
    direct = load_local_history(tmp_path, "000001", "2020-01-03", "2020-01-03")
    assert len(direct) == 1


def test_sina_retry_three_times_and_no_eastmoney(tmp_path, monkeypatch):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("simulated outage")

    fake_ak = SimpleNamespace(stock_zh_a_daily=fail)
    import quant_lab.data.stock as stock_module
    monkeypatch.setattr(stock_module, "ak", fake_ak)
    monkeypatch.setattr(stock_module.time, "sleep", lambda _: None)
    monkeypatch.setitem(__import__("sys").modules, "yfinance", None)
    stock = StockData(settings=make_settings(tmp_path))
    stock.min_request_interval = timedelta(0)
    stock.last_request_time = datetime.now() - timedelta(days=1)
    result = stock.get_history_data("000001", "2024-01-01", "2024-01-05")
    assert result is None
    assert len(calls) == 3
    assert not any("em" in key for key in vars(fake_ak))


def test_finance_cache_days_setting_is_used(tmp_path, monkeypatch):
    cache = pd.DataFrame([{"日期": "20240101", "净资产收益率(%)": 10}])
    cache.to_csv(tmp_path / "finance_000001.csv", index=False, encoding="utf-8-sig")
    settings = make_settings(tmp_path)
    settings.data.finance_cache_days = 0
    stock = StockData(settings=settings)
    stock._is_cache_fresh = lambda filename: (False, str(tmp_path / filename))
    calls = []

    def online(**kwargs):
        calls.append(kwargs)
        return None

    import quant_lab.data.stock as stock_module
    monkeypatch.setattr(stock_module, "ak", SimpleNamespace(stock_financial_abstract=online))
    monkeypatch.setattr(stock_module.time, "sleep", lambda _: None)
    result = stock.get_stock_report("000001")
    assert result is not None  # stale cache fallback
    assert len(calls) == 3


def test_finance_failure_marker_uses_cache_without_retry(tmp_path):
    cache = pd.DataFrame([{"日期": "20240101", "净资产收益率(%)": 10}])
    cache.to_csv(tmp_path / "finance_000001.csv", index=False, encoding="utf-8-sig")
    (tmp_path / "finance_000001.csv.fail").write_text("recent", encoding="utf-8")
    stock = StockData(settings=make_settings(tmp_path))
    stock.verbose_output = False
    result = stock.get_stock_report("000001")
    assert result is not None
    assert result[0]["日期"] == "20240101"


def test_next_open_execution_hand_case():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["A"]
    opens = pd.DataFrame([[10], [10], [11], [12]], index=dates, columns=codes, dtype=float)
    closes = pd.DataFrame([[10], [11], [12], [13]], index=dates, columns=codes, dtype=float)
    signals = pd.DataFrame([[1], [np.nan], [np.nan], [np.nan]], index=dates, columns=codes)
    settings = BacktestSettings(initial_cash=1000, commission_rate=0, min_commission=0,
                                stamp_tax_rate=0, transfer_fee_rate=0, slippage_bps=0, lot_size=1)
    result = LongOnlyBacktest(settings, n_stocks=1, min_names=1).run(signals, opens, closes)
    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["date"] == dates[1]
    assert trades.iloc[0]["side"] == "BUY"
    assert trades.iloc[0]["shares"] == 100
    assert result["equity"]["nav"].iloc[0] == 1000
    assert result["equity"]["nav"].iloc[1] == 1100
    assert result["equity"]["nav"].iloc[-1] == 1300
    metrics = compute_metrics(result["equity"])
    assert metrics["days"] == 3
    assert np.isfinite(metrics["total_return"])


def test_rebalance_slots_follow_full_calendar_when_signals_missing():
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    codes = ["A", "B"]
    opens = pd.DataFrame(10.0, index=dates, columns=codes)
    closes = pd.DataFrame(10.0, index=dates, columns=codes)
    signals = pd.DataFrame(np.nan, index=dates, columns=codes)
    # Slots are dates[0], dates[5], dates[10]. Only the latter has enough names.
    signals.iloc[10] = [2.0, 1.0]
    settings = BacktestSettings(initial_cash=200000, commission_rate=0, min_commission=0,
                                stamp_tax_rate=0, transfer_fee_rate=0, slippage_bps=0, lot_size=100)
    result = LongOnlyBacktest(settings, n_stocks=1, rebalance_period=5, min_names=2).run(signals, opens, closes)
    buys = result["trades"].query("side == 'BUY'")
    assert len(buys) == 1
    assert buys.iloc[0]["date"] == dates[11]


def test_suspended_open_delays_order():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    opens = pd.DataFrame({"A": [10, np.nan, 10, 10]}, index=dates)
    closes = pd.DataFrame({"A": [10, 10, 11, 11]}, index=dates)
    signals = pd.DataFrame({"A": [1, np.nan, np.nan, np.nan]}, index=dates)
    settings = BacktestSettings(commission_rate=0, min_commission=0, stamp_tax_rate=0,
                                transfer_fee_rate=0, slippage_bps=0, lot_size=1)
    result = LongOnlyBacktest(settings, n_stocks=1, min_names=1).run(signals, opens, closes)
    assert result["trades"].iloc[0]["date"] == dates[2]


def test_partial_suspension_preserves_quota_and_pending_order():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    codes = ["A", "B", "C"]
    opens = pd.DataFrame({
        "A": [10, 10, 10, 10, 10],
        "B": [20, np.nan, np.nan, 20, 20],
        "C": [10, 10, 10, 10, 10],
    }, index=dates)
    closes = opens.fillna(20)
    signals = pd.DataFrame(0.0, index=dates, columns=codes)
    signals.iloc[0] = [3, 2, 1]
    settings = BacktestSettings(initial_cash=300000, commission_rate=0, min_commission=0,
                                stamp_tax_rate=0, transfer_fee_rate=0, slippage_bps=0, lot_size=100)
    result = LongOnlyBacktest(settings, n_stocks=3, min_names=1).run(signals, opens, closes)
    buys = result["trades"].query("side == 'BUY'")
    day1 = buys[buys["date"] == dates[1]].set_index("code")
    assert "A" in day1.index and "C" in day1.index and "B" not in day1.index
    assert day1.loc["A", "value"] < 110000
    assert day1.loc["C", "value"] < 110000
    b_buys = buys[buys["code"] == "B"]
    assert not b_buys.empty
    assert b_buys.iloc[0]["date"] == dates[3]
    assert result["equity"]["cash"].min() >= -1e-8


def test_multi_day_suspension_does_not_sell_completed_targets():
    dates = pd.date_range("2024-01-01", periods=7, freq="D")
    codes = ["A", "B", "C"]
    opens = pd.DataFrame({
        "A": [10, 10, 10, 10, 10, 10, 10],
        "B": [20, np.nan, np.nan, np.nan, 20, 20, 20],
        "C": [10, 10, 10, 10, 10, 10, 10],
    }, index=dates)
    closes = opens.fillna(20)
    signals = pd.DataFrame(0.0, index=dates, columns=codes)
    signals.iloc[0] = [3, 2, 1]
    settings = BacktestSettings(initial_cash=300000, commission_rate=0, min_commission=0,
                                stamp_tax_rate=0, transfer_fee_rate=0, slippage_bps=0, lot_size=100)
    result = LongOnlyBacktest(settings, n_stocks=3, min_names=1).run(signals, opens, closes)
    trades = result["trades"]
    a_sells = trades[(trades.code == "A") & (trades.side == "SELL")]
    c_sells = trades[(trades.code == "C") & (trades.side == "SELL")]
    assert a_sells.empty and c_sells.empty
    assert trades[(trades.code == "A") & (trades.side == "BUY")].iloc[0]["shares"] == 10000
    assert trades[(trades.code == "C") & (trades.side == "BUY")].iloc[0]["shares"] == 10000
    b_buys = trades[(trades.code == "B") & (trades.side == "BUY")]
    assert b_buys.iloc[0]["date"] == dates[4]
    assert b_buys.iloc[0]["shares"] == 5000
    assert result["equity"]["cash"].min() >= -1e-8


def test_close_execution_setting_is_used():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    opens = pd.DataFrame({"A": [10, 10, 10, 10]}, index=dates)
    closes = pd.DataFrame({"A": [10, 11, 12, 13]}, index=dates)
    signals = pd.DataFrame({"A": [1, np.nan, np.nan, np.nan]}, index=dates)
    settings = BacktestSettings(initial_cash=1000, execution_price="close", commission_rate=0,
                                min_commission=0, stamp_tax_rate=0, transfer_fee_rate=0,
                                slippage_bps=0, lot_size=1)
    result = LongOnlyBacktest(settings, n_stocks=1, min_names=1).run(signals, opens, closes)
    assert result["trades"].iloc[0]["price"] == 11


def test_stale_cache_local_only_still_filters(tmp_path):
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": 1, "high": 1, "low": 1,
                  "close": 1, "volume": 100}).to_csv(tmp_path / "daily_000001.csv", index=False)
    settings = make_settings(tmp_path)
    stock = StockData(settings=settings)
    # Force the stale-cache branch regardless of file mtime.
    stock._is_cache_fresh = lambda filename: (False, str(tmp_path / filename))
    out = stock.get_history_data("000001", "2020-01-02", "2020-01-02", local_only=True)
    assert len(out) == 1
    assert out.index[0] == pd.Timestamp("2020-01-02")


def test_forward_return_and_purge_split():
    close = pd.DataFrame({"A": [10, 11, 12, 13]}, index=pd.date_range("2024-01-01", periods=4))
    future = forward_returns(close, 2)
    assert future.iloc[0, 0] == pytest_approx(0.2)
    assert np.isnan(future.iloc[-1, 0])
    train, test = time_split(close.index, 0.5)
    assert list(train) == list(close.index[:2])
    assert list(test) == list(close.index[2:])


def pytest_approx(value, tol=1e-12):
    class Approx:
        def __eq__(self, other):
            return abs(other - value) <= tol
    return Approx()
