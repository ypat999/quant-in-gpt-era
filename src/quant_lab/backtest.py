from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
import pandas as pd

from .config import BacktestSettings


class LongOnlyBacktest:
    """Event-driven equal-weight long-only simulator with next-open execution."""

    def __init__(self, settings: BacktestSettings | None = None, n_stocks: int = 10,
                 rebalance_period: int = 5, min_names: int = 2):
        self.settings = settings or BacktestSettings()
        if self.settings.execution_price not in {"open", "close"}:
            raise ValueError("execution_price must be 'open' or 'close'")
        self.n_stocks = int(n_stocks)
        self.rebalance_period = max(1, int(rebalance_period))
        self.min_names = max(1, int(min_names))
        self.trades: list[dict] = []

    def _fees(self, side: str, value: float) -> float:
        s = self.settings
        commission = max(s.min_commission, value * s.commission_rate) if value > 0 else 0.0
        stamp = value * s.stamp_tax_rate if side == "SELL" else 0.0
        transfer = value * s.transfer_fee_rate
        return commission + stamp + transfer

    def run(self, signals: pd.DataFrame, open_prices: pd.DataFrame,
            close_prices: pd.DataFrame, exposure: pd.Series | None = None,
            signal_dates: pd.DatetimeIndex | None = None) -> dict[str, pd.DataFrame]:
        dates = close_prices.index.sort_values()
        if len(dates) < 3:
            raise ValueError("at least three trading dates are required")
        signals = signals.reindex(dates)
        open_prices = open_prices.reindex(dates)
        close_prices = close_prices.reindex(dates)
        all_codes = close_prices.columns
        cash = float(self.settings.initial_cash)
        shares = pd.Series(0.0, index=all_codes)
        last_close = pd.Series(np.nan, index=all_codes)
        target_codes: list[str] = []
        target_quantities: dict[str, float] = {}
        sell_review_done: set[str] = set()
        plan_active = False
        target_value: float | None = None
        target_exposure = 1.0
        rows = []
        holdings_rows = []
        previous_nav = cash
        # Calendar-based rebalance slots: sparse signals skip a slot rather than
        # silently compressing the interval between otherwise eligible dates.
        selected_signal_dates = (dates[::self.rebalance_period] if signal_dates is None
                                 else pd.DatetimeIndex(signal_dates).intersection(dates))
        signal_set = set(selected_signal_dates)
        exposure_by_date = (exposure.reindex(dates).ffill().fillna(1.0)
                            if exposure is not None else pd.Series(1.0, index=dates))
        self.trades = []

        for i, date in enumerate(dates):
            opens = open_prices.loc[date].reindex(all_codes)
            closes = close_prices.loc[date].reindex(all_codes)
            execution_prices = opens if self.settings.execution_price == "open" else closes
            executable_price = execution_prices.where(execution_prices > 0)

            if plan_active and target_codes and i > 0:
                target_set = set(target_codes)
                if target_value is None:
                    raw_equity = cash + float((shares * executable_price.fillna(last_close).fillna(0)).sum())
                    target_value = (raw_equity * target_exposure /
                                    max(1, len(target_codes)))
                slippage = self.settings.slippage_bps / 10_000.0

                # Sell positions absent from the target or above their fixed quota.
                for code in list(shares[shares > 0].index):
                    price = executable_price.get(code, np.nan)
                    if not np.isfinite(price):
                        continue
                    if code in target_set and code in sell_review_done:
                        continue
                    execution_price = price * (1 - slippage)
                    desired_shares = 0
                    if code in target_set:
                        if code not in target_quantities:
                            target_quantities[code] = np.floor(
                                target_value / (price * (1 + slippage)) / self.settings.lot_size
                            ) * self.settings.lot_size
                        desired_shares = target_quantities[code]
                    sell_shares = max(0.0, shares[code] - desired_shares)
                    if desired_shares == 0:
                        sell_shares = shares[code]  # odd lots may be liquidated in full
                    else:
                        sell_shares = np.floor(sell_shares / self.settings.lot_size) * self.settings.lot_size
                    if sell_shares <= 0:
                        continue
                    value = sell_shares * execution_price
                    fees = self._fees("SELL", value)
                    if value - fees < 0:
                        continue
                    shares[code] -= sell_shares
                    cash += value - fees
                    self.trades.append({"date": date, "code": code, "side": "SELL",
                                        "shares": sell_shares, "price": execution_price,
                                        "value": value, "fees": fees})
                    if code in target_set:
                        sell_review_done.add(code)

                for code in target_codes:
                    if target_value is not None and target_value <= 0:
                        target_quantities[code] = 0.0
                        continue
                    price = executable_price.get(code, np.nan)
                    if not np.isfinite(price) or price <= 0:
                        continue
                    execution_price = price * (1 + slippage)
                    if code not in target_quantities:
                        target_quantities[code] = np.floor(
                            target_value / execution_price / self.settings.lot_size
                        ) * self.settings.lot_size
                    desired = target_quantities[code]
                    buy_shares = max(0.0, desired - shares[code])
                    buy_shares = np.floor(buy_shares / self.settings.lot_size) * self.settings.lot_size
                    while buy_shares > 0:
                        value = buy_shares * execution_price
                        fees = self._fees("BUY", value)
                        if value + fees <= cash + 1e-8:
                            break
                        buy_shares -= self.settings.lot_size
                    if buy_shares <= 0:
                        if shares[code] < desired:
                            # Cash constrained after sells; do not retry every day forever.
                            target_quantities[code] = float(shares[code])
                        continue
                    value = buy_shares * execution_price
                    fees = self._fees("BUY", value)
                    shares[code] += buy_shares
                    cash -= value + fees
                    self.trades.append({"date": date, "code": code, "side": "BUY",
                                        "shares": buy_shares, "price": execution_price,
                                        "value": value, "fees": fees})
                unfinished = False
                for code in all_codes:
                    quantity = float(shares.get(code, 0))
                    if code not in target_set:
                        if quantity > 0:
                            unfinished = True
                        continue
                    if code not in target_quantities:
                        unfinished = True  # awaiting first executable quote
                    elif quantity + 1e-8 < target_quantities[code]:
                        unfinished = True
                plan_active = unfinished
                if not plan_active:
                    target_value = None

            valid_close = closes.where(closes > 0)
            last_close = valid_close.fillna(last_close)
            nav = cash + float((shares * last_close.fillna(0)).sum())
            returns = nav / previous_nav - 1 if previous_nav > 0 else np.nan
            day_trades = [trade for trade in self.trades if trade["date"] == date]
            traded_value = float(sum(trade["value"] for trade in day_trades))
            traded_fees = float(sum(trade["fees"] for trade in day_trades))
            previous_nav = nav
            invested = float((shares * last_close.fillna(0)).sum())
            rows.append({"date": date, "nav": nav, "return": returns, "cash": cash,
                         "market_value": invested, "gross_exposure": invested / nav if nav else np.nan,
                         "turnover": traded_value / nav if nav else np.nan,
                         "fees": traded_fees, "n_holdings": int((shares > 0).sum())})
            held = shares[shares > 0]
            for code, quantity in held.items():
                holdings_rows.append({"date": date, "code": code, "shares": quantity,
                                      "close": last_close.get(code, np.nan),
                                      "market_value": quantity * last_close.get(code, np.nan)})

            if date in signal_set and i + 1 < len(dates):
                cross = signals.loc[date].replace([np.inf, -np.inf], np.nan).dropna()
                cross = cross[cross.index.isin(all_codes)]
                if len(cross) >= self.min_names:
                    target_codes = cross.nlargest(min(self.n_stocks, len(cross))).index.tolist()
                    target_quantities = {}
                    sell_review_done = set()
                    raw_equity = cash + float((shares * closes.fillna(last_close).fillna(0)).sum())
                    target_value = (raw_equity * float(exposure_by_date.get(date, 1.0)) /
                                    len(target_codes))
                    # Keep the signal-close exposure fixed while delayed orders
                    # complete; execution-day features would be look-ahead.
                    target_exposure = float(exposure_by_date.get(date, 1.0))
                    plan_active = True

        equity = pd.DataFrame(rows).set_index("date")
        holdings = pd.DataFrame(holdings_rows)
        trades = pd.DataFrame(self.trades)
        if not trades.empty:
            trades["date"] = pd.to_datetime(trades["date"])
        return {"equity": equity, "holdings": holdings, "trades": trades}


def compute_metrics(equity: pd.DataFrame) -> dict[str, float | int]:
    if equity.empty or len(equity) < 2:
        return {"total_return": np.nan, "annual_return": np.nan, "annual_volatility": np.nan,
                "sharpe": np.nan, "max_drawdown": np.nan, "win_rate": np.nan, "days": 0}
    nav = equity["nav"].replace([np.inf, -np.inf], np.nan).dropna()
    rets = nav.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(rets) == 0 or nav.iloc[0] <= 0:
        return {"total_return": np.nan, "annual_return": np.nan, "annual_volatility": np.nan,
                "sharpe": np.nan, "max_drawdown": np.nan, "win_rate": np.nan, "days": 0}
    total = nav.iloc[-1] / nav.iloc[0] - 1
    years = len(rets) / 252
    annual = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    vol = rets.std() * np.sqrt(252)
    sharpe = annual / vol if np.isfinite(vol) and vol > 1e-12 else np.nan
    dd = (nav.cummax() - nav) / nav.cummax()
    return {"total_return": total, "annual_return": annual, "annual_volatility": vol,
            "sharpe": sharpe, "max_drawdown": dd.max(), "win_rate": (rets > 0).mean(),
            "days": len(rets)}
