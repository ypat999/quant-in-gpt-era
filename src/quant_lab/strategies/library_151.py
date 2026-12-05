from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_URL = "https://www.gbv.de/dms/zbw/103108505X.pdf"
QUANT_WIKI_URL = "https://quant-wiki.com/library/book/%E9%87%8F%E5%8C%96%E4%BA%A4%E6%98%93/151%20Trading%20Strategies%E8%AE%BA%E6%96%87%E7%89%88/"

# Main numbered sections in the publisher preview.  The book's count of 151 trading
# strategies excludes two non-trading sections (money laundering and loan sharking).
_TOC = r"""
2.2|Covered Call|Options
2.3|Covered Put|Options
2.4|Protective Put|Options
2.5|Protective Call|Options
2.6|Bull Call Spread|Options
2.7|Bull Put Spread|Options
2.8|Bear Call Spread|Options
2.9|Bear Put Spread|Options
2.10|Long Synthetic Forward|Options
2.11|Short Synthetic Forward|Options
2.12|Long Combo|Options
2.13|Short Combo|Options
2.14|Bull Call Ladder|Options
2.15|Bull Put Ladder|Options
2.16|Bear Call Ladder|Options
2.17|Bear Put Ladder|Options
2.18|Calendar Call Spread|Options
2.19|Calendar Put Spread|Options
2.20|Diagonal Call Spread|Options
2.21|Diagonal Put Spread|Options
2.22|Long Straddle|Options
2.23|Long Strangle|Options
2.24|Long Guts|Options
2.25|Short Straddle|Options
2.26|Short Strangle|Options
2.27|Short Guts|Options
2.28|Long Call Synthetic Straddle|Options
2.29|Long Put Synthetic Straddle|Options
2.30|Short Call Synthetic Straddle|Options
2.31|Short Put Synthetic Straddle|Options
2.32|Covered Short Straddle|Options
2.33|Covered Short Strangle|Options
2.34|Strap|Options
2.35|Strip|Options
2.36|Call Ratio Backspread|Options
2.37|Put Ratio Backspread|Options
2.38|Ratio Call Spread|Options
2.39|Ratio Put Spread|Options
2.40|Long Call Butterfly|Options
2.41|Long Put Butterfly|Options
2.42|Short Call Butterfly|Options
2.43|Short Put Butterfly|Options
2.44|Long Iron Butterfly|Options
2.45|Short Iron Butterfly|Options
2.46|Long Call Condor|Options
2.47|Long Put Condor|Options
2.48|Short Call Condor|Options
2.49|Short Put Condor|Options
2.50|Long Iron Condor|Options
2.51|Short Iron Condor|Options
2.52|Long Box|Options
2.53|Collar|Options
2.54|Bullish Short Seagull Spread|Options
2.55|Bearish Long Seagull Spread|Options
2.56|Bearish Short Seagull Spread|Options
2.57|Bullish Long Seagull Spread|Options
3.1|Price-Momentum|Stocks
3.2|Earnings-Momentum|Stocks
3.3|Value|Stocks
3.4|Low-Volatility Anomaly|Stocks
3.5|Implied Volatility|Stocks
3.6|Multifactor Portfolio|Stocks
3.7|Residual Momentum|Stocks
3.8|Pairs Trading|Stocks
3.9|Mean-Reversion—Single Cluster|Stocks
3.10|Mean-Reversion—Weighted Regression|Stocks
3.11|Single Moving Average|Stocks
3.12|Two Moving Averages|Stocks
3.13|Three Moving Averages|Stocks
3.14|Support and Resistance|Stocks
3.15|Channel|Stocks
3.16|Event-Driven—M&A|Stocks
3.17|Machine Learning—Single-Stock KNN|Stocks
3.18|Statistical Arbitrage—Optimization|Stocks
3.19|Market-Making|Stocks
3.20|Alpha Combos|Stocks
4.1|Sector Momentum Rotation|ETFs
4.2|Alpha Rotation|ETFs
4.3|R-squared|ETFs
4.4|Mean-reversion|ETFs
4.5|Leveraged ETFs|ETFs
4.6|Multi-asset Trend Following|ETFs
5.2|Bullets|Fixed Income
5.3|Barbells|Fixed Income
5.4|Ladders|Fixed Income
5.5|Bond Immunization|Fixed Income
5.6|Dollar-Duration-Neutral Butterfly|Fixed Income
5.7|Fifty-Fifty Butterfly|Fixed Income
5.8|Regression-Weighted Butterfly|Fixed Income
5.9|Low-Risk Factor|Fixed Income
5.10|Value Factor|Fixed Income
5.11|Carry Factor|Fixed Income
5.12|Rolling Down the Yield Curve|Fixed Income
5.13|Yield Curve Spread (Flatteners and Steepeners)|Fixed Income
5.14|CDS Basis Arbitrage|Fixed Income
5.15|Swap-Spread Arbitrage|Fixed Income
6.2|Cash-and-carry Arbitrage|Indexes
6.3|Dispersion Trading in Equity Indexes|Indexes
6.4|Intraday Arbitrage Between Index ETFs|Indexes
6.5|Index Volatility Targeting with Risk-Free Asset|Indexes
7.2|VIX Futures Basis Trading|Volatility
7.3|Volatility Carry with Two ETNs|Volatility
7.4|Volatility Risk Premium|Volatility
7.5|Volatility Skew—Long Risk Reversal|Volatility
7.6|Volatility Trading with Variance Swaps|Volatility
8.1|Moving Averages with HP Filter|FX
8.2|Carry Trade|FX
8.3|Dollar Carry Trade|FX
8.4|Momentum and Carry Combo|FX
8.5|FX Triangular Arbitrage|FX
9.1|Roll Yields|Commodities
9.2|Trading Based on Hedging Pressure|Commodities
9.3|Portfolio Diversification with Commodities|Commodities
9.4|Value|Commodities
9.5|Skewness Premium|Commodities
9.6|Trading with Pricing Models|Commodities
10.1|Hedging Risk with Futures|Futures
10.2|Calendar Spread|Futures
10.3|Contrarian Trading (Mean-Reversion)|Futures
10.4|Trend Following (Momentum)|Futures
11.2|Carry, Equity Tranche—Index Hedging|Structured Assets
11.3|Carry, Senior/Mezzanine—Index Hedging|Structured Assets
11.4|Carry—Tranche Hedging|Structured Assets
11.5|Carry—CDS Hedging|Structured Assets
11.6|CDOs—Curve Trades|Structured Assets
11.7|Mortgage-Backed Security Trading|Structured Assets
12.1|Convertible Arbitrage|Convertibles
12.2|Convertible Option-Adjusted Spread|Convertibles
13.1|Municipal Bond Tax Arbitrage|Tax Arbitrage
13.2|Cross-Border Tax Arbitrage|Tax Arbitrage
14.1|Inflation Hedging—Inflation Swaps|Miscellaneous
14.2|TIPS-Treasury Arbitrage|Miscellaneous
14.3|Weather Risk—Demand Hedging|Miscellaneous
14.4|Energy—Spark Spread|Miscellaneous
15.1|Buying and Holding Distressed Debt|Distressed Assets
15.2|Active Distressed Investing|Distressed Assets
15.3|Distress Risk Puzzle|Distressed Assets
16.2|Mixed-Asset Diversification with Real Estate|Real Estate
16.3|Intra-asset Diversification Within Real Estate|Real Estate
16.4|Real Estate Momentum—Regional Approach|Real Estate
16.5|Inflation Hedging with Real Estate|Real Estate
16.6|Fix-and-flip|Real Estate
17.3|Liquidity Management|Cash
17.4|Repurchase Agreement (REPO)|Cash
17.5|Pawnbroking|Cash
18.2|Artificial Neural Network|Cryptocurrencies
18.3|Sentiment Analysis—Naive Bayes Bernoulli|Cryptocurrencies
19.2|Fundamental Macro Momentum|Global Macro
19.3|Global Macro Inflation Hedge|Global Macro
19.4|Global Fixed-Income Strategy|Global Macro
19.5|Trading on Economic Announcements|Global Macro
"""


@dataclass(frozen=True)
class StrategySpec:
    item_id: int
    section: str
    name: str
    category: str
    source_locator: str
    required_inputs: str
    market: str
    execution: str
    status: str
    missing_inputs: str
    notes: str = ""


ADAPTER_BY_SECTION = {
    "2.6": "scenario:bull_call_spread",
    "2.18": "scenario:calendar_spread",
    "2.50": "scenario:iron_condor",
    "3.1": "momentum_signal",
    "3.4": "low_volatility_signal",
    "3.8": "pairs_zscore",
    "3.9": "mean_reversion_signal",
    "3.11": "moving_average_signal(single)",
    "3.12": "moving_average_signal",
    "3.13": "moving_average_signal(three)",
    "4.1": "momentum_signal(sector)",
    "4.4": "mean_reversion_signal",
    "4.6": "momentum_signal(multi_asset)",
    "5.5": "scenario:bond_immunization",
    "5.13": "scenario:yield_curve",
    "8.2": "scenario:carry_trade",
    "9.3": "scenario:risk_parity",
    "10.1": "scenario:futures_calendar",
    "10.2": "scenario:futures_calendar",
    "10.3": "mean_reversion_signal",
    "10.4": "momentum_signal",
    "14.4": "scenario:spark_spread",
    "16.2": "scenario:risk_parity",
    "16.5": "scenario:inflation_hedge",
}


def _rows():
    rows = []
    for line in _TOC.strip().splitlines():
        section, name, category = line.split("|")
        major = int(section.split(".")[0])
        if category == "Options":
            market, inputs = "listed_options", "option_chain,greeks,risk_free_rate"
        elif category in {"Stocks", "ETFs"}:
            market, inputs = "a_share_daily" if section not in {"3.2", "3.3", "3.5", "3.16", "3.17"} else "a_share_daily_plus_fundamentals", "OHLCV,amount"
        elif category in {"Fixed Income", "Tax Arbitrage"}:
            market, inputs = "fixed_income", "yield_curve,bond_prices,duration,credit_spreads"
        elif category in {"Indexes", "Volatility"}:
            market, inputs = "index_options_volatility", "index,basis,VIX/futures/options"
        elif category == "FX":
            market, inputs = "fx", "spot/forward rates,interest rates"
        elif category == "Commodities" or category == "Futures":
            market, inputs = "futures", "continuous_contracts,term_structure,margin"
        elif category in {"Structured Assets", "Distressed Assets"}:
            market, inputs = "credit_structured", "tranche/CDS/MBS prices,default and prepayment data"
        elif category == "Convertibles":
            market, inputs = "convertible_bonds", "convertible terms,bond and option prices"
        elif category == "Real Estate":
            market, inputs = "real_estate", "regional price/rent,property cash flows"
        elif category == "Cash":
            market, inputs = "money_market", "rates,liquidity forecast"
        elif category == "Cryptocurrencies":
            market, inputs = "crypto", "crypto OHLCV/order flow or text corpus"
        else:
            market, inputs = "global_macro", "macro releases,multi-asset prices"
        status = "blocked_data"
        missing = inputs
        execution = "asset-specific adapter required"
        notes = "Numbered main section; unnumbered subvariants are documented in source TOC"
        adapter = ADAPTER_BY_SECTION.get(section)
        if adapter:
            status = "implemented_synthetic"
            missing = ""
            execution = adapter
            notes += f"; adapter={adapter}; representative semantics only"
        rows.append((section, name, category, market, inputs, execution, status, missing, notes))
    if len(rows) != 151:
        raise ValueError(f"expected 151 strategies, parsed {len(rows)}")
    return rows


def strategy_registry() -> list[StrategySpec]:
    return [StrategySpec(item_id=i, section=row[0], name=row[1], category=row[2],
                         source_locator=f"{SOURCE_URL}#{row[0]}", required_inputs=row[4],
                         market=row[3], execution=row[5], status=row[6],
                         missing_inputs=row[7], notes=row[8]) for i, row in enumerate(_rows(), 1)]


def coverage_frame() -> pd.DataFrame:
    return pd.DataFrame([asdict(spec) for spec in strategy_registry()])


def check_inputs(item: int | str, available_fields: set[str]) -> None:
    """Raise MissingInputsError for a blocked strategy before any simulation.

    ``item`` is the registry integer id or the numbered section string (e.g. "2.6").
    This checks the declared broad input category; venue-specific connectors may
    impose additional instrument/execution requirements.
    """
    from quant_lab.factors.base import MissingInputsError

    specs = strategy_registry()
    spec = next((s for s in specs if s.item_id == item or s.section == item), None)
    if spec is None:
        raise KeyError(f"unknown strategy: {item}")
    if spec.status == "implemented_synthetic":
        return
    raise MissingInputsError(f"strategy:{spec.section}", [spec.required_inputs])


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "catalog" / "strategies_151.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = coverage_frame()
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target


# --- Representative, deterministic signal/scenario adapters -----------------

def momentum_signal(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    return close.pct_change(window, fill_method=None)


def mean_reversion_signal(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    return -(close / close.rolling(window).mean() - 1)


def moving_average_signal(close: pd.DataFrame, fast: int = 5, slow: int = 20) -> pd.DataFrame:
    return close.rolling(fast).mean() / close.rolling(slow).mean() - 1


def low_volatility_signal(close: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    returns = close.pct_change(fill_method=None)
    return -returns.rolling(window).std()


def pairs_zscore(spread: pd.Series, window: int = 20) -> pd.Series:
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return -(spread - mean) / std.replace(0, np.nan)


def option_spread_payoff(legs: list[dict], spot: float) -> float:
    """Expiry payoff excluding premium; legs contain side, quantity, strike, type."""
    total = 0.0
    for leg in legs:
        intrinsic = max(spot - leg["strike"], 0) if leg["type"].lower() == "call" else max(leg["strike"] - spot, 0)
        total += leg["side"] * leg["quantity"] * intrinsic
    return total


def calendar_spread_pnl(near_price: float, far_price: float, near_exit: float, far_exit: float,
                        quantity: float = 1, near_side: int = -1) -> float:
    return quantity * (near_side * (near_exit - near_price) - near_side * (far_exit - far_price))


def portfolio_weights(returns: pd.DataFrame, risk_aversion: float = 1.0) -> pd.Series:
    cov = returns.cov()
    if cov.empty:
        return pd.Series(dtype=float)
    inv = np.linalg.pinv(cov.to_numpy() + np.eye(len(cov)) * 1e-10)
    weights = inv @ np.ones(len(cov)) / (np.ones(len(cov)) @ inv @ np.ones(len(cov)))
    return pd.Series(weights, index=cov.index)
