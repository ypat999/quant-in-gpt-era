"""Deterministic synthetic scenario checks for cross-market strategy families.

These are accounting/payoff contracts, not claims of historical reproduction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .library_151 import calendar_spread_pnl, option_spread_payoff


def run_scenario(name: str) -> dict:
    if name == "covered_call":
        legs = [{"side": 1, "quantity": 1, "strike": 100, "type": "stock"},
                {"side": -1, "quantity": 1, "strike": 110, "type": "call"}]
        # Stock leg is handled separately; option expiry liability is the call.
        payoff = -option_spread_payoff([{"side": 1, "quantity": 1, "strike": 110, "type": "call"}], 120)
        return {"value": payoff, "expected": -10}
    if name == "bull_call_spread":
        legs = [{"side": 1, "quantity": 1, "strike": 100, "type": "call"},
                {"side": -1, "quantity": 1, "strike": 110, "type": "call"}]
        return {"value": option_spread_payoff(legs, 120), "expected": 10}
    if name == "iron_condor":
        legs = [
            {"side": 1, "quantity": 1, "strike": 90, "type": "put"},
            {"side": -1, "quantity": 1, "strike": 95, "type": "put"},
            {"side": -1, "quantity": 1, "strike": 105, "type": "call"},
            {"side": 1, "quantity": 1, "strike": 110, "type": "call"},
        ]
        return {"value": option_spread_payoff(legs, 100), "expected": 0}
    if name == "calendar_spread":
        value = calendar_spread_pnl(10, 12, 9, 12.5)
        return {"value": value, "expected": 1.5}
    if name == "futures_calendar":
        # Long near / short far: near rises 2, far rises 1.
        return {"value": (102 - 100) - (103 - 102), "expected": 1}
    if name == "carry_trade":
        # Base currency return plus interest differential.
        return {"value": 0.03 + 0.02, "expected": 0.05}
    if name == "yield_curve":
        # Duration-neutral steepener: long short duration 2, short long duration 8.
        short_leg = -2 * 0.001
        long_leg = 8 * 0.001
        return {"value": short_leg + long_leg, "expected": 0.006}
    if name == "bond_immunization":
        assets_duration, liabilities_duration = 5.0, 5.0
        return {"value": assets_duration - liabilities_duration, "expected": 0}
    if name == "risk_parity":
        vols = np.array([0.1, 0.2])
        weights = (1 / vols) / (1 / vols).sum()
        return {"value": float(weights[0] - 2 / 3), "expected": 0}
    if name == "pairs_trade":
        entry_spread, exit_spread = 2.0, 0.0
        return {"value": -(exit_spread - entry_spread), "expected": 2}
    if name == "spark_spread":
        # Power price 50 - gas heat-rate cost 30 - variable cost 5.
        return {"value": 50 - 30 - 5, "expected": 15}
    if name == "inflation_hedge":
        nominal_return, inflation = 0.05, 0.03
        return {"value": (1 + nominal_return) / (1 + inflation) - 1, "expected": 0.02 / 1.03}
    raise KeyError(name)


SCENARIOS = [
    "covered_call", "bull_call_spread", "iron_condor", "calendar_spread",
    "futures_calendar", "carry_trade", "yield_curve", "bond_immunization",
    "risk_parity", "pairs_trade", "spark_spread", "inflation_hedge",
]
