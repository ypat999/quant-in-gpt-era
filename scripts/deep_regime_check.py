"""Two earlier out-of-window checks for the champion-like small/volume rules."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab.etf_model import execution_aligned_labels, weekly_signal_dates  # noqa: E402

OUT = ROOT / "artifacts/deep_factor_discovery"


def main():
    data = pd.read_pickle(OUT / "signal_panels.pkl")
    close, open_, amount = data["close"], data["open"], data["amount"]
    calendar = close.index
    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(open_, calendar, slots)
    cap = close * data["outstanding_share"]
    volume = data["volume"]
    size_score = -np.log(cap.replace(0, np.nan))
    surge = volume.rolling(5, min_periods=4).mean() / volume.rolling(60, min_periods=40).mean().replace(0, np.nan)
    vol20 = close.pct_change(fill_method=None).where(close.notna()).rolling(20, min_periods=15).std()
    turnover5 = data["turnover"].rolling(5, min_periods=4).mean()
    amount20 = amount.rolling(20, min_periods=15).mean()
    rows = []
    for date in [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")]:
        # Use last actual session on/before requested date that has a next-week label.
        candidates = slots[slots <= date]
        date = candidates[-1]
        actual = labels.forward.loc[date]
        eligible = ((close.loc[date] >= 1) & (amount20.loc[date] >= 20e6) & actual.notna())
        ranks_size = size_score.loc[date].rank(pct=True)
        ranks_surge = surge.loc[date].rank(pct=True)
        masks = {
            "all": eligible,
            "small30": eligible & (ranks_size >= .7),
            "surge30": eligible & (ranks_surge >= .7),
            "small_surge": eligible & (ranks_size >= .6) & (ranks_surge >= .6),
        }
        for universe, mask in masks.items():
            scores = {
                "size": size_score.loc[date],
                "surge": surge.loc[date],
                "small_surge_combo": (ranks_size + ranks_surge) / 2,
                "low_vol": -vol20.loc[date],
                "low_turnover": -turnover5.loc[date],
            }
            for factor, score in scores.items():
                for n in (5, 20, 50):
                    valid = score[mask].replace([np.inf, -np.inf], np.nan).dropna()
                    top = valid.nlargest(min(n, len(valid))).index
                    if len(top) < n:
                        continue
                    rr = actual.reindex(top)
                    rows.append({"signal": date, "universe": universe, "factor": factor,
                                 "top_n": n, "n": len(rr), "forward_open_return": rr.mean(),
                                 "median": rr.median(), "win_rate": (rr > 0).mean(),
                                 "codes": ",".join(top)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "earlier_regime_check.csv", index=False, encoding="utf-8-sig")
    print(result[(result.top_n == 20)].sort_values(["signal", "universe", "factor"])[
        ["signal", "universe", "factor", "forward_open_return", "win_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
