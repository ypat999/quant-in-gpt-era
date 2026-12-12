"""Combine recomputed recent candidates and test robustness out of sample."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.etf_model import execution_aligned_labels, weekly_signal_dates  # noqa: E402
from recent_winrate_search import load_recent_panels, attach_history, period_table, summarize_periods  # noqa: E402

OUT = ROOT / "artifacts/recent_winrate"
RECENT_START = pd.Timestamp("2026-10-08")
RECENT_END = pd.Timestamp("2026-12-10")


def load_data():
    recent = load_recent_panels()
    data = attach_history(recent)
    idx = pd.read_csv(ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
                      parse_dates=["date"])
    calendar = pd.DatetimeIndex(idx.date)
    calendar = calendar[(calendar >= "2010-01-01") & (calendar <= RECENT_END)]
    calendar = calendar.union(recent["close"].index).sort_values()
    return {k: v.reindex(calendar) for k, v in data.items()}, calendar


def main():
    data, calendar = load_data()
    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(data["open"], calendar, slots)
    recent = [d for d in slots if RECENT_START <= d <= RECENT_END]
    completed = [d for d in recent if pd.notna(labels.exit_dates.get(d, pd.NaT))
                 and labels.exit_dates[d] <= RECENT_END]
    factor_dirs = {
        "ash_upside_semivariance20": -1,
        "KUP2": 1, "KSFT": -1, "KSFT2": -1, "alpha060": 1,
        "beta_dimson_21d": -1, "ash_intraday_reversal_5d": 1,
        "RSV10": -1, "alpha038": 1, "alpha053": 1, "QTLD5": 1,
        "WVMA5": -1, "STD10": -1, "RESI20": -1, "CORD10": -1,
        "alpha041": 1, "MIN20": -1, "CNTN10": 1,
    }
    panels = {}
    for name, direction in factor_dirs.items():
        frame = pd.read_csv(OUT / "recomputed" / f"{name}.csv", index_col=0, parse_dates=True)
        frame.columns = frame.columns.astype(str)
        panels[name] = frame.rank(axis=1, pct=True) * direction

    # Correlation on recent completed signal dates, pair-wise complete ranks.
    corr_rows = []
    names = list(panels)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = panels[a].loc[completed].stack(future_stack=True)
            y = panels[b].loc[completed].stack(future_stack=True)
            both = pd.concat([x, y], axis=1, join="inner").dropna()
            if len(both) > 30:
                corr_rows.append({"a": a, "b": b, "corr": both.iloc[:, 0].corr(both.iloc[:, 1])})
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(OUT / "candidate_correlations.csv", index=False, encoding="utf-8-sig")

    combos = {
        "defense4": ["ash_upside_semivariance20", "STD10", "MIN20", "beta_dimson_21d"],
        "path4": ["KUP2", "KSFT", "KSFT2", "RSV10"],
        "price_volume4": ["alpha060", "alpha038", "alpha053", "ash_intraday_reversal_5d"],
        "lowcorr6": ["ash_upside_semivariance20", "KUP2", "alpha060", "WVMA5", "CORD10", "RESI20"],
        "blend8": ["ash_upside_semivariance20", "KUP2", "KSFT", "alpha060",
                   "beta_dimson_21d", "ash_intraday_reversal_5d", "RSV10", "alpha038"],
        "blend12": list(factor_dirs)[:12],
        "all18": list(factor_dirs),
    }
    rows, details = [], []
    for combo_name, members in combos.items():
        numerator = None
        denominator = None
        for name in members:
            p = panels[name]
            numerator = p.fillna(0) if numerator is None else numerator.add(p.fillna(0), fill_value=0)
            valid = p.notna().astype(int)
            denominator = valid if denominator is None else denominator.add(valid, fill_value=0)
        signal = numerator / denominator.replace(0, np.nan)
        signal.to_csv(OUT / f"combo_{combo_name}.csv", encoding="utf-8-sig")
        for n in (1, 3, 5):
            detail = period_table(signal, labels.forward, completed, n=n)
            stats = summarize_periods(detail)
            rows.append({"combo": combo_name, "members": ";".join(members), "top_n": n, **stats})
            detail["combo"] = combo_name
            detail["top_n"] = n
            details.append(detail)
        # Historical diagnostics on all completed weekly slots since 2018.
        hist_dates = slots[(slots >= "2018-01-01") & (slots < RECENT_START)]
        hist_dates = [d for d in hist_dates if pd.notna(labels.exit_dates.get(d, pd.NaT))]
        hist = period_table(signal, labels.forward, hist_dates, n=5)
        for year, group in hist.groupby(hist.signal_date.dt.year):
            rows.append({"combo": combo_name, "members": ";".join(members), "top_n": 5,
                         "history_year": year, **summarize_periods(group)})
        hist.to_csv(OUT / f"history_periods_{combo_name}.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "combination_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(details, ignore_index=True).to_csv(OUT / "combination_recent_periods.csv",
                                                index=False, encoding="utf-8-sig")
    recent_rows = summary[summary.history_year.isna()] if "history_year" in summary else summary
    print(recent_rows[["combo", "top_n", "periods", "win_rate_positive", "win_rate_vs_universe",
                       "period_compound_top_equal_open", "mean_excess"]].to_string(index=False))
    hist_rows = summary[summary.history_year.notna()] if "history_year" in summary else pd.DataFrame()
    print("\nHISTORY BY YEAR")
    print(hist_rows[["combo", "history_year", "periods", "win_rate_positive",
                     "period_compound_top_equal_open"]].to_string(index=False))


if __name__ == "__main__":
    main()
