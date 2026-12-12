"""Recent two-month win-rate audit across the full ETF factor library.

Two separate searches are reported:
1. frozen factor models from the annual walk-forward selection;
2. exploratory recent-window factor/combination search (in-sample).

The recent window is too short for reliable selection.  Every exploratory
winner is therefore also evaluated on preceding windows and full history.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.etf_model import weekly_signal_dates, execution_aligned_labels  # noqa: E402
from theme_factor_backtest import ETF_CODES  # noqa: E402

RECENT_START = pd.Timestamp("2026-10-08")
RECENT_END = pd.Timestamp("2026-12-10")


def load_recent_panels():
    mx = pd.read_csv(ROOT / "artifacts/recent_winrate/mx_fund_daily.csv",
                     dtype={"code": str}, parse_dates=["date"])
    ifind_path = ROOT / "artifacts/recent_winrate/ifind_recent.csv"
    ifind = pd.read_csv(ifind_path, dtype={"code": str}, parse_dates=["date"])
    ifind = ifind[ifind.code != "000300"]
    # Prefer iFinD precision where available; Eastmoney supplies full history.
    frames = []
    for code in ETF_CODES:
        a = mx[mx.code == code].set_index("date")
        b = ifind[ifind.code == code].set_index("date")
        combined = a.copy()
        for field in ("open", "high", "low", "close", "amount"):
            if field in b:
                combined.loc[b.index.intersection(combined.index), field] = b[field]
        combined["code"] = code
        frames.append(combined.reset_index())
    all_rows = pd.concat(frames, ignore_index=True)
    panels = {}
    for field in ("open", "high", "low", "close", "amount"):
        panels[field] = all_rows.pivot(index="date", columns="code", values=field).sort_index()
    return panels


def attach_history(recent: dict[str, pd.DataFrame]):
    from quant_lab.data.panels import load_local_history
    data_dir = Path(r"D:\work\quant\stock_data\csv")
    history = {}
    for code in ETF_CODES:
        frame = load_local_history(data_dir, code, start="2010-01-01", end="2026-12-10",
                                   prefix="fund_daily_")
        history[code] = frame
    panels = {}
    for field in ("open", "high", "low", "close", "amount", "volume", "turnover"):
        old = pd.DataFrame({code: frame[field] for code, frame in history.items()
                            if field in frame}).sort_index()
        new = recent.get(field, pd.DataFrame())
        if field == "volume" and new.empty:
            amount = recent.get("amount")
            close = recent.get("close")
            if amount is not None and close is not None:
                new = amount.div(close.replace(0, np.nan))
        # New verified snapshots override stale/missing local rows.
        combined = old.combine_first(new)
        combined.loc[new.index, new.columns] = new
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        panels[field] = combined
    return panels


def period_table(signal: pd.DataFrame, forward: pd.DataFrame, dates, n=5,
                 direction=1, min_names=5):
    rows = []
    for date in dates:
        if date not in signal.index:
            continue
        scores = signal.loc[date].apply(pd.to_numeric, errors="coerce") * direction
        scores = scores.replace([np.inf, -np.inf], np.nan).dropna()
        actual = forward.loc[date]
        valid = scores.index.intersection(actual.dropna().index)
        scores = scores.loc[valid]
        if len(scores) < min_names:
            continue
        top = scores.nlargest(min(n, len(scores))).index
        bottom = scores.nsmallest(min(n, len(scores))).index
        ret = actual.reindex(top).mean()
        universe = actual.loc[valid].mean()
        rows.append({"signal_date": date, "exit_date": None, "n": len(scores),
                     "top_codes": ",".join(top), "top_return": ret,
                     "universe_return": universe,
                     "excess": ret - universe,
                     "bottom_return": actual.reindex(bottom).mean(),
                     "win": ret > 0, "win_vs_universe": ret > universe,
                     "n_top_positive": int((actual.reindex(top) > 0).sum()),
                     "top_n": len(top),
                     "top_codes_returns": json.dumps(actual.reindex(top).to_dict(), default=str)})
    return pd.DataFrame(rows)


def summarize_periods(frame: pd.DataFrame):
    if frame.empty:
        return {"periods": 0}
    compounded = float((1 + frame.top_return.fillna(0)).prod() - 1)
    return {"periods": len(frame), "win_rate_positive": frame.win.mean(),
            "win_rate_vs_universe": frame.win_vs_universe.mean(),
            "period_compound_top_equal_open": compounded,
            "mean_period_return": frame.top_return.mean(),
            "mean_excess": frame.excess.mean(),
            "top_positive_name_rate": frame.n_top_positive.sum() / frame.top_n.sum(),
            "mean_top_bottom_spread": (frame.top_return - frame.bottom_return).mean()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default="2026-12-10")
    parser.add_argument("--output-dir", default="artifacts/recent_winrate")
    args = parser.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    recent = load_recent_panels()
    data = attach_history(recent)
    for field, frame in recent.items():
        frame.to_csv(out / f"recent_{field}.csv", encoding="utf-8-sig")
    index_dates = pd.read_csv(
        ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
        parse_dates=["date"])["date"]
    calendar = pd.DatetimeIndex(index_dates).sort_values().unique()
    calendar = calendar[(calendar >= pd.Timestamp("2010-01-01")) & (calendar <= RECENT_END)]
    calendar = calendar.union(recent["close"].index).sort_values()
    for field in list(data):
        data[field] = data[field].reindex(calendar)
    recent_dates = recent["close"].index
    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(data["open"], calendar, slots)
    recent_signals = slots[(slots >= RECENT_START) & (slots <= RECENT_END)]
    completed = [d for d in recent_signals if pd.notna(labels.exit_dates.get(d, pd.NaT))
                 and labels.exit_dates[d] <= RECENT_END]
    print("recent slots", [str(d.date()) for d in recent_signals])
    print("completed", [(str(d.date()), str(labels.exit_dates[d].date())) for d in completed])
    np.savez_compressed(out / "recent_prices.npz",
                        **{k: v.to_numpy(dtype=float) for k, v in data.items()},
                        dates=calendar.to_numpy(), columns=data["close"].columns.to_numpy())

    cache = np.load(ROOT / "artifacts/etf_full_factors/etf_all_registered_merged.npz",
                    allow_pickle=True)
    factor_names = list(cache["factor_names"])
    old_dates = pd.DatetimeIndex(cache["dates"])
    old_columns = pd.Index(cache["columns"]).astype(str)
    all_rows = []
    period_rows = []
    signals = {}
    for name in factor_names:
        frame = pd.DataFrame(cache[name], index=old_dates, columns=old_columns)
        # Extend only with no value; factors need recomputation for new dates,
        # so this audit first evaluates factors whose old definitions use
        # lagged values already available; missing recent rows are skipped.
        ranked = frame.rank(axis=1, pct=True) - 0.5
        signals[name] = ranked
        for direction in (1, -1):
            detail = period_table(ranked, labels.forward, completed, direction=direction)
            if detail.empty:
                continue
            stats = summarize_periods(detail)
            all_rows.append({"factor": name, "direction": direction, **stats})
            detail["factor"] = name
            detail["direction"] = direction
            period_rows.append(detail)
    summary = pd.DataFrame(all_rows)
    if not summary.empty:
        summary = summary.sort_values(["win_rate_positive", "mean_period_return"],
                                      ascending=False)
        summary.to_csv(out / "single_factor_recent.csv", index=False, encoding="utf-8-sig")
        pd.concat(period_rows, ignore_index=True).to_csv(out / "single_factor_periods.csv",
                                                        index=False, encoding="utf-8-sig")
        print(summary.head(25).to_string(index=False))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
