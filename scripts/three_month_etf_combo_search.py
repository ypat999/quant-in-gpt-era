"""Hindsight ETF factor-combination and perfect-foresight upper bounds."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.etf_model import execution_aligned_labels, weekly_signal_dates  # noqa: E402
from three_month_etf_search import (  # noqa: E402
    OUT, START, END, account, load_data, rank, simple_features,
)


def blend(panels: list[pd.DataFrame]):
    numerator = denominator = None
    for panel in panels:
        valid = panel.notna().astype(float)
        numerator = panel.fillna(0) if numerator is None else numerator.add(panel.fillna(0), fill_value=0)
        denominator = valid if denominator is None else denominator.add(valid, fill_value=0)
    return numerator / denominator.replace(0, np.nan)


def main():
    data, calendar = load_data()
    slots = weekly_signal_dates(calendar)
    dates = pd.DatetimeIndex([START]).union(slots[(slots > START) & (slots < END)])
    labels = execution_aligned_labels(data["open"], calendar, dates)
    amount = data["amount"]
    history = data["close"].notna().rolling(252, min_periods=120).sum()
    eligible = ((data["close"] > 0) & (data["open"] > 0) &
                (amount.rolling(20, min_periods=15).mean() >= 5_000_000) &
                (data["close"] >= 0.1) & (history >= 120))
    panels = simple_features(data, eligible)
    for path in sorted((ROOT / "artifacts/recent_winrate/recomputed").glob("*.csv")):
        if path.name == "events.csv":
            continue
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frame.columns = frame.columns.astype(str)
        panels[path.stem] = rank(frame)

    screen = pd.read_csv(OUT / "etf_factor_screen.csv")
    screen = screen[~screen.signal.str.startswith(("frozen_", "hindsight_"))]
    chosen = []
    for metric in ("weekly_completed_open_compound", "buyhold_gross_return"):
        top = screen.nlargest(18, metric)
        for row in top.itertuples():
            if row.signal in panels:
                chosen.append((row.signal, int(row.direction)))
    for name in ("mom20", "mom60", "mom120_20", "rev5", "max21_low",
                 "downside_vol60_low", "amihud20", "amount_ratio20"):
        if name in panels:
            chosen.append((name, 1))
            chosen.append((name, -1))
    chosen = list(dict.fromkeys(chosen))[:44]
    signed = {f"{name}:d{direction}": panels[name].reindex(dates) * direction
              for name, direction in chosen}
    print("signed candidate factors", len(signed), flush=True)

    valid_dates = [d for d in dates if pd.notna(labels.exit_dates.get(d, pd.NaT))
                   and labels.exit_dates[d] <= END]
    forward = labels.forward
    rows = []

    def evaluate(combo: tuple[str, ...], signal: pd.DataFrame, arity: int):
        for n in (1, 3, 5):
            rets = []
            for d in valid_dates:
                scores = signal.loc[d].dropna()
                actual = forward.loc[d]
                codes = [c for c in scores.index if pd.notna(actual.get(c, np.nan))]
                if len(codes) < 5:
                    continue
                top = scores.loc[codes].nlargest(min(n, len(codes))).index
                rets.append(float(actual.reindex(top).mean()))
            if not rets:
                return
            rows.append({"arity": arity, "combo": ";".join(combo), "top_n": n,
                         "periods": len(rets),
                         "gross_open_compound": float(np.prod([1 + x for x in rets]) - 1),
                         "win_rate": float(np.mean([x > 0 for x in rets])),
                         "mean_period": float(np.mean(rets))})

    for key, signal in signed.items():
        evaluate((key,), signal, 1)
    for arity in (2, 3):
        for combo in itertools.combinations(signed, arity):
            signal = blend([signed[k] for k in combo])
            evaluate(combo, signal, arity)
        print("finished arity", arity, "rows", len(rows), flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "etf_hindsight_factor_combos.csv", index=False, encoding="utf-8-sig")
    print(result.nlargest(25, "gross_open_compound").to_string(index=False))

    # Perfect weekly foresight: choose the best realized open-to-open ETF each
    # week.  This is NOT a strategy and uses future labels at signal time.
    perfect_rows = []
    perfect_signals = {}
    for n in (1, 3, 5):
        sig = pd.DataFrame(np.nan, index=dates, columns=data["close"].columns)
        rets = []
        for d in valid_dates:
            actual = forward.loc[d].dropna()
            actual = actual[actual.index.isin(panels["mom20"].columns)]
            top = actual.nlargest(min(n, len(actual)))
            rets.append(float(top.mean()))
            for rank_i, code in enumerate(top.index):
                sig.loc[d, code] = n - rank_i
            perfect_rows.append({"top_n": n, "signal_date": d,
                                 "exit_date": labels.exit_dates[d],
                                 "codes": ",".join(top.index),
                                 "period_return": float(top.mean())})
        perfect_signals[n] = sig
        gross = float(np.prod([1 + x for x in rets]) - 1)
        print("PERFECT FORESIGHT", n, "gross", gross, flush=True)
        stats, account_result = account(sig, data, calendar, dates, n)
        print("PERFECT FORESIGHT", n, "net account", stats["total_return"], flush=True)
        account_result["trades"].to_csv(OUT / f"etf_perfect_foresight_trades_n{n}.csv",
                                        index=False, encoding="utf-8-sig")
        account_result["equity"].to_csv(OUT / f"etf_perfect_foresight_equity_n{n}.csv",
                                        encoding="utf-8-sig")
        with (OUT / "etf_perfect_foresight_summary.csv").open("a", encoding="utf-8-sig") as handle:
            if n == 1:
                handle.write("top_n,gross_open_compound,net_account_return,warning\n")
            handle.write(f'{n},{gross},{stats["total_return"]},uses future returns; not executable\n')
    pd.DataFrame(perfect_rows).to_csv(OUT / "etf_perfect_foresight_periods.csv",
                                      index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
