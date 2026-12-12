"""Three-month ETF double-return audit: ex-ante rules vs hindsight winners.

Signal at the 2026-09-10 close; first execution at the next open.  Weekly
variants then rebalance every five trading days.  The factor screen includes
both signs and is explicitly in-sample/hindsight when ranked by this window.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.backtest import LongOnlyBacktest, compute_metrics  # noqa: E402
from quant_lab.config import Settings  # noqa: E402
from quant_lab.etf_model import (  # noqa: E402
    adjust_fund_events, build_feature_panels, execution_aligned_labels,
    fit_ridge_pooled, predict_slots, weekly_signal_dates,
)
from recent_winrate_search import load_recent_panels, attach_history  # noqa: E402

OUT = ROOT / "artifacts/three_month_double"
START = pd.Timestamp("2026-09-10")
END = pd.Timestamp("2026-12-10")
ETF_CODES = [
    "510300", "512170", "512690", "512010", "159992",
    "510050", "159915", "588000", "512480", "159995",
    "159819", "562500", "512800", "159865", "518880",
    "159934", "162411", "501018", "159985", "512400",
    "510880", "515180", "512600", "159766", "512660",
]


def rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True) - 0.5


def load_data():
    recent = load_recent_panels()
    raw = attach_history(recent)
    adjusted, events = adjust_fund_events(raw["open"], raw["high"], raw["low"],
                                          raw["close"], gap_threshold=0.25)
    raw.update(adjusted)
    calendar = raw["close"].loc["2018-01-01":END].dropna(how="all").index
    calendar = pd.DatetimeIndex(calendar).sort_values().unique()
    data = {key: frame.reindex(calendar) for key, frame in raw.items()}
    events.to_csv(OUT / "etf_data_events.csv", index=False, encoding="utf-8-sig")
    return data, calendar


def simple_features(data: dict, eligible: pd.DataFrame) -> dict[str, pd.DataFrame]:
    close = data["close"].ffill()
    raw_close = data["close"]
    returns = close.pct_change(fill_method=None).where(raw_close.notna())
    amount = data["amount"]
    amount20 = amount.rolling(20, min_periods=15).mean()
    features = {
        "mom20": close / close.shift(20) - 1,
        "mom60": close / close.shift(60) - 1,
        "mom120": close / close.shift(120) - 1,
        "mom120_20": close.shift(20) / close.shift(120) - 1,
        "rev5": -(close / close.shift(5) - 1),
        "max21_low": -returns.rolling(21, min_periods=15).max(),
        "downside_vol60_low": -returns.clip(upper=0).rolling(60, min_periods=40).std(),
        "amihud20": (returns.abs() / amount.replace(0, np.nan)).rolling(20, min_periods=15).mean(),
        "vol_scaled_mom": (close.shift(20) / close.shift(120) - 1) /
                          (returns.rolling(60, min_periods=40).std() * np.sqrt(252)),
        "amount_ratio20": np.log(amount20 / amount.rolling(60, min_periods=40).mean().replace(0, np.nan)),
    }
    return {name: rank(frame.where(eligible)) for name, frame in features.items()}


def account(signal: pd.DataFrame, data: dict, calendar: pd.DatetimeIndex,
            dates: pd.DatetimeIndex, n: int, cost_multiplier: float = 1.0,
            etf_stamp: float = 0.0):
    run_calendar = calendar[calendar >= START]
    settings = Settings().backtest
    settings.initial_cash = 1_000_000
    settings.lot_size = 100
    settings.slippage_bps *= cost_multiplier
    settings.commission_rate *= cost_multiplier
    settings.min_commission *= cost_multiplier
    settings.transfer_fee_rate *= cost_multiplier
    settings.stamp_tax_rate = etf_stamp
    engine = LongOnlyBacktest(settings, n_stocks=n, rebalance_period=5, min_names=1)
    result = engine.run(signal.reindex(run_calendar), data["open"].reindex(run_calendar),
                        data["close"].reindex(run_calendar), signal_dates=dates)
    equity = result["equity"].loc[START:END]
    stats = compute_metrics(equity)
    stats["total_fees"] = float(result["trades"].fees.sum()) if not result["trades"].empty else 0.0
    stats["n_trades"] = len(result["trades"])
    stats["final_nav"] = float(equity.nav.iloc[-1])
    return stats, result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, calendar = load_data()
    if START not in calendar:
        raise RuntimeError("start date missing from calendar")
    start_i = int(calendar.get_loc(START))
    trading = calendar[start_i:]
    week_slots = weekly_signal_dates(calendar)
    # The initial 9/10 signal exits/rolls at the open after the next weekly
    # signal (9/11), so these are consecutive, non-overlapping holding periods.
    rebalance_dates = pd.DatetimeIndex([START]).union(
        week_slots[(week_slots > START) & (week_slots < END)])
    amount20 = data["amount"].rolling(20, min_periods=15).mean()
    history_count = data["close"].notna().rolling(252, min_periods=120).sum()
    eligible = ((data["close"] > 0) & (data["open"] > 0) &
                (amount20 >= 5_000_000) & (data["close"] >= 0.1) &
                (history_count >= 120))

    signals: dict[str, pd.DataFrame] = {}
    # Frozen fixed eight-feature ridge: all training labels exit by 2025-12-31.
    baseline_features = build_feature_panels(data)
    all_week_slots = weekly_signal_dates(calendar)
    all_labels = execution_aligned_labels(data["open"], calendar, all_week_slots)
    train_slots = all_week_slots[(all_week_slots >= "2018-01-01") &
                                 (all_week_slots <= "2025-12-31")]
    train_slots = train_slots[all_labels.exit_dates.reindex(train_slots) <= pd.Timestamp("2025-12-31")]
    ridge_model = fit_ridge_pooled(baseline_features, all_labels, train_slots, alpha=100.0)
    signals["frozen_ridge8"] = predict_slots(
        ridge_model, baseline_features, rebalance_dates, fill_missing=None)

    simple = simple_features(data, eligible)
    for name, frame in simple.items():
        signals[name] = frame.reindex(rebalance_dates)

    # Updated 18-factor panels from the immediately preceding win-rate audit.
    recomputed = ROOT / "artifacts/recent_winrate/recomputed"
    for path in sorted(recomputed.glob("*.csv")):
        if path.name == "events.csv":
            continue
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frame.columns = frame.columns.astype(str)
        signals[path.stem] = rank(frame).reindex(rebalance_dates)

    # Full registered factor cache: extract only signal rows to limit memory.
    cache_path = ROOT / "artifacts/etf_full_factors/etf_all_registered_merged.npz"
    if not cache_path.exists():
        cache_path = ROOT / "artifacts/etf_full_factors/etf_all_registered.npz"
    cache = np.load(cache_path, allow_pickle=True)
    cache_dates = pd.DatetimeIndex(cache["dates"])
    cache_columns = pd.Index(cache["columns"]).astype(str)
    col_pos = {c: i for i, c in enumerate(cache_columns)}
    code_order = [c for c in data["close"].columns if c in col_pos]
    cpos = np.array([col_pos[c] for c in code_order])
    date_pos = {d: i for i, d in enumerate(cache_dates)}
    for name in cache["factor_names"]:
        name = str(name)
        if name in signals:
            continue
        positions = [(d, date_pos[d]) for d in rebalance_dates if d in date_pos]
        if not positions:
            continue
        arr = cache[name]
        values = np.full((len(rebalance_dates), len(code_order)), np.nan)
        for out_i, (_, source_i) in enumerate(positions):
            values[out_i] = np.asarray(arr[source_i, cpos], dtype=float)
        frame = pd.DataFrame(values, index=[d for d, _ in positions], columns=code_order)
        signals[name] = rank(frame)
    cache.close()

    # Frozen 2026 ensemble: factors/directions selected using data before 2026.
    selection = pd.read_csv(ROOT / "artifacts/etf_full_factors/annual_factor_selection.csv")
    selected = selection[(selection.year == 2026) & (selection.selected_rank <= 30)]
    numerator = denominator = None
    for row in selected.itertuples():
        if row.factor not in signals:
            continue
        piece = signals[row.factor] * float(row.direction)
        valid = piece.notna().astype(float)
        numerator = piece.fillna(0) if numerator is None else numerator.add(piece.fillna(0), fill_value=0)
        denominator = valid if denominator is None else denominator.add(valid, fill_value=0)
    if numerator is not None:
        signals["frozen_2026_ensemble30"] = numerator / denominator.replace(0, np.nan)

    # Previously explored blends are reported as hindsight combinations.
    for path in sorted((ROOT / "artifacts/recent_winrate").glob("combo_*.csv")):
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        frame.columns = frame.columns.astype(str)
        signals["hindsight_" + path.stem] = frame.reindex(rebalance_dates)

    entry_dates = []
    exit_dates = []
    for d in rebalance_dates:
        i = int(calendar.get_loc(d))
        entry_dates.append(calendar[i + 1] if i + 1 < len(calendar) else pd.NaT)
    labels = execution_aligned_labels(data["open"], calendar, rebalance_dates)
    start_i = int(calendar.get_loc(START))
    final_close = data["close"].loc[END]
    entry_open = data["open"].loc[calendar[start_i + 1]]
    bh_asset = final_close / entry_open.where(entry_open > 0) - 1

    rows = []
    for name, frame in signals.items():
        frame = frame.reindex(columns=data["close"].columns)
        for direction in ((1, -1) if not name.startswith(("frozen_", "hindsight_")) else (1,)):
            signed = frame * direction
            for n in (1, 3, 5, 10):
                period_returns = []
                selected_codes = {}
                for d in rebalance_dates:
                    if d not in signed.index or pd.isna(labels.exit_dates.get(d, pd.NaT)):
                        continue
                    scores = signed.loc[d].dropna()
                    valid = scores.index.intersection(labels.forward.columns)
                    actual = labels.forward.loc[d]
                    valid = [c for c in valid if pd.notna(actual.get(c, np.nan))]
                    if len(valid) < 5:
                        continue
                    top = scores.loc[valid].nlargest(min(n, len(valid))).index
                    period_returns.append(float(actual.reindex(top).mean()))
                    selected_codes[d] = ",".join(top)
                weekly_compound = float(np.prod([1 + x for x in period_returns]) - 1) if period_returns else np.nan
                if START not in signed.index:
                    continue
                scores = signed.loc[START].dropna()
                valid = [c for c in scores.index if pd.notna(bh_asset.get(c, np.nan))]
                if len(valid) < 5:
                    continue
                top = scores.loc[valid].nlargest(min(n, len(valid))).index
                bh_ret = float(bh_asset.reindex(top).mean())
                rows.append({
                    "signal": name, "direction": direction, "top_n": n,
                    "buyhold_gross_return": bh_ret,
                    "weekly_completed_open_compound": weekly_compound,
                    "weekly_periods": len(period_returns),
                    "start_top_codes": ",".join(top),
                    "start_top_code_returns": json.dumps(bh_asset.reindex(top).to_dict(), default=str),
                    "classification": "frozen_ex_ante" if name.startswith("frozen_") else
                                       ("recent_hindsight_combo" if name.startswith("hindsight_") else
                                        "factor_screen_direction_tested"),
                })
    screen = pd.DataFrame(rows)
    screen.to_csv(OUT / "etf_factor_screen.csv", index=False, encoding="utf-8-sig")

    # Exact accounts for frozen models, simple ex-ante rules and the most
    # successful hindsight screens.  Avoid running hundreds of account loops.
    account_specs = {}
    for name in ("frozen_2026_ensemble30", "frozen_ridge8", "mom20", "mom60",
                 "mom120_20", "rev5", "max21_low", "downside_vol60_low", "amihud20"):
        if name in signals:
            account_specs[name] = (name, 1)
    for name in [x for x in signals if x.startswith("hindsight_")]:
        account_specs[name] = (name, 1)
    candidates = pd.concat([
        screen[(screen.classification == "factor_screen_direction_tested")]
        .nlargest(12, "buyhold_gross_return"),
        screen[(screen.classification == "factor_screen_direction_tested")]
        .nlargest(12, "weekly_completed_open_compound"),
    ]).drop_duplicates(["signal", "direction", "top_n"])
    for row in candidates.itertuples():
        key = f"best_{row.signal}_d{row.direction}"
        account_specs[key] = (row.signal, int(row.direction))

    account_rows = []
    for key, (name, direction) in account_specs.items():
        frame = signals[name] * direction
        for mode, n in (("buyhold", 1), ("buyhold", 3), ("buyhold", 5),
                        ("weekly5d", 1), ("weekly5d", 3), ("weekly5d", 5)):
            if mode == "buyhold" and n != 5 and not key.startswith(("best_", "mom", "frozen")):
                continue
            dates = pd.DatetimeIndex([START]) if mode == "buyhold" else rebalance_dates
            try:
                stats, result = account(frame, data, calendar, dates, n)
            except Exception as exc:
                account_rows.append({"strategy": key, "mode": mode, "top_n": n,
                                     "error": str(exc)})
                continue
            account_rows.append({"strategy": key, "source_signal": name,
                                 "direction": direction, "mode": mode, "top_n": n, **stats})
            safe = key.replace("/", "_")
            if key.startswith(("frozen", "mom", "hindsight", "best_")):
                result["equity"].to_csv(OUT / f"etf_equity_{safe}_{mode}_n{n}.csv",
                                        encoding="utf-8-sig")
                result["trades"].to_csv(OUT / f"etf_trades_{safe}_{mode}_n{n}.csv",
                                        index=False, encoding="utf-8-sig")

    # Equal-weight fixed ETF universe, executed at 9/11 open.
    equal_signal = pd.DataFrame(0.0, index=calendar, columns=data["close"].columns)
    equal_signal.loc[START] = 1.0
    stats, _ = account(equal_signal, data, calendar, pd.DatetimeIndex([START]), len(ETF_CODES))
    account_rows.append({"strategy": "equal_weight_25_etf", "source_signal": "equal",
                         "direction": 1, "mode": "buyhold", "top_n": 25, **stats})
    accounts = pd.DataFrame(account_rows)
    accounts.to_csv(OUT / "etf_account_results.csv", index=False, encoding="utf-8-sig")

    asset_rows = []
    for code in ETF_CODES:
        asset_rows.append({"code": code, "signal_date": START,
                           "entry_date": calendar[start_i + 1],
                           "entry_open": entry_open.get(code), "end_date": END,
                           "end_close": final_close.get(code),
                           "gross_return": bh_asset.get(code)})
    pd.DataFrame(asset_rows).sort_values("gross_return", ascending=False).to_csv(
        OUT / "etf_asset_returns.csv", index=False, encoding="utf-8-sig")

    cols = ["signal", "direction", "top_n", "buyhold_gross_return",
            "weekly_completed_open_compound", "weekly_periods", "start_top_codes"]
    print("TOP BUY/HOLD HINDSIGHT SCREEN")
    print(screen.nlargest(20, "buyhold_gross_return")[cols].to_string(index=False))
    print("\nTOP WEEKLY HINDSIGHT SCREEN")
    print(screen.nlargest(20, "weekly_completed_open_compound")[cols].to_string(index=False))
    print("\nFROZEN / BASELINE ACCOUNTS")
    if not accounts.empty:
        show = accounts[accounts.strategy.str.startswith(("frozen", "equal", "mom"))]
        print(show[["strategy", "mode", "top_n", "total_return", "max_drawdown",
                    "total_fees", "n_trades"]].to_string(index=False))
    print(f"[done] {OUT}")


if __name__ == "__main__":
    main()
