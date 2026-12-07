"""Train fixed ETF factor combinations with annual walk-forward validation.

Example:
    $env:PYTHONPATH = "src"
    python scripts/etf_walk_forward.py --end 2026-12-04

The current 25-ETF/LOF theme pool is a fixed representative universe, not a
point-in-time complete ETF universe.  Results therefore retain selection and
survivorship bias.  Fund share-conversion gaps are adjusted approximately;
see the generated data_event_audit.csv before using results for trading.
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

from quant_lab.backtest import LongOnlyBacktest, compute_metrics  # noqa: E402
from quant_lab.config import Settings  # noqa: E402
from quant_lab.data.panels import load_local_history  # noqa: E402
from quant_lab.etf_model import (  # noqa: E402
    FEATURE_NAMES, adjust_fund_events, build_feature_panels,
    execution_aligned_labels, fit_ridge_pooled, predict_slots,
    risk_exposure, weekly_signal_dates,
)
from theme_factor_backtest import ETF_CODES, realized_trade_stats  # noqa: E402

DEFAULT_INDEX = ROOT / "artifacts/theme_factor_backtest/external/market_index.csv"


def load_etf_panels(data_dir: Path, codes: list[str], calendar: pd.DatetimeIndex,
                    end: str, start: str = "2010-01-01") -> dict[str, pd.DataFrame]:
    histories = {}
    for code in codes:
        path = data_dir / f"fund_daily_{code}.csv"
        if not path.exists():
            continue
        frame = load_local_history(data_dir, code, start=start, end=end,
                                   prefix="fund_daily_")
        if not frame.empty:
            histories[code] = frame
    panels = {}
    for field in ("open", "high", "low", "close", "volume", "amount",
                  "turnover", "outstanding_share"):
        series = {code: frame[field] for code, frame in histories.items() if field in frame}
        frame = pd.DataFrame(series).sort_index().reindex(calendar)
        panels[field] = frame.apply(pd.to_numeric, errors="coerce")
    return panels


def annual_returns(equity: pd.DataFrame) -> dict[str, float]:
    nav = equity["nav"].resample("YE").last().dropna()
    if nav.empty:
        return {}
    first_year = nav.index[0].year
    result = {}
    previous = equity["nav"].iloc[0]
    for date, value in nav.items():
        result[str(date.year)] = float(value / previous - 1)
        previous = value
    return result


def run_backtest(signal: pd.DataFrame, data: dict, dates: pd.DatetimeIndex,
                 slots: pd.DatetimeIndex, n: int, cost_multiplier: float = 1.0,
                 exposure: pd.Series | None = None) -> dict:
    settings = Settings().backtest
    settings.initial_cash = 1_000_000
    settings.lot_size = 100
    settings.slippage_bps *= cost_multiplier
    settings.commission_rate *= cost_multiplier
    settings.min_commission *= cost_multiplier
    settings.stamp_tax_rate *= cost_multiplier
    settings.transfer_fee_rate *= cost_multiplier
    result = LongOnlyBacktest(settings, n_stocks=n, rebalance_period=5, min_names=3).run(
        signal.reindex(dates), data["open"].reindex(dates), data["close"].reindex(dates),
        exposure=exposure, signal_dates=slots)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"D:\work\quant\stock_data\csv")
    parser.add_argument("--index-file", default=str(DEFAULT_INDEX))
    parser.add_argument("--output-dir", default="artifacts/etf_walk_forward")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--first-test-year", type=int, default=2022)
    parser.add_argument("--end", default="2026-12-04")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=100.0)
    args = parser.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    index_frame = pd.read_csv(args.index_file, parse_dates=["date"]).set_index("date").sort_index()
    calendar = pd.DatetimeIndex(index_frame.loc["2010-01-01":args.end].index)
    raw = load_etf_panels(Path(args.data_dir), ETF_CODES, calendar, args.end)
    adjusted, events = adjust_fund_events(raw["open"], raw["high"], raw["low"], raw["close"])
    data = {**raw, **adjusted}
    events.to_csv(out / "data_event_audit.csv", index=False, encoding="utf-8-sig")
    features = build_feature_panels(data)
    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(data["open"], calendar, slots)
    exposure, risk_features, risk_rules = risk_exposure(index_frame["close"], calendar,
                                                        args.train_end)
    start = pd.Timestamp(args.start)
    train_end = pd.Timestamp(args.train_end)
    test_slots = slots[(slots > train_end) & (slots >= start)]
    predictions = pd.DataFrame(np.nan, index=calendar, columns=data["close"].columns)
    models = []
    coefficients = []
    for year in range(args.first_test_year, calendar[-1].year + 1):
        year_slots = test_slots[test_slots.year == year]
        if year_slots.empty:
            continue
        train_dates = slots[(slots >= start) & ((slots <= train_end) | (slots.year < year))]
        # Remove labels whose exit is at/after the validation year boundary.
        cutoff = pd.Timestamp(f"{year}-01-01")
        train_dates = train_dates[labels.exit_dates.reindex(train_dates) < cutoff]
        model = fit_ridge_pooled(features, labels, train_dates, alpha=args.alpha)
        predicted = predict_slots(model, features, year_slots)
        predictions.loc[year_slots] = predicted
        models.append({"test_year": year, "train_signals": len(train_dates),
                       "train_first": str(train_dates.min().date()),
                       "train_last": str(train_dates.max().date())})
        coefficients.append({"year": year, **dict(zip(FEATURE_NAMES, model.coef_))})
        print(f"[{year}] train signals={len(train_dates)}, test={len(year_slots)}", flush=True)

    prediction_rows = []
    for date in test_slots:
        if date not in predictions.index:
            continue
        scores = predictions.loc[date].dropna().sort_values(ascending=False)
        if scores.empty:
            continue
        forward = labels.forward.loc[date]
        ranked = scores.rank(pct=True)
        actual_rank = forward.rank(pct=True)
        valid = ranked.notna() & actual_rank.notna()
        ic = ranked[valid].corr(actual_rank[valid], method="spearman") if valid.sum() >= 5 else np.nan
        top = scores.head(args.n).index
        bottom = scores.tail(args.n).index
        prediction_rows.append({
            "date": date, "exit_date": labels.exit_dates.loc[date], "ic": ic,
            "n_valid": int(valid.sum()), "top_return": forward.reindex(top).mean(),
            "bottom_return": forward.reindex(bottom).mean(),
            "universe_return": forward.mean(), "spread_top_bottom":
                forward.reindex(top).mean() - forward.reindex(bottom).mean(),
            "state": risk_features.loc[date, "state"], "exposure": exposure.loc[date],
            "top_codes": ",".join(top), "scores": json.dumps(scores.to_dict(), ensure_ascii=False),
        })
    pred_audit = pd.DataFrame(prediction_rows)
    pred_audit.to_csv(out / "prediction_audit.csv", index=False, encoding="utf-8-sig")

    signal = predictions.copy()
    # Predictions are already cross-sectional learned scores.  Missing weeks
    # remain absent rather than being forward-filled into stale orders.
    dates = calendar[(calendar >= args.start) & (calendar <= args.end)]
    test_dates = dates[dates > train_end]
    test_slots = slots.intersection(test_dates)
    results = []
    equity_frames = {}
    variants = {
        "model_long": (signal, None, 1.0),
        "model_risk_sized": (signal, exposure, 1.0),
        "model_cost2": (signal, None, 2.0),
    }
    momentum = features["mom120"]
    variants["momentum_120d"] = (momentum, None, 1.0)
    for name, (sig, exp, cost) in variants.items():
        result = run_backtest(sig, data, dates, test_slots, args.n, cost, exp)
        eq = result["equity"].loc[test_dates]
        stats = compute_metrics(eq)
        trade_stats = realized_trade_stats(result["trades"])
        annual = annual_returns(eq)
        results.append({"strategy": name, **stats, **trade_stats,
                        "n_trades": len(result["trades"]), **{f"ret_{k}": v for k, v in annual.items()}})
        equity_frames[name] = result["equity"]
        result["trades"].to_csv(out / f"trades_{name}.csv", index=False, encoding="utf-8-sig")
        eq.to_csv(out / f"equity_{name}.csv", encoding="utf-8-sig")

    # Equal-weight buy-and-hold eligible-universe proxy, rebalanced weekly.
    universe_return = labels.forward.loc[test_slots].mean(axis=1).dropna()
    results.append({"strategy": "equal_weight_etf_open_to_open",
                    "total_return": float((1 + universe_return).prod() - 1),
                    "annual_return": np.nan, "sharpe": np.nan,
                    "max_drawdown": np.nan, "n_trades": 0})
    summary = pd.DataFrame(results)
    summary.to_csv(out / "strategy_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(models).to_csv(out / "training_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefficients).to_csv(out / "model_coefficients.csv", index=False, encoding="utf-8-sig")
    risk_features.to_csv(out / "risk_features.csv", encoding="utf-8-sig")

    if not pred_audit.empty:
        ic = pred_audit.ic.dropna()
        metrics = {
            "ic_mean": float(ic.mean()), "icir": float(ic.mean() / ic.std()) if ic.std() > 0 else np.nan,
            "ic_positive_rate": float((ic > 0).mean()), "ic_weeks": int(len(ic)),
            "mean_top_open_return": float(pred_audit.top_return.mean()),
            "mean_universe_open_return": float(pred_audit.universe_return.mean()),
            "mean_top_minus_universe": float((pred_audit.top_return - pred_audit.universe_return).mean()),
            "mean_top_minus_bottom": float(pred_audit.spread_top_bottom.mean()),
            "top_win_rate_vs_universe": float((pred_audit.top_return > pred_audit.universe_return).mean()),
        }
    else:
        metrics = {}
    latest_date = slots[-1]
    latest_scores = predictions.loc[latest_date].dropna().sort_values(ascending=False) if latest_date in predictions.index else pd.Series(dtype=float)
    # If the latest week has no validation model yet, fit using all completed labels.
    if latest_scores.empty:
        train_dates = slots[(slots >= start) &
                            (labels.exit_dates.reindex(slots) <= pd.Timestamp(args.end))]
        model = fit_ridge_pooled(features, labels, train_dates, alpha=args.alpha)
        latest_scores = predict_slots(model, features, pd.DatetimeIndex([latest_date])).loc[latest_date].dropna().sort_values(ascending=False)
        latest_source = "fit_all_completed_labels_for_latest_signal"
    else:
        latest_source = f"walk_forward_{latest_date.year}"
    latest_rows = []
    for rank, (code, score) in enumerate(latest_scores.head(max(args.n, 10)).items(), 1):
        latest_rows.append({"signal_date": latest_date, "code": code, "rank": rank,
                            "score": score, "raw_close": raw["close"].loc[latest_date, code],
                            "state": risk_features.loc[latest_date, "state"],
                            "exposure_limit": exposure.loc[latest_date],
                            "execution": "next trading day open; check suspension and limit"})
    pd.DataFrame(latest_rows).to_csv(out / "latest_targets.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "start": args.start, "train_end": args.train_end, "end": args.end,
        "first_test_year": args.first_test_year, "alpha": args.alpha,
        "features": list(FEATURE_NAMES), "label": "next-week signal t to next signal next open; open-to-open",
        "universe": ETF_CODES, "universe_warning": "fixed current representative theme ETFs; not PIT complete; survivorship/selection bias",
        "fund_adjustment": "approximate large overnight open-gap event adjustment; not official total-return adjustment",
        "costs": Settings().backtest.__dict__,
        "risk_exposure_note": "state at signal close t, target gross exposure for t+1 execution; no next-day index direction prediction",
        "latest_source": latest_source, "prediction_metrics": metrics, "risk_rules": risk_rules,
        "event_count": len(events),
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    print(summary[["strategy", "total_return", "sharpe", "max_drawdown", "n_trades"]].to_string(index=False))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
