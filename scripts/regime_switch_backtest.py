"""Market-regime detection and frozen regime-to-portfolio switching.

Regime definitions and the mapping from state to candidate portfolio are fit
on 2018-2021 only.  2022-2026 is a frozen test.  The same T-close signal and
next-open execution convention as the factor backtester is used.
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
from quant_lab.backtest import compute_metrics  # noqa: E402
from quant_lab.data.panels import normalize_code  # noqa: E402
from theme_factor_backtest import load_data, backtest, realized_trade_stats  # noqa: E402

CYCLE = ROOT / "artifacts" / "theme_factor_4y"


def market_features(index_frame: pd.DataFrame, calendar: pd.DatetimeIndex,
                    etf_close: pd.DataFrame) -> pd.DataFrame:
    close = pd.to_numeric(index_frame["close"], errors="coerce").sort_index()
    close = close.reindex(calendar).ffill()
    ret = close.pct_change(fill_method=None)
    volume = pd.to_numeric(index_frame.get("volume"), errors="coerce")
    volume = volume.reindex(calendar).ffill()
    features = pd.DataFrame(index=calendar)
    features["ret20"] = close / close.shift(20) - 1
    features["vol20"] = ret.rolling(20, min_periods=15).std() * np.sqrt(252)
    features["drawdown60"] = close / close.rolling(60, min_periods=40).max() - 1
    features["above_ma200"] = (close > close.rolling(200, min_periods=120).mean()).astype(float)
    features["volume_ratio20"] = volume / volume.rolling(20, min_periods=15).mean() - 1
    breadth = etf_close.ffill().pct_change(fill_method=None)
    features["etf_breadth20"] = (breadth > 0).rolling(20, min_periods=10).mean().mean(axis=1)
    return features


def define_regimes(features: pd.DataFrame, train: pd.DatetimeIndex) -> tuple[pd.Series, dict]:
    """Three deterministic states using train-only volatility quantiles.

    risk_off: close 60d drawdown <= -10% OR (below MA200 and 20d return < 0).
    risk_on: above MA200, positive 20d return and volatility below train q70.
    range: everything else.  Thresholds are fixed before test evaluation.
    """
    vol_threshold = float(features.loc[train, "vol20"].quantile(0.70))
    state = pd.Series("range", index=features.index, dtype=object)
    risk_on = ((features.above_ma200 > 0.5) & (features.ret20 > 0) &
               (features.vol20 <= vol_threshold))
    risk_off = ((features.drawdown60 <= -0.10) |
                ((features.above_ma200 < 0.5) & (features.ret20 < 0)))
    state[risk_on] = "risk_on"
    state[risk_off] = "risk_off"
    rules = {"vol20_train_q70": vol_threshold, "drawdown60_risk_off": -0.10,
             "definition": "risk_on=aboveMA200 & ret20>0 & vol<=q70; risk_off=dd60<=-10% or (belowMA200 & ret20<0); else range"}
    return state, rules


def load_signals(asset: str, members: pd.DataFrame, index: pd.DatetimeIndex,
                 columns: pd.Index) -> dict[str, pd.DataFrame]:
    cache = CYCLE / "cache" / f"{asset}_394.npz"
    payload = np.load(cache, allow_pickle=True)
    dates = pd.DatetimeIndex(payload["dates"])
    codes = pd.Index(payload["columns"])
    signals = {}
    for row in members.itertuples():
        name = row.factor
        raw = pd.DataFrame(payload[name], index=dates, columns=codes)
        raw = raw.reindex(index=index, columns=columns)
        signals[name] = raw.rank(axis=1, pct=True) * row.direction
    return signals


def combine(signals: dict[str, pd.DataFrame], members: pd.DataFrame) -> pd.DataFrame:
    score, count = None, None
    for name, piece in signals.items():
        valid = piece.notna()
        score = piece.fillna(0) if score is None else score.add(piece.fillna(0), fill_value=0)
        count = valid.astype(int) if count is None else count.add(valid.astype(int), fill_value=0)
    return score / count.replace(0, np.nan)


def metrics_row(result, asset, strategy, state, variant):
    m = result["test"]
    stats = realized_trade_stats(result["trades"])
    trades = result["trades"]
    return {"asset": asset, "strategy": strategy, "state": state, "variant": variant,
            **m, **stats, "n_trades": len(trades),
            "max_holdings": int(result["equity"].n_holdings.max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/regime_switch")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--end", default="2026-12-07")
    parser.add_argument("--n-stocks", type=int, default=5)
    parser.add_argument("--rebalance", type=int, default=5)
    args = parser.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    etf, stocks, _ = load_data(Path(r"d:\work\quant\stock_data\csv"),
                              ROOT / "artifacts/theme_factor_backtest/external", args.end)
    index_frame = pd.read_csv(ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
                              parse_dates=["date"]).set_index("date")
    rows, state_audit, latest = [], [], []
    all_equity = {}
    for asset, data in (("etf", etf), ("stock", stocks)):
        calendar = data["close"].index
        analysis = calendar[(calendar >= args.start) & (calendar <= args.end)]
        train = analysis[analysis <= args.train_end]
        test = analysis[analysis > args.train_end]
        features = market_features(index_frame, calendar, etf["close"])
        state, rules = define_regimes(features, train)
        rank = pd.read_csv(CYCLE / f"{asset}_train_ranking.csv")
        candidates = {
            "best_positive": rank.head(5),
            "best_negative": rank.tail(5).sort_values("train_return"),
        }
        # Add top single factors as separate candidate portfolios (one signal).
        for row in rank.head(10).itertuples():
            candidates[f"single_positive:{row.factor}"] = rank[rank.factor == row.factor]
        for row in rank.tail(10).itertuples():
            candidates[f"single_negative:{row.factor}"] = rank[rank.factor == row.factor]
        candidate_signals = {}
        for label, members in candidates.items():
            signals = load_signals(asset, members, analysis, data["close"].columns)
            candidate_signals[label] = combine(signals, members)
        # Train-period performance by state.  Simulate each candidate once on
        # train+test, then attribute its train equity returns by state.
        train_scores = {}
        for label, signal in candidate_signals.items():
            result = backtest(signal, data, analysis, train, test, args.n_stocks, args.rebalance)
            eq = result["equity"]
            train_eq = eq.loc[eq.index.intersection(train)]
            ret = train_eq.nav.pct_change().fillna(0)
            train_scores[label] = {}
            for regime in ("risk_on", "range", "risk_off"):
                mask = state.reindex(ret.index) == regime
                # Compound only returns assigned to the state; this is a score,
                # not a stand-alone portfolio equity curve.
                train_scores[label][regime] = float((1 + ret[mask]).prod() - 1)
            if label in {"best_positive", "best_negative"}:
                full = backtest(signal, data, analysis, train, test, args.n_stocks, args.rebalance)
                rows.append(metrics_row(full, asset, label, "all", "fixed"))
                all_equity[f"{asset}:{label}"] = full["equity"]
        mapping = {}
        for regime in ("risk_on", "range", "risk_off"):
            mapping[regime] = max(train_scores, key=lambda label: train_scores[label][regime])
        # Avoid frequent switching between nearly identical candidates: mapping
        # remains fixed for the whole test; only state changes over time.
        switched = pd.DataFrame(np.nan, index=analysis, columns=data["close"].columns)
        chosen_label = pd.Series("", index=analysis, dtype=object)
        for date in analysis:
            regime = state.get(date, "range")
            label = mapping[regime]
            chosen_label.loc[date] = label
            if date in candidate_signals[label].index:
                switched.loc[date] = candidate_signals[label].loc[date]
        result = backtest(switched, data, analysis, train, test, args.n_stocks, args.rebalance)
        rows.append(metrics_row(result, asset, "regime_switch", ";".join(f"{k}={v}" for k, v in mapping.items()),
                                "frozen_mapping"))
        all_equity[f"{asset}:regime_switch"] = result["equity"]
        # MA200-only variant for direct comparison.
        ma_signal = candidate_signals[mapping["risk_on"]].where(features.above_ma200.reindex(analysis) > 0.5)
        ma_result = backtest(ma_signal, data, analysis, train, test, args.n_stocks, args.rebalance)
        rows.append(metrics_row(ma_result, asset, "ma200_switch", "above=on/below=off", "preset"))
        all_equity[f"{asset}:ma200_switch"] = ma_result["equity"]
        state_audit.append({"asset": asset, **rules, "mapping": mapping,
                            "train_state_days": state.loc[train].value_counts().to_dict(),
                            "test_state_days": state.loc[test].value_counts().to_dict(),
                            "train_scores": train_scores})
        last_date = analysis[-1]
        latest.append({"asset": asset, "asof": str(last_date.date()),
                       "state": state.loc[last_date], "selected": mapping[state.loc[last_date]],
                       "ret20": features.ret20.loc[last_date], "vol20": features.vol20.loc[last_date],
                       "drawdown60": features.drawdown60.loc[last_date],
                       "above_ma200": features.above_ma200.loc[last_date]})
        print(asset, mapping, state.loc[test].value_counts().to_dict(), flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "regime_summary.csv", index=False, encoding="utf-8-sig")
    (out / "regime_mapping.json").write_text(json.dumps(state_audit, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    pd.DataFrame(latest).to_csv(out / "latest_regime.csv", index=False, encoding="utf-8-sig")
    for key, equity in all_equity.items():
        equity.to_csv(out / f"equity_{key.replace(':', '_')}.csv", encoding="utf-8-sig")
    features.to_csv(out / "market_features.csv", encoding="utf-8-sig")
    metadata = {"start": args.start, "train_end": args.train_end, "end": args.end,
                "selection": "state thresholds and per-state candidate chosen on train only; frozen mapping for test",
                "caveat": "Per-state compounded train returns are selection scores, not independent state portfolios; overlapping candidate searches remain exploratory.",
                "execution": "T-close state and factor signal; next open; 5-day calendar rebalance"}
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
