"""2018-2021 train / 2022-2026 test cycle experiment.

All applicable factors are computed, but only a bounded IC-shortlist enters
portfolio simulation.  Daily rebalance, doubled costs, yearly stability and a
fixed 200-day market filter are evaluated after the frozen train selection.
Latest rankings are observation lists, not discretionary buy instructions.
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
from theme_factor_backtest import (  # noqa: E402
    ETF_CODES, STOCK_CODES, THEMES, THEME_BY_CODE, BLOCKED_PREFIXES,
    load_data, compute_factors, family, backtest, buy_hold,
    realized_trade_stats,
)
from quant_lab.evaluation import daily_ic  # noqa: E402
from quant_lab.factors.registry import available_factor_names  # noqa: E402


def annual_returns(equity: pd.DataFrame) -> dict[str, float]:
    nav = equity.nav
    yearly = nav.resample("YE").last().dropna()
    previous = np.nan
    out = {}
    for position, (date, value) in enumerate(yearly.items()):
        year = str(date.year)
        if position == 0:
            same_year = nav[nav.index.year == date.year]
            base = same_year.iloc[0]
        else:
            base = previous
        out[year] = value / base - 1 if base and base > 0 else np.nan
        previous = value
    return out


def latest_watch(signals: dict[str, pd.DataFrame], members: pd.DataFrame,
                 asof: pd.Timestamp, n: int = 5) -> pd.DataFrame:
    score = None
    votes = {}
    for _, row in members.iterrows():
        name = row.factor
        piece = signals[name] * int(row.direction)
        score = piece if score is None else score.add(piece, fill_value=0)
        votes[name] = piece.loc[asof] if asof in piece.index else pd.Series(dtype=float)
    if score is None or asof not in score.index:
        return pd.DataFrame()
    score = score.loc[asof] / max(1, len(members))
    ranked = score.dropna().sort_values(ascending=False)
    rows = []
    for rank, (code, value) in enumerate(ranked.head(n).items(), 1):
        factor_votes = sum(bool(code in v.index and pd.notna(v.get(code))) for v in votes.values())
        rows.append({"asof": asof.strftime("%Y-%m-%d"), "code": code,
                     "theme": THEME_BY_CODE.get(code, ""), "rank": rank,
                     "composite_rank": value, "valid_factor_votes": factor_votes,
                     "factor_members": ",".join(members.factor)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="artifacts/theme_factor_4y")
    p.add_argument("--external-dir", default="artifacts/theme_factor_backtest/external")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--train-end", default="2021-12-31")
    p.add_argument("--end", default="2026-12-07")
    p.add_argument("--min-ic-days", type=int, default=120)
    p.add_argument("--shortlist", type=int, default=30)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--n-stocks", type=int, default=5)
    p.add_argument("--asset", choices=["both", "etf", "stock"], default="both")
    args = p.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    etf, stocks, audit = load_data(Path(r"d:\work\quant\stock_data\csv"),
                                   ROOT / args.external_dir, args.end)
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    names = [n for n in available_factor_names(False) if not n.startswith(BLOCKED_PREFIXES)]
    summaries, annuals, watchlists, rankings, ics, coverages = [], [], [], [], [], []
    for asset, data in (("etf", etf), ("stock", stocks)):
        if args.asset not in ("both", asset):
            continue
        calendar = data["close"].index
        analysis = calendar[(calendar >= args.start) & (calendar <= args.end)]
        train = analysis[analysis <= args.train_end]
        test = analysis[analysis > args.train_end]
        # Five-day labels whose exit crosses the train boundary are excluded
        # from train IC.  No test-period return enters factor selection.
        train_ic_dates = train[:-5] if len(train) > 5 else train
        cache = out / "cache"
        factors, errors = compute_factors(data, names, asset, cache / f"{asset}_{len(names)}.npz")
        signals, coverage_rows = {}, []
        family_map = {n: family(n) for n in factors}
        for name, raw in factors.items():
            raw = raw.reindex(analysis).replace([np.inf, -np.inf], np.nan)
            if int(raw.notna().sum().sum()) < 200:
                continue
            signals[name] = raw.rank(axis=1, pct=True)
            coverage_rows.append({"asset": asset, "factor": name, "family": family_map[name],
                                  "observations": int(raw.notna().sum().sum()),
                                  "error": errors.get(name, "")})
        future = data["close"].reindex(analysis).shift(-5) / data["close"].reindex(analysis) - 1
        ic_rows = []
        for name, signal in signals.items():
            ic = daily_ic(signal, future, min_samples=3)
            dev = ic.loc[ic.index.intersection(train_ic_dates)]
            oos = ic.loc[ic.index.intersection(test)]
            if dev.empty:
                continue
            yearly = dev.groupby(dev.index.year).mean()
            direction = 1 if dev.mean() > 0 else -1
            ic_rows.append({"asset": asset, "factor": name, "family": family_map[name],
                            "direction": direction, "train_ic_mean": dev.mean(),
                            "train_icir": dev.mean() / dev.std() if dev.std() > 1e-12 else np.nan,
                            "train_ic_days": len(dev), "train_positive_ratio": (dev > 0).mean(),
                            "train_years_same_sign": int((yearly * direction > 0).sum()),
                            "train_years": len(yearly), "test_ic_mean": oos.mean(),
                            "test_ic_days": len(oos)})
        ic_summary = pd.DataFrame(ic_rows)
        eligible = ic_summary[ic_summary.train_ic_days >= args.min_ic_days].copy()
        positive_pool = eligible.nlargest(args.shortlist, "train_ic_mean")
        negative_pool = eligible.nsmallest(args.shortlist, "train_ic_mean")
        candidates = pd.concat([positive_pool, negative_pool]).drop_duplicates("factor")
        print(f"[{asset}] covered={len(signals)} eligible={len(eligible)} "
              f"shortlist={len(candidates)} train={len(train)} test={len(test)}", flush=True)
        stored = {}
        rank_rows = []
        for pos, row in enumerate(candidates.itertuples(), 1):
            result = backtest(signals[row.factor] * row.direction, data, analysis,
                              train, test, args.n_stocks, 5)
            stored[row.factor] = result
            rank_rows.append({"asset": asset, "factor": row.factor, "family": row.family,
                              "direction": row.direction, "train_ic_mean": row.train_ic_mean,
                              "train_years_same_sign": row.train_years_same_sign,
                              "train_return": result["train"]["total_return"],
                              "train_sharpe": result["train"]["sharpe"],
                              "train_max_drawdown": result["train"]["max_drawdown"],
                              "train_trades": len(result["trades"][result["trades"].date <= train[-1]])
                              if not result["trades"].empty else 0})
            if pos % 20 == 0:
                print(f"[{asset}] train simulation {pos}/{len(candidates)}", flush=True)
        rank = pd.DataFrame(rank_rows).sort_values("train_return", ascending=False)
        rank.to_csv(out / f"{asset}_train_ranking.csv", index=False, encoding="utf-8-sig")
        positive = rank.head(args.top_k)
        negative = rank.tail(args.top_k).sort_values("train_return")
        selected = pd.concat([positive.assign(selection="positive"),
                              negative.assign(selection="negative")])
        # Base results for selected single factors, plus daily and cost2 tests.
        for row in selected.itertuples():
            base = stored[row.factor]
            for rebalance, cost_mult, suffix in ((5, 1.0, "weekly"), (1, 1.0, "daily"),
                                                 (5, 2.0, "weekly_cost2")):
                if rebalance == 5 and cost_mult == 1:
                    result = base
                else:
                    result = backtest(signals[row.factor] * row.direction, data, analysis,
                                      train, test, args.n_stocks, rebalance,
                                      cost_multiplier=cost_mult)
                m = result["test"]
                stats = realized_trade_stats(result["trades"])
                summaries.append({"asset": asset, "combo": row.factor, "factor": row.factor,
                                  "family": row.family, "selection": row.selection,
                                  "variant": suffix, "rebalance": rebalance,
                                  "cost_multiplier": cost_mult,
                                  "train_return": row.train_return, **m,
                                  **stats, "max_holdings": int(result["equity"].n_holdings.max())})
                if suffix == "weekly":
                    annual_row = {"asset": asset, "combo": row.factor,
                                  "selection": row.selection}
                    annual_row.update(annual_returns(result["equity"]))
                    annuals.append(annual_row)
                    result["equity"].to_csv(out / f"{asset}_equity_{row.factor}.csv",
                                            encoding="utf-8-sig")
                    result["trades"].to_csv(out / f"{asset}_trades_{row.factor}.csv",
                                            index=False, encoding="utf-8-sig")
        # Five-factor ensembles, weekly/daily, normal/double costs and MA200.
        benchmark = etf["close"]["510300"] if "510300" in etf["close"] else data["close"].iloc[:, 0]
        ma200 = benchmark.rolling(200, min_periods=120).mean()
        risk_on = (benchmark > ma200).reindex(analysis).fillna(False)
        for selection, members in (("positive", positive.head(5)), ("negative", negative.head(5))):
            score = None
            for row in members.itertuples():
                piece = signals[row.factor] * row.direction
                score = piece if score is None else score.add(piece, fill_value=0)
            score /= len(members)
            for rebalance, cost_mult, regime in ((5, 1.0, False), (1, 1.0, False),
                                                 (5, 2.0, False), (5, 1.0, True),
                                                 (1, 1.0, True)):
                signal = score.where(risk_on) if regime else score
                result = backtest(signal, data, analysis, train, test, args.n_stocks,
                                  rebalance, cost_multiplier=cost_mult)
                suffix = f"{'daily' if rebalance == 1 else 'weekly'}_cost{cost_mult:g}" + ("_ma200" if regime else "")
                m = result["test"]
                stats = realized_trade_stats(result["trades"])
                combo = f"combo_{selection}"
                summaries.append({"asset": asset, "combo": combo,
                                  "factor": ",".join(members.factor), "family": "ensemble",
                                  "selection": selection, "variant": suffix,
                                  "rebalance": rebalance, "cost_multiplier": cost_mult,
                                  "train_return": result["train"]["total_return"], **m,
                                  **stats, "max_holdings": int(result["equity"].n_holdings.max())})
                if suffix == "weekly_cost1":
                    annual_row = {"asset": asset, "combo": combo, "selection": selection}
                    annual_row.update(annual_returns(result["equity"]))
                    annuals.append(annual_row)
                    result["equity"].to_csv(out / f"{asset}_equity_{combo}.csv", encoding="utf-8-sig")
                    result["trades"].to_csv(out / f"{asset}_trades_{combo}.csv", index=False,
                                            encoding="utf-8-sig")
            latest = analysis[-1]
            watch = latest_watch(signals, members, latest, args.n_stocks)
            if not watch.empty:
                watch["asset"] = asset
                watch["selection"] = selection
                watch["regime_risk_on_510300"] = bool(risk_on.iloc[-1])
                latest_prices = data["close"].loc[latest]
                watch["latest_close"] = watch.code.map(latest_prices).astype(float)
                watchlists.append(watch)
        # Buy-hold theme benchmarks over test.
        for theme, spec in THEMES.items():
            codes = spec.get("etfs" if asset == "etf" else "stocks", [])
            codes = [c for c in codes if c in data["close"].columns]
            if codes:
                m = buy_hold(data, analysis, test, codes)
                benchmark_row = {"asset": asset, "combo": f"buy_hold:{theme}", "factor": "",
                                 "family": "benchmark", "selection": "benchmark",
                                 "variant": "buy_hold", "rebalance": np.nan,
                                 "cost_multiplier": 1.0, "n_trades": 0,
                                 "max_holdings": len(codes)}
                benchmark_row.update(m)
                summaries.append(benchmark_row)
        rankings.append(rank)
        ics.append(ic_summary)
        coverages.append(pd.DataFrame(coverage_rows))
        print(f"[{asset}] selected and stress tests complete", flush=True)
    if not summaries or not all(isinstance(row, dict) for row in summaries):
        raise TypeError(f"summary rows must be dictionaries, got {[type(x).__name__ for x in summaries]}")
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "long_cycle_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(annuals, ignore_index=True).to_csv(out / "annual_returns.csv", index=False,
                                                 encoding="utf-8-sig")
    pd.concat(watchlists, ignore_index=True).to_csv(out / "latest_watchlist.csv", index=False,
                                                    encoding="utf-8-sig")
    pd.concat(rankings, ignore_index=True).to_csv(out / "train_factor_ranking.csv", index=False,
                                                  encoding="utf-8-sig")
    pd.concat(ics, ignore_index=True).to_csv(out / "ic_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(coverages, ignore_index=True).to_csv(out / "factor_coverage.csv", index=False,
                                                   encoding="utf-8-sig")
    metadata = {"start": args.start, "train_end": args.train_end, "end": args.end,
                "calendar_by_asset": {a: {"train": int(((d["close"].index >= args.start) &
                                                         (d["close"].index <= args.train_end)).sum()),
                                          "test": int((d["close"].index > args.train_end).sum())}
                                       for a, d in (("etf", etf), ("stock", stocks))},
                "train_ic_label_purge_days": 5, "min_ic_days": args.min_ic_days,
                "shortlist_per_side": args.shortlist, "top_k": args.top_k,
                "selection": "2018-2021 IC shortlist then train-return top/bottom; 2022-2026 frozen test",
                "daily_note": "Daily variants are robustness checks, not re-optimized strategies.",
                "regime": "510300 close > MA200, fixed and not parameter-optimized",
                "universe_warning": "Fixed current representative symbols; not survivorship-free PIT constituents."}
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
