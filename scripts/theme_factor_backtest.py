"""Popular theme universes with all locally applicable factors.

ETF and stock pools are evaluated separately so cross-sectional directions are
not shared across unlike assets.  Factor selection uses train-period returns;
the final portion is untouched out-of-sample reporting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.backtest import LongOnlyBacktest, compute_metrics  # noqa: E402
from quant_lab.config import Settings  # noqa: E402
from quant_lab.data.external import load_external_panels  # noqa: E402
from quant_lab.data.industry import (  # noqa: E402
    align_industry_to_trading_dates, normalize_industry_snapshots,
)
from quant_lab.data.panels import load_local_history, normalize_code  # noqa: E402
from quant_lab.evaluation import daily_ic  # noqa: E402
from quant_lab.factors.registry import available_factor_names, compute_named_factors  # noqa: E402

THEMES = {
    "broad_index": {"etfs": ["510300", "510050", "159915", "588000"]},
    "ai_semis_robot": {"etfs": ["512480", "159995", "159819", "562500"],
                       "stocks": ["300750", "002594", "688981", "002371"]},
    "banks": {"etfs": ["512800"], "stocks": ["600036", "000001", "601398"]},
    "white_horse": {"stocks": ["600519", "000858", "601318", "000333", "300760"]},
    "medicine": {"etfs": ["512170", "512010", "159992"], "stocks": ["600276"]},
    "pig_cycle": {"etfs": ["159865"], "stocks": ["002714", "300498", "000876"]},
    "gold": {"etfs": ["518880", "159934"], "stocks": ["600547"]},
    "oil_commodities": {"etfs": ["162411", "501018", "159985", "512400"], "stocks": ["601857"]},
    "dividend": {"etfs": ["510880", "515180"]},
    "consumption_travel": {"etfs": ["512690", "512600", "159766"]},
    "defense": {"etfs": ["512660"]},
}
ETF_CODES = sorted({c for s in THEMES.values() for c in s.get("etfs", [])})
STOCK_CODES = sorted({c for s in THEMES.values() for c in s.get("stocks", [])})
THEME_BY_CODE = {c: theme for theme, s in THEMES.items()
                 for c in s.get("etfs", []) + s.get("stocks", [])}
BLOCKED_PREFIXES = (
    "anu_holder", "anu_lhb", "anu_block", "anu_insider", "anu_lockup", "anu_inst",
    "anu_margin", "anu_short", "anu_northbound", "anu_theme", "anu_penalty",
    "anu_inquiry", "anu_risk", "anu_futures", "anu_monetary", "anu_credit",
    "anu_policy", "anu_first_seal", "anu_limit_reopen", "anu_close_seal",
    "anu_tail", "anu_small_order", "anu_large_order", "anu_order_size",
    "anu_retail_attention",
)


def load_asset(data_dir: Path, codes: list[str], prefix: str, end: str):
    histories, audit = {}, {}
    for raw in codes:
        code = normalize_code(raw)
        path = data_dir / f"{prefix}{code}.csv"
        if not path.exists():
            audit[code] = {"status": "missing"}
            continue
        raw_frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        df = load_local_history(data_dir, code, start="2016-01-01", end=end, prefix=prefix)
        if df.empty:
            audit[code] = {"status": "empty"}
            continue
        histories[code] = df
        audit[code] = {"status": "ok", "raw_rows": len(raw_frame),
                       "unique_rows_in_cache": int(len(df)),
                       "duplicate_dates_removed": int(raw_frame["date"].nunique() and
                                                      len(raw_frame) - raw_frame["date"].nunique()),
                       "first": str(df.index.min().date()), "last": str(df.index.max().date())}
    panels = {}
    for field in ("open", "high", "low", "close", "volume", "amount", "turnover", "outstanding_share"):
        series = {c: df[field] for c, df in histories.items() if field in df}
        if series:
            panels[field] = pd.DataFrame(series).sort_index()
    return panels, audit


def load_data(data_dir: Path, external_dir: Path, end: str):
    etf, etf_audit = load_asset(data_dir, ETF_CODES, "fund_daily_", end)
    stocks, stock_audit = load_asset(data_dir, STOCK_CODES, "daily_", end)
    calendar = etf["close"].index.union(stocks["close"].index).sort_values()
    for asset in (etf, stocks):
        for key, frame in list(asset.items()):
            asset[key] = frame.reindex(calendar)
    ext_audit = {}
    if external_dir.exists():
        ext, ext_audit = load_external_panels(external_dir, calendar, stocks["close"].columns)
        stocks.update(ext)
        path = ROOT / "artifacts" / "industry" / "industry_history_normalized.csv"
        if path.exists():
            snapshots = normalize_industry_snapshots(pd.read_csv(path))
            industry = align_industry_to_trading_dates(snapshots, calendar)
            industry = industry.reindex(columns=stocks["close"].columns)
            for level in ("industry", "sector", "subindustry"):
                stocks[level] = industry
    return etf, stocks, {"etf": etf_audit, "stock": stock_audit, "external": ext_audit}


def family(name: str) -> str:
    if name.startswith("alpha"):
        return "alpha101"
    if name.startswith("ash_"):
        return "a_share50"
    if name.startswith("anu_"):
        return "unusual50"
    if name in set(pd.read_csv(ROOT / "catalog" / "alpha158.csv").name):
        return "alpha158"
    return "jkp153"


def compute_factors(data: dict, names: list[str], label: str, cache: Path):
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = np.load(cache, allow_pickle=True)
        factors = {n: pd.DataFrame(payload[n], index=payload["dates"], columns=payload["columns"])
                   for n in payload["factor_names"]}
        print(f"[{label}] loaded {len(factors)} cached factor panels", flush=True)
        return factors, json.loads(str(payload["errors"]))
    started = time.time()
    factors, errors = compute_named_factors(
        data, names, strict=False,
        progress=lambda msg: print(f"[{label}] {msg}", flush=True))
    arrays = {n: f.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
              for n, f in factors.items()}
    np.savez_compressed(cache, **arrays, dates=data["close"].index.to_numpy(),
                        columns=data["close"].columns.to_numpy(),
                        factor_names=np.array(list(factors), dtype=object),
                        errors=json.dumps(errors, ensure_ascii=False))
    print(f"[{label}] {len(factors)} panels, {len(errors)} errors, {time.time()-started:.1f}s", flush=True)
    return factors, errors


def backtest(signal: pd.DataFrame, data: dict, dates: pd.DatetimeIndex,
             train: pd.DatetimeIndex, test: pd.DatetimeIndex, n_stocks: int,
             rebalance: int, initial_cash: float = 1_000_000,
             cost_multiplier: float = 1.0):
    cfg = Settings().backtest
    base_rates = (cfg.slippage_bps, cfg.commission_rate, cfg.stamp_tax_rate, cfg.transfer_fee_rate)
    cfg.initial_cash, cfg.lot_size = initial_cash, 100
    cfg.slippage_bps = base_rates[0] * cost_multiplier
    cfg.commission_rate = base_rates[1] * cost_multiplier
    cfg.stamp_tax_rate = base_rates[2] * cost_multiplier
    cfg.transfer_fee_rate = base_rates[3] * cost_multiplier
    result = LongOnlyBacktest(cfg, n_stocks=n_stocks, rebalance_period=rebalance,
                              min_names=2).run(signal.reindex(dates), data["open"].reindex(dates),
                                               data["close"].reindex(dates))
    equity = result["equity"]
    test_equity = equity.loc[equity.index.intersection(test)]
    train_equity = equity.loc[equity.index.intersection(train)]
    return {"test": compute_metrics(test_equity if len(test_equity) > 2 else equity),
            "train": compute_metrics(train_equity if len(train_equity) > 2 else equity),
            "equity": equity, "trades": result["trades"]}


def realized_trade_stats(trades: pd.DataFrame) -> dict:
    """FIFO round-trip statistics; open lots remain unrealized and excluded."""
    if trades.empty:
        return {"closed_trades": 0, "trade_win_rate": np.nan, "avg_trade_return": np.nan,
                "realized_pnl": 0.0, "total_fees": 0.0}
    from collections import defaultdict, deque
    queues = defaultdict(deque)
    closed, wins, returns, realized = 0, 0, [], 0.0
    fees = float(trades.fees.sum())
    for row in trades.sort_values(["date", "side"]).itertuples():
        if row.side == "BUY":
            queues[row.code].append([float(row.shares), float(row.price), float(row.fees)])
            continue
        remaining = float(row.shares)
        proceeds_fee_per_share = float(row.fees) / max(1.0, remaining)
        while remaining > 1e-8 and queues[row.code]:
            lot = queues[row.code][0]
            quantity = min(remaining, lot[0])
            buy_cost = quantity * lot[1] + lot[2] * quantity / lot[0]
            sell_value = quantity * float(row.price) - proceeds_fee_per_share * quantity
            pnl = sell_value - buy_cost
            realized += pnl
            returns.append(pnl / buy_cost if buy_cost > 0 else np.nan)
            closed += 1
            wins += int(pnl > 0)
            lot[0] -= quantity
            remaining -= quantity
            if lot[0] <= 1e-8:
                queues[row.code].popleft()
    return {"closed_trades": closed, "trade_win_rate": wins / closed if closed else np.nan,
            "avg_trade_return": float(np.nanmean(returns)) if returns else np.nan,
            "realized_pnl": realized, "total_fees": fees}


def buy_hold(data: dict, dates: pd.DatetimeIndex, test: pd.DatetimeIndex, codes: list[str]):
    prices = data["close"].reindex(dates)[codes].ffill()
    returns = prices.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0)
    nav = (1 + returns).cumprod() * 1_000_000
    frame = pd.DataFrame({"nav": nav})
    test_frame = frame.loc[frame.index.intersection(test)]
    return compute_metrics(test_frame if len(test_frame) > 2 else frame)


def run_asset(asset: str, data: dict, names: list[str], args, out: Path):
    dates = data["close"].index
    analysis = dates[(dates >= args.start) & (dates <= args.end)]
    train, test = analysis[analysis <= args.train_end], analysis[analysis > args.train_end]
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    factors, errors = compute_factors(data, names, asset, cache / f"{asset}_{len(names)}.npz")
    signals, coverage = {}, []
    family_by_name = {name: family(name) for name in factors}
    for name, raw in factors.items():
        raw = raw.reindex(analysis).replace([np.inf, -np.inf], np.nan)
        if int(raw.notna().sum().sum()) < 100:
            continue
        signals[name] = raw.rank(axis=1, pct=True)
        coverage.append({"asset": asset, "factor": name, "family": family_by_name[name],
                         "observations": int(raw.notna().sum().sum()),
                         "coverage": float(raw.notna().mean().mean()),
                         "error": errors.get(name, "")})
    future = data["close"].reindex(analysis).shift(-5) / data["close"].reindex(analysis) - 1
    ic_rows = []
    for name, signal in signals.items():
        ic = daily_ic(signal, future, min_samples=3)
        dev, oos = ic.loc[ic.index.intersection(train)], ic.loc[ic.index.intersection(test)]
        if len(dev):
            ic_rows.append({"asset": asset, "factor": name, "family": family_by_name[name],
                            "train_ic_mean": dev.mean(),
                            "train_icir": dev.mean()/dev.std() if dev.std() > 1e-12 else np.nan,
                            "train_ic_days": len(dev), "test_ic_mean": oos.mean(),
                            "test_ic_days": len(oos)})
    ic_summary = pd.DataFrame(ic_rows)
    eligible = ic_summary[ic_summary.train_ic_days >= args.min_ic_days].copy()
    eligible["direction"] = np.where(eligible.train_ic_mean > 0, 1, -1)
    print(f"[{asset}] {len(signals)} covered panels, {len(eligible)} IC-eligible", flush=True)

    ranking, stored = [], {}
    for pos, (_, row) in enumerate(eligible.iterrows(), 1):
        name = row.factor
        result = backtest(signals[name] * int(row.direction), data, analysis, train, test,
                          args.n_stocks, args.rebalance)
        stored[name] = result
        ranking.append({"asset": asset, "factor": name, "family": row.family,
                        "direction": int(row.direction), "train_ic_mean": row.train_ic_mean,
                        "train_return": result["train"]["total_return"],
                        "train_sharpe": result["train"]["sharpe"],
                        "train_max_drawdown": result["train"]["max_drawdown"],
                        "train_trades": len(result["trades"][result["trades"].date <= train[-1]])
                        if not result["trades"].empty else 0})
        if pos % 25 == 0:
            print(f"[{asset}] train backtest {pos}/{len(eligible)}", flush=True)
    rank = pd.DataFrame(ranking).sort_values("train_return", ascending=False)
    rank.to_csv(out / f"{asset}_train_ranking.csv", index=False, encoding="utf-8-sig")
    if rank.empty:
        return pd.DataFrame(), pd.DataFrame(coverage), ic_summary, pd.DataFrame()
    positive, negative = rank.head(args.top_k), rank.tail(args.top_k).sort_values("train_return")
    selected = pd.concat([positive.assign(selection="positive"), negative.assign(selection="negative")])
    rows = []
    for _, row in selected.iterrows():
        result = stored[row.factor]
        rows.append({"asset": asset, "factor": row.factor, "combo": row.factor,
                     "family": row.family, "direction": row.direction, "selection": row.selection,
                     "train_return": row.train_return, "train_sharpe": row.train_sharpe,
                     "train_max_drawdown": row.train_max_drawdown,
                     "test_return": result["test"]["total_return"],
                     "test_annual_return": result["test"]["annual_return"],
                     "test_sharpe": result["test"]["sharpe"],
                     "test_max_drawdown": result["test"]["max_drawdown"],
                     "test_volatility": result["test"]["annual_volatility"],
                     "test_win_rate": result["test"]["win_rate"],
                     "test_days": result["test"]["days"], "n_trades": len(result["trades"]),
                     "max_holdings": int(result["equity"].n_holdings.max())})
        result["equity"].to_csv(out / f"{asset}_equity_{row.factor}.csv", encoding="utf-8-sig")
        result["trades"].to_csv(out / f"{asset}_trades_{row.factor}.csv", index=False, encoding="utf-8-sig")
    for label, members in (("combo_positive", positive.head(5)), ("combo_negative", negative.head(5))):
        score = None
        for _, row in members.iterrows():
            piece = signals[row.factor] * int(row.direction)
            score = piece if score is None else score.add(piece, fill_value=0)
        score /= len(members)
        result = backtest(score, data, analysis, train, test, args.n_stocks, args.rebalance)
        rows.append({"asset": asset, "factor": ",".join(members.factor), "combo": label,
                     "family": "ensemble", "direction": 1, "selection": label.replace("combo_", ""),
                     "train_return": result["train"]["total_return"],
                     "train_sharpe": result["train"]["sharpe"],
                     "train_max_drawdown": result["train"]["max_drawdown"],
                     "test_return": result["test"]["total_return"],
                     "test_annual_return": result["test"]["annual_return"],
                     "test_sharpe": result["test"]["sharpe"],
                     "test_max_drawdown": result["test"]["max_drawdown"],
                     "test_volatility": result["test"]["annual_volatility"],
                     "test_win_rate": result["test"]["win_rate"], "test_days": result["test"]["days"],
                     "n_trades": len(result["trades"]),
                     "max_holdings": int(result["equity"].n_holdings.max())})
        result["equity"].to_csv(out / f"{asset}_equity_{label}.csv", encoding="utf-8-sig")
        result["trades"].to_csv(out / f"{asset}_trades_{label}.csv", index=False, encoding="utf-8-sig")
    benchmarks = []
    for theme, spec in THEMES.items():
        codes = spec.get("etfs" if asset == "etf" else "stocks", [])
        codes = [c for c in codes if c in data["close"].columns]
        if codes:
            metrics = buy_hold(data, analysis, test, codes)
            benchmarks.append({"asset": asset, "theme": theme, "n_codes": len(codes),
                               "test_return": metrics["total_return"], **metrics})
    return pd.DataFrame(rows), pd.DataFrame(coverage), ic_summary, pd.DataFrame(benchmarks)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(Settings().data.dir))
    p.add_argument("--external-dir", default="artifacts/theme_factor_backtest/external")
    p.add_argument("--output-dir", default="artifacts/theme_factor_backtest")
    p.add_argument("--start", default="2024-12-01")
    p.add_argument("--end", default="2026-12-04")
    p.add_argument("--train-end", default="2025-11-28")
    p.add_argument("--n-stocks", type=int, default=5)
    p.add_argument("--rebalance", type=int, default=5)
    p.add_argument("--min-ic-days", type=int, default=40)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--asset", choices=["both", "etf", "stock"], default="both")
    args = p.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    etf, stocks, audit = load_data(Path(args.data_dir), ROOT / args.external_dir, args.end)
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    pd.DataFrame([{"code": c, "theme": t, "asset": "etf" if c in ETF_CODES else "stock"}
                  for c, t in THEME_BY_CODE.items()]).to_csv(out / "theme_universe.csv",
                                                             index=False, encoding="utf-8-sig")
    names = [n for n in available_factor_names(False) if not n.startswith(BLOCKED_PREFIXES)]
    all_results, all_coverage, all_ic, all_benchmarks = [], [], [], []
    for asset, data in (("etf", etf), ("stock", stocks)):
        if args.asset not in ("both", asset):
            continue
        result, coverage, ic, benchmark = run_asset(asset, data, names, args, out)
        result.to_csv(out / f"{asset}_backtest_summary.csv", index=False, encoding="utf-8-sig")
        coverage.to_csv(out / f"{asset}_factor_coverage.csv", index=False, encoding="utf-8-sig")
        ic.to_csv(out / f"{asset}_ic_summary.csv", index=False, encoding="utf-8-sig")
        benchmark.to_csv(out / f"{asset}_theme_buy_hold.csv", index=False, encoding="utf-8-sig")
        all_results.append(result)
        all_coverage.append(coverage)
        all_ic.append(ic)
        all_benchmarks.append(benchmark)
    pd.concat(all_results, ignore_index=True).to_csv(out / "backtest_summary.csv", index=False,
                                                      encoding="utf-8-sig")
    pd.concat(all_coverage, ignore_index=True).to_csv(out / "factor_coverage.csv", index=False,
                                                       encoding="utf-8-sig")
    pd.concat(all_ic, ignore_index=True).to_csv(out / "ic_summary.csv", index=False,
                                                 encoding="utf-8-sig")
    pd.concat(all_benchmarks, ignore_index=True).to_csv(out / "theme_buy_hold.csv", index=False,
                                                         encoding="utf-8-sig")
    metadata = {"start": args.start, "end": args.end, "train_end": args.train_end,
                "etf_codes": ETF_CODES, "stock_codes": STOCK_CODES, "themes": THEMES,
                "names_attempted": len(names), "n_stocks": args.n_stocks,
                "rebalance": args.rebalance, "top_k": args.top_k,
                "selection": "train IC direction; top/bottom train-period return; frozen for OOS",
                "costs": {"commission": 0.0003, "min_commission": 5, "sell_stamp": 0.0005,
                          "transfer": 0.00001, "slippage_bps": 5},
                "warning": "Fixed current representative symbols, not PIT theme constituents; no survivorship-free claim."}
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"[done] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
