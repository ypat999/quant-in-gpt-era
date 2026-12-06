"""Development-trained composite portfolios for deduplicated A-share pools."""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import LongOnlyBacktest, compute_metrics
from .config import Settings
from .data.panels import load_panel
from .evaluation import daily_ic
from .factors.a_share import iter_a_share_factors
from .data.industry import industry_coverage
from .factors.dedup import CATALOG_DIR as DEFAULT_CATALOG_DIR, pool_factor_names
from .neutralization import (
    estimate_log_float_mcap,
    neutralize_industry_size_rows,
    neutralize_size_rows,
    standardize_rows,
)
from .research_stats import open_to_open_returns, period_masks

DEV_START = pd.Timestamp("2018-01-01")
DEV_CUTOFF = pd.Timestamp("2024-12-23")  # h=5, entry T+1 and exit T+6
OOS_START = pd.Timestamp("2025-01-01")


@dataclass
class Trainer:
    names: list[str]
    method: str
    ridge_alpha: float = 1.0
    ic_weights: dict[str, float] = field(default_factory=dict)
    xtx: np.ndarray | None = None
    xty: np.ndarray | None = None
    observations: int = 0
    ic_stats: list[dict] = field(default_factory=list)
    model: object | None = None

    def add_development_day(self, date: pd.Timestamp, factors: dict[str, pd.DataFrame],
                            future: pd.DataFrame, min_samples: int) -> None:
        if not (DEV_START <= pd.Timestamp(date) <= DEV_CUTOFF):
            raise ValueError(f"training date {date} is outside the development window")
        if self.method == "ic":
            return  # IC is accumulated separately in this implementation.
        arrays = []
        for name in self.names:
            panel = factors.get(name)
            if panel is None or date not in panel.index:
                return
            arrays.append(panel.loc[date].rename(name))
        x = pd.concat(arrays, axis=1)
        y = future.loc[date].reindex(x.index) if date in future.index else pd.Series(np.nan, index=x.index)
        valid = x.notna().all(axis=1) & y.notna()
        if int(valid.sum()) < min_samples:
            return
        xv = x.loc[valid].to_numpy(float)
        yv = y.loc[valid].to_numpy(float)
        # Inputs are already cross-sectionally standardized on the common domain.
        if not np.isfinite(xv).all():
            return
        self.xtx = xv.T @ xv if self.xtx is None else self.xtx + xv.T @ xv
        self.xty = xv.T @ yv if self.xty is None else self.xty + xv.T @ yv
        self.observations += int(len(yv))

    def finalize(self) -> None:
        if self.method == "ridge":
            if self.xtx is None or self.observations < 1000:
                return
            penalty = np.eye(len(self.names)) * self.ridge_alpha
            self.model = np.linalg.solve(self.xtx + penalty, self.xty)

    def predict_day(self, rows: pd.DataFrame) -> pd.Series:
        if self.method == "ic":
            score = pd.Series(0.0, index=rows.index)
            weight_sum = pd.Series(0.0, index=rows.index)
            for name, weight in self.ic_weights.items():
                if name not in rows or not np.isfinite(weight) or weight == 0:
                    continue
                values = rows[name]
                valid = values.notna()
                score.loc[valid] += values[valid] * weight
                weight_sum.loc[valid] += abs(weight)
            return score / weight_sum.replace(0, np.nan)
        if self.model is None:
            return pd.Series(np.nan, index=rows.index)
        if any(name not in rows for name in self.names):
            return pd.Series(np.nan, index=rows.index)
        valid = rows[self.names].notna().all(axis=1)
        result = pd.Series(np.nan, index=rows.index)
        if valid.any():
            result.loc[valid] = rows.loc[valid, self.names].to_numpy(float) @ self.model
        return result


def ic_weights_from_series(ic_by_name: dict[str, pd.Series], min_days: int = 60) -> tuple[dict[str, float], list[dict]]:
    weights = {}
    records = []
    for name, ic in ic_by_name.items():
        clean = ic.dropna()
        mean = clean.mean() if len(clean) else np.nan
        std = clean.std() if len(clean) > 1 else np.nan
        icir = mean / std if np.isfinite(std) and std > 1e-12 else np.nan
        weight = icir if len(clean) >= min_days and np.isfinite(icir) else 0.0
        weights[name] = float(weight) if np.isfinite(weight) else 0.0
        records.append({"factor": name, "ic_days": len(clean), "ic_mean": mean,
                        "ic_std": std, "icir": icir, "weight": weights[name]})
    total = sum(abs(w) for w in weights.values())
    if total > 0:
        weights = {name: value / total for name, value in weights.items()}
    return weights, records


def ridge_sufficient_statistics(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return x.T @ x, x.T @ y


def _load_legacy_panels(data: dict[str, pd.DataFrame], names: list[str]) -> dict[str, pd.DataFrame]:
    result = {}
    alpha101 = [name for name in names if name.startswith("alpha")]
    alpha158 = [name for name in names if name.isupper()]
    jkp = [name for name in names if name not in alpha101 and name not in alpha158]
    if alpha101:
        from .factors.alpha101 import compute_alpha101
        result.update(compute_alpha101(data, names=alpha101))
    if alpha158:
        from .factors.alpha158 import compute_alpha158
        result.update(compute_alpha158(data, names=alpha158))
    if jkp:
        from .factors.jkp import compute_jkp_local
        for name in jkp:
            result.update(compute_jkp_local(data, names=[name]))
    return result


def pool_factor_list(threshold: float, pool_mode: str = "full",
                     catalog_dir: str | Path | None = None) -> list[str]:
    directory = Path(catalog_dir) if catalog_dir else DEFAULT_CATALOG_DIR
    if pool_mode == "strict":
        frame = pd.read_csv(directory / f"a_share_strict_dedup_{int(threshold * 100):03d}.csv")
        selected = frame[frame.selected]
        return selected.factor_name.tolist()
    names = pool_factor_names(threshold, catalog_dir=directory)
    return names["new"] + names["legacy"]


def iter_pool_panels(data: dict[str, pd.DataFrame], threshold: float,
                     pool_mode: str = "full", catalog_dir: str | Path | None = None):
    """Yield one raw factor at a time; never retain the full raw factor library."""
    directory = Path(catalog_dir) if catalog_dir else DEFAULT_CATALOG_DIR
    if pool_mode == "strict":
        frame = pd.read_csv(directory / f"a_share_strict_dedup_{int(threshold * 100):03d}.csv")
        selected = frame[frame.selected]
        names = {
            "new": selected.loc[selected.in_original_50, "factor_name"].tolist(),
            "legacy": selected.loc[~selected.in_original_50, "factor_name"].tolist(),
        }
    elif pool_mode == "full":
        names = pool_factor_names(threshold, catalog_dir=directory)
    else:
        raise ValueError(f"unknown pool_mode: {pool_mode}")
    yield from iter_a_share_factors(data, names=names["new"], strict=True)
    for name in names["legacy"]:
        panel = _load_legacy_panels(data, [name])[name]
        yield name, panel


def _prepare_factor_panel(panel: pd.DataFrame, log_mcap: pd.DataFrame,
                          volume: pd.DataFrame, neutralization: str, min_samples: int,
                          dates: pd.DatetimeIndex,
                          industry: pd.DataFrame | None = None) -> pd.DataFrame:
    """Transform one factor at a time so full-market memory stays bounded."""
    aligned = panel.reindex(dates)
    valid = aligned.notna() & log_mcap.reindex(dates).notna() & (volume.reindex(dates) > 0)
    masked = aligned.where(valid)
    if neutralization == "size":
        masked = neutralize_size_rows(masked, log_mcap.reindex(dates), min_samples=min_samples)
    elif neutralization == "industry_size":
        if industry is None:
            raise ValueError("industry panel required for industry_size neutralization")
        masked = neutralize_industry_size_rows(
            masked, log_mcap.reindex(dates), industry.reindex(dates), min_samples=min_samples)
    elif neutralization != "raw":
        raise ValueError(f"unknown neutralization: {neutralization}")
    return standardize_rows(masked, min_samples=min_samples).astype("float32")


def _benchmark_equity(close: pd.DataFrame, volume: pd.DataFrame,
                      start: pd.Timestamp,
                      domain: pd.DataFrame | None = None) -> pd.Series:
    """Equal-weight close-to-close proxy with membership known at t-1.

    A signal/validity row dated t cannot earn the return ending at t.  We thus
    lag the eligible universe by one trading row.  Current close availability
    is still required for a return observation.  Empty days have zero return.
    """
    daily_ret = close.pct_change(fill_method=None)
    member = (volume > 0) & close.notna()
    if domain is not None:
        member &= domain.reindex_like(close).fillna(False)
    eligible = member.shift(1).eq(True) & close.notna()
    benchmark = daily_ret.where(eligible).mean(axis=1).fillna(0.0)
    benchmark = benchmark[benchmark.index >= start]
    nav = (1 + benchmark).cumprod()
    return nav / nav.iloc[0] if len(nav) else nav


def _excess_stats(strategy_nav: pd.Series, benchmark_nav: pd.Series) -> tuple[float, float]:
    aligned = benchmark_nav.reindex(strategy_nav.index).ffill()
    strategy_ret = strategy_nav.pct_change().fillna(0)
    benchmark_ret = aligned.pct_change().fillna(0)
    strategy_ret.iloc[0] = 0.0
    benchmark_ret.iloc[0] = 0.0
    excess = strategy_ret - benchmark_ret
    annual = float(excess.mean() * 252)
    tracking_error = float(excess.std() * np.sqrt(252))
    return annual, annual / tracking_error if tracking_error > 1e-12 else np.nan


def run_portfolio_research(
    settings: Settings,
    codes: list[str],
    output_dir: str | Path,
    *,
    start: str = "2018-01-01",
    end: str = "2026-12-04",
    min_samples: int = 30,
    top_ns: tuple[int, ...] = (20, 50),
    methods: tuple[str, ...] = ("ic", "ridge"),
    variants: tuple[str, ...] = ("raw", "size"),
    pool_mode: str = "full",
    thresholds: tuple[float, ...] = (0.95, 0.90),
    industry: pd.DataFrame | None = None,
    catalog_dir: str | Path | None = None,
) -> dict:
    started = time.time()
    data = load_panel(settings.data.dir, codes, start=start, end=end)
    close, opens, volume = data["close"], data["open"], data["volume"]
    dates = pd.DatetimeIndex(close.index)
    log_mcap = estimate_log_float_mcap(data)
    future = open_to_open_returns(opens, 5, volume)
    dev_dates = dates[dates <= DEV_CUTOFF]
    oos_dates = dates[dates >= OOS_START]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit = {
        "codes_requested": len(codes), "codes_loaded": len(close.columns),
        "date_range": [str(dates.min().date()), str(dates.max().date())],
        "development_cutoff": str(DEV_CUTOFF.date()), "oos_start": str(OOS_START.date()),
        "size_method": "log((amount/volume)*outstanding_share); estimated float market value, not audited free float",
        "industry_neutralization": ("CSRC updateDate-lagged quarterly snapshots; UNKNOWN group for missing"
                                    if industry is not None else "not supplied"),
        "size_coverage": {"observations": int(log_mcap.notna().sum().sum()), "cells": int(log_mcap.size),
                          "ratio": float(log_mcap.notna().mean().mean())},
        "industry_coverage": (industry_coverage(industry, log_mcap.notna() & volume.gt(0))
                              if industry is not None else None),
        "costs": settings.backtest.__dict__,
    }
    (output / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    benchmark = _benchmark_equity(close, volume, OOS_START)
    benchmark.rename("nav").to_csv(output / "benchmark_equal_weight.csv", index_label="date", encoding="utf-8-sig")

    training_rows, signal_rows, summary_rows = [], [], []
    for threshold in thresholds:
        pool_tag = f"{pool_mode}{int(threshold * 100):03d}"
        factor_names = pool_factor_list(threshold, pool_mode, catalog_dir)
        print(f"[portfolio] pool {pool_tag}: {len(factor_names)} factors", flush=True)
        for variant in variants:
            prepared = {}
            for position, (name, panel) in enumerate(iter_pool_panels(data, threshold, pool_mode, catalog_dir), start=1):
                prepared[name] = _prepare_factor_panel(
                    panel, log_mcap, volume, variant, min_samples, dates, industry)
                if position % 10 == 0:
                    print(f"[portfolio] prepared {variant} {threshold}: {position}/{len(factor_names)}", flush=True)
            print(f"[portfolio] prepared {variant} {threshold}", flush=True)
            for method in methods:
                key = f"{pool_tag}_{variant}_{method}"
                print(f"[portfolio] training {key}", flush=True)
                trainer = Trainer(factor_names, method)
                if method == "ic":
                    ic_series = {}
                    for name in factor_names:
                        ic_series[name] = daily_ic(prepared[name].loc[dev_dates], future, min_samples=min_samples)
                    weights, stats = ic_weights_from_series(ic_series)
                    trainer.ic_weights = weights
                    trainer.ic_stats = stats
                    training_rows.extend({"pool": pool_tag, "threshold": threshold, "pool_mode": pool_mode,
                                      "variant": variant, "method": method, **row} for row in stats)
                else:
                    for position, date in enumerate(dev_dates):
                        if date > DEV_CUTOFF:
                            continue
                        day_factors = {name: prepared[name] for name in factor_names}
                        trainer.add_development_day(date, day_factors, future, min_samples)
                    trainer.finalize()
                    training_rows.append({"pool": pool_tag, "threshold": threshold, "pool_mode": pool_mode,
                                          "variant": variant, "method": method,
                                          "factor": "RIDGE", "observations": trainer.observations,
                                          "weight": np.nan, "ic_days": np.nan, "ic_mean": np.nan,
                                          "ic_std": np.nan, "icir": np.nan})
                if method == "ridge" and trainer.model is None:
                    summary_rows.append({"pool": pool_tag, "threshold": threshold, "pool_mode": pool_mode,
                                         "variant": variant, "method": method,
                                         "top_n": np.nan, "status": "insufficient_training_data",
                                         "training_observations": trainer.observations})
                    continue
                # Build OOS composite signal. Each row uses only same-day factors.
                signal = pd.DataFrame(np.nan, index=oos_dates, columns=close.columns)
                coverage_counts = []
                for date in oos_dates:
                    rows = pd.concat({name: prepared[name].loc[date] for name in factor_names
                                      if date in prepared[name].index}, axis=1)
                    if rows.empty:
                        continue
                    prediction = trainer.predict_day(rows)
                    signal.loc[date] = prediction
                    coverage_counts.append({"date": date, "valid_signals": int(prediction.notna().sum())})
                signal_domain = signal.notna() & log_mcap.reindex_like(signal).notna() & volume.reindex_like(signal).gt(0)
                same_benchmark = _benchmark_equity(close, volume, OOS_START, signal_domain)
                same_benchmark.rename("nav").to_csv(
                    output / f"benchmark_same_domain_{key}.csv", index_label="date", encoding="utf-8-sig")
                for top_n in top_ns:
                    run_key = f"{key}_top{top_n}"
                    backtest = LongOnlyBacktest(settings.backtest, n_stocks=top_n, rebalance_period=5,
                                                min_names=max(5, min_samples // 2))
                    result = backtest.run(signal, opens, close)
                    equity = result["equity"]
                    equity.to_csv(output / f"equity_{run_key}.csv", encoding="utf-8-sig")
                    result["trades"].to_csv(output / f"trades_{run_key}.csv", index=False, encoding="utf-8-sig")
                    oos_equity = equity.loc[equity.index >= OOS_START].copy()
                    metrics = compute_metrics(oos_equity)
                    strategy_nav = oos_equity["nav"]
                    excess_annual, information_ratio = _excess_stats(strategy_nav, same_benchmark)
                    all_excess_annual, all_information_ratio = _excess_stats(strategy_nav, benchmark)
                    summary_rows.append({
                        "pool": pool_tag, "threshold": threshold, "pool_mode": pool_mode,
                        "variant": variant, "method": method, "top_n": top_n,
                        "status": "completed", "training_observations": trainer.observations,
                        **metrics,
                        "annual_excess_same_domain_equal_weight": excess_annual,
                        "information_ratio_same_domain": information_ratio,
                        "annual_excess_all_tradable_equal_weight": all_excess_annual,
                        "information_ratio_vs_all_tradable": all_information_ratio,
                        "total_fees": float(oos_equity["fees"].sum()),
                        "mean_daily_turnover": float(oos_equity["turnover"].mean()),
                        "mean_holdings": float(oos_equity["n_holdings"].mean()),
                        "run_key": run_key,
                    })
                    print(f"[portfolio] {run_key}: annual={metrics.get('annual_return')} maxdd={metrics.get('max_drawdown')}", flush=True)
            del prepared
            gc.collect()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "portfolio_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(training_rows).to_csv(output / "training_summary.csv", index=False, encoding="utf-8-sig")
    industry_params = {}
    if industry is not None:
        industry_params = {
            "source": "BaoStock 0.9.4 query_stock_industry; CSRC classification",
            "effective_rule": "first trading date strictly after updateDate; no same-day use; quarterly snapshots forward-filled",
            "missing_group": "UNKNOWN",
            "request_calendar": "union of all requested stock dates",
        }
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.time() - started,
        "industry": industry_params,
        "industry_coverage": audit["industry_coverage"],
        "strict_catalog_scope": ("development only through 2024-12-23" if pool_mode == "strict"
                                 else "full correlation sample through 2026-12; see catalog summary"),
        "scenarios_expected": len(thresholds) * len(variants) * len(methods) * len(top_ns),
        "scenarios_completed": int((summary.status == "completed").sum()),
        "pool_mode": pool_mode, "thresholds": list(thresholds), "variants": list(variants),
        "methods": list(methods), "top_ns": list(top_ns),
        "ridge": "pooled daily cross-sectional X'X/X'y; fixed L2=1.0; complete cases only; no OOS fitting",
        "ic_weights": "development ICIR, normalized by sum abs weights; zero if <60 IC days",
        "universe": "same valid factor/log-float-cap/volume domain for raw and neutral variants",
        "benchmark": "all in-panel stocks with close and positive volume, equal-weight close-to-close proxy; not the narrower factor/size universe and not CSI300",
        "same_domain_benchmark": "per date, stocks with a finite composite signal, log float cap and positive volume; equal-weight close-to-close returns, zero on empty days; no transaction costs",
        "limitations": audit["industry_neutralization"] + "; estimated size cap and survivorship bias remain; no limit-up queue or market impact beyond fixed slippage.",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"summary": summary, "output_dir": output, "audit": audit, "metadata": metadata}


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .a_share_research import discover_local_codes

    parser = argparse.ArgumentParser(prog="python -m quant_lab.portfolio_research")
    parser.add_argument("--config")
    parser.add_argument("--data-dir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-12-04")
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, nargs="*", default=[20, 50])
    parser.add_argument("--methods", nargs="*", default=["ic", "ridge"])
    parser.add_argument("--variants", nargs="*", default=["raw", "size", "industry_size"])
    parser.add_argument("--pool-mode", choices=["full", "strict"], default="full")
    parser.add_argument("--thresholds", type=float, nargs="*", default=[0.95, 0.90])
    parser.add_argument("--industry-file", help="Normalized industry_history_normalized.csv")
    args = parser.parse_args(argv)
    settings = Settings.load(args.config)
    if args.data_dir:
        from .config import DataSettings
        settings.data = DataSettings(**{**settings.data.__dict__, "dir": args.data_dir})
    codes, _ = discover_local_codes(settings.data.dir)
    if args.limit:
        codes = codes[:args.limit]
    industry = None
    if args.industry_file:
        from .data.industry import align_industry_to_trading_dates, normalize_industry_snapshots
        raw = pd.read_csv(args.industry_file, dtype=str)
        snapshots = normalize_industry_snapshots(raw)
        # Use the union calendar, not the first stock's dates: suspended or newly
        # listed first codes must not make an industry update effective too late.
        calendar_data = load_panel(settings.data.dir, codes, fields=("close",),
                                   start=args.start, end=args.end)
        trading_dates = pd.DatetimeIndex(calendar_data["close"].index)
        del calendar_data
        gc.collect()
        industry = align_industry_to_trading_dates(snapshots, trading_dates)
    result = run_portfolio_research(
        settings, codes, args.output_dir, start=args.start, end=args.end,
        min_samples=args.min_samples, top_ns=tuple(args.top_n),
        methods=tuple(args.methods), variants=tuple(args.variants),
        pool_mode=args.pool_mode, thresholds=tuple(args.thresholds), industry=industry,
    )
    print(result["summary"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
