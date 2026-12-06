from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .data.panels import load_panel, normalize_code
from .evaluation import daily_ic
from .factors.alpha101 import _NAMES as ALPHA101_NAMES
from .factors.a_share import (
    FACTOR_NAMES,
    FACTOR_SPECS,
    a_share_catalog,
    iter_a_share_factors,
)
from .research_stats import (
    annotate_bh,
    classify_factor,
    summarize_quantiles,
    quantile_forward_returns,
    newey_west_mean,
    open_to_open_returns,
    period_masks,
)

STOCK_PREFIXES = (
    "000", "001", "002", "003", "300", "301", "302",
    "600", "601", "603", "605", "688", "689",
    "430", "830", "831", "832", "833", "834", "835", "836",
    "837", "838", "839", "870", "871", "872", "873", "920",
)
HORIZONS = (1, 5, 20)


def discover_local_codes(data_dir: str | Path) -> tuple[list[str], dict]:
    root = Path(data_dir)
    files = sorted(root.glob("daily_*.csv"))
    stock_files = []
    non_stock = 0
    for path in files:
        code = normalize_code(path.stem.removeprefix("daily_"))
        if code.startswith(STOCK_PREFIXES):
            stock_files.append(code)
        else:
            non_stock += 1
    return stock_files, {"daily_files": len(files), "eligible_stock_files": len(stock_files),
                         "excluded_non_stock_files": non_stock}


def _git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _working_tree_dirty(root: Path) -> bool:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "tests", "catalog", "docs"],
            cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        return bool(output.strip())
    except (OSError, subprocess.SubprocessError):
        return True


def _select_corr_codes(codes: list[str], limit: int) -> list[str]:
    if limit <= 0 or len(codes) <= limit:
        return list(codes)
    positions = np.linspace(0, len(codes) - 1, limit, dtype=int)
    return [codes[i] for i in sorted(set(positions))]


def _month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(index)
    frame = pd.DataFrame({"date": dates}, index=dates)
    return pd.DatetimeIndex(frame.groupby([dates.year, dates.month]).tail(1)["date"])


def _ic_record(name: str, horizon: int, period: str, ic: pd.Series, lag: int) -> dict:
    clean = ic.dropna()
    std = clean.std() if len(clean) > 1 else np.nan
    hac = newey_west_mean(clean, lag=lag)
    return {
        "factor": name, "horizon": horizon, "period": period,
        "n_days": len(clean), "ic_mean": clean.mean() if len(clean) else np.nan,
        "ic_std": std,
        "icir": clean.mean() / std if np.isfinite(std) and std > 1e-12 else np.nan,
        "positive_ratio": (clean > 0).mean() if len(clean) else np.nan,
        **hac,
    }


def _legacy_monthly_panels(data: dict[str, pd.DataFrame], dates: pd.DatetimeIndex,
                           codes: list[str]) -> dict[str, pd.DataFrame]:
    subset = {}
    for key, value in data.items():
        if not isinstance(value, pd.DataFrame) or key == "code":
            continue
        aligned = value.reindex(index=data["close"].index, columns=codes)
        if key in {"open", "high", "low", "close", "volume", "amount", "turnover", "outstanding_share"}:
            aligned = aligned.apply(pd.to_numeric, errors="coerce")
        subset[key] = aligned
    monthly = {}
    try:
        from .factors.alpha101 import compute_alpha101
        selected = sorted(n for n in ALPHA101_NAMES if n <= "alpha040")[:20]
        for alpha_name in selected:
            try:
                monthly.update(compute_alpha101(subset, names=[alpha_name]))
            except Exception as exc:
                print(f"[a-share50] legacy {alpha_name} correlation skipped: {type(exc).__name__}: {exc}", flush=True)
    except Exception as exc:
        print(f"[a-share50] legacy Alpha101 correlation setup skipped: {exc}", flush=True)
    try:
        from .factors.alpha158 import compute_alpha158
        names = ["KMID", "KLEN", "ROC5", "ROC20", "MA5", "MA20", "STD20", "RSV20",
                 "CORR20", "CORD20", "CNTP20", "SUMP20", "VMA20", "VSTD20"]
        monthly.update(compute_alpha158(subset, names=names))
    except Exception as exc:
        print(f"[a-share50] legacy Alpha158 correlation subset skipped: {exc}", flush=True)
    try:
        from .factors.jkp import LOCAL_PRICE_VOLUME, compute_jkp_local
        monthly.update(compute_jkp_local(subset, names=sorted(LOCAL_PRICE_VOLUME)))
    except Exception as exc:
        print(f"[a-share50] legacy JKP correlation subset skipped: {exc}", flush=True)
    return {name: panel.reindex(dates) for name, panel in monthly.items()
            if isinstance(panel, pd.DataFrame)}


def _pair_ic(new_panel: pd.DataFrame, old_panel: pd.DataFrame, min_samples: int) -> pd.Series:
    return daily_ic(new_panel, old_panel, min_samples=min_samples)


def _correlation_rows(name: str, panel_monthly: pd.DataFrame,
                      old_monthly: dict[str, pd.DataFrame],
                      new_monthly: dict[str, pd.DataFrame],
                      min_samples: int) -> tuple[dict, list[dict]]:
    candidates = []
    for old_name, old_panel in old_monthly.items():
        series = _pair_ic(panel_monthly, old_panel, min_samples)
        if len(series):
            candidates.append(("old", old_name, series.mean(), series.abs().mean(), series.abs().max(), len(series)))
    for other_name, other_panel in new_monthly.items():
        if other_name == name:
            continue
        series = _pair_ic(panel_monthly, other_panel, min_samples)
        if len(series):
            candidates.append(("new", other_name, series.mean(), series.abs().mean(), series.abs().max(), len(series)))
    old_candidates = [row for row in candidates if row[0] == "old"]
    if candidates:
        nearest = max(candidates, key=lambda row: abs(row[2]))
        max_mean_abs = max(abs(row[2]) for row in candidates)
        max_daily_abs = max(row[4] for row in candidates)
        mean_abs_at_nearest = nearest[3]
    else:
        nearest = ("none", "", np.nan, np.nan, np.nan, 0)
        max_mean_abs = max_daily_abs = mean_abs_at_nearest = np.nan
    if old_candidates:
        nearest_old = max(old_candidates, key=lambda row: row[3])
        max_old_abs = max(row[3] for row in old_candidates)
    else:
        nearest_old = ("none", "", np.nan, np.nan, np.nan, 0)
        max_old_abs = np.nan
    row = {
        "factor": name, "nearest_kind": nearest[0], "nearest_factor": nearest[1],
        "nearest_mean_spearman": nearest[2], "nearest_mean_abs_spearman": mean_abs_at_nearest,
        "max_abs_mean_spearman": max_mean_abs, "max_abs_daily_spearman": max_daily_abs,
        "nearest_old_factor": nearest_old[1],
        "nearest_old_mean_spearman": nearest_old[2],
        "nearest_old_mean_abs_spearman": nearest_old[3],
        "max_old_abs_mean_spearman": max_old_abs,
        "high_old_redundancy": bool(np.isfinite(max_old_abs) and max_old_abs >= 0.95),
        "correlation_days": nearest[5],
        "high_redundancy": bool(np.isfinite(max_mean_abs) and max_mean_abs >= 0.95),
        "method": "monthly cross-sectional Spearman; max abs time-mean rho >=0.95; old subset=20 Alpha101+14 Alpha158+21 JKP",
    }
    pairs = [{
        "factor": name, "other_factor": other, "other_kind": kind,
        "mean_spearman": mean_rho, "mean_abs_spearman": mean_abs,
        "max_abs_daily_spearman": max_abs, "n_months": n,
    } for kind, other, mean_rho, mean_abs, max_abs, n in candidates]
    return row, pairs


def run_research_panels(
    data: dict[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    min_samples: int = 30,
    corr_codes: int = 200,
    calculate_correlations: bool = True,
    progress_every: int = 5,
) -> dict:
    started = time.time()
    close = data["close"]
    opens = data.get("open", close)
    dates = pd.DatetimeIndex(close.index)
    codes = list(close.columns)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    masks = period_masks(dates)
    dev_positions = np.flatnonzero(dates <= pd.Timestamp("2024-12-31"))
    dev_last_position = int(dev_positions[-1]) if len(dev_positions) else -1
    volume = data.get("volume")
    future = {h: open_to_open_returns(opens, h, volume) for h in HORIZONS}
    dev_cutoff_by_h = {
        h: (dates[dev_last_position - (h + 1)]
            if dev_last_position >= h + 1 else None)
        for h in HORIZONS
    }
    month_dates = _month_end_dates(dates)
    corr_code_list = _select_corr_codes(codes, corr_codes)
    old_monthly = {}
    if calculate_correlations and corr_code_list:
        old_monthly = _legacy_monthly_panels(data, month_dates, corr_code_list)
        print(f"[a-share50] {len(old_monthly)} legacy correlation panels on {len(corr_code_list)} stocks", flush=True)

    ic_records: list[dict] = []
    subperiod_records: list[dict] = []
    coverage_records: list[dict] = []
    quantile_summary: list[dict] = []
    quantile_daily_frames = []
    ic_daily_records = []
    new_monthly: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    factor_panels = iter_a_share_factors(data, errors=errors)

    for position, (name, panel) in enumerate(factor_panels, start=1):
        values = panel.to_numpy()
        finite = np.isfinite(values)
        coverage = float(finite.mean()) if values.size else 0.0
        valid_by_date = finite.sum(axis=1)
        has_valid_by_date = finite.any(axis=1)
        valid_date_positions = np.flatnonzero(has_valid_by_date)
        first_valid = str(dates[valid_date_positions[0]].date()) if len(valid_date_positions) else ""
        last_valid = str(dates[valid_date_positions[-1]].date()) if len(valid_date_positions) else ""
        coverage_records.append({
            "factor": name, "status": "computed", "error": "",
            "observations": int(finite.sum()), "coverage_ratio_all_cells": coverage,
            "daily_valid_median": float(np.median(valid_by_date)),
            "daily_valid_p10": float(np.quantile(valid_by_date, 0.1)),
            "first_valid_date": first_valid,
            "last_valid_date": last_valid,
        })
        for h in HORIZONS:
            ic = daily_ic(panel, future[h], min_samples=min_samples)
            for date, value in ic.items():
                ic_daily_records.append({"date": date, "factor": name, "horizon": h, "ic": value})
            for period in ("development", "oos", "all"):
                selected_mask = masks[period].reindex(ic.index, fill_value=False)
                if period == "development":
                    if dev_cutoff_by_h[h] is None:
                        selected_mask &= False
                    else:
                        selected_mask &= ic.index <= dev_cutoff_by_h[h]
                selected = ic[selected_mask]
                ic_records.append(_ic_record(name, h, period, selected, lag=h))
            for year in sorted(set(dates.year)):
                selected = ic[ic.index.year == year]
                if len(selected):
                    row = _ic_record(name, h, str(year), selected, lag=h)
                    subperiod_records.append({"factor": name, "horizon": h, "segment_type": "calendar_year", **row})
            market = close.pct_change(fill_method=None).mean(axis=1)
            market_index = (1 + market.fillna(0)).cumprod()
            regime = pd.Series(np.where(market_index >= market_index.rolling(120, min_periods=60).mean(), "above_ma120", "below_ma120"), index=dates)
            for segment in ("above_ma120", "below_ma120"):
                selected = ic[regime.reindex(ic.index) == segment]
                if len(selected):
                    row = _ic_record(name, h, segment, selected, lag=h)
                    subperiod_records.append({"factor": name, "horizon": h, "segment_type": "market_regime", **row})

        # Quantile diagnostics are evaluated every fifth signal date to bound runtime.
        sampled_dates = dates[::5]
        q_daily = quantile_forward_returns(panel.loc[sampled_dates], future[5], quantiles=5,
                                           min_samples=min_samples)
        if not q_daily.empty:
            q_daily.insert(0, "factor", name)
            quantile_daily_frames.append(q_daily.reset_index().rename(columns={"index": "date"}))
        for period in ("development", "oos", "all"):
            if q_daily.empty:
                stats = {}
            else:
                selected_mask = masks[period].reindex(q_daily.index, fill_value=False)
                if period == "development":
                    if dev_cutoff_by_h[5] is None:
                        selected_mask &= False
                    else:
                        selected_mask &= q_daily.index <= dev_cutoff_by_h[5]
                selected = q_daily[selected_mask]
                stats = summarize_quantiles(selected, frozen_direction=0)
            quantile_summary.append({"factor": name, "horizon": 5, "period": period, **stats})

        if calculate_correlations:
            new_monthly[name] = panel.reindex(index=month_dates, columns=corr_code_list)
        if position % progress_every == 0 or position == 50:
            print(f"[a-share50] processed {position}/50 in {time.time() - started:.1f}s", flush=True)

    computed_names = {row["factor"] for row in coverage_records if row["status"] == "computed"}
    for name in FACTOR_NAMES:
        if name in computed_names:
            continue
        message = errors.get(name, "factor did not produce a panel")
        coverage_records.append({"factor": name, "status": "error_or_missing_input", "error": message,
                                 "observations": 0, "coverage_ratio_all_cells": 0.0,
                                 "daily_valid_median": 0, "daily_valid_p10": 0,
                                 "first_valid_date": "", "last_valid_date": ""})
        for h in HORIZONS:
            for period in ("development", "oos", "all"):
                ic_records.append({"factor": name, "horizon": h, "period": period, "n_days": 0,
                                   "ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan,
                                   "positive_ratio": np.nan, "n": 0, "mean": np.nan,
                                   "t_stat": np.nan, "p_value": np.nan, "se": np.nan,
                                   "error": message})
            quantile_summary.append({"factor": name, "horizon": 5, "period": "development"})
            quantile_summary.append({"factor": name, "horizon": 5, "period": "oos"})
            quantile_summary.append({"factor": name, "horizon": 5, "period": "all"})

    # BH is applied within each horizon x period family over all 50 factors;
    # unavailable p-values stay NaN and are not counted as discoveries.
    annotate_bh(ic_records)
    ic_summary = pd.DataFrame(ic_records)
    if not ic_summary.empty:
        ic_summary["direction"] = 0
        for name in FACTOR_NAMES:
            primary_dev = ic_summary[(ic_summary.factor == name) & (ic_summary.horizon == 5) &
                                     (ic_summary.period == "development")]
            direction = 0
            if len(primary_dev) and np.isfinite(primary_dev.iloc[0]["ic_mean"]):
                direction = 1 if primary_dev.iloc[0]["ic_mean"] > 0 else -1
            ic_summary.loc[ic_summary.factor == name, "direction"] = direction
            mask = ic_summary.factor == name
            ic_summary.loc[mask, "directed_ic_mean"] = ic_summary.loc[mask, "ic_mean"] * direction
    quantile_summary = pd.DataFrame(quantile_summary)
    if not quantile_summary.empty and "direction" in ic_summary:
        directions = ic_summary[(ic_summary.horizon == 5) & (ic_summary.period == "development")].set_index("factor")["direction"]
        quantile_summary["frozen_direction"] = quantile_summary.factor.map(directions)
        # Recompute directed group columns with the frozen sign, preserving raw groups.
        for period in ("development", "oos", "all"):
            for name, direction in directions.items():
                mask = (quantile_summary.factor == name) & (quantile_summary.period == period)
                if mask.any():
                    row = quantile_summary.loc[mask].iloc[0]
                    if not bool(row.get("quantile_applicable", False)):
                        long_mean = excess = np.nan
                    elif direction > 0:
                        long_mean, excess = row.get("q5_mean", np.nan), row.get("q_high_excess_mean", np.nan)
                    elif direction < 0:
                        long_mean, excess = row.get("q1_mean", np.nan), row.get("q_low_excess_mean", np.nan)
                    else:
                        long_mean = excess = np.nan
                    quantile_summary.loc[mask, "directed_long_mean"] = long_mean
                    quantile_summary.loc[mask, "directed_long_excess_mean"] = excess

    classifications = []
    for name in FACTOR_NAMES:
        dev = ic_summary[(ic_summary.factor == name) & (ic_summary.horizon == 5) &
                         (ic_summary.period == "development")]
        oos = ic_summary[(ic_summary.factor == name) & (ic_summary.horizon == 5) &
                         (ic_summary.period == "oos")]
        cov = next((row for row in coverage_records if row["factor"] == name), {})
        dev_row = dev.iloc[0].to_dict() if len(dev) else {}
        oos_row = oos.iloc[0].to_dict() if len(oos) else {}
        grade, reason = classify_factor(dev_row, oos_row, cov.get("coverage_ratio_all_cells", 0.0))
        classifications.append({"factor": name, "grade": grade, "grade_reason": reason,
                                "direction": dev_row.get("direction", 0),
                                "development_ic": dev_row.get("ic_mean", np.nan),
                                "development_hac_t": dev_row.get("t_stat", np.nan),
                                "development_q": dev_row.get("q_value", np.nan),
                                "oos_ic": oos_row.get("ic_mean", np.nan),
                                "oos_hac_t": oos_row.get("t_stat", np.nan),
                                "oos_q": oos_row.get("q_value", np.nan)})
    classification_frame = pd.DataFrame(classifications)

    corr_rows, pair_rows = [], []
    if calculate_correlations:
        for name in FACTOR_NAMES:
            if name not in new_monthly:
                corr_rows.append({"factor": name, "nearest_kind": "none", "nearest_factor": "",
                                  "high_redundancy": False, "correlation_days": 0,
                                  "method": "not computed: insufficient factor coverage"})
                continue
            row, pairs = _correlation_rows(name, new_monthly[name], old_monthly, new_monthly, min_samples)
            corr_rows.append(row)
            pair_rows.extend(pairs)

    # Persist canonical artifacts.
    a_share_catalog().to_csv(output / "factor_catalog.csv", index=False, encoding="utf-8-sig")
    ic_summary.to_csv(output / "ic_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ic_daily_records).to_csv(output / "ic_daily.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(subperiod_records).to_csv(output / "subperiod_summary.csv", index=False, encoding="utf-8-sig")
    quantile_summary.to_csv(output / "quantile_returns.csv", index=False, encoding="utf-8-sig")
    if quantile_daily_frames:
        pd.concat(quantile_daily_frames, ignore_index=True).to_csv(output / "quantile_daily.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage_records).to_csv(output / "factor_coverage.csv", index=False, encoding="utf-8-sig")
    classification_frame.to_csv(output / "factor_grades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(corr_rows).to_csv(output / "correlation_redundancy.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_rows).to_csv(output / "factor_correlation_pairs.csv", index=False, encoding="utf-8-sig")

    project_root = Path(__file__).resolve().parents[2]
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_version": _git_revision(project_root),
        "working_tree_dirty": _working_tree_dirty(project_root),
        "python": platform.python_version(),
        "date_range": [str(dates.min().date()), str(dates.max().date())] if len(dates) else [],
        "codes": len(codes), "min_cross_section": min_samples,
        "ic_method": "daily cross-sectional Spearman; pairwise valid observations",
        "label": "T+1 open to T+1+h open; missing open means no hypothetical fill",
        "development_end": "2024-12-31", "oos_start": "2025-01-01",
        "direction_rule": "primary horizon=5; sign of development mean; |HAC t|<1 is unstable",
        "significance": "Newey-West/Bartlett lag=h; BH within each horizon x period family over 50 factors",
        "quantile_method": "five rank groups every fifth signal date; raw mean gross returns, no costs",
        "market_regime": "panel equal-weight market index relative to trailing 120-day mean",
        "correlation_scope": {"codes": len(corr_code_list), "dates": len(month_dates),
                              "frequency": "month-end", "legacy_factors": len(old_monthly)},
        "market_benchmark": "in-panel equal-weight stock return, not an official index",
        "limitations": [
            "No historical index membership, industry, ST, delisting or point-in-time fundamentals; results are not industry/size neutralized and may have survivorship bias.",
            "Forward-adjusted cached prices may be restated after corporate actions; overnight and limit moves can be distorted.",
            "IC and quantile returns are gross diagnostics, not executable after-cost portfolio returns; long-short Q5-Q1 assumes shorting and is not directly feasible for many A-share stocks.",
            "Recent OOS is short and 50 tests remain subject to model/data mining despite BH correction.",
        ],
        "factor_count": len(FACTOR_NAMES),
        "grades": classification_frame["grade"].value_counts().to_dict(),
        "elapsed_seconds": time.time() - started,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[a-share50] outputs: {output}", flush=True)
    print(json.dumps(metadata["grades"], ensure_ascii=False), flush=True)
    return {"output_dir": output, "ic_summary": ic_summary, "grades": classification_frame,
            "coverage": pd.DataFrame(coverage_records), "metadata": metadata}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m quant_lab.a_share_research",
                                     description="Evaluate 50 A-share daily candidates with frozen dev/OOS periods")
    parser.add_argument("--config", help="YAML config path")
    parser.add_argument("--data-dir", help="Local daily CSV directory; overrides config")
    parser.add_argument("--stock-list", help="Optional code list; otherwise scan all eligible local stock files")
    parser.add_argument("--codes", nargs="*", help="Optional explicit codes")
    parser.add_argument("--limit", type=int, help="Limit requested codes after discovery/list reading")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end")
    parser.add_argument("--output-dir")
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--corr-codes", type=int, default=200)
    parser.add_argument("--no-correlations", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings.load(args.config)
    data_dir = Path(args.data_dir) if args.data_dir else settings.data.dir
    audit = {"data_dir": str(data_dir), "selection": "all_eligible_stocks"}
    if args.stock_list or args.codes:
        if args.stock_list:
            from .pipeline import read_code_list
            codes = read_code_list(args.stock_list, args.limit)
        else:
            codes = [normalize_code(c) for c in args.codes]
        audit.update({"daily_files": None, "eligible_stock_files": len(codes),
                      "excluded_non_stock_files": 0})
    else:
        codes, discovery = discover_local_codes(data_dir)
        audit.update(discovery)
    if args.limit and not args.stock_list:
        codes = codes[:args.limit]
    data = load_panel(data_dir, codes, start=args.start, end=args.end)
    loaded = list(data["close"].columns) if "close" in data else []
    audit.update({
        "requested_codes": len(codes), "loaded_codes": len(loaded),
        "missing_or_empty_codes": len(set(codes) - set(loaded)),
        "excluded_not_selected_codes": max(0, audit.get("eligible_stock_files", len(codes)) - len(codes)) if not (args.stock_list or args.codes) else 0,
        "date_range": [str(data["close"].index.min().date()), str(data["close"].index.max().date())] if loaded else [],
        "field_coverage": {
            field: {"observations": int(frame.notna().sum().sum()), "cells": int(frame.size),
                    "ratio": float(frame.notna().mean().mean()) if frame.size else 0.0}
            for field, frame in data.items() if isinstance(frame, pd.DataFrame)
        },
        "adjustment": "Cached prices are used as-is; no corporate-action audit was possible.",
        "survivorship": "No historical delisting universe or index membership was supplied.",
    })
    if not loaded:
        raise SystemExit(f"no usable local data for {len(codes)} codes under {data_dir}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(args.output_dir) if args.output_dir else settings.project_root / "artifacts" / f"a_share50_{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    result = run_research_panels(data, output, min_samples=args.min_samples,
                                 corr_codes=args.corr_codes,
                                 calculate_correlations=not args.no_correlations)
    result["metadata"]["data_audit"] = audit
    (output / "run_metadata.json").write_text(json.dumps(result["metadata"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
