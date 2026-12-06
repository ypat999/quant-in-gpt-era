"""Development-only correlation replay and strict pool generation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .a_share_research import _legacy_monthly_panels, _month_end_dates, _select_corr_codes, discover_local_codes
from .data.panels import load_panel
from .evaluation import daily_ic
from .factors.a_share import FACTOR_NAMES, compute_a_share_50
from .factors.dedup import generate_pools

STRICT_END = pd.Timestamp("2024-12-23")
DEVELOPMENT_LABEL_END = pd.Timestamp("2024-12-31")


def replay_development_correlations(
    data: dict[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    corr_codes: int = 200,
    min_samples: int = 30,
) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Preserve prices through DEVELOPMENT_LABEL_END so the final T+6 labels can
    # complete inside 2024.  Factor panels and correlation dates are explicitly
    # truncated at STRICT_END below; no 2025+ price enters selection statistics.
    all_dates = pd.DatetimeIndex(data["close"].index)
    label_dates = all_dates[all_dates <= DEVELOPMENT_LABEL_END]
    data = {key: (value.loc[:DEVELOPMENT_LABEL_END] if isinstance(value, pd.DataFrame) else value)
            for key, value in data.items()}
    dates = label_dates[label_dates <= STRICT_END]
    month_dates = _month_end_dates(dates)
    codes = _select_corr_codes(list(data["close"].columns), corr_codes)
    old_panels = _legacy_monthly_panels(data, month_dates, codes)
    new_panels = compute_a_share_50(data, names=FACTOR_NAMES, strict=True)
    new_monthly = {name: panel.reindex(index=month_dates, columns=codes) for name, panel in new_panels.items()}
    coverage_rows = []
    for name, panel in {**old_panels, **new_monthly}.items():
        values = panel.reindex(index=month_dates, columns=codes).to_numpy(float)
        coverage_rows.append({
            "factor": name,
            "coverage_ratio_all_cells": float(np.isfinite(values).mean()) if values.size else 0.0,
        })
    pd.DataFrame(coverage_rows).to_csv(root / "development_factor_coverage.csv", index=False)
    from .research_stats import newey_west_mean, open_to_open_returns
    future = open_to_open_returns(data["open"], 5, data.get("volume"))
    new_stats = []
    for name, panel in new_panels.items():
        ic = daily_ic(panel.reindex(dates), future, min_samples=min_samples).dropna()
        hac = newey_west_mean(ic, lag=5)
        new_stats.append({
            "factor": name, "horizon": 5, "period": "development",
            "n_days": len(ic), "ic_mean": ic.mean() if len(ic) else np.nan,
            "t_stat": hac["t_stat"],
        })
    pd.DataFrame(new_stats).to_csv(root / "development_new_stats.csv", index=False,
                                  encoding="utf-8", lineterminator="\n")
    records = []
    for name, panel in new_monthly.items():
        for other, old in old_panels.items():
            series = daily_ic(panel, old, min_samples=min_samples).dropna()
            if len(series):
                records.append(_pair_record(name, other, "old", series))
        for other, other_panel in new_monthly.items():
            if other <= name:
                continue
            series = daily_ic(panel, other_panel, min_samples=min_samples).dropna()
            if len(series):
                records.append(_pair_record(name, other, "new", series))
    pairs = pd.DataFrame(records)
    pairs.to_csv(root / "correlation_pairs_dev.csv", index=False, encoding="utf-8-sig")
    monthly_rows = []
    # Recompute only edges for monthly evidence; keep the artifact small by storing
    # month-end long records only for pairs that reach 0.90 in development mean abs.
    for row in records:
        if row["mean_abs_spearman"] < 0.90:
            continue
        left = row["factor"]
        right = row["other_factor"]
        left_panel = new_monthly[left] if left in new_monthly else old_panels[left]
        right_panel = new_monthly[right] if right in new_monthly else old_panels[right]
        series = daily_ic(left_panel, right_panel, min_samples=min_samples).dropna()
        for date, value in series.items():
            monthly_rows.append({"date": date, "factor": left, "other_factor": right, "spearman": value})
    pd.DataFrame(monthly_rows).to_csv(root / "correlation_monthly_edges.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strict_end": str(STRICT_END.date()), "month_end_count": len(month_dates),
        "codes": len(codes), "min_samples": min_samples,
        "legacy_panels": len(old_panels), "new_panels": len(new_monthly),
        "pair_count": len(pairs), "max_month": str(month_dates.max().date()),
        "label_scope": "signals/factors/correlation <=2024-12-23; T+6 exits may complete through 2024-12-31 only; no 2025+ prices",
    }
    (root / "correlation_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return pairs


def compute_development_legacy_stats(data: dict[str, pd.DataFrame], pairs: pd.DataFrame,
                                     output_dir: str | Path, min_samples: int = 30) -> pd.DataFrame:
    """Recompute old-factor ranking statistics using only development labels."""
    from .portfolio_research import _load_legacy_panels
    from .research_stats import newey_west_mean, open_to_open_returns

    root = Path(output_dir)
    old_names = sorted({
        str(row.other_factor)
        for row in pairs.itertuples(index=False)
        if row.other_kind == "old" and float(row.mean_abs_spearman) >= 0.90
    })
    dates = pd.DatetimeIndex(data["close"].index)
    if dates.max() > DEVELOPMENT_LABEL_END:
        raise ValueError("legacy development stats require input truncated at 2024-12-31 or earlier")
    dev_dates = dates[dates <= STRICT_END]
    future = open_to_open_returns(data["open"], 5, data.get("volume"))
    coverage_path = root / "development_factor_coverage.csv"
    coverage = (pd.read_csv(coverage_path).set_index("factor")["coverage_ratio_all_cells"]
                if coverage_path.exists() else pd.Series(dtype=float))
    rows = []
    for name in old_names:
        panel = _load_legacy_panels(data, [name]).get(name)
        if panel is None:
            continue
        ic = daily_ic(panel.reindex(dev_dates), future, min_samples=min_samples).dropna()
        hac = newey_west_mean(ic, lag=5)
        rows.append({
            "factor": name, "n_days": len(ic), "ic_mean": ic.mean() if len(ic) else np.nan,
            "t_stat": hac["t_stat"], "coverage_ratio": float(coverage.get(name, np.nan)),
        })
    legacy = pd.DataFrame(rows, columns=["factor", "n_days", "ic_mean", "t_stat", "coverage_ratio"])
    legacy.to_csv(root / "development_legacy_stats.csv", index=False, encoding="utf-8", lineterminator="\n")
    return legacy


def _pair_record(name: str, other: str, kind: str, series: pd.Series) -> dict:
    return {
        "factor": name, "other_factor": other, "other_kind": kind,
        "mean_spearman": series.mean(), "mean_abs_spearman": series.abs().mean(),
        "max_abs_daily_spearman": series.abs().max(), "n_months": len(series),
    }


def build_strict_pools(pairs: pd.DataFrame, artifact_dir: str | Path,
                       catalog_dir: str | Path, *,
                       legacy_stats_path: str | Path) -> dict:
    root = Path(artifact_dir)
    metadata_path = root / "correlation_metadata.json"
    if not metadata_path.exists():
        raise ValueError("strict pool requires correlation_metadata.json with max_month <= 2024-12-23")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if pd.Timestamp(metadata.get("max_month", "NaT")) > STRICT_END:
        raise ValueError("strict correlation metadata contains months after 2024-12-23")
    if str(metadata.get("strict_end", "")) != str(STRICT_END.date()):
        raise ValueError("strict correlation metadata has unexpected strict_end")
    expected_months = metadata.get("month_end_count")
    if expected_months is not None and "n_months" in pairs.columns:
        numeric_months = pd.to_numeric(pairs["n_months"], errors="coerce")
        if numeric_months.isna().any() or (numeric_months > int(expected_months)).any():
            raise ValueError("pair n_months exceeds development month-end count; refusing external pairs")
    monthly_path = root / "correlation_monthly_edges.csv"
    if monthly_path.exists():
        monthly_dates = pd.to_datetime(pd.read_csv(monthly_path, usecols=["date"])["date"], errors="coerce")
        if monthly_dates.isna().any() or (monthly_dates > STRICT_END).any():
            raise ValueError("monthly correlation evidence contains dates after 2024-12-23")
    new_stats_path = root / "development_new_stats.csv"
    if not new_stats_path.exists():
        raise ValueError("strict pool requires development_new_stats.csv; rerun correlation replay")
    ic_summary = pd.read_csv(new_stats_path)
    # Representative selection must not use full-sample coverage.  Development
    # IC/HAC rows are already frozen; recompute coverage on the same <= cutoff
    # monthly panels used for correlation and pass it through a separate file.
    strict_coverage_path = root / "development_factor_coverage.csv"
    if not strict_coverage_path.exists():
        raise ValueError("strict pool requires development_factor_coverage.csv; rerun correlation replay")
    coverage = pd.read_csv(strict_coverage_path)
    legacy_stats_file = Path(legacy_stats_path)
    if not legacy_stats_file.exists():
        raise ValueError(f"strict pool requires development-only legacy stats: {legacy_stats_file}")
    legacy = pd.read_csv(legacy_stats_file)
    # Never let legacy stats' coverage_ratio replace the strict development
    # coverage computed from month-end panels (the full catalog file may carry
    # full-sample coverage).
    legacy = legacy.drop(columns=["coverage_ratio"], errors="ignore")
    if {"n_days", "ic_mean", "t_stat"} - set(legacy.columns):
        raise ValueError("legacy development stats missing required columns")
    # Generate into a temporary directory, then rename files and summary keys so
    # full-sample catalogs remain untouched.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        pools = generate_pools(pairs, ic_summary, coverage, legacy_dev_stats=legacy, output_dir=tmp)
        for threshold, pool in pools.items():
            tag = f"{int(threshold * 100):03d}"
            frame = pool.frame
            frame["pool_name"] = f"a_share_strict_dedup_{tag}"
            frame.to_csv(Path(catalog_dir) / f"a_share_strict_dedup_{tag}.csv",
                         index=False, encoding="utf-8", lineterminator="\n")
        summary = json.loads((Path(tmp) / "a_share_dedup_summary.json").read_text(encoding="utf-8"))
    summary["sample_scope"] = ("factor/correlation/IC signal dates and coverage through 2024-12-23; "
                               "T+6 label exits may complete through 2024-12-31; no 2025+ data")
    summary["correlation_method"] = summary["correlation_method"].replace(
        "108 month-end dates", "development month-end dates")
    summary["coverage_scope"] = "development month-end x 200 correlation stocks; not full-sample coverage"
    metadata_path = root / "correlation_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        summary["correlation_sample"] = {
            "max_month": metadata.get("max_month"), "month_end_count": metadata.get("month_end_count"),
            "codes": metadata.get("codes"), "min_samples": metadata.get("min_samples"),
            "strict_end": metadata.get("strict_end"), "label_scope": metadata.get("label_scope"),
        }
    summary["selection_rule"] += " Strict pools additionally recompute legacy IC/HAC and require development-only coverage."
    for threshold, info in summary["pools"].items():
        tag = f"{int(float(threshold) * 100):03d}"
        info["file"] = f"a_share_strict_dedup_{tag}.csv"
    target = Path(catalog_dir) / "a_share_strict_dedup_summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
                      encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    import argparse
    from .config import Settings

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="artifacts/strict_dedup_dev")
    parser.add_argument("--catalog-dir", default="catalog")
    parser.add_argument("--corr-codes", type=int, default=200)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse-pairs", action="store_true")
    parser.add_argument("--legacy-stats", default="artifacts/strict_dedup_dev/development_legacy_stats.csv")
    parser.add_argument("--skip-legacy-stats", action="store_true")
    args = parser.parse_args()
    root = Path(args.output_dir)
    settings = Settings.load()
    data_dir = Path(args.data_dir) if args.data_dir else settings.data.dir
    codes, _ = discover_local_codes(data_dir)
    if args.limit:
        codes = codes[:args.limit]
    needs_data = not (args.reuse_pairs and args.skip_legacy_stats)
    data = None
    if needs_data:
        data = load_panel(data_dir, codes, start="2018-01-01", end="2024-12-31")
    if args.reuse_pairs and (root / "correlation_pairs_dev.csv").exists():
        pairs = pd.read_csv(root / "correlation_pairs_dev.csv")
    else:
        pairs = replay_development_correlations(data, root, corr_codes=args.corr_codes)
    if not args.skip_legacy_stats:
        compute_development_legacy_stats(data, pairs, root)
    summary = build_strict_pools(
        pairs, root, args.catalog_dir, legacy_stats_path=args.legacy_stats)
    for threshold, info in summary["pools"].items():
        print(threshold, "selected_new", info["selected_new_count"],
              "removed", info["removed_new"], "legacy", info["legacy_representatives"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
