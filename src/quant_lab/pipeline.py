from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import LongOnlyBacktest, compute_metrics
from .config import Settings
from .data.panels import load_panel
from .evaluation import evaluate_factors, time_split
from .research_stats import open_to_open_returns
from .factors.alpha158 import compute_alpha158
from .factors.alpha101 import compute_alpha101, alpha101_catalog
from .factors.jkp import compute_jkp_local
from .training import make_dataset


def _git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root,
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def read_code_list(path: str | Path, limit: int | None = None) -> list[str]:
    codes = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        code = line.replace(",", "\t").split()[0].split(".")[0]
        if code and code not in codes:
            codes.append(code)
    return codes[:limit] if limit else codes


def _ic_weighted_signal(dates: pd.DatetimeIndex, columns: pd.Index,
                        signal_dates: pd.DatetimeIndex, factor_panels: dict[str, pd.DataFrame],
                        weights: pd.Series) -> pd.DataFrame:
    signal = pd.DataFrame(np.nan, index=dates, columns=columns)
    for date in signal_dates:
        score = pd.Series(0.0, index=columns)
        valid_names = pd.Series(0, index=columns, dtype=int)
        used = 0
        for name, weight in weights.items():
            panel = factor_panels.get(name)
            if panel is None or date not in panel.index:
                continue
            cross = panel.loc[date].reindex(columns)
            std = cross.std()
            if not np.isfinite(std) or std <= 1e-12:
                continue
            standardized = (cross - cross.mean()) / std
            valid = standardized.notna()
            score = score.add(standardized.fillna(0) * float(weight), fill_value=0)
            valid_names += valid.astype(int)
            used += 1
        if used:
            score = score.where(valid_names > 0)
            signal.loc[date] = score.replace(0, np.nan)
    return signal


def run_research(settings: Settings, codes: list[str], start: str, end: str,
                 horizon: int = 5, n_stocks: int = 10, rebalance: int = 5,
                 output_dir: str | Path | None = None, max_alpha101: int = 20,
                 alpha101_names: list[str] | None = None,
                 factor_sets: list[str] | None = None,
                 external_data_dir: str | Path | None = None,
                 strict_pit: bool = False,
                 selected_factors: list[str] | None = None,
                 random_seed: int | None = None,
                 sampling_audit: dict | None = None) -> dict:
    started = time.time()
    out = Path(output_dir) if output_dir else settings.artifacts_dir / "latest_research"
    out.mkdir(parents=True, exist_ok=True)
    data = load_panel(settings.data.dir, codes, start=start, end=end)
    print(f"[research] loaded {data['close'].shape} in {time.time() - started:.1f}s", flush=True)
    close = data["close"]
    if close.empty or len(close.index) < 80:
        raise ValueError(f"not enough local data in {settings.data.dir} for {len(codes)} codes")
    factor_panels = {}
    factor_errors: dict[str, str] = {}
    from .data.external import load_external_panels
    from .factors.registry import compute_named_factors
    external, external_audit = load_external_panels(external_data_dir, close.index, close.columns)
    data.update(external)
    selected_sets = set(factor_sets or ([] if selected_factors else ["legacy"]))
    if "all" in selected_sets:
        selected_sets = {"legacy", "a_share50", "unusual50"}
    if selected_factors:
        selected_sets.add("explicit")
    pool_threshold = None
    if "a_share50_dedup095" in selected_sets and "a_share50_dedup090" in selected_sets:
        raise ValueError("choose only one dedup pool per research run")
    for pool_name, threshold in (("a_share50_dedup095", 0.95), ("a_share50_dedup090", 0.90)):
        if pool_name in selected_sets:
            if "a_share50" in selected_sets:
                raise ValueError("a_share50 and a dedup pool are mutually exclusive in one run")
            selected_sets.add("a_share50_pool")
            pool_threshold = threshold
    run_legacy = "legacy" in selected_sets or pool_threshold is not None
    if "explicit" in selected_sets:
        explicit, explicit_errors = compute_named_factors(
            data, selected_factors or [], strict=strict_pit,
            progress=lambda message: print(f"[factors] {message}", flush=True))
        factor_panels.update(explicit)
        factor_errors.update(explicit_errors)
    if run_legacy and (max_alpha101 > 0 or alpha101_names):
        try:
            from .factors.alpha101 import _NAMES
            selected = alpha101_names or sorted(_NAMES)[:max_alpha101]
            factor_panels.update(compute_alpha101(data, names=selected))
        except Exception as exc:
            print(f"Alpha101 skipped: {type(exc).__name__}: {exc}")
    legacy_representatives = set()
    if pool_threshold is not None:
        from .factors.dedup import pool_factor_names
        legacy_representatives = set(pool_factor_names(pool_threshold)["legacy"])
        # Only requested representatives should be computed, not the full legacy set.
        run_legacy = "legacy" in selected_sets
    from .factors.jkp import LOCAL_PRICE_VOLUME
    jkp_names = (sorted(LOCAL_PRICE_VOLUME) if run_legacy else [])
    jkp_names += sorted(name for name in legacy_representatives if name in LOCAL_PRICE_VOLUME and name not in jkp_names)
    for name in jkp_names:
        try:
            factor_panels.update(compute_jkp_local(data, names=[name]))
        except Exception as exc:
            if name in legacy_representatives:
                raise RuntimeError(f"required dedup legacy representative {name} failed: {exc}") from exc
            print(f"JKP {name} skipped: {type(exc).__name__}: {exc}")
    selected158 = []
    if run_legacy:
        # A representative subset keeps the small real-data run fast; all 174
        # remain available through compute_alpha158 and its catalog/tests.
        selected158 = [
            "KMID", "KLEN", "ROC5", "ROC20", "MA5", "MA20", "STD20", "RSV20",
            "CORR20", "CORD20", "CNTP20", "SUMP20", "VMA20", "VSTD20",
        ]
    if pool_threshold is not None:
        selected158 += sorted(name for name in legacy_representatives if name not in selected158)
    if selected158:
        try:
            factor_panels.update(compute_alpha158(data, names=selected158))
        except Exception as exc:
            missing_reps = sorted(set(selected158) & legacy_representatives)
            if missing_reps:
                raise RuntimeError(f"required dedup Alpha158 representatives failed {missing_reps}: {exc}") from exc
            print(f"Alpha158 skipped: {type(exc).__name__}: {exc}")
    if "unusual50" in selected_sets:
        from .factors.a_share_unusual import CANDIDATE_NAMES
        unusual, unusual_errors = compute_named_factors(data, CANDIDATE_NAMES, strict=strict_pit)
        factor_panels.update(unusual)
        factor_errors.update(unusual_errors)
        for name, message in unusual_errors.items():
            print(f"Unusual50 {name} skipped: {message}")
    if "a_share50" in selected_sets or "a_share50_pool" in selected_sets:
        from .factors.a_share import compute_a_share_50
        selected_new = None
        if pool_threshold is not None:
            selected_new = pool_factor_names(pool_threshold)["new"]
        errors = {}
        factor_panels.update(compute_a_share_50(data, names=selected_new, errors=errors))
        if pool_threshold is not None and errors:
            raise RuntimeError(f"required dedup new factors failed: {errors}")
        for name, message in errors.items():
            print(f"A-share50 {name} skipped: {message}")
    if not factor_panels:
        coverage = pd.DataFrame([
            {"factor": name, "observations": 0, "dates_with_values": 0,
             "coverage_ratio": 0.0, "ic_days": 0,
             "real_data_status": "blocked_missing_inputs", "skip_reason": reason}
            for name, reason in sorted(factor_errors.items())
        ])
        coverage.to_csv(out / "factor_coverage.csv", index=False, encoding="utf-8-sig")
        metadata = {"blocked": True, "factor_count": 0, "factor_errors": factor_errors,
                    "external_data": external_audit, "strict_pit": bool(strict_pit),
                    "codes": list(close.columns), "start": str(close.index.min().date()),
                    "end": str(close.index.max().date()), "code_version": _git_revision(settings.project_root),
                    "random_seed": random_seed, "sampling_audit": sampling_audit or {},
                    "selected_factors": selected_factors or []}
        (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
        print(f"[research] no factors computed; blocked report: {out}")
        return {"output_dir": str(out), "metrics": {}, "factor_count": 0,
                "blocked": True, "factor_errors": factor_errors}
    print(f"[research] computed {len(factor_panels)} factors in {time.time() - started:.1f}s", flush=True)
    future = open_to_open_returns(data.get("open", close), horizon, data.get("volume"))
    summary, ic_details = evaluate_factors(factor_panels, future, min_samples=max(3, min(10, len(close.columns) // 3)))
    print(f"[research] full IC in {time.time() - started:.1f}s", flush=True)
    dates = close.index
    train_dates, test_dates = time_split(dates, 0.7, purge_days=0)
    if len(train_dates) > horizon + 1:
        # Signal T uses entry T+1 and exit T+1+h; purge h+1 rows at the boundary.
        train_dates = train_dates[:-(horizon + 1)]
    last_complete_signal = dates[-1 - (horizon + 1)] if len(dates) > horizon + 1 else dates[0]
    test_signal_dates = pd.DatetimeIndex([d for d in test_dates if d <= last_complete_signal])
    train_summary, _ = evaluate_factors(
        {name: panel.loc[train_dates] for name, panel in factor_panels.items()},
        future.loc[train_dates], min_samples=max(3, min(10, len(close.columns) // 3)),
    )
    x_train, y_train = make_dataset(factor_panels, future, train_dates)
    x_test, y_test = make_dataset(factor_panels, future, test_signal_dates)
    model = None
    if len(x_train) >= 100 and len(x_test) >= 10:
        try:
            from sklearn.linear_model import Ridge
            model = Ridge(alpha=1.0).fit(x_train, y_train)
        except ImportError:
            model = None
    if model is not None and len(x_test):
        predictions = pd.Series(model.predict(x_test), index=x_test.index)
        signal = predictions.unstack(level=1).reindex(index=dates, columns=close.columns)
    else:
        # Deterministic composite fitted ONLY on the training interval.
        weights = train_summary.set_index("factor")["ic_mean"].dropna()
        weights = weights[weights > 0]
        signal = _ic_weighted_signal(dates, close.columns, test_signal_dates,
                                     factor_panels, weights)
        if weights.empty or not signal.loc[test_signal_dates].notna().any().any():
            print("no positive training-IC composite; backtest has no positions")
    opens = data.get("open", close)
    backtest = LongOnlyBacktest(settings.backtest, n_stocks=n_stocks, rebalance_period=rebalance,
                                min_names=max(2, min(3, len(close.columns))))
    print(f"[research] model/signal ready in {time.time() - started:.1f}s", flush=True)
    result = backtest.run(signal, opens, close)
    test_equity = result["equity"].loc[result["equity"].index.intersection(test_signal_dates)]
    metrics = compute_metrics(test_equity if len(test_equity) > 2 else result["equity"])
    metrics_full = compute_metrics(result["equity"])
    print(f"[research] backtest finished in {time.time() - started:.1f}s", flush=True)
    summary.to_csv(out / "ic_summary.csv", index=False, encoding="utf-8-sig")
    ic_details.to_csv(out / "ic_daily.csv", encoding="utf-8-sig")
    coverage_rows = []
    for name, panel in factor_panels.items():
        values = panel.reindex(close.index)
        coverage_rows.append({
            "factor": name, "observations": int(values.notna().sum().sum()),
            "dates_with_values": int(values.notna().any(axis=1).sum()),
            "coverage_ratio": float(values.notna().sum().sum() / values.size) if values.size else 0,
            "ic_days": int(ic_details[name].notna().sum()) if name in ic_details else 0,
            "real_data_status": "verified_real_data" if values.notna().any().any() else "no_valid_window_in_sample",
            "skip_reason": factor_errors.get(name, ""),
        })
    for name, reason in factor_errors.items():
        if name in factor_panels:
            continue
        coverage_rows.append({
            "factor": name, "observations": 0, "dates_with_values": 0,
            "coverage_ratio": 0.0, "ic_days": 0,
            "real_data_status": "blocked_missing_inputs", "skip_reason": reason,
        })
    pd.DataFrame(coverage_rows).to_csv(out / "factor_coverage.csv", index=False, encoding="utf-8-sig")
    result["equity"].to_csv(out / "equity.csv", encoding="utf-8-sig")
    result["holdings"].to_csv(out / "holdings.csv", index=False, encoding="utf-8-sig")
    result["trades"].to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_versions": json.loads((settings.project_root / "catalog" / "source_versions.json").read_text(encoding="utf-8-sig")) if (settings.project_root / "catalog" / "source_versions.json").exists() else {},
        "python": platform.python_version(),
        "data_dir": str(settings.data.dir), "start": start, "end": end,
        "requested_codes": len(codes), "codes": list(close.columns),
        "random_seed": random_seed, "sampling_audit": sampling_audit or {},
        "factor_sets": sorted(selected_sets), "selected_factors": selected_factors or [],
        "date_range": [str(dates.min().date()), str(dates.max().date())],
        "horizon": horizon, "n_stocks": n_stocks, "rebalance": rebalance,
        "train_dates": [str(train_dates.min().date()), str(train_dates.max().date())] if len(train_dates) else [],
        "train_signal_dates_after_embargo": len(train_dates),
        "test_dates": [str(test_dates.min().date()), str(test_dates.max().date())] if len(test_dates) else [],
        "test_signal_dates_with_complete_labels": len(test_signal_dates),
        "model": "ridge" if model is not None else "train_ic_weighted_composite",
        "factor_count": len(factor_panels), "metrics": metrics, "metrics_full_period": metrics_full,
        "metric_window": "test_signal_dates_with_complete_labels" if len(test_equity) > 2 else "full_period_fallback",
        "costs": settings.backtest.__dict__,
        "external_data": external_audit,
        "strict_pit": bool(strict_pit),
        "factor_errors": factor_errors,
        "code_version": _git_revision(settings.project_root),
        "notes": ["T日信号，下一交易日开盘成交；信号使用当日及历史数据。",
                  "前复权缓存可能随公司行为重述；结果仅用于研究，不构成投资建议。"],
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"output_dir": out, "metrics": metrics, "metadata": metadata, "ic_summary": summary}
