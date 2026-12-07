"""Full-library ETF factor audit and regularized walk-forward combinations.

This is deliberately separate from the small fixed eight-feature baseline.
Every registered factor is documented; every factor with a local computation
entry point is attempted.  Blocked fundamental/event factors remain NaN and
are never imputed as zero.

Selection is repeated inside each training window.  Full-sample IC columns in
the factor encyclopedia are descriptive only and must not be used to claim
independent test performance.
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
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.data.external import load_external_panels  # noqa: E402
from quant_lab.etf_model import (  # noqa: E402
    adjust_fund_events, execution_aligned_labels, risk_exposure, weekly_signal_dates,
)
from quant_lab.evaluation import daily_ic  # noqa: E402
try:
    from quant_lab.factor_catalog_docs import build_documentation  # noqa: E402
except ImportError:
    build_documentation = None
from quant_lab.factors.registry import (  # noqa: E402
    ALPHA101_NAMES, ALPHA158_NAMES, ASHARE50_NAMES, JKP_CATALOG, JKP_NAMES,
    UNUSUAL_NAMES, available_factor_names, compute_named_factors,
)
from etf_walk_forward import (  # noqa: E402
    DEFAULT_INDEX, annual_returns, load_etf_panels, run_backtest,
)
from theme_factor_backtest import ETF_CODES, realized_trade_stats  # noqa: E402

FAMILY_BY_NAME = {}
for _family, _names in {
    "alpha101": ALPHA101_NAMES, "alpha158": ALPHA158_NAMES,
    "a_share50": ASHARE50_NAMES, "unusual50": UNUSUAL_NAMES, "jkp153": JKP_NAMES,
}.items():
    for _name in _names:
        FAMILY_BY_NAME[_name] = _family


def factor_metadata() -> pd.DataFrame:
    frames = []
    for family, path in (
        ("alpha101", "alpha101.csv"), ("alpha158", "alpha158.csv"),
        ("a_share50", "a_share_50.csv"), ("unusual50", "a_share_unusual_candidates.csv"),
    ):
        frame = pd.read_csv(ROOT / "catalog" / path)
        frame["family"] = family
        frames.append(frame)
    jkp = JKP_CATALOG.reset_index().rename(columns={"index": "name"})
    jkp["family"] = "jkp153"
    frames.append(jkp)
    meta = pd.concat(frames, ignore_index=True, sort=False)
    known = set(available_factor_names(include_blocked=True))
    missing = known - set(meta.name)
    if missing:
        raise RuntimeError(f"catalog metadata missing factors: {sorted(missing)[:10]}")
    meta = meta.drop_duplicates("name", keep="first")
    meta["registered"] = True
    meta["computable_entry"] = meta.name.isin(available_factor_names(False))
    meta["family"] = meta.name.map(FAMILY_BY_NAME)
    if build_documentation is not None:
        meta = build_documentation(meta)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=r"D:\work\quant\stock_data\csv")
    parser.add_argument("--external-dir", default="artifacts/theme_factor_backtest/external")
    parser.add_argument("--index-file", default=str(DEFAULT_INDEX))
    parser.add_argument("--output-dir", default="artifacts/etf_full_factors")
    parser.add_argument("--catalog-output", default="catalog/factor_encyclopedia.csv")
    parser.add_argument("--cache-name", default="etf_all_registered.npz")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--end", default="2026-12-04")
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--max-per-family", type=int, default=20)
    parser.add_argument("--ensemble-k", type=int, default=30)
    parser.add_argument("--min-train-weeks", type=int, default=40)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cache = out / args.cache_name
    started = time.time()

    meta = factor_metadata()
    meta.to_csv(ROOT / args.catalog_output, index=False, encoding="utf-8-sig",
                lineterminator="\n")
    meta.to_csv(out / "factor_encyclopedia.csv", index=False, encoding="utf-8-sig")
    index_frame = pd.read_csv(args.index_file, parse_dates=["date"]).set_index("date").sort_index()
    calendar = pd.DatetimeIndex(index_frame.loc["2010-01-01":args.end].index)
    raw = load_etf_panels(Path(args.data_dir), ETF_CODES, calendar, args.end)
    adjusted, events = adjust_fund_events(raw["open"], raw["high"], raw["low"], raw["close"])
    data = {**raw, **adjusted}
    first_dates = raw["close"].apply(lambda column: column.first_valid_index())
    data["listing_age_days"] = pd.DataFrame(
        {code: (calendar - first_dates[code]).days for code in raw["close"].columns},
        index=calendar)
    events.to_csv(out / "data_event_audit.csv", index=False, encoding="utf-8-sig")
    ext_path = ROOT / args.external_dir
    if ext_path.exists():
        ext, _ = load_external_panels(ext_path, calendar, raw["close"].columns)
        # ETFs have no stock financial/holder data.  Only the shared market
        # return and reference fields are relevant to local price factors.
        for key in ("market_return",):
            if key in ext:
                data[key] = ext[key]
    market_path = ext_path / "panels" / "market_return.csv"
    if market_path.exists():
        market = pd.read_csv(market_path, parse_dates=["date"]).set_index("date")
        data["market_return"] = market.reindex(calendar)

    names = available_factor_names(False)
    if cache.exists() and args.reuse_cache:
        payload = np.load(cache, allow_pickle=True)
        dates = pd.DatetimeIndex(payload["dates"])
        columns = pd.Index(payload["columns"]).astype(str)
        errors = json.loads(str(payload["errors"]))
        factors = {name: pd.DataFrame(payload[name], index=dates, columns=columns)
                   for name in payload["factor_names"]}
        factors = {name: frame.apply(pd.to_numeric, errors="coerce")
                   for name, frame in factors.items()}
        print(f"loaded {len(factors)} cached panels", flush=True)
    else:
        factors, errors = compute_named_factors(
            data, names, strict=False,
            progress=lambda message: print(message, flush=True))
        arrays = {name: frame.reindex(index=calendar, columns=raw["close"].columns)
                  .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                  for name, frame in factors.items()}
        np.savez_compressed(
            cache, **arrays, dates=calendar.to_numpy(),
            columns=raw["close"].columns.to_numpy(),
            factor_names=np.array(list(factors), dtype=object),
            errors=json.dumps(errors, ensure_ascii=False))
        dates, columns = calendar, raw["close"].columns
        print(f"computed {len(factors)} panels, {len(errors)} errors", flush=True)

    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(data["open"], calendar, slots)
    future = labels.forward
    start, train_end = pd.Timestamp(args.start), pd.Timestamp(args.train_end)
    analysis = calendar[(calendar >= start) & (calendar <= args.end)]
    test_dates = analysis[analysis > train_end]
    test_slots = slots.intersection(test_dates)
    exposure, risk_features, risk_rules = risk_exposure(index_frame["close"], calendar,
                                                        args.train_end)

    # Full-sample descriptive audit, never used for walk-forward selection.
    audit_rows = []
    rank_panels = {}
    for name in sorted(set(meta.name) | set(factors) | set(errors)):
        family = FAMILY_BY_NAME.get(name, "unknown")
        row = {"name": name, "family": family, "attempted": name in names,
               "computed": name in factors, "error": errors.get(name, "")}
        if name not in factors:
            audit_rows.append(row)
            continue
        frame = factors[name].reindex(index=analysis, columns=columns)
        frame = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = np.isfinite(frame.to_numpy(dtype=float))
        row.update({
            "observations": int(finite.sum()),
            "coverage": float(finite.mean()),
            "active_dates": int((finite.sum(axis=1) >= 5).sum()),
            "latest_nonmissing_date": str(frame.notna().any(axis=1).loc[lambda x: x].index.max().date())
            if frame.notna().any(axis=1).any() else "",
        })
        # Rankings use only the current cross-section.  The audit IC uses the
        # exact execution-aligned open-to-open label.
        ranked = frame.rank(axis=1, pct=True) - 0.5
        rank_panels[name] = ranked.astype(np.float32)
        ic = daily_ic(ranked, future, min_samples=5)
        all_ic = ic.loc[ic.index.intersection(test_slots)]
        train_ic = ic.loc[ic.index.intersection(slots[slots <= train_end])]
        row.update({
            "ic_weeks_test_descriptive": int(len(all_ic)),
            "ic_mean_test_descriptive": float(all_ic.mean()) if len(all_ic) else np.nan,
            "icir_test_descriptive": float(all_ic.mean() / all_ic.std()) if len(all_ic) > 1 and all_ic.std() > 0 else np.nan,
            "ic_mean_train_initial": float(train_ic.mean()) if len(train_ic) else np.nan,
            "ic_weeks_train_initial": int(len(train_ic)),
        })
        audit_rows.append(row)
    audit = pd.DataFrame(audit_rows)
    encyclopedia = meta.merge(audit, on=["name", "family"], how="left", suffixes=("", "_run"))
    encyclopedia["etf_model_usable"] = ((encyclopedia.coverage.fillna(0) >= 0.02) &
                                        (encyclopedia.active_dates.fillna(0) >= 40))
    encyclopedia.to_csv(out / "factor_encyclopedia.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(out / "factor_run_audit.csv", index=False, encoding="utf-8-sig")

    # Annual selection, correlation de-duplication and model fitting.
    predictions = {"ensemble": pd.DataFrame(np.nan, index=calendar, columns=columns),
                   "ridge60": pd.DataFrame(np.nan, index=calendar, columns=columns)}
    selection_rows, coefficient_rows, model_rows = [], [], []
    for year in range(2022, calendar[-1].year + 1):
        year_slots = test_slots[test_slots.year == year]
        if year_slots.empty:
            continue
        cutoff = pd.Timestamp(f"{year}-01-01")
        train_dates = slots[(slots >= start) &
                            ((slots <= train_end) | (slots.year < year))]
        train_dates = train_dates[labels.exit_dates.reindex(train_dates) < cutoff]
        candidates = []
        for name, ranked in rank_panels.items():
            ic = daily_ic(ranked.loc[train_dates], future, min_samples=5)
            if len(ic) < args.min_train_weeks:
                continue
            mean_ic = float(ic.mean())
            std_ic = float(ic.std())
            if not np.isfinite(mean_ic) or abs(mean_ic) < 0.005:
                continue
            direction = 1 if mean_ic > 0 else -1
            candidates.append({"factor": name, "family": FAMILY_BY_NAME.get(name, "unknown"),
                               "train_ic": mean_ic, "train_icir": mean_ic / std_ic if std_ic > 0 else np.nan,
                               "train_weeks": len(ic), "direction": direction,
                               "score": abs(mean_ic) * np.sqrt(len(ic))})
        candidates.sort(key=lambda x: x["score"], reverse=True)
        selected, family_counts = [], {}
        # Stack each training cross-section once.  Pairwise complete cases are
        # then cheap; repeated MultiIndex joins were the main runtime cost.
        train_flat = {}
        for candidate in candidates:
            name = candidate["factor"]
            series = rank_panels[name].loc[train_dates].stack(future_stack=True)
            series.index = series.index.set_names(["date", "code"])
            train_flat[name] = series
        # Correlation de-duplication is estimated on training weekly ranks.
        for candidate in candidates:
            family = candidate["family"]
            if family_counts.get(family, 0) >= args.max_per_family:
                continue
            name = candidate["factor"]
            panel = rank_panels[name]
            duplicate = False
            for other in selected:
                both = pd.concat([train_flat[name], train_flat[other]], axis=1,
                                 join="inner").dropna()
                if len(both) < 100:
                    continue
                corr = both.iloc[:, 0].corr(both.iloc[:, 1])
                if np.isfinite(corr) and abs(corr) >= 0.95:
                    duplicate = True
                    break
            if duplicate:
                continue
            selected.append(name)
            family_counts[family] = family_counts.get(family, 0) + 1
            selection_rows.append({"year": year, **candidate, "selected_rank": len(selected)})
            if len(selected) >= args.top_k:
                break
        if not selected:
            print(f"[{year}] no selected factors", flush=True)
            continue
        ensemble_members = selected[:args.ensemble_k]
        for date in year_slots:
            scores, count = None, None
            for name in ensemble_members:
                piece = rank_panels[name].loc[date] * next(x["direction"] for x in candidates if x["factor"] == name)
                valid = piece.notna()
                scores = piece.fillna(0) if scores is None else scores.add(piece.fillna(0), fill_value=0)
                count = valid.astype(int) if count is None else count.add(valid.astype(int), fill_value=0)
            predictions["ensemble"].loc[date] = scores / count.replace(0, np.nan)
        # Ranks are centered at zero; missing rank values use that neutral
        # median only after a fund has at least one third of selected factors.
        from quant_lab.etf_model import fit_ridge_pooled, predict_slots
        model = fit_ridge_pooled(rank_panels, labels, train_dates, alpha=100.0,
                                 feature_names=selected, fill_missing=0.0)
        predicted = predict_slots(model, rank_panels, year_slots, feature_names=selected,
                                   min_valid=max(3, len(selected) // 3), fill_missing=0.0)
        predictions["ridge60"].loc[year_slots] = predicted
        coefficient_rows.append({"year": year, **dict(zip(selected, model.coef_))})
        model_rows.append({"year": year, "train_weeks": len(train_dates),
                           "candidates": len(candidates), "selected": len(selected),
                           "ensemble_k": len(ensemble_members), "ridge_features": len(selected),
                           "family_counts": json.dumps(family_counts, ensure_ascii=False)})
        pd.DataFrame(selection_rows).to_csv(out / "annual_factor_selection.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(model_rows).to_csv(out / "training_summary.csv", index=False, encoding="utf-8-sig")
        print(f"[{year}] candidates={len(candidates)} selected={len(selected)} families={family_counts}", flush=True)

    pd.DataFrame(selection_rows).to_csv(out / "annual_factor_selection.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(model_rows).to_csv(out / "training_summary.csv", index=False, encoding="utf-8-sig")
    if coefficient_rows:
        pd.DataFrame(coefficient_rows).to_csv(out / "ridge_coefficients.csv", index=False, encoding="utf-8-sig")

    # Weekly prediction audit for ensemble.
    pred_rows = []
    for date in test_slots:
        signal = predictions["ensemble"].loc[date].dropna()
        if signal.empty:
            continue
        top = signal.nlargest(min(5, len(signal))).index
        bottom = signal.nsmallest(min(5, len(signal))).index
        actual = future.loc[date]
        ic = signal.corr(actual, method="spearman")
        pred_rows.append({"date": date, "exit_date": labels.exit_dates.loc[date],
                          "ic": ic, "n_scores": len(signal),
                          "top_return": actual.reindex(top).mean(),
                          "bottom_return": actual.reindex(bottom).mean(),
                          "universe_return": actual.mean(),
                          "spread_top_bottom": actual.reindex(top).mean() - actual.reindex(bottom).mean(),
                          "top_codes": ",".join(top), "state": risk_features.loc[date, "state"]})
    pred_audit = pd.DataFrame(pred_rows)
    pred_audit.to_csv(out / "prediction_audit.csv", index=False, encoding="utf-8-sig")

    rows, equity_frames = [], {}
    variants = {
        "ensemble_long": ("ensemble", None, 1.0),
        "ensemble_risk_sized": ("ensemble", exposure, 1.0),
        "ensemble_cost2": ("ensemble", None, 2.0),
        "ridge60_long": ("ridge60", None, 1.0),
    }
    for name, (kind, exp, cost) in variants.items():
        result = run_backtest(predictions[kind], data, dates, test_slots, 5, cost, exp)
        eq = result["equity"].loc[test_dates]
        rows.append({"strategy": name, **__import__("quant_lab.backtest", fromlist=["compute_metrics"]).compute_metrics(eq),
                     **realized_trade_stats(result["trades"]), "n_trades": len(result["trades"]),
                     **{f"ret_{k}": v for k, v in annual_returns(eq).items()}})
        result["trades"].to_csv(out / f"trades_{name}.csv", index=False, encoding="utf-8-sig")
        eq.to_csv(out / f"equity_{name}.csv", encoding="utf-8-sig")
        equity_frames[name] = eq
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "strategy_summary.csv", index=False, encoding="utf-8-sig")

    latest_date = slots[-1]
    latest_rows = []
    for kind, prediction in predictions.items():
        scores = prediction.loc[latest_date].dropna().sort_values(ascending=False)
        for rank, (code, score) in enumerate(scores.head(10).items(), 1):
            latest_rows.append({"model": kind, "signal_date": latest_date, "code": code,
                                "rank": rank, "score": score,
                                "raw_close": raw["close"].loc[latest_date, code],
                                "state": risk_features.loc[latest_date, "state"],
                                "exposure_limit": exposure.loc[latest_date]})
    pd.DataFrame(latest_rows).to_csv(out / "latest_targets.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "factor_count_registry": len(meta), "attempted": len(names), "computed_panels": len(factors),
        "errors": len(errors), "start": args.start, "train_end": args.train_end, "end": args.end,
        "selection": "annual train-only IC sign/rank, abs(IC)*sqrt(n), max 20/family, abs(rank correlation)<0.95, top60",
        "warnings": "Selection still has multiple-testing and small-universe overfit risk; test period was inspected in prior experiments; fixed 25 ETF representative universe; approximate fund event adjustment; no fabricated alternative data.",
        "risk_rules": risk_rules, "elapsed_seconds": time.time() - started,
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(summary[["strategy", "total_return", "sharpe", "max_drawdown", "n_trades"]].to_string(index=False))
    print(f"[done] {out} in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
