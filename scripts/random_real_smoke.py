"""Fixed-seed real-stock end-to-end smoke validation (not alpha research).

Each seed samples local daily files uniformly.  Reference and publication-dated
share/financial panels are downloaded only for those codes.  Results stay under
artifacts/ and must never be used to select factors or update dedup pools.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.config import Settings  # noqa: E402
from quant_lab.data.announcements import build_announcement_events  # noqa: E402
from quant_lab.data.build_external import (  # noqa: E402
    build_financial_panels,
    build_market_panel,
    build_reference_panels,
)
from quant_lab.pipeline import run_research  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261206, 20261207])
    parser.add_argument("--n-stocks", type=int, default=24)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--run-root", default="artifacts/random_real_smoke")
    parser.add_argument("--run-tag", default="v2", help="suffix for research_<tag>_seed and summary_<tag>.json")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--rebuild-financial-only", action="store_true",
                        help="reuse reference/events/market caches but rebuild PIT financial panels")
    args = parser.parse_args()
    settings = Settings()
    candidates = sorted(p.stem.removeprefix("daily_") for p in settings.data.dir.glob("daily_*.csv"))
    run_root = ROOT / args.run_root
    run_root.mkdir(parents=True, exist_ok=True)
    summary_path = run_root / f"summary_{args.run_tag}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    done = {row["seed"] for row in summary if row.get("metrics_finite") and all(row["metrics_finite"].values())}
    for seed in args.seeds:
        if seed in done:
            print(f"seed {seed}: existing complete result, skipping", flush=True)
            continue
        codes = random.Random(seed).sample(candidates, args.n_stocks)
        external = run_root / f"external_seed{seed}"
        output = run_root / f"research_{args.run_tag}_seed{seed}"
        if not args.skip_download:
            if not args.rebuild_financial_only:
                build_reference_panels(codes, args.start, args.end, external)
            build_financial_panels(codes, args.start, args.end, external,
                                   data_dir=settings.data.dir, availability="pub_date")
            if not args.rebuild_financial_only:
                if not (external / "announcements.csv").exists():
                    build_announcement_events(codes, args.start, args.end, external)
                if not (external / "panels" / "market_return.csv").exists():
                    build_market_panel(external, "2019-01-01", args.end)
        industry_source = ROOT / "artifacts" / "industry" / "industry_history_normalized.csv"
        if industry_source.exists():
            external.mkdir(parents=True, exist_ok=True)
            target = external / industry_source.name
            if not target.exists():
                target.write_bytes(industry_source.read_bytes())
        audit = {"method": "uniform_random_sample_of_local_daily_files",
                 "population": len(candidates), "seed": seed,
                 "requested_n": args.n_stocks, "sampled_codes": codes}
        selected = [
            # All newly completed Alpha101 formulas.
            *(f"alpha{n:03d}" for n in (48, 56, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100)),
            # New JKP reference/risk/high-low/seasonality formulas.
            "age", "market_equity", "rskew_21d", "iskew_capm_21d", "ivol_capm_21d",
            "ivol_capm_252d", "betadown_252d", "beta_dimson_21d", "coskew_21d",
            "corr_1260d", "betabab_1260d", "beta_60m", "bidaskhl_21d",
            "seas_1_1an", "seas_1_1na", "seas_2_5an", "seas_2_5na",
            "seas_6_10an", "seas_6_10na", "seas_11_15an", "seas_11_15na",
            "seas_16_20an", "seas_16_20na",
            # PIT financial adapters and unusual engine.
            "be_me", "sale_me", "at_me", "debt_me", "ni_be", "ocf_at", "gp_at",
            "cash_at", "ebit_sale", "ni_me", "ocf_me", "at_be",
        ]
        result = run_research(settings, codes, args.start, args.end,
                              horizon=5, n_stocks=5, rebalance=5, output_dir=output,
                              max_alpha101=0, factor_sets=["unusual50"],
                              external_data_dir=external, selected_factors=selected,
                              random_seed=seed, sampling_audit=audit)
        metrics = result.get("metrics", {})
        required = ["total_return", "annual_return", "annual_volatility", "sharpe",
                    "max_drawdown", "win_rate"]
        finite = {key: bool(isinstance(metrics.get(key), (int, float, np.number))
                            and np.isfinite(metrics[key])) for key in required}
        factor_count = int(result.get("factor_count",
                                      result.get("metadata", {}).get("factor_count", 0)))
        trades = pd.read_csv(output / "trades.csv")
        equity = pd.read_csv(output / "equity.csv")
        row = {"seed": seed, "codes": codes, "output": str(output),
               "blocked": bool(result.get("blocked", False)), "factor_count": factor_count,
               "metrics": {key: float(value) if isinstance(value, np.number) else value
                           for key, value in metrics.items()},
               "metrics_finite": finite, "n_trades": len(trades),
               "n_buy": int((trades["side"] == "BUY").sum()),
               "n_sell": int((trades["side"] == "SELL").sum()),
               "max_holdings": int(equity["n_holdings"].max()),
               "final_nav": float(equity["nav"].iloc[-1])}
        summary = [item for item in summary if item["seed"] != seed] + [row]
        summary.sort(key=lambda item: item["seed"])
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
