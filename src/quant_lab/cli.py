from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .data.panels import load_local_history
from .factors.alpha101 import alpha101_catalog, write_catalog as write_alpha101
from .factors.alpha158 import alpha158_catalog, write_catalog as write_alpha158
from .factors.a_share import a_share_catalog, write_catalog as write_a_share
from .factors.a_share_unusual import unusual_candidates_catalog, write_catalog as write_unusual
from .factors.jkp import jkp_catalog, write_catalog as write_jkp
from .strategies.library_151 import coverage_frame as strategies_frame, write_catalog as write_strategies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quant-lab", description="Traceable factor research and A-share backtests")
    parser.add_argument("--config", help="YAML config path")
    parser.add_argument("--data-dir", help="Override local CSV data directory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalog", help="Generate all coverage CSV files and summary")
    sub.add_parser("coverage", help="Print coverage counts without writing")

    dedup = sub.add_parser("dedup", help="Rebuild correlation-deduplicated A-share pools from existing artifacts")
    dedup.add_argument("--from-artifacts", required=True, help="Directory containing correlation and development-stat artifacts")
    dedup.add_argument("--pool-mode", choices=["full", "strict"], default="full")

    check = sub.add_parser("data-check", help="Read local cached bars for a few codes")
    check.add_argument("codes", nargs="+")
    check.add_argument("--start")
    check.add_argument("--end")

    research = sub.add_parser("research", help="Run local factor IC evaluation and next-open backtest")
    research.add_argument("--codes", nargs="*", help="Stock codes; alternative to --stock-list")
    research.add_argument("--stock-list", help="Text/CSV list, one code per line")
    research.add_argument("--random-seed", type=int, help="Uniformly sample --limit real local stocks with this seed")
    research.add_argument("--limit", type=int, default=30)
    research.add_argument("--start", default="2022-01-01")
    research.add_argument("--end")
    research.add_argument("--horizon", type=int, default=5)
    research.add_argument("--n-stocks", type=int, default=10)
    research.add_argument("--rebalance", type=int, default=5)
    research.add_argument("--output-dir")
    research.add_argument("--max-alpha101", type=int, default=20,
                          help="Limit Alpha101 factors for the small research run; 0 disables")
    research.add_argument("--alpha101", default="", help="Comma-separated Alpha101 names, overrides --max-alpha101")
    research.add_argument("--factor-set", default=None,
                          help="legacy(default),a_share50,unusual50,a_share50_dedup095,a_share50_dedup090 or all; comma-separated")
    research.add_argument("--factors", default="", help="Comma-separated explicit factor names across families")
    research.add_argument("--external-data-dir", help="Directory containing aligned external panels and manifest.json")
    research.add_argument("--strict-pit", action="store_true", help="Fail on missing required external/PIT inputs")
    research.add_argument("--a-share50", action="store_true", help="Add the 50 A-share research factors")

    update = sub.add_parser("update-data", help="Explicitly run online data update")
    update.add_argument("--threads", type=int, default=5)
    update.add_argument("--stocks-only", action="store_true")
    return parser


def _settings(args) -> Settings:
    settings = Settings.load(args.config)
    if args.data_dir:
        from .config import DataSettings
        settings.data = DataSettings(**{**settings.data.__dict__, "dir": args.data_dir})
    return settings


def _coverage() -> dict[str, dict]:
    frames = {
        "alpha101": alpha101_catalog(),
        "alpha158": alpha158_catalog(),
        "a_share50": a_share_catalog(),
        "unusual50": unusual_candidates_catalog(),
        "jkp153": jkp_catalog(),
        "strategies151": strategies_frame(),
    }
    result = {}
    for name, frame in frames.items():
        item = {"total": len(frame), "status": frame["status"].value_counts().to_dict()}
        if "implementation_status" in frame:
            item["implementation_status"] = frame["implementation_status"].value_counts().to_dict()
        result[name] = item
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = _settings(args)
    if args.command == "coverage":
        print(json.dumps(_coverage(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "dedup":
        from .factors.dedup import rebuild_dedup_from_artifacts
        summary = rebuild_dedup_from_artifacts(args.from_artifacts, pool_mode=args.pool_mode)
        print(json.dumps({key: {"selected_new": value["selected_new_count"],
                                "removed_new": value["removed_new_count"],
                                "legacy_representatives": value["legacy_representatives"]}
                           for key, value in summary["pools"].items()}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "catalog":
        paths = [write_alpha101(), write_alpha158(), write_a_share(), write_unusual(),
                 write_jkp(), write_strategies()]
        summary = _coverage()
        summary_path = Path(__file__).resolve().parents[2] / "catalog" / "coverage_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        for path in paths:
            print(path)
        print(summary_path)
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    if args.command == "data-check":
        for code in args.codes:
            df = load_local_history(settings.data.dir, code, args.start, args.end)
            if df.empty:
                print(f"{code}: no local data")
            else:
                print(f"{code}: {len(df)} rows, {df.index.min().date()} .. {df.index.max().date()}")
        return 0
    if args.command == "research":
        from .pipeline import read_code_list, run_research
        import random
        sampling_audit = {}
        if args.random_seed is not None:
            if args.stock_list or args.codes:
                raise SystemExit("--random-seed cannot be combined with --codes/--stock-list")
            data_path = Path(settings.data.dir)
            candidates = sorted(p.stem.removeprefix("daily_") for p in data_path.glob("daily_*.csv"))
            if args.limit > len(candidates):
                raise SystemExit(f"--limit {args.limit} exceeds {len(candidates)} local stocks")
            codes = random.Random(args.random_seed).sample(candidates, args.limit)
            sampling_audit = {"method": "uniform_random_sample_of_local_daily_files",
                              "population": len(candidates), "seed": args.random_seed,
                              "requested_n": args.limit, "sampled_codes": codes}
        elif args.stock_list:
            codes = read_code_list(args.stock_list, args.limit)
        elif args.codes:
            codes = args.codes[:args.limit]
        else:
            default_list = settings.project_root / "hs300_stocks.txt"
            codes = read_code_list(default_list, args.limit)
        factor_sets = [x.strip() for x in (args.factor_set or "").split(",") if x.strip()] or None
        if args.a_share50:
            factor_sets = factor_sets or ["legacy"]
            if "a_share50" not in factor_sets:
                factor_sets.append("a_share50")
        valid_sets = {"legacy", "a_share50", "unusual50", "a_share50_dedup095", "a_share50_dedup090", "all"}
        unknown_sets = set(factor_sets or []) - valid_sets
        if unknown_sets:
            raise SystemExit(f"unknown factor set(s): {','.join(sorted(unknown_sets))}; choose legacy,a_share50,unusual50,a_share50_dedup095,a_share50_dedup090,all")
        explicit = [x.strip() for x in args.factors.split(",") if x.strip()] or None
        if explicit:
            from .factors.registry import validate_factor_names
            try:
                validate_factor_names(explicit, strict=args.strict_pit)
            except (KeyError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
        result = run_research(settings, codes, args.start, args.end or "2025-12-31",
                              horizon=args.horizon, n_stocks=args.n_stocks,
                              rebalance=args.rebalance, output_dir=args.output_dir,
                              max_alpha101=args.max_alpha101,
                              alpha101_names=[x.strip() for x in args.alpha101.split(",") if x.strip()] or None,
                              factor_sets=factor_sets,
                              external_data_dir=args.external_data_dir,
                              strict_pit=args.strict_pit,
                              selected_factors=explicit,
                              random_seed=args.random_seed,
                              sampling_audit=sampling_audit)
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2, default=str))
        print(f"artifacts: {result['output_dir']}")
        return 2 if result.get("blocked") else 0
    if args.command == "update-data":
        from .data.update import FinanceData
        updater = FinanceData(settings=settings)
        if args.stocks_only:
            updater.stock_data.batch_update_daily_hybrid(thread_num=args.threads)
        else:
            updater.update_all_data(thread_num=args.threads)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
