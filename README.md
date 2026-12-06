# Quant Lab

A-share local data, traceable factor research, next-open portfolio backtests, and archived teaching strategies.

## Quick start

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[data,dev]"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m quant_lab.cli coverage
.\.venv\Scripts\python.exe -m quant_lab.cli data-check 600519 000001
.\.venv\Scripts\python.exe -m quant_lab.cli research --stock-list hs300_stocks.txt --limit 30 --start 2022-01-01 --end 2025-12-31
```

If `.venv` creation is restricted, use another local interpreter/venv; Python 3.10–3.12 are supported by the core stack. `QUANT_LAB_DATA_DIR` or `--data-dir` overrides the default `D:/work/quant/stock_data/csv`. The repository's `data/` entry is normally a junction to that cache and is never migrated or deleted by this project.

```powershell
$env:QUANT_LAB_DATA_DIR = "D:\work\quant\stock_data\csv"
```

Run tests:

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
```

## Commands

| Command | Purpose |
|---|---|
| `quant-lab coverage` | Print total and status counts for all five factor/strategy catalogs |
| `quant-lab catalog` | Regenerate `catalog/*.csv` and `coverage_summary.json` |
| `quant-lab data-check CODES` | Read local cached OHLCV without network access |
| `quant-lab research ...` | IC evaluation, time-split training, T+1 open execution and artifacts |
| `quant-lab update-data --stocks-only` | Explicit online stock update; not run by research |

## Factor coverage

| Source | Catalog | Current verified scope |
|---|---:|---|
| WorldQuant Alpha101 / KunQuant expressions | [alpha101.csv](catalog/alpha101.csv) | 101 registered; 82 upstream expressions execute in local pandas; 19 require further formula/data verification |
| KunQuant / Qlib Alpha158 | [alpha158.csv](catalog/alpha158.csv) | 174 outputs in the fixed default config (9 kbar + 15 price + 5 volume + 145 rolling); the historical name does not equal output count |
| A-share research expansion 50 | [a_share_50.csv](catalog/a_share_50.csv) | 50 traceable daily candidates; full [0.95](catalog/a_share_dedup_095.csv) / [0.90](catalog/a_share_dedup_090.csv) and development-only [strict095](catalog/a_share_strict_dedup_095.csv) / [strict090](catalog/a_share_strict_dedup_090.csv) pools; empirical grading is separate from implementation status |
| Jensen–Kelly–Pedersen JKP v0 | [jkp_153.csv](catalog/jkp_153.csv) | 153 official characteristics; 21 daily approximations, 10 input adapters (PIT flag required), 122 blocked by WRDS/Compustat/IBES/risk inputs |
| 151 Trading Strategies | [strategies_151.csv](catalog/strategies_151.csv) | 151 numbered trading sections from the publisher TOC; representative stock signals and scenario adapters; cross-market strategies remain data-blocked |

**Registration is not reproduction.** `implemented_pandas` means an expression runs and has shape/numeric tests. `implemented_daily_approximation` is not the official monthly JKP construction. `adapter_ready` means input contracts and synthetic tests exist; fundamental adapters require an explicit `point_in_time_flag`. `blocked_data` means no real-data result is claimed. `verified_real_data` is only written after a real-cache run.

The actual strategy status counts are generated in [coverage_summary.json](catalog/coverage_summary.json): currently 24 numbered 151 sections have explicit representative signal/payoff bindings and 127 remain data-blocked.

See [docs/reproduction.md](docs/reproduction.md) for sources, limitations and the exact counting convention.

For the complete CLI/Python factor-backtesting guide, input contracts, output fields and execution semantics, see [docs/factor_backtesting.md](docs/factor_backtesting.md).

## Backtest semantics

- Signals use information available at date `T` after close.
- Orders execute at the next tradable day's open, with configurable slippage.
- Long-only equal-weight target portfolio, 100-share lots, cash constraint, commission/minimum fee, stamp duty and transfer fee.
- Suspended or missing-open orders remain pending; no imaginary fill.
- Training IC weights or Ridge models use the training interval only. Forward labels crossing the split are embargoed.
- Outputs include equity, positions, trades, fees and run metadata under `artifacts/`.

This is a research simulator, not a production execution system. It does not fully model price limits, queue position, market impact, suspensions in corporate actions, or real-time tradability. Adjusted historical prices can be restated by subsequent corporate actions.

## Repository layout

```text
src/quant_lab/data       CSV cache, normalized panels, stock/fund updates
src/quant_lab/factors    expression evaluator, Alpha101/158, JKP
src/quant_lab/strategies 151-strategy catalog and representative adapters
tests/                  offline synthetic and compatibility tests
configs/default.yaml    data and backtest parameters
catalog/                source-fixed coverage tables and migration map
third_party/KunQuant    Apache-2.0 reference expressions and license
strategies/legacy       archived book/teaching strategies
strategies/ml           optional LSTM/CNN/LGBM experiments
strategies/experimental research experiments
scripts/                maintenance helpers
artifacts/              generated run outputs (ignored)
```

Old imports still work: `from data_feed import StockData` and `from data_feed_stock import StockData`. Root-level Chinese strategy filenames are compatibility wrappers around files under `strategies/`. `ori/` contains untouched original teaching material.

Optional dependencies:

```powershell
python -m pip install -e ".[ml]"         # scikit-learn / xgboost
python -m pip install -e ".[backtrader]" # legacy Backtrader strategies
python -m pip install -e ".[kunquant]"   # optional compiled engine; requires C++ toolchain
```

TensorFlow/Keras and Kronos are not base dependencies. Their original scripts remain archived but require a separate compatible environment.

## Data update scheduler

`data_feed/start_scheduler.bat` and `data_feed/scheduler.py` are retained. Set `QUANT_LAB_PYTHON` to the environment with the `data` extra; otherwise the scheduler uses its current interpreter. The scheduler runs weekdays at 17:00 and writes `data_feed/update_log.txt`.

## License and third-party sources

The repository retains its Apache-2.0 LICENSE. KunQuant reference files retain their upstream Apache-2.0 license. JKP source metadata is MIT-licensed code metadata; WRDS-derived data and precomputed factor returns have separate vendor/CC BY-NC terms. No WRDS credentials, licensed data, large PDFs, model files or proxy secrets are committed.

No result here is investment advice.
