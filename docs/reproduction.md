# Reproduction notes and source boundaries

## Sources fixed for this implementation

1. **WorldQuant Alpha101**: public paper `https://arxiv.org/abs/1601.00991`; expression reference Menooker/KunQuant `KunQuant/predefined/Alpha101.py`, Apache-2.0. The `yli188/WorldQuant_alpha101_code` repository has no detected license, so its source was not copied.
2. **Alpha158**: KunQuant `KunQuant/predefined/Alpha158.py`; Qlib-style configuration. The fixed default `build()` yields 174 names. A different Qlib config may add quantile or other operators; regenerate the catalog for that config rather than assuming 158.
3. **JKP v0**: Jensen, Kelly and Pedersen, *Is There a Replication Crisis in Finance?*, SSRN 3774514 / Journal of Finance 2023. Official code `https://github.com/bkelly-lab/jkp-data` (MIT). The v0 direction and cluster tables each contain 153 characteristics and 13 clusters.
4. **151 Trading Strategies**: Zura Kakushadze and Juan Andrés Serur. Publisher preview `https://www.gbv.de/dms/zbw/103108505X.pdf`; quant-wiki page links a separate PDF. The catalog uses numbered main sections. Section 17.2 (money laundering) and 17.6 (loan sharking) are excluded as non-trading content; 17.5 pawnbroking remains. Unnumbered subvariants are not double-counted. This is a catalog convention, not a claim that every listed section is an independent systematic alpha.

## Status vocabulary

| Status | Meaning |
|---|---|
| `implemented_pandas` | Expression executes locally; synthetic shape and representative formula tests exist |
| `implemented_daily_approximation` | Local daily proxy following the broad definition, not official monthly JKP output |
| `adapter_ready` | Input contract and synthetic calculation exist; real source data are not available |
| `implemented_synthetic` | Representative signal/payoff works on synthetic scenarios; no target-market validation claimed |
| `blocked_data` | Missing licensed data, target market or execution venue; no fabricated value |
| `blocked_definition` | Upstream expression absent and original formula still needs verification |
| `blocked_environment` | Optional compiler/engine unavailable; local path remains separate |
| `verified_real_data` | A real local-cache run completed with coverage and evidence |

## Important limitations

- **Point-in-time fundamentals.** A financial report date is not necessarily the date the market could know it. Adapters require an explicit announcement/available date and a point-in-time flag. The legacy `finance_*.csv` cache is not sufficient by itself for error-free historical backtests.
- **Official JKP universe.** The global construction uses WRDS/CRSP/Compustat/IBES, exchange identifiers, delisting returns, country conventions, monthly rebalancing and industry controls. Local daily approximations cannot reproduce its published factor returns.
- **Alpha101 semantics.** Cross-sectional rank uses the available stock universe. Coverage changes, suspensions and universe size can materially change ranks. Some original formulas use `cap`, `indclass`, or fields absent from this cache. Floating window constants in the paper are rounded to integer trading-day windows in the KunQuant implementation.
- **KunQuant differential validation.** The pandas evaluator shares expression definitions but is not the optimized C++ runtime. Before claiming exact numerical equivalence, run the optional KunQuant engine on the same input and compare rank/correlation/std/argmax semantics and NaN behavior.
- **151 strategies.** Option, futures, FX, fixed-income, convertible, CDO, CDS, MBS, weather, real-estate and distressed-debt sections require their own markets and data. A generic stock moving average is not a valid implementation of those strategies.
- **Universe bias.** The bundled HS300 list is a current snapshot, not historical point-in-time membership; real-data smoke results have survivorship bias.
- **Backtest realism.** Next-open execution removes same-close look-ahead but does not guarantee fills at the quoted open. Limit-up/down and order-book participation remain future work.

## Reproduce catalogs and tests

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.cli catalog
python -m pytest -q
```

The generated `catalog/coverage_summary.json` is the authoritative count for the current source snapshots.
