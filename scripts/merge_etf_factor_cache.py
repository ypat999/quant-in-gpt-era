"""Merge newly computed factor panels into the full ETF research cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.factors.registry import compute_named_factors  # noqa: E402
from etf_walk_forward import load_etf_panels  # noqa: E402
from theme_factor_backtest import ETF_CODES  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="artifacts/etf_full_factors/etf_all_registered.npz")
    parser.add_argument("--end", default="2026-12-04")
    parser.add_argument("--data-dir", default=r"D:\work\quant\stock_data\csv")
    args = parser.parse_args()
    path = ROOT / args.cache
    payload = np.load(path, allow_pickle=True)
    dates = pd.DatetimeIndex(payload["dates"])
    columns = pd.Index(payload["columns"]).astype(str)
    names = list(payload["factor_names"])
    errors = json.loads(str(payload["errors"]))
    arrays = {name: payload[name] for name in names}
    missing = [name for name, error in errors.items()
               if name.startswith("alpha") and not error.startswith("MissingInputsError")]
    print(f"recomputing {len(missing)} failed Alpha101 panels", flush=True)
    index = pd.read_csv(ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
                        parse_dates=["date"]).set_index("date")
    calendar = pd.DatetimeIndex(index.loc["2010-01-01":args.end].index)
    data = load_etf_panels(Path(args.data_dir), ETF_CODES, calendar, args.end)
    # Reapply the same approximate event adjustment used by the research run.
    from quant_lab.etf_model import adjust_fund_events
    adjusted, _ = adjust_fund_events(data["open"], data["high"], data["low"], data["close"])
    data.update(adjusted)
    factors, new_errors = compute_named_factors(data, missing, strict=False)
    for name, frame in factors.items():
        frame = frame.reindex(index=dates, columns=columns).apply(pd.to_numeric, errors="coerce")
        arrays[name] = frame.to_numpy(dtype=float)
        if name not in names:
            names.append(name)
        errors.pop(name, None)
    errors.update(new_errors)
    payload.close()
    temporary = path.with_name(path.stem + "_merged.npz")
    np.savez_compressed(temporary, **arrays, dates=dates.to_numpy(), columns=columns.to_numpy(),
                        factor_names=np.array(names, dtype=object),
                        errors=json.dumps(errors, ensure_ascii=False))
    print(f"merged cache written to {temporary} with {len(names)} panels and {len(errors)} errors", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
