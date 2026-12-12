"""Earlier-date recomputation for promising internal/new factor families.

Factors are recomputed from truncated panel history at each signal date; no
September values are reused.  Forward returns use the next session open and a
fixed 40-session exit to make windows comparable across dates.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SPEC = importlib.util.spec_from_file_location("micro", ROOT / "scripts/deep_microstructure_factors.py")
micro = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(micro)


def main() -> None:
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    calendar = panels["close"].index
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)].tolist()
    close_all = panels["close"].reindex(columns=codes)
    market_series = close_all.pct_change(fill_method=None).mean(axis=1)
    rows = []
    details = []
    for requested in ("2026-03-31", "2026-06-30", "2026-07-31"):
        signal_date = calendar[calendar <= requested][-1]
        t = calendar.get_loc(signal_date)
        exit_pos = min(len(calendar) - 1, t + 40)
        entry_pos = t + 1
        if entry_pos >= len(calendar):
            continue
        market = market_series.to_numpy(dtype=float)[:t + 1]
        for code in codes:
            arrays = {}
            for field in ("open", "high", "low", "close", "volume", "amount", "turnover", "outstanding_share"):
                if field in panels:
                    arrays[field] = panels[field][code].to_numpy(dtype=float)[:t + 1]
            try:
                features, _ = micro.compute_stock(code, arrays, market, {}, "")
            except Exception:
                continue
            entry_open = panels["open"][code].iloc[entry_pos]
            exit_close = panels["close"][code].iloc[exit_pos]
            ret = exit_close / entry_open - 1 if np.isfinite(entry_open) and entry_open > 0 and np.isfinite(exit_close) else np.nan
            rows.append({"signal": signal_date, "code": code, "forward40": ret,
                         **{k: features.get(k, np.nan) for k in (
                             "cs_spread20", "cs_spread60", "chip120_profit_ratio",
                             "chip60_profit_ratio", "delay_abs_share60", "resid_down_car60",
                             "bvc_signed_mean20", "margin_placeholder")}})
        print("computed", signal_date.date(), len(rows), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "internal_earlier_regime_values.csv", index=False, encoding="utf-8-sig")
    result = []
    for (date,), group in frame.groupby(["signal"]):
        y = group.forward40
        for factor in ("cs_spread20", "cs_spread60", "chip120_profit_ratio", "chip60_profit_ratio",
                       "delay_abs_share60", "resid_down_car60", "bvc_signed_mean20"):
            values = pd.to_numeric(group[factor], errors="coerce")
            for direction in (1, -1):
                score = values * direction
                for n in (20, 50):
                    idx = score.dropna().nlargest(n).index
                    rr = y.loc[idx].dropna()
                    if len(rr) < n:
                        continue
                    result.append({"signal": date, "factor": factor, "direction": direction,
                                   "top_n": n, "n": len(rr), "mean_return": rr.mean(),
                                   "median_return": rr.median(), "win_rate": (rr > 0).mean(),
                                   "baseline_mean": y.mean(), "codes": ",".join(group.loc[idx, "code"])})
    result = pd.DataFrame(result)
    result.to_csv(OUT / "internal_earlier_regime_check.csv", index=False, encoding="utf-8-sig")
    print(result[(result.top_n == 50)].sort_values(["factor", "signal", "direction"])[
        ["signal", "factor", "direction", "n", "mean_return", "median_return", "baseline_mean"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
