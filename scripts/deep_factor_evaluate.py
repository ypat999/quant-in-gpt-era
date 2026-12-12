"""Evaluate the 09/10 deep cross-section using verified returns where available.

The first pass is a cross-sectional screen, not a full account backtest.  It
reports both top-group mean returns and recall of the eight future doubles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "artifacts/deep_factor_discovery"
PREV = ROOT / "artifacts/three_month_double"
DOUBLES = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def load_returns():
    verified_path = PREV / "stock_top_verified.csv"
    verified = pd.read_csv(verified_path, dtype={"code": str})
    ret = verified.set_index("code")["qfq_ret_0911open_to_1210"]
    # Fill any missing verified qfq values from raw returns only when no action detected.
    raw = verified.set_index("code")["raw_ret_0911open_to_1210"]
    action = verified.set_index("code")["adjustment_detected"].fillna(False).astype(bool)
    ret = ret.where(ret.notna(), raw.where(~action))
    # All eligible local stocks get a provisional local return through 12/08-09.
    scan = pd.read_csv(PREV / "stock_local_scan.csv", dtype={"code": str}).set_index("code")
    local = scan["local_ret_0910_to_last"]
    return ret, local


def load_open_labels() -> pd.DataFrame:
    path = OUT / "forward_returns_local.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"code": str}).set_index("code")


def main():
    all_path = OUT / "signal_factor_values_all.csv"
    input_path = all_path if all_path.exists() else OUT / "signal_factor_values.csv"
    frame = pd.read_csv(input_path, dtype={"code": str}).set_index("code")
    verified_ret, local_ret = load_returns()
    open_labels = load_open_labels()
    open_ret = open_labels.get("raw_ret_0911open_to_last", pd.Series(dtype=float))
    buyable = ~open_labels.get("entry_open_at_limit_approx", pd.Series(dtype=bool)).fillna(False)
    buyable &= ~open_labels.get("entry_one_word_limit_approx", pd.Series(dtype=bool)).fillna(False)
    eligible = frame.eligible.fillna(False)
    codes = frame.index[eligible]
    ranks = frame.loc[codes].rank(pct=True, method="average")
    # High score = larger raw factor.  Both directions are evaluated.
    rows, selections = [], []
    for factor in frame.columns:
        if factor in {"eligible", "name_current_not_pit"}:
            continue
        values = pd.to_numeric(frame[factor], errors="coerce")
        coverage = values.loc[codes].notna().mean()
        if coverage < 0.2:
            continue
        for direction in (1, -1):
            score = values * direction
            for n in (1, 3, 5, 10, 20, 50):
                top = score.loc[codes].dropna().nlargest(min(n, int(score.loc[codes].notna().sum()))).index
                if len(top) < n:
                    continue
                r_verified = verified_ret.reindex(top).dropna()
                r_local = local_ret.reindex(top).dropna()
                r_open = open_ret.reindex(top).dropna()
                top_buyable = [c for c in top if bool(buyable.get(c, True))]
                r_open_buyable = open_ret.reindex(top_buyable).dropna()
                rows.append({
                    "factor": factor, "direction": direction, "top_n": n,
                    "coverage": coverage, "n_codes": len(top),
                    "verified_n": len(r_verified),
                    "verified_mean_return": r_verified.mean() if len(r_verified) else np.nan,
                    "verified_compound_equal": float(np.prod(1 + r_verified) ** (1 / len(r_verified)) - 1) if len(r_verified) else np.nan,
                    "local_n": len(r_local),
                    "local_mean_return": r_local.mean() if len(r_local) else np.nan,
                    "local_median_return": r_local.median() if len(r_local) else np.nan,
                    "open_n": len(r_open),
                    "open_mean_return": r_open.mean() if len(r_open) else np.nan,
                    "open_median_return": r_open.median() if len(r_open) else np.nan,
                    "open_win_rate": (r_open > 0).mean() if len(r_open) else np.nan,
                    "open_buyable_n": len(r_open_buyable),
                    "open_buyable_mean_return": r_open_buyable.mean() if len(r_open_buyable) else np.nan,
                    "open_blocked_count": int(n - len(top_buyable)),
                    "local_hit_double": int(sum(c in DOUBLES for c in top)),
                    "top_codes": ",".join(top),
                    "top_names": ",".join(str(frame.loc[c, "name_current_not_pit"]) for c in top),
                })
                for rank, code in enumerate(top, 1):
                    selections.append({"factor": factor, "direction": direction, "top_n": n,
                                       "rank": rank, "code": code,
                                       "name": frame.loc[code, "name_current_not_pit"],
                                       "score": score.loc[code],
                                       "verified_return": verified_ret.get(code, np.nan),
                                       "local_return": local_ret.get(code, np.nan),
                                       "open_return": open_ret.get(code, np.nan),
                                       "entry_open_at_limit_approx": bool(open_labels.get(
                                           "entry_open_at_limit_approx", pd.Series(dtype=bool)).get(code, False)),
                                       "future_double": code in DOUBLES})
    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["verified_mean_return", "local_mean_return"], ascending=False)
    summary.to_csv(OUT / "factor_topn_screen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(OUT / "factor_topn_selections.csv", index=False,
                                    encoding="utf-8-sig")
    print("rows", len(summary), "factors", summary.factor.nunique())
    print("\nTOP VERIFIED (only groups with >=80% verified coverage)")
    good = summary[summary.verified_n >= summary.top_n * 0.8]
    print(good.head(40)[["factor", "direction", "top_n", "verified_n", "verified_mean_return",
                         "local_mean_return", "local_hit_double", "top_codes"]].to_string(index=False))
    print("\nTOP LOCAL")
    print(summary.nlargest(30, "local_mean_return")[["factor", "direction", "top_n", "local_n",
          "local_mean_return", "local_hit_double", "top_codes"]].to_string(index=False))
    print("\nDOUBLE RECALL")
    recall = summary[summary.local_hit_double > 0].sort_values(
        ["local_hit_double", "local_mean_return"], ascending=False)
    print(recall.head(40)[["factor", "direction", "top_n", "local_hit_double",
                           "local_mean_return", "top_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
