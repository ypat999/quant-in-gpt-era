"""Extreme-path profile and style-adjusted association for trace factors."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SPEC = importlib.util.spec_from_file_location("iic", ROOT / "scripts/deep_incremental_ic.py")
iic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(iic)
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
KEYS = ["suppress_down_ret_sum20", "suppress_down_range_mean60", "suppress_down_volume_share60",
        "wash_path_efficiency60", "wash_activity_per_move60", "wash_reversal_day_share60",
        "distribute_run_then_fade60", "distribute_recent_volume_price60",
        "distribute_high_volume_close_loc60", "leak_absret_ratio20", "leak_overnight_abs20"]


def auc_score(x, positive):
    pair = pd.DataFrame({"x": x, "y": positive}).dropna()
    if pair.y.nunique() < 2 or len(pair[pair.y == 1]) < 5:
        return np.nan
    ranks = pair.x.rank(pct=True)
    return ranks[pair.y == 1].mean() - ranks[pair.y == 0].mean() + 0.5


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    base = base[base.eligible.fillna(False)]
    sig = pd.read_csv(OUT / "manipulation_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    comp = pd.read_csv(OUT / "manipulation_composite_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    sig = pd.concat([sig, comp], axis=1)
    labels = pd.read_csv(OUT / "manipulation_future_paths.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    endpoint_ret = forward.raw_ret_0911open_to_last.reindex(base.index)
    endpoint_double = endpoint_ret >= 1
    touch100 = labels.max_close_ret_all >= 1
    touch50 = labels.max_close_ret_all >= .5

    controls = iic.rank01(base[[v for v in iic.CONTROLS.values() if v in base]])
    yrank40 = labels.max_close_ret40.rank(pct=True)
    yrankall = labels.max_close_ret_all.rank(pct=True)
    rows = []
    for factor in sig:
        x = sig[factor]
        if x.notna().sum() < 300 or x.nunique() < 10 or x.value_counts(normalize=True).iloc[0] > .5:
            continue
        ranks = x.rank(pct=True)
        residual = iic.residualize(ranks.to_frame("x"), controls)["x"]
        pair40 = pd.concat([residual, yrank40], axis=1).dropna()
        pairall = pd.concat([residual, yrankall], axis=1).dropna()
        raw40 = pd.concat([ranks, yrank40], axis=1).dropna()
        rows.append({
            "factor": factor, "n": int(x.notna().sum()),
            "median_endpoint8_pct": ranks.reindex(CHAMPIONS).median(),
            "median_touch100_pct": ranks[touch100].median(),
            "median_touch50_pct": ranks[touch50].median(),
            "median_other_pct": ranks[~touch50].median(),
            "auc_touch100": auc_score(x, touch100),
            "auc_touch50": auc_score(x, touch50),
            "raw_ic_max40": spearmanr(raw40.iloc[:, 0], raw40.iloc[:, 1]).statistic if len(raw40) > 30 else np.nan,
            "partial_ic_max40": spearmanr(pair40.iloc[:, 0], pair40.iloc[:, 1]).statistic if len(pair40) > 30 else np.nan,
            "partial_ic_maxall": spearmanr(pairall.iloc[:, 0], pairall.iloc[:, 1]).statistic if len(pairall) > 30 else np.nan,
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "manipulation_extreme_profile.csv", index=False, encoding="utf-8-sig")

    profile = []
    for group, mask in [("endpoint8", endpoint_double), ("touched100", touch100), ("touched50", touch50)]:
        for factor in KEYS + list(comp.columns):
            ranks = sig[factor].rank(pct=True)
            profile.append({"group": group, "factor": factor, "n": int(mask.sum()),
                            "median_percentile": ranks[mask].median(), "mean_percentile": ranks[mask].mean()})
    pd.DataFrame(profile).to_csv(OUT / "manipulation_extreme_group_profile.csv", index=False, encoding="utf-8-sig")
    summary = {"endpoint_double_n": int(endpoint_double.sum()), "touched100_n": int(touch100.sum()),
               "touched50_n": int(touch50.sum()),
               "note": "Touched groups use future maximum close and are not ex-ante membership labels or realizable exit returns. Partial IC controls old size/volatility/liquidity/momentum styles.",
               "top_auc100": result.nlargest(20, "auc_touch100").to_dict("records"),
               "top_partial_max40": result.nlargest(20, "partial_ic_max40").to_dict("records")}
    (OUT / "manipulation_extreme_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    cols = ["factor", "median_endpoint8_pct", "median_touch100_pct", "median_other_pct",
            "auc_touch100", "raw_ic_max40", "partial_ic_max40"]
    print("TOP AUC TOUCH100")
    print(result.nlargest(25, "auc_touch100")[cols].to_string(index=False))
    print("\nTOP PARTIAL MAX40")
    print(result.nlargest(20, "partial_ic_max40")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
