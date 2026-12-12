"""Rule-based interaction search on the 09/10 deep factor cross-section.

Rules are simple percentile filters and rank composites, not unrestricted ML.
Every candidate is evaluated on the same eligible universe and champion recall.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from deep_factor_evaluate import load_returns  # noqa: E402

OUT = ROOT / "artifacts/deep_factor_discovery"
DOUBLES = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def main():
    raw = pd.read_csv(OUT / "signal_factor_values.csv", dtype={"code": str}).set_index("code")
    eligible = raw.eligible.fillna(False)
    frame = raw[eligible].copy()
    ranks = frame.rank(pct=True, method="average")
    verified, local = load_returns()

    # High percentile always means the hypothesized positive direction.
    directional = {}
    for name in frame.columns:
        if name in {"eligible", "name_current_not_pit"}:
            continue
        directional[name] = ranks[name]
    hypothesized = {
        "volume_surge": "ash_abnormal_volume_5_60",
        "turnover_surge": "turnover_ratio_5_60",
        "range_expansion": "ash_true_range_expansion_5_60",
        "small_cap": "size_log_cap",
        "small_share": "shares_log",
        "short_turnover": "turnover5",
        "low_turnover20": "turnover20_low",
        "amihud_change": "ash_amihud_change20",
        "gap_continuation": "ash_gap_continuation20",
        "near_low60": "ash_distance_from_low60",  # low raw is near low; invert below
        "high_vol": "ash_parkinson_vol20",
        "low_vol": "ash_parkinson_vol20",
        "max1": "jkp_rmax1_21d",
        "low_max1": "jkp_rmax1_21d",
        "mom20": "close_to_ma20",
        "mom60": "close_to_ma60",
        "intraday_rev": "ash_intraday_reversal_5d",
        "overnight_rev": "ash_overnight_reversal_5d",
        "close_location_change": "ash_close_location_change5_20",
        "amount_concentration": "ash_amount_concentration20",
        "volume_cv": "ash_volume_cv20",
        "up_days": "up_day_ratio20",
        "skew": "ash_realized_skew20",
    }
    sign = {"near_low60": -1, "low_vol": -1, "low_max1": -1, "overnight_rev": 1,
            "intraday_rev": 1, "close_location_change": 1}
    scores = {}
    for label, source in hypothesized.items():
        if source in ranks:
            scores[label] = ranks[source] * sign.get(label, 1)

    rows, chosen = [], []
    # Single conditions and all pairs/triples among a compact economically motivated set.
    sets = list(scores)
    combos = [(x,) for x in sets]
    combos += list(itertools.combinations(sets, 2))
    core = ["volume_surge", "small_cap", "small_share", "near_low60", "high_vol",
            "max1", "mom20", "mom60", "intraday_rev", "amount_concentration", "up_days"]
    combos += list(itertools.combinations(core, 3))
    seen = set()
    for combo in combos:
        if combo in seen:
            continue
        seen.add(combo)
        composite = sum(scores[x] for x in combo) / len(combo)
        for n in (5, 10, 20, 50):
            top = composite.dropna().nlargest(n).index
            r_local = local.reindex(top).dropna()
            r_verified = verified.reindex(top).dropna()
            hits = [c for c in top if c in DOUBLES]
            rows.append({"combo": "+".join(combo), "arity": len(combo), "top_n": n,
                         "local_n": len(r_local), "local_mean": r_local.mean(),
                         "local_median": r_local.median(),
                         "verified_n": len(r_verified),
                         "verified_mean": r_verified.mean() if len(r_verified) else np.nan,
                         "hit_count": len(hits), "hits": ";".join(hits),
                         "top_codes": ",".join(top)})
            for rank, code in enumerate(top, 1):
                chosen.append({"combo": "+".join(combo), "top_n": n, "rank": rank,
                               "code": code, "name": frame.loc[code, "name_current_not_pit"],
                               "score": composite.loc[code], "future_double": code in DOUBLES,
                               "local_return": local.get(code, np.nan),
                               "verified_return": verified.get(code, np.nan)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "interaction_search.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chosen).to_csv(OUT / "interaction_top_selections.csv", index=False,
                                encoding="utf-8-sig")
    print("rules", len(result))
    print("\nMOST DOUBLE RECALL")
    print(result.sort_values(["hit_count", "local_mean"], ascending=False).head(40)[
        ["combo", "top_n", "hit_count", "hits", "local_mean", "verified_n", "top_codes"]].to_string(index=False))
    print("\nBEST LOCAL MEAN (n>=10)")
    print(result[result.top_n >= 10].nlargest(30, "local_mean")[
        ["combo", "top_n", "hit_count", "local_mean", "local_median", "verified_n", "top_codes"]].to_string(index=False))
    print("\nBEST VERIFIED COVERAGE (n>=10, verified>=80%)")
    good = result[(result.top_n >= 10) & (result.verified_n >= result.top_n * .8)]
    print(good.nlargest(30, "verified_mean")[
        ["combo", "top_n", "hit_count", "verified_mean", "local_mean", "top_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
