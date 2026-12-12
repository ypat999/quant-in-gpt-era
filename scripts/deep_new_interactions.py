"""Bounded interaction search: new information inside small/high-volume pools.

This is deliberately exploratory.  Do not interpret the best in-sample filter
as a pre-specified strategy.  Sparse event flags use full boolean groups.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def read_signal(name: str, path: Path, prefixes: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"code": str}).set_index("code")
    cols = [c for c in frame if c.startswith(prefixes)]
    return frame[cols].apply(pd.to_numeric, errors="coerce")


def main() -> None:
    old = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    old = old[old.eligible.fillna(False)]
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(old.index)
    clean = ~forward.entry_open_at_limit_approx.reindex(old.index).fillna(False).astype(bool)
    clean &= ~forward.post_company_action_gap_flag.reindex(old.index).fillna(False).astype(bool)
    signals = [
        read_signal("internal", OUT / "internal_signal.csv", ("chip", "roll_", "cs_", "vpin_", "bvc_",
                                                               "limit_", "share_", "resid_", "delay_", "lag_beta")),
        read_signal("external", OUT / "external_signal.csv", ("fin_",)),
        read_signal("margin", OUT / "leverage_factor_values.csv", ("margin_",)),
        read_signal("peer", OUT / "peer_signal.csv", ("peer_",)),
        read_signal("industry", OUT / "industry_signal.csv", ("ind_", "stock_minus")),
        read_signal("intraday", OUT / "intraday_signal.csv", ("im_",)),
        read_signal("announcement", OUT / "announcement_signal.csv", ("conservative_",)),
    ]
    all_new = pd.concat(signals, axis=1)
    all_new = all_new.loc[:, ~all_new.columns.duplicated()]
    ranks = all_new.rank(pct=True)
    size_rank = old.shares_log.rank(pct=True)
    volume_rank = old.volume_ratio_5_60.rank(pct=True)
    base_masks = {
        "small": (size_rank <= 0.3),
        "volume": (volume_rank >= 0.7),
        "small_volume": (size_rank <= 0.4) & (volume_rank >= 0.6),
        "small30_volume30": (size_rank <= 0.3) & (volume_rank >= 0.7),
        "small_or_volume_champion_union": (size_rank <= 0.2) | (volume_rank >= 0.8),
    }
    rows = []
    champion_rows = []
    for base_name, base_mask in base_masks.items():
        for factor in all_new:
            values = all_new[factor]
            if values.notna().sum() < 300:
                continue
            percentile = ranks[factor]
            if values.nunique(dropna=True) < 10:
                conditions = {
                    "event_ge1": values >= 1,
                    "no_event": values <= 0,
                }
            else:
                conditions = {
                    "high40": percentile >= 0.6,
                    "low40": percentile <= 0.4,
                    "high20": percentile >= 0.8,
                    "low20": percentile <= 0.2,
                }
            for condition_name, condition in conditions.items():
                mask = base_mask & condition & clean & y.notna()
                n = int(mask.sum())
                if n < 5:
                    continue
                ret = y[mask]
                hits = [c for c in ret.index if c in CHAMPIONS]
                base_ret = y[base_mask & clean & y.notna()]
                rows.append({
                    "base": base_name, "factor": factor, "condition": condition_name,
                    "n": n, "mean_return": ret.mean(), "median_return": ret.median(),
                    "win_rate": (ret > 0).mean(), "baseline_n": len(base_ret),
                    "baseline_mean": base_ret.mean(),
                    "incremental_mean_vs_base": ret.mean() - base_ret.mean(),
                    "champion_hits": len(hits), "champion_codes": ",".join(hits),
                    "codes": ",".join(ret.index),
                })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "new_interaction_search.csv", index=False, encoding="utf-8-sig")
    # Champion percentile profile for continuous factors.
    profile = []
    for factor in all_new:
        for code in CHAMPIONS:
            if code not in all_new.index:
                continue
            profile.append({"factor": factor, "code": code, "value": all_new.at[code, factor],
                            "percentile": ranks.at[code, factor]})
    pd.DataFrame(profile).to_csv(OUT / "new_champion_factor_percentiles.csv", index=False,
                                 encoding="utf-8-sig")
    summary = {
        "factor_count": len(all_new.columns), "tests": len(result),
        "warning": "Thousands of correlated in-sample tests; no multiple-testing-adjusted significance claim.",
        "top_by_recall": result.sort_values(["champion_hits", "mean_return"], ascending=False).head(50).to_dict("records"),
        "top_by_mean_n20plus": result[result.n >= 20].nlargest(30, "mean_return").to_dict("records"),
    }
    (OUT / "new_interaction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                     encoding="utf-8")
    cols = ["base", "factor", "condition", "n", "mean_return", "median_return", "baseline_mean",
            "champion_hits", "champion_codes"]
    print("RECALL")
    print(result.sort_values(["champion_hits", "mean_return"], ascending=False).head(30)[cols].to_string(index=False))
    print("MEAN n>=20")
    print(result[result.n >= 20].nlargest(25, "mean_return")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
