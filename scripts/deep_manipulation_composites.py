"""Theory-led composite traces and fundamental/news interactions.

Weights and directions are fixed ex ante as equal averages of cross-sectional
percentile ranks.  They are not fitted to the eight champion stocks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    base = base[base.eligible.fillna(False)]
    m = pd.read_csv(OUT / "manipulation_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    fin = pd.read_csv(OUT / "external_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    news = pd.read_csv(OUT / "news_trace_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    peer = pd.read_csv(OUT / "peer_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    internal = pd.read_csv(OUT / "internal_signal.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    ranks = m.rank(pct=True)

    def avg(cols, signs=None, frame=ranks):
        signs = signs or [1] * len(cols)
        parts = []
        for c, sign in zip(cols, signs):
            if c in frame:
                parts.append(frame[c] * sign)
        return pd.concat(parts, axis=1).mean(axis=1, skipna=True) if parts else pd.Series(np.nan, index=base.index)

    composite = pd.DataFrame(index=base.index)
    composite["manip_accumulation_proxy"] = avg(
        ["suppress_down_volume_share60", "suppress_down_close_location60", "suppress_lower_shadow_mean60"],
        [1, 1, 1])
    composite["manip_churn_no_progress"] = avg(
        ["wash_activity_per_move60", "wash_stall_day_share60", "wash_reversal_day_share60", "wash_path_efficiency60"],
        [1, 1, 1, -1])
    composite["manip_markup_distribution"] = avg(
        ["markup_prior_run20_60", "distribute_upper_shadow60", "distribute_high_volume_upper60",
         "distribute_high_volume_close_loc60", "distribute_recent_volume_price60"],
        [1, 1, 1, -1, 1])
    composite["manip_leakage_attention"] = avg(
        ["leak_absret_ratio20", "leak_overnight_abs20"], [1, 1])
    composite["manip_pump_fade"] = avg(
        ["distribute_run_then_fade60", "distribute_recent_volume_price60", "distribute_upper_shadow20"],
        [1, 1, 1])

    fin_rank = fin.rank(pct=True)
    fundamental = pd.DataFrame(index=base.index)
    fundamental["fundamental_dearth"] = avg(["fin_ep_ttm_bs", "fin_h1_gross_margin_bs"], [-1, -1], fin_rank)
    fundamental["fundamental_loss"] = pd.to_numeric(fin.fin_loss_h1, errors="coerce")
    composite["manip_churn_x_dearth"] = composite.manip_churn_no_progress * fundamental.fundamental_dearth
    composite["manip_pump_x_dearth"] = composite.manip_pump_fade * fundamental.fundamental_dearth
    composite["manip_leak_x_dearth"] = composite.manip_leakage_attention * fundamental.fundamental_dearth
    composite["manip_pump_x_peer_heat"] = composite.manip_pump_fade * peer.peer_breadth20.rank(pct=True)
    composite["manip_leak_x_peer_heat"] = composite.manip_leakage_attention * peer.peer_breadth20.rank(pct=True)
    # Announcement intensity is attention, not proof of theme collusion.
    ann_count = pd.to_numeric(news.get("news_pos20_n", pd.Series(np.nan, index=base.index)), errors="coerce")
    composite["manip_pump_x_news_events"] = composite.manip_pump_fade * ann_count.rank(pct=True)

    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    labels = pd.read_csv(OUT / "manipulation_future_paths.csv", dtype={"code": str}).set_index("code").reindex(base.index)
    y = forward.raw_ret_0911open_to_last.reindex(base.index)
    blocked = forward.entry_open_at_limit_approx.reindex(base.index).fillna(False).astype(bool)
    action = forward.post_company_action_gap_flag.reindex(base.index).fillna(False).astype(bool)
    clean = ~blocked & ~action

    # Evaluate composites and their event conditions in both broad and small /
    # high-activity universes.  No optimization over weights.
    size_rank = base.shares_log.rank(pct=True)
    volume_rank = base.volume_ratio_5_60.rank(pct=True)
    universes = {"all": pd.Series(True, index=base.index),
                 "small40": size_rank <= .4,
                 "small_volume": (size_rank <= .4) & (volume_rank >= .6)}
    rows = []
    selections = []
    for universe, umask in universes.items():
        for factor in composite:
            x = composite[factor]
            for direction in (1, -1):
                for n in (20, 50):
                    valid = umask & clean & y.notna() & x.notna()
                    if valid.sum() < n:
                        continue
                    top = (x * direction).where(valid).nlargest(n).index
                    rr = y.loc[top]
                    path40 = labels.max_close_ret40.reindex(top)
                    pathall = labels.max_close_ret_all.reindex(top)
                    hits = [c for c in top if c in CHAMPIONS]
                    rows.append({"universe": universe, "factor": factor, "direction": direction,
                                 "top_n": n, "n": len(rr), "mean_return": rr.mean(),
                                 "median_return": rr.median(), "win_rate": (rr > 0).mean(),
                                 "max_close40_mean": path40.mean(),
                                 "close_hit50_all": int((pathall >= .5).sum()),
                                 "close_hit100_all": int((pathall >= 1).sum()),
                                 "champion_hits": len(hits), "champion_codes": ",".join(hits),
                                 "codes": ",".join(top)})
                    selections.extend([{"universe": universe, "factor": factor, "direction": direction,
                                        "top_n": n, "rank": i, "code": c} for i, c in enumerate(top, 1)])
    # Full-group loss interaction avoids arbitrary top-N ties.
    for factor in ("manip_churn_no_progress", "manip_pump_fade", "manip_leakage_attention"):
        high = composite[factor] >= composite[factor].quantile(.8)
        for loss in (False, True):
            mask = clean & y.notna() & high & (fundamental.fundamental_loss == float(loss))
            rr = y[mask]
            rows.append({"universe": f"high_{factor}", "factor": f"loss_{int(loss)}_event_group",
                         "direction": 1, "top_n": 0, "n": len(rr), "mean_return": rr.mean(),
                         "median_return": rr.median(), "win_rate": (rr > 0).mean(),
                         "max_close40_mean": labels.max_close_ret40.reindex(rr.index).mean(),
                         "close_hit50_all": int((labels.max_close_ret_all.reindex(rr.index) >= .5).sum()),
                         "close_hit100_all": int((labels.max_close_ret_all.reindex(rr.index) >= 1).sum()),
                         "champion_hits": sum(c in CHAMPIONS for c in rr.index),
                         "champion_codes": ",".join(c for c in rr.index if c in CHAMPIONS),
                         "codes": ",".join(rr.index)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "manipulation_composite_screen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(OUT / "manipulation_composite_selections.csv", index=False, encoding="utf-8-sig")
    composite.to_csv(OUT / "manipulation_composite_signal.csv", encoding="utf-8-sig")

    champ_profile = []
    for factor in composite:
        pct = composite[factor].rank(pct=True)
        for code in CHAMPIONS:
            champ_profile.append({"factor": factor, "code": code, "value": composite.at[code, factor],
                                  "percentile": pct.at[code] if code in pct.index else np.nan})
    pd.DataFrame(champ_profile).to_csv(OUT / "manipulation_composite_champions.csv", index=False, encoding="utf-8-sig")
    summary = {"method": "equal-weight ex-ante percentile composites, no fitted champion weights",
               "top_recall": result.sort_values(["champion_hits", "mean_return"], ascending=False).head(30).to_dict("records"),
               "best_path40": result[result.top_n == 50].nlargest(20, "max_close40_mean").to_dict("records")}
    (OUT / "manipulation_composite_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    cols = ["universe", "factor", "direction", "top_n", "n", "mean_return", "max_close40_mean",
            "close_hit50_all", "champion_hits", "champion_codes"]
    print("TOP RECALL")
    print(result.sort_values(["champion_hits", "mean_return"], ascending=False).head(25)[cols].to_string(index=False))
    print("\nALL-MARKET COMPOSITES")
    print(result[(result.universe == "all") & (result.top_n == 50)][cols].to_string(index=False))


if __name__ == "__main__":
    main()
