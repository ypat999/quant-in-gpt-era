"""Compare archived v1 behavior scan with the current v2 context scan."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/manipulation_recent_scan"


def main() -> None:
    old = pd.read_csv(OUT / "v1_20261211/scan_all.csv", dtype={"code": str}, low_memory=False)
    new = pd.read_csv(OUT / "scan_all.csv", dtype={"code": str}, low_memory=False)
    old_core_path = OUT / "v1_20261211/core_watchlist.csv"
    old_core_codes = set(pd.read_csv(old_core_path, dtype={"code": str}).code)
    old["core_watch"] = old.code.isin(old_core_codes)
    old_cols = {
        "code": "code", "name": "old_name", "stage_code": "old_stage",
        "priority_score": "old_score", "priority_rank": "old_rank",
        "priority_tier": "old_tier", "core_watch": "old_core",
    }
    old = old[[c for c in old_cols if c in old]].rename(columns=old_cols)
    cols = [
        "code", "name", "industry_short", "stage_code", "stage", "v2_tier",
        "priority_tier", "priority_score", "v2_score", "v2_rank", "trace_score",
        "setup_type_v2", "event_archetype", "overhang_penalty", "market_regime",
        "industry_tailwind", "relative_industry20", "event_catalyst_near_launch",
        "capital_motive_or_supply_flag", "core_v2", "ret20", "ret60",
        "amount_ratio20", "close_loc5", "distribution_score",
        "evt_reduction_active30", "evt_reduction_active90", "evt_pledge_supplement30",
        "evt_formal_investigation90", "evt_regulatory90", "evt_pending_risk",
    ]
    merged = new[[c for c in cols if c in new]].merge(old, on="code", how="left")
    merged["stage_changed"] = merged.old_stage.fillna("") != merged.stage_code.fillna("")
    merged["score_delta"] = merged.v2_score - merged.old_score
    merged["rank_delta"] = merged.old_rank - merged.v2_rank
    merged["core_added"] = merged.core_v2.fillna(False) & ~merged.old_core.fillna(False)
    merged["core_removed"] = ~merged.core_v2.fillna(False) & merged.old_core.fillna(False)
    ab = merged[merged.stage_code.isin(["A", "B"]) | merged.old_stage.isin(["A", "B"])].copy()
    ab = ab.sort_values(["core_v2", "v2_score"], ascending=[False, False])
    ab.to_csv(OUT / "v1_v2_changes.csv", index=False, encoding="utf-8-sig")

    old_core = set(old.loc[old.old_core.fillna(False), "code"])
    new_core = set(new.loc[new.core_v2.fillna(False), "code"])
    summary = {
        "old_core_n": len(old_core), "new_core_n": len(new_core),
        "core_added": sorted(new_core - old_core),
        "core_removed": sorted(old_core - new_core),
        "stage_changed_ab": int(ab.stage_changed.sum()),
        "old_ab_n": int(old.old_stage.isin(["A", "B"]).sum()),
        "new_ab_n": int(new.stage_code.isin(["A", "B"]).sum()),
        "risk_penalized_ab": int((ab.overhang_penalty.fillna(0) > 0).sum()),
        "formal_risk_ab": int((ab.evt_formal_investigation90.fillna(0) > 0).sum()),
        "reduction30_ab": int((ab.evt_reduction_active30.fillna(0) > 0).sum()),
    }
    print(summary)
    print("\nTop positive score deltas")
    print(ab.nlargest(12, "score_delta")[["code", "name", "old_stage", "stage_code",
          "old_score", "v2_score", "score_delta", "industry_tailwind"]].to_string(index=False))
    print("\nTop negative score deltas")
    print(ab.nsmallest(12, "score_delta")[["code", "name", "old_stage", "stage_code",
          "old_score", "v2_score", "score_delta", "overhang_penalty", "event_archetype"]].to_string(index=False))
    print("\nRisk-flagged A/B")
    risk = ab[(ab.overhang_penalty.fillna(0) > 0) | (ab.evt_formal_investigation90.fillna(0) > 0)]
    print(risk[["code", "name", "stage_code", "v2_tier", "overhang_penalty",
                "evt_reduction_active90", "evt_formal_investigation90",
                "evt_regulatory90"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
