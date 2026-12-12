"""Case-equal-weight news density and announcement reaction summaries."""
from __future__ import annotations

import pandas as pd

from manipulation_case_quant import STUDY


def main():
    density = pd.read_csv(STUDY / "news_density_by_phase.csv")
    tag_cols = [c for c in density if c.startswith("tag_") and c.endswith("_per_30d")]
    rows = []
    for phase, g in density.groupby("phase"):
        for col in ["announcements_per_30d"] + tag_cols:
            x = g[col].fillna(0)  # Missing tag in a successfully fetched full title set = zero.
            rows.append({"phase": phase, "metric": col, "n_cases": len(g),
                         "median": x.median(), "mean": x.mean(),
                         "present_case_share": (x > 0).mean()})
    out = pd.DataFrame(rows)
    wide = out.pivot(index="metric", columns="phase", values="median")
    if {"pre120", "manipulation"}.issubset(wide.columns):
        wide["manip_minus_pre"] = wide.manipulation - wide.pre120
    wide.to_csv(STUDY / "news_density_summary.csv", encoding="utf-8-sig")

    events = pd.read_csv(STUDY / "news_event_study.csv")
    tag_rows = []
    for phase in ("pre", "manipulation", "post"):
        for tags, g0 in events[events.phase == phase].groupby("tags"):
            # Split multi-label tags into one row per type, but dedupe event-type pairs.
            for tag in str(tags).split("|"):
                g = g0
                if len(g):
                    case_means = g.groupby("case_id")[["event_ret0", "pre5_ret", "pre20_ret",
                                                        "post1_excess", "post5_excess", "post20_excess"]].mean()
                    tag_rows.append({"phase": phase, "tag": tag, "events": len(g),
                                     "cases": g.case_id.nunique(),
                                     "event_ret0_median": g.event_ret0.median(),
                                     "pre20_mean": g.pre20_ret.mean(),
                                     "post5_excess_mean": g.post5_excess.mean(),
                                     "post20_excess_mean": g.post20_excess.mean(),
                                     "case_equal_post5": case_means.post5_excess.mean(),
                                     "case_equal_post20": case_means.post20_excess.mean(),
                                     "positive_post20_share": (g.post20_excess > 0).mean()})
    reactions = pd.DataFrame(tag_rows)
    reactions.to_csv(STUDY / "news_reaction_by_tag.csv", index=False, encoding="utf-8-sig")
    print("DENSITY MEDIANS")
    print(wide.sort_values("manipulation", ascending=False).head(25).to_string())
    print("\nMANIPULATION NEWS REACTIONS n>=20 events")
    print(reactions[(reactions.phase == "manipulation") & (reactions.events >= 20)].sort_values("events", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
