"""Phase-level case vs matched-control comparison and sign consistency."""
from __future__ import annotations

import numpy as np
import pandas as pd

from manipulation_case_quant import STUDY

PHASES = ["pre60", "first20", "first60", "early", "middle", "late", "last20", "post20"]
METRICS = ["return", "excess_return", "amount_median", "turnover_median", "daily_vol",
           "amplitude_mean", "max_drawdown", "max_runup", "close_location_mean"]


def main():
    m = pd.read_csv(STUDY / "window_metrics.csv")
    cpath = STUDY / "matched_control_metrics.csv"
    c = pd.read_csv(cpath) if cpath.exists() else pd.DataFrame()
    mapping = pd.read_csv(STUDY / "matched_controls.csv")
    idmap = dict(zip(mapping.case_id, mapping.source_case_id))
    if len(c):
        c["source_case_id"] = c.case_id.map(idmap)
        cmed = c.groupby(["source_case_id", "window"])[METRICS].median(numeric_only=True)
    rows = []
    for phase in PHASES:
        g = m[m.window == phase]
        for metric in METRICS:
            x = g[metric].dropna()
            rec = {"phase": phase, "metric": metric, "n": len(x), "median": x.median(),
                   "mean": x.mean(), "positive_share": (x > 0).mean() if len(x) else np.nan}
            deltas = []
            for values in g.to_dict("records"):
                if not len(c):
                    continue
                case_id = values["case_id"]
                try:
                    cv = cmed.loc[(case_id, phase), metric]
                except KeyError:
                    continue
                current = values.get(metric, np.nan)
                if np.isfinite(cv) and np.isfinite(current):
                    deltas.append(current - cv)
            rec["paired_n"] = len(deltas)
            rec["control_delta_median"] = np.median(deltas) if deltas else np.nan
            rec["control_delta_positive_share"] = np.mean(np.asarray(deltas) > 0) if deltas else np.nan
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(STUDY / "phase_comparison.csv", index=False, encoding="utf-8-sig")
    show = out[out.metric.isin(["return", "excess_return", "amount_median", "daily_vol"])]
    print(show[["phase", "metric", "n", "median", "positive_share", "paired_n",
                "control_delta_median", "control_delta_positive_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
