"""Illustrative observable-alert probe at the end of the first 20 sessions.

Thresholds are fixed before looking at alert counts: positive CSI300 excess,
>=10% runup, and >=1.5x median amount versus pre60.  Case/control prevalence is
artificially enriched, so precision here is NOT population precision.
"""
from __future__ import annotations

import json
import pandas as pd

from manipulation_case_quant import STUDY


def build_frame():
    m = pd.read_csv(STUDY / "window_metrics.csv")
    pre = m[m.window == "pre60"].set_index("case_id")
    first = m[m.window == "first20"].set_index("case_id")
    mapping = pd.read_csv(STUDY / "matched_controls.csv")
    rows = []
    for case_id, r in first.iterrows():
        if case_id not in pre.index:
            continue
        p = pre.loc[case_id]
        amount_ratio = r.amount_median / p.amount_median if p.amount_median > 0 else None
        turn_ratio = r.turnover_median / p.turnover_median if p.turnover_median > 0 else None
        rows.append({"case_id": case_id, "source_case_id": case_id,
                     "excess20": r.excess_return, "runup20": r.max_runup,
                     "amount_ratio": amount_ratio, "turnover_ratio": turn_ratio})
    case = pd.DataFrame(rows)
    cpath = STUDY / "matched_control_metrics.csv"
    if cpath.exists():
        cm = pd.read_csv(cpath)
        cp = cm[cm.window == "pre60"].set_index("case_id")
        cf = cm[cm.window == "first20"].set_index("case_id")
        controls = []
        for case_id, r in cf.iterrows():
            if case_id not in cp.index:
                continue
            p = cp.loc[case_id]
            controls.append({"case_id": case_id,
                             "source_case_id": mapping.set_index("case_id").loc[case_id, "source_case_id"],
                             "excess20": r.excess_return, "runup20": r.max_runup,
                             "amount_ratio": r.amount_median / p.amount_median if p.amount_median > 0 else None,
                             "turnover_ratio": r.turnover_median / p.turnover_median if p.turnover_median > 0 else None})
        ctrl = pd.DataFrame(controls)
    else:
        ctrl = pd.DataFrame()
    return case, ctrl


def evaluate(df, mask):
    valid = df[["excess20", "runup20", "amount_ratio"]].notna().all(axis=1)
    x = df[valid]
    alerts = mask(x)
    return {"n": len(x), "alerts": int(alerts.sum()), "rate": float(alerts.mean()) if len(x) else None}


def main():
    case, ctrl = build_frame()
    rules = {
        "excess_positive": lambda x: x.excess20 > 0,
        "excess_positive_and_runup10": lambda x: (x.excess20 > 0) & (x.runup20 >= .10),
        "activity_1p5x": lambda x: x.amount_ratio >= 1.5,
        "combo_excess_runup_activity": lambda x: (x.excess20 > 0) & (x.runup20 >= .10) & (x.amount_ratio >= 1.5),
        "combo_excess_turnover1p5x": lambda x: (x.excess20 > 0) & (x.runup20 >= .10) & (x.turnover_ratio >= 1.5),
    }
    rows = []
    for name, rule in rules.items():
        a = evaluate(case, rule)
        b = evaluate(ctrl, rule) if len(ctrl) else {"n": 0, "alerts": 0, "rate": None}
        rows.append({"rule": name, **{f"case_{k}": v for k, v in a.items()},
                     **{f"control_{k}": v for k, v in b.items()},
                     "rate_ratio": a["rate"] / b["rate"] if b["rate"] and b["rate"] > 0 else None})
    out = pd.DataFrame(rows)
    out.to_csv(STUDY / "alert_probe.csv", index=False, encoding="utf-8-sig")
    case.to_csv(STUDY / "alert_case_features.csv", index=False, encoding="utf-8-sig")
    ctrl.to_csv(STUDY / "alert_control_features.csv", index=False, encoding="utf-8-sig")
    summary = {"warning": "Enriched case/control sample. Control stocks are not proven non-manipulated; rate_ratio is not a full-market false-positive rate or precision.",
               "timing": "Features use only the first 20 sessions after the alleged start; that start is official ex-post information and would not be known in live monitoring. A live system must evaluate every rolling 20-day window.",
               "results": rows}
    (STUDY / "alert_probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
