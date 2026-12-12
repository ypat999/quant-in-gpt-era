"""Method-group and decision-cluster descriptive robustness."""
from __future__ import annotations

import numpy as np
import pandas as pd

from manipulation_case_quant import STUDY, load_cases


def main():
    cases = load_cases()
    m = pd.read_csv(STUDY / "window_metrics.csv")
    full = m[m.window == "full"].merge(cases[["case_id", "official_url", "decision_no", "methods_summary", "outcome"]],
                                       on="case_id", how="left")
    text = full.methods_summary.fillna("")
    full["method_wash"] = text.str.contains("对倒|实际控制的账户之间|实际控制账户间", regex=True)
    full["method_false_order"] = text.str.contains("虚假申报|撤单", regex=True)
    full["method_limit"] = text.str.contains("封涨停|涨停", regex=True)
    full["method_information"] = text.str.contains("信息|公告|重组|高送转|宣传|热点", regex=True)
    rows = []
    for method in ("method_wash", "method_false_order", "method_limit", "method_information"):
        for value, g in full.groupby(method):
            if len(g) < 5:
                continue
            rows.append({"method": method, "value": bool(value), "n": len(g),
                         "return_median": g["return"].median(),
                         "excess_median": g.excess_return.median(),
                         "runup_median": g.max_runup.median(),
                         "drawdown_median": g.max_drawdown.median(),
                         "turnover_median": g.turnover_median.median(),
                         "amount_median": g.amount_median.median(),
                         "negative_return_share": (g["return"] < 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(STUDY / "method_group_comparison.csv", index=False, encoding="utf-8-sig")

    # One observation per official decision; multi-stock decisions get medians.
    cluster = full.groupby("official_url").agg(
        cases=("case_id", "size"), return_median=("return", "median"),
        excess_median=("excess_return", "median"), runup_median=("max_runup", "median"),
        drawdown_median=("max_drawdown", "median"), turnover_median=("turnover_median", "median"),
        amount_median=("amount_median", "median"))
    cluster.to_csv(STUDY / "decision_cluster_metrics.csv", encoding="utf-8-sig")
    summary = {"stock_cases": len(full), "official_decisions": len(cluster),
               "decision_cluster_medians": {c: cluster[c].median() for c in cluster if c != "cases"},
               "note": "Decision clusters prevent one multi-stock enforcement action from receiving full weight. Method groups overlap and are not causal categories."}
    import json
    (STUDY / "method_cluster_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(out.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
