"""Case-level descriptive statistics and paired control comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from manipulation_case_quant import STUDY

METRICS = ["return", "excess_return", "daily_vol", "max_drawdown", "max_runup",
           "amplitude_mean", "close_location_mean", "upper_shadow_mean",
           "turnover_median", "amount_median", "limit_up_sealed_days", "big_up5_days"]


def paired_table(metrics: pd.DataFrame, controls: pd.DataFrame) -> pd.DataFrame:
    full = metrics[metrics.window == "full"].set_index("case_id")
    pre = metrics[metrics.window == "pre60"].set_index("case_id")
    ctrl = controls[controls.window == "full"].copy()
    ctrl["source_case_id"] = ctrl.case_id.str.replace(r"^ctrl_", "", regex=True).str.replace(r"_\d+$", "", regex=True)
    # The above fallback is only used if explicit mapping is unavailable.
    map_path = STUDY / "matched_controls.csv"
    if map_path.exists():
        mapping = pd.read_csv(map_path)
        id_map = dict(zip(mapping.case_id, mapping.source_case_id))
        ctrl["source_case_id"] = ctrl.case_id.map(id_map)
    ctrl_med = ctrl.groupby("source_case_id")[METRICS].median(numeric_only=True)
    rows = []
    for case_id, row in full.iterrows():
        for metric in METRICS:
            if metric not in row:
                continue
            before = pre.loc[case_id, metric] if case_id in pre.index and metric in pre.columns else np.nan
            control = (ctrl_med.at[case_id, metric]
                       if case_id in ctrl_med.index and metric in ctrl_med.columns else np.nan)
            rows.append({"case_id": case_id, "metric": metric, "value": row[metric],
                         "pre60": before, "control_median": control,
                         "minus_pre60": row[metric] - before if np.isfinite(before) else np.nan,
                         "minus_control": row[metric] - control if np.isfinite(control) else np.nan})
    long = pd.DataFrame(rows)
    long.to_csv(STUDY / "case_paired_metrics.csv", index=False, encoding="utf-8-sig")
    summary = []
    rng = np.random.default_rng(20261211)
    for metric, g in long.groupby("metric"):
        rec = {"metric": metric, "n": int(g.value.notna().sum()),
               "median": g.value.median(), "q25": g.value.quantile(.25), "q75": g.value.quantile(.75),
               "pre_delta_median": g.minus_pre60.median(),
               "pre_delta_positive_share": (g.minus_pre60.dropna() > 0).mean(),
               "control_delta_median": g.minus_control.median(),
               "control_delta_positive_share": (g.minus_control.dropna() > 0).mean(),
               "paired_n": int(g.minus_control.notna().sum())}
        x = g.minus_control.dropna().to_numpy()
        if len(x) >= 8:
            boots = [np.median(rng.choice(x, len(x), replace=True)) for _ in range(2000)]
            rec["control_delta_ci95_low"] = np.quantile(boots, .025)
            rec["control_delta_ci95_high"] = np.quantile(boots, .975)
        summary.append(rec)
    out = pd.DataFrame(summary)
    if len(out):
        # Benjamini-Hochberg across paired tests with n>=8; descriptive q-values.
        from scipy.stats import wilcoxon
        pvals = []
        for rec in summary:
            g = long[(long.metric == rec["metric"])].minus_control.dropna()
            if len(g) >= 8:
                try:
                    p = wilcoxon(g).pvalue
                except Exception:
                    p = np.nan
            else:
                p = np.nan
            pvals.append(p)
        valid = np.isfinite(pvals)
        p = np.asarray(pvals, float)
        q = np.full(len(p), np.nan)
        if valid.sum():
            from statsmodels.stats.multitest import multipletests
            q[valid] = multipletests(p[valid], method="fdr_bh")[1]
        for rec, pv, qv in zip(summary, p, q):
            rec["wilcoxon_p"] = pv
            rec["fdr_q"] = qv
        out = pd.DataFrame(summary)
    out.to_csv(STUDY / "case_statistics.csv", index=False, encoding="utf-8-sig")
    return out


def main():
    metrics = pd.read_csv(STUDY / "window_metrics.csv")
    ctrl_path = STUDY / "matched_control_metrics.csv"
    controls = pd.read_csv(ctrl_path) if ctrl_path.exists() else pd.DataFrame()
    stats = paired_table(metrics, controls)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
