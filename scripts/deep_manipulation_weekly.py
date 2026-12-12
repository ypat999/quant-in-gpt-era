"""Weekly nonoverlapping-ish stability checks for trace hypotheses.

Signal dates are every five sessions; 20-session outcomes overlap, so date-level
means and IC time series are the unit of robustness, not pooled stock events.
Universe is re-formed at each date using data then available.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SPEC = importlib.util.spec_from_file_location("mo", ROOT / "scripts/deep_manipulation_outcomes.py")
mo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mo)

KEYS = ["suppress_down_ret_sum20", "distribute_run_then_fade60", "leak_absret_ratio20",
        "wash_path_efficiency60", "wash_activity_per_move60", "suppress_down_volume_share60",
        "distribute_high_volume_close_loc60"]


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str})
    codes = base.loc[base.eligible.fillna(False), "code"].str.zfill(6).tolist()
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    sc = panels["close"].index
    daily, market_cal = mo.load_daily(codes)
    calendar = sc.union(market_cal).sort_values()
    hist = pd.read_csv(OUT / "external_reference_20260910.csv", dtype={"code": str})
    name_col = "name_historical_20260910" if "name_historical_20260910" in hist else hist.columns[-1]
    st_map = dict(zip(hist.code.str.zfill(6), hist[name_col].astype(str).str.upper().str.contains("ST")))
    amount = panels["amount"]
    close_panel = panels["close"]

    top_rows, event_rows, ic_rows = [], [], []
    signal_positions = list(range(119, len(sc) - 21, 5))
    for ti in signal_positions:
        sig_date = sc[ti]
        # Dynamic historical eligibility: price, 20-day turnover/amount and history.
        amt20 = amount.iloc[ti - 19:ti + 1].median(axis=0)
        px = close_panel.iloc[ti]
        universe = amt20[amt20 >= 20_000_000].index.intersection(px[px >= 1].index)
        universe = [c for c in universe if c in codes]
        rows = []
        for code in universe:
            arrays = {}
            for field in ("open", "high", "low", "close", "volume", "amount", "turnover"):
                if field in panels:
                    arrays[field] = panels[field][code].to_numpy(float)[:ti + 1]
            try:
                f = mo.mt.compute_features(code, arrays, ti, bool(st_map.get(code, False)))
                # Same-day activation state from raw arrays.
                c = arrays["close"]
                o = arrays["open"]
                h = arrays["high"]
                l = arrays["low"]
                v = arrays["volume"]
                pc = c[ti - 1]
                ret = c[ti] / pc - 1 if pc > 0 else np.nan
                base_v = v[max(0, ti - 79):max(1, ti - 19)]
                base_v = base_v[np.isfinite(base_v) & (base_v > 0)]
                vr = v[ti] / np.nanmedian(base_v[-60:]) if len(base_v) >= 20 else np.nan
                clv = (c[ti] - l[ti]) / (h[ti] - l[ti]) if h[ti] > l[ti] else np.nan
                f["activation_volume_up"] = float(ret > .03 and vr > 1.5 and clv > .6)
                f["signal_ret"] = ret
                f["signal_vratio"] = vr
                rows.append({"code": code, **f})
            except Exception:
                continue
        sig = pd.DataFrame(rows).set_index("code")
        labels = mo.path_labels(daily, calendar, sig.index, sig_date)
        if labels.empty or "end_ret20" not in labels:
            continue
        y20 = labels.end_ret20.reindex(sig.index)
        max20 = labels.max_close_ret20.reindex(sig.index)
        y5 = labels.end_ret5.reindex(sig.index)
        valid = y20.notna()
        baseline = y20[valid]
        date_str = str(sig_date.date())
        for factor in KEYS:
            x = pd.to_numeric(sig[factor], errors="coerce")
            for direction in (1, -1):
                score = x * direction
                pick = score[valid & x.notna()].nlargest(min(50, int((valid & x.notna()).sum()))).index
                if len(pick) < 20:
                    continue
                rr = y20.loc[pick].dropna()
                top_rows.append({"signal": date_str, "factor": factor, "direction": direction,
                                 "n": len(rr), "baseline_n": len(baseline),
                                 "end20_mean": rr.mean(), "baseline20_mean": baseline.mean(),
                                 "excess20": rr.mean() - baseline.mean(),
                                 "max_close20_mean": max20.loc[pick].mean(),
                                 "hit50_20d": int((max20.loc[pick] >= .5).sum()),
                                 "champion_hits": sum(c in mo.CHAMPIONS for c in pick)})
            pair = pd.concat([x, y20], axis=1).dropna()
            if len(pair) >= 200 and pair.iloc[:, 0].nunique() >= 10:
                ic = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic
                ic_rows.append({"signal": date_str, "factor": factor, "ic20": ic, "n": len(pair)})
        # Preparation ranks within this date, no fitted direction.
        acc = sig[["suppress_down_volume_share60", "suppress_down_close_location60", "suppress_lower_shadow_mean60"]].rank(pct=True).mean(axis=1)
        churn = sig[["wash_activity_per_move60", "wash_stall_day_share60", "wash_reversal_day_share60"]].rank(pct=True).mean(axis=1)
        pump = sig.distribute_run_then_fade60.rank(pct=True)
        leak = sig.leak_absret_ratio20.rank(pct=True)
        activation = sig.activation_volume_up > 0
        groups = {
            "all_valid": pd.Series(True, index=sig.index),
            "activation_only": activation,
            "ready_acc_then_activate": activation & (acc >= .7),
            "ready_churn_then_activate": activation & (churn >= .7),
            "pump_top_then_activate": activation & (pump >= .8),
            "leak_top_then_activate": activation & (leak >= .8),
            "ready_acc_no_activation": (acc >= .7) & ~activation,
            "ready_churn_no_activation": (churn >= .7) & ~activation,
        }
        for name, mask in groups.items():
            idx = sig.index[mask & valid]
            if len(idx) < 5:
                continue
            event_rows.append({"signal": date_str, "group": name, "n": len(idx),
                               "end5_mean": y5.reindex(idx).mean(), "end20_mean": y20.loc[idx].mean(),
                               "baseline20_mean": baseline.mean(),
                               "excess20": y20.loc[idx].mean() - baseline.mean(),
                               "max_close20_mean": max20.loc[idx].mean(),
                               "hit50_20d": int((max20.loc[idx] >= .5).sum()),
                               "champion_hits": sum(c in mo.CHAMPIONS for c in idx),
                               "codes": ",".join(idx)})
        print(date_str, "universe", len(sig), "labels", int(valid.sum()), "activation", int(activation.sum()), flush=True)

    top = pd.DataFrame(top_rows)
    top.to_csv(OUT / "manipulation_weekly_topn.csv", index=False, encoding="utf-8-sig")
    events = pd.DataFrame(event_rows)
    events.to_csv(OUT / "manipulation_weekly_events.csv", index=False, encoding="utf-8-sig")
    ics = pd.DataFrame(ic_rows)
    ics.to_csv(OUT / "manipulation_weekly_ic.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (factor, direction), g in top.groupby(["factor", "direction"]):
        summary.append({"factor": factor, "direction": direction, "dates": len(g),
                        "mean_end20": g.end20_mean.mean(), "mean_excess20": g.excess20.mean(),
                        "median_excess20": g.excess20.median(), "positive_excess_date_share": (g.excess20 > 0).mean(),
                        "worst_excess20": g.excess20.min(), "mean_max_close20": g.max_close20_mean.mean(),
                        "hit50_total": g.hit50_20d.sum()})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "manipulation_weekly_topn_summary.csv", index=False, encoding="utf-8-sig")
    print("\nWEEKLY TOPN")
    print(summary.sort_values("mean_excess20", ascending=False).to_string(index=False))
    print("\nACTIVATION GROUPS")
    if len(events):
        print(events.groupby("group").agg(dates=("signal", "nunique"), n_total=("n", "sum"),
              mean_end5=("end5_mean", "mean"), mean_end20=("end20_mean", "mean"),
              mean_excess20=("excess20", "mean"), positive_dates=("excess20", lambda x: (x > 0).mean()),
              total_hits50=("hit50_20d", "sum"), champions=("champion_hits", "sum")).to_string())
    print("\nIC")
    print(ics.groupby("factor").ic20.agg(["count", "mean", "std", lambda x: (x > 0).mean()]).to_string())


if __name__ == "__main__":
    main()
