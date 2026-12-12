"""Post-signal first-activation event study with fixed pre-activation traces.

Static 2026-09-10 preparation scores are known before every later activation.
Each stock contributes only its first activation, reducing overlapping events.
Next-session open execution; no champion-based fitting or future information in
the preparation score.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SPEC = importlib.util.spec_from_file_location("mo", ROOT / "scripts/deep_manipulation_outcomes.py")
mo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mo)
CHAMPIONS = set(mo.CHAMPIONS)


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)].tolist()
    traces = pd.read_csv(OUT / "manipulation_signal.csv", dtype={"code": str}).set_index("code")
    comp = pd.read_csv(OUT / "manipulation_composite_signal.csv", dtype={"code": str}).set_index("code")
    traces = pd.concat([traces, comp], axis=1)
    ranks = traces.rank(pct=True)
    daily, _ = mo.load_daily(codes)
    # The shared path loader intentionally reads only OHLC.  Merge the volume
    # column needed for activation without changing that shared function.
    for code in list(daily):
        path = Path(r"D:\work\quant\stock_data\csv") / f"daily_{code}.csv"
        try:
            vol = pd.read_csv(path, usecols=["date", "volume"], encoding="utf-8-sig")
            vol["date"] = pd.to_datetime(vol.date.astype(str).str.slice(0, 10), errors="coerce")
            vol["volume"] = pd.to_numeric(vol.volume, errors="coerce")
            vol = vol.drop_duplicates("date", keep="last").set_index("date").volume
            daily[code] = daily[code].copy()
            daily[code]["volume"] = daily[code].date.map(vol)
        except Exception:
            daily.pop(code, None)
    st = pd.read_csv(OUT / "external_reference_20260910.csv", dtype={"code": str})
    st_map = dict(zip(st.code.str.zfill(6), st.code_name.astype(str).str.upper().str.contains("ST")))
    rows = []
    for code in codes:
        df = daily.get(code)
        if df is None or len(df) < 100:
            continue
        df = df.reset_index(drop=True)
        if "volume" not in df:
            continue
        signal_pos = df.index[df.date == pd.Timestamp("2026-09-10")]
        if not len(signal_pos):
            continue
        t0 = int(signal_pos[-1])
        pct = .05 if st_map.get(code, False) else .20 if code.startswith(("30", "68")) else .10
        for i in range(t0 + 1, len(df) - 1):
            pc = df.at[i - 1, "close"]
            if not np.isfinite(pc) or pc <= 0:
                continue
            ret = df.at[i, "close"] / pc - 1
            vbase = df.volume.iloc[max(0, i - 79):max(1, i - 19)]
            vbase = vbase[np.isfinite(vbase) & (vbase > 0)]
            if len(vbase) < 20:
                continue
            vmed = vbase.median()
            vr = df.at[i, "volume"] / vmed if vmed > 0 else np.nan
            lp = np.floor(pc * (1 + pct) * 100 + .5) / 100
            limit = df.at[i, "close"] >= lp - .001 and df.at[i, "high"] <= lp + .001
            activation = (ret >= .05 and np.isfinite(vr) and vr >= 1.5) or limit
            if not activation:
                continue
            entry_i = i + 1
            entry = df.at[entry_i, "open"]
            if not np.isfinite(entry) or entry <= 0:
                break
            entry_limit = np.floor(df.at[i, "close"] * (1 + pct) * 100 + .5) / 100
            blocked = entry >= entry_limit - .001 or df.at[entry_i, "volume"] <= 0
            rec = {"code": code, "activation_date": df.at[i, "date"], "entry_date": df.at[entry_i, "date"],
                   "activation_ret": ret, "activation_vr": vr, "activation_limit": limit,
                   "entry_open": entry, "entry_blocked": blocked}
            for horizon in (5, 20, 40):
                j = entry_i + horizon
                if j < len(df) and np.isfinite(df.at[j, "close"]):
                    rec[f"end{horizon}"] = df.at[j, "close"] / entry - 1
                else:
                    rec[f"end{horizon}"] = np.nan
                window = df.iloc[entry_i:min(len(df), entry_i + horizon + 1)]
                rec[f"maxclose{horizon}"] = window.close.max() / entry - 1 if len(window) else np.nan
            # Flag large raw gaps after entry; returns remain raw and approximate.
            post = df.iloc[entry_i + 1:min(len(df), entry_i + 41)]
            if len(post):
                gaps = post.open.to_numpy() / df.close.iloc[entry_i:entry_i + len(post)].to_numpy() - 1
                rec["action_gap_flag"] = bool(np.nanmax(np.abs(gaps)) > .35) if len(gaps) else False
            rows.append(rec)
            break  # first activation only
    events = pd.DataFrame(rows).set_index("code")
    events = events.join(ranks, how="left")
    events["champion"] = [c in CHAMPIONS for c in events.index]
    events.to_csv(OUT / "activation_first_events.csv", encoding="utf-8-sig")

    factors = ["activation_ret", "activation_vr"] + [c for c in ranks.columns if c in {
        "suppress_down_ret_sum20", "suppress_down_volume_share60", "suppress_down_close_location60",
        "wash_path_efficiency60", "wash_activity_per_move60", "distribute_run_then_fade60",
        "distribute_recent_volume_price60", "leak_absret_ratio20", "leak_overnight_abs20",
        "manip_accumulation_proxy", "manip_churn_no_progress", "manip_markup_distribution",
        "manip_leakage_attention", "manip_pump_fade", "manip_pump_x_dearth", "manip_leak_x_dearth"}]
    result = []
    eligible = events[~events.entry_blocked.fillna(False) & ~events.action_gap_flag.fillna(False)].copy()
    for factor in factors:
        if factor not in eligible or eligible[factor].notna().sum() < 100:
            continue
        if factor.startswith("activation_"):
            # Same-day activation strength, not a preparation score.
            q = eligible[factor].rank(pct=True)
        else:
            q = eligible[factor]  # percentile rank from the 09/10 static cross-section
        for side, mask in [("top20", q >= .8), ("bottom20", q <= .2), ("all", q.notna())]:
            group = eligible[mask]
            if len(group) < 20:
                continue
            result.append({"factor": factor, "group": side, "n": len(group),
                           "end5_mean": group.end5.mean(), "end5_median": group.end5.median(),
                           "end20_mean": group.end20.mean(), "end20_median": group.end20.median(),
                           "end40_mean": group.end40.mean(), "end40_median": group.end40.median(),
                           "maxclose20_mean": group.maxclose20.mean(),
                           "win20": (group.end20 > 0).mean(),
                           "champion_n": int(group.champion.sum()),
                           "champion_codes": ",".join(group.index[group.champion])})
    result = pd.DataFrame(result)
    result.to_csv(OUT / "activation_event_study.csv", index=False, encoding="utf-8-sig")
    summary = {"events": len(events), "tradable_clean": len(eligible),
               "blocked_entry": int(events.entry_blocked.sum()),
               "action_gap_excluded": int(events.action_gap_flag.fillna(False).sum()),
               "champions_with_event": int(events.champion.sum()),
               "note": "First post-09/10 activation only; raw prices, next open execution, no costs, overlapping market dates and no cross-sectional independence claim."}
    (OUT / "activation_event_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    x = result[result.group != "all"]
    print(x.sort_values("end20_mean", ascending=False).head(30)[
        ["factor", "group", "n", "end5_mean", "end20_mean", "end40_mean", "win20", "champion_n"]].to_string(index=False))
    print("\nCHAMPIONS")
    print(events[events.champion][["activation_date", "entry_date", "entry_blocked", "end20", "end40"]].to_string())


if __name__ == "__main__":
    main()
