"""Account audit for a tiny number of exploratory manipulation-trace groups."""
from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SPEC = importlib.util.spec_from_file_location("dtv", ROOT / "scripts/deep_trade_validate.py")
dtv = importlib.util.module_from_spec(SPEC)
sys.modules["dtv"] = dtv
SPEC.loader.exec_module(dtv)
scan = dtv.scan

SELECT = [
    ("small_volume", "manip_churn_x_dearth", -1, 20),
    ("all", "manip_pump_x_peer_heat", -1, 20),
    ("all", "manip_pump_x_peer_heat", -1, 50),
]


def main():
    screen = pd.read_csv(OUT / "manipulation_composite_screen.csv")
    used = {}
    for universe, factor, direction, n in SELECT:
        hit = screen[(screen.universe == universe) & (screen.factor == factor)
                     & (screen.direction == direction) & (screen.top_n == n)]
        assert len(hit) == 1, (universe, factor, direction, n, len(hit))
        used[f"{universe}|{factor}|{direction}|{n}"] = str(hit.iloc[0].codes).split(",")
    codes = sorted({c for values in used.values() for c in values if c})
    prior = scan.load_cache()
    scan.OUT = OUT
    cache = scan.load_cache()
    cache.update(prior)
    jobs = [(c, a) for c in codes for a in ("qfq", "raw")
            if f"{c}|{a}|{scan.FETCH_START}|{scan.END_DATE}" not in cache]
    print("codes", len(codes), "requests", len(jobs), flush=True)
    if jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(scan.fetch_one, c, a): (c, a) for c, a in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                c, a = futures[future]
                try:
                    _, _, source, rows, _ = future.result()
                    if rows:
                        cache[f"{c}|{a}|{scan.FETCH_START}|{scan.END_DATE}"] = {
                            "fetched_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                            "source_key": source, "rows": rows}
                except Exception:
                    pass
                if i % 50 == 0 or i == len(jobs):
                    scan.save_cache(cache)
    scan.save_cache(cache)
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    calendar = [str(x.date()) for x in pd.date_range("2026-09-10", "2026-12-10", freq="B")]
    audits = {}
    for code in codes:
        qfq = scan.cache_frame(cache, code, "qfq")
        raw = scan.cache_frame(cache, code, "raw")
        if raw.empty:
            continue
        audit = scan.audit_stock(code, qfq, raw, base.loc[code], None, calendar, {})
        r_end = scan.row_on(raw, audit.get("raw_end_date", "")) if audit.get("raw_end_date") else None
        q_end = scan.row_on(qfq, audit.get("qfq_end_date", "")) if audit.get("qfq_end_date") else None
        audit["_exit_close_raw"] = float(r_end.close) if r_end is not None else np.nan
        entry_q = float(audit.get("entry_open_qfq", np.nan))
        q_end_close = float(audit.get("qfq_close_end_used", np.nan))
        q_common = q_end_close / entry_q - 1 if np.isfinite(entry_q) and entry_q > 0 and np.isfinite(q_end_close) else np.nan
        tail = 0.0
        if audit.get("qfq_stale_vs_raw_end", False) and audit.get("qfq_end_date"):
            r_qend = scan.row_on(raw, audit.qfq_end_date)
            if r_qend is not None and r_end is not None and r_qend.close > 0:
                tail = float(r_end.close) / float(r_qend.close) - 1
        total = (1 + q_common) * (1 + tail) - 1 if np.isfinite(q_common) else audit.get("qfq_ret_0911open_to_last", np.nan)
        audit["_total_ret_last_est"] = total
        audit["_total_ret_1210_est"] = total if audit.get("raw_1210_present") else np.nan
        audits[code] = audit

    summaries, legs = [], []
    for key, members in used.items():
        n = len(members)
        budget = 1_000_000 / n
        end_value = 0.0
        group = []
        for rank, code in enumerate(members, 1):
            audit = audits.get(code, {})
            sim = dtv.simulate_strict_lot(audit, budget)
            end_value += sim["end_value"]
            row = {"group": key, "rank": rank, "code": code, **sim,
                   "entry_open_raw": audit.get("entry_open_raw", np.nan),
                   "total_ret_1210_est": audit.get("_total_ret_1210_est", np.nan),
                   "champion": code in dtv.CHAMPIONS}
            group.append(row)
            legs.append(row)
        g = pd.DataFrame(group)
        summaries.append({"group": key, "n": n, "end_value": end_value,
                          "net_return": end_value / 1_000_000 - 1,
                          "bought": int((g.shares > 0).sum()),
                          "cash_blocked": int((g.shares <= 0).sum()),
                          "champion_hits": int(g.champion.sum()),
                          "approx_action_n": int(g.approx_corporate_action.fillna(False).sum())})
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "manipulation_trade_account_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(legs).to_csv(OUT / "manipulation_trade_account_legs.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
