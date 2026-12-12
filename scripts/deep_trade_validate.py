"""Tencent verification and exact-lot account checks for a few new candidates."""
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
DOUBLE = ROOT / "artifacts/three_month_double"
spec = importlib.util.spec_from_file_location("scan", ROOT / "scripts/three_month_stock_scan.py")
scan = importlib.util.module_from_spec(spec)
sys.modules["scan"] = scan
spec.loader.exec_module(scan)

CHAMPIONS = {"002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"}

GROUPS = [
    ("cs_spread60", -1, 20), ("cs_spread60", -1, 50),
    ("fin_ep_ttm_bs", 1, 20), ("fin_ep_ttm_bs", 1, 50),
    ("value_quality_equalweight", 1, 20), ("value_quality_equalweight", 1, 50),
    ("margin_crowding_float", -1, 20), ("margin_crowding_float", -1, 50),
    ("im_realized_vol5m_mean", -1, 20), ("im_realized_vol5m_mean", -1, 50),
    ("delay_abs_share60", 1, 20),
]


def simulate_strict_lot(audit: dict, budget: float) -> dict:
    """Integer 100-share purchase; qfq total-return equivalence only at exit."""
    result = {"budget": budget, "shares": 0, "buy_notional": 0.0, "buy_commission": 0.0,
              "sell_commission": 0.0, "stamp_duty": 0.0, "transfer_fee": 0.0,
              "cash_after_buy": budget, "unused_cash_at_buy": budget,
              "end_value": budget, "net_return": 0.0, "sold_at_1210": False,
              "approx_corporate_action": False, "simulation_status": "blocked_keep_cash"}
    if not audit.get("buyable_0911", False):
        result["simulation_status"] = str(audit.get("execution_status", "blocked_keep_cash"))
        return result
    entry = audit.get("entry_open_raw", np.nan)
    if not np.isfinite(entry) or entry <= 0:
        result["simulation_status"] = "missing_entry_price_keep_cash"
        return result
    buy_fill = entry * (1 + scan.SLIPPAGE_RATE)
    shares = int(np.floor(budget / (buy_fill * 100 * (1 + scan.COMMISSION_RATE + scan.TRANSFER_RATE)))) * 100
    while shares > 0:
        notional = shares * buy_fill
        commission = max(scan.MIN_COMMISSION, notional * scan.COMMISSION_RATE)
        transfer = notional * scan.TRANSFER_RATE
        if notional + commission + transfer <= budget + 1e-8:
            break
        shares -= 100
    if shares <= 0:
        result["simulation_status"] = "cannot_afford_100_shares_keep_cash"
        return result
    notional = shares * buy_fill
    commission = max(scan.MIN_COMMISSION, notional * scan.COMMISSION_RATE)
    transfer = notional * scan.TRANSFER_RATE
    cash = budget - notional - commission - transfer
    result.update({"shares": shares, "buy_notional": notional, "buy_commission": commission,
                   "transfer_fee": transfer, "cash_after_buy": cash, "unused_cash_at_buy": cash,
                   "simulation_status": "bought"})
    adjustment = bool(audit.get("adjustment_detected", False))
    result["approx_corporate_action"] = adjustment
    at_1210 = bool(audit.get("raw_1210_present", False)
                   and np.isfinite(audit.get("_exit_close_raw", np.nan)))
    if adjustment:
        label = "_total_ret_1210_est" if at_1210 else "_total_ret_last_est"
        qret = audit.get(label, np.nan)
        if not np.isfinite(qret):
            qret = audit.get("raw_ret_0911open_to_last", np.nan)
        if not np.isfinite(qret):
            qret = 0.0
        # Raw shares are actually bought; qfq ratio only estimates total-return
        # terminal value when dividends/splits cannot be reconstructed exactly.
        exit_equivalent = entry * (1.0 + qret)
        result["simulation_status"] = "qfq_exit_equivalent_approx"
    else:
        exit_equivalent = (audit.get("_exit_close_raw", np.nan) if at_1210
                           else audit.get("_exit_close_raw", np.nan))
        if not np.isfinite(exit_equivalent) or exit_equivalent <= 0:
            exit_equivalent = entry
    if at_1210:
        sell_notional = shares * exit_equivalent * (1 - scan.SLIPPAGE_RATE)
        sell_commission = max(scan.MIN_COMMISSION, sell_notional * scan.COMMISSION_RATE)
        stamp = sell_notional * scan.STAMP_DUTY_RATE
        sell_transfer = sell_notional * scan.TRANSFER_RATE
        end_value = cash + sell_notional - sell_commission - stamp - sell_transfer
        result.update({"sell_commission": sell_commission, "stamp_duty": stamp,
                       "transfer_fee": result["transfer_fee"] + sell_transfer,
                       "sold_at_1210": True, "end_value": end_value})
        result["simulation_status"] += "_sold_1210"
    else:
        end_value = cash + shares * exit_equivalent
        result.update({"end_value": end_value, "sold_at_1210": False})
        result["simulation_status"] += "_marked_last_no_sell_fee"
    result["net_return"] = end_value / budget - 1
    return result


def main() -> None:
    selections = json.loads((OUT / "new_trade_candidates.json").read_text(encoding="utf-8"))
    used = {}
    for factor, direction, n in GROUPS:
        key = f"{factor}|{direction}|{n}"
        used[key] = selections[key]
    codes = sorted({c for values in used.values() for c in values})
    prior_cache = scan.load_cache()
    scan.OUT = OUT
    cache = scan.load_cache()
    cache.update(prior_cache)
    jobs = []
    for code in codes:
        for adj in ("qfq", "raw"):
            key = f"{code}|{adj}|{scan.FETCH_START}|{scan.END_DATE}"
            if key not in cache:
                jobs.append((code, adj))
    print("codes", len(codes), "requests", len(jobs), flush=True)
    done = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(scan.fetch_one, code, adj): (code, adj) for code, adj in jobs}
            for future in as_completed(futures):
                code, adj = futures[future]
                done += 1
                try:
                    c, a, source, rows, detail = future.result()
                    if rows:
                        key = f"{c}|{a}|{scan.FETCH_START}|{scan.END_DATE}"
                        cache[key] = {"fetched_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                                      "source_key": source, "rows": rows}
                except Exception as exc:
                    print("fetch error", code, adj, exc, flush=True)
                if done % 50 == 0 or done == len(jobs):
                    scan.save_cache(cache)
                    print("fetched", done, "/", len(jobs), flush=True)
    scan.save_cache(cache)

    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    calendar = [str(x.date()) for x in pd.date_range("2026-09-10", "2026-12-10", freq="B")]
    audits = {}
    for code in codes:
        qfq = scan.cache_frame(cache, code, "qfq")
        raw = scan.cache_frame(cache, code, "raw")
        if qfq.empty and raw.empty:
            continue
        row = base.loc[code] if code in base.index else pd.Series(dtype=object)
        audit = scan.audit_stock(code, qfq, raw, row, None, calendar, {})
        r_end = scan.row_on(raw, audit.get("raw_end_date", "")) if audit.get("raw_end_date") else None
        q_end = scan.row_on(qfq, audit.get("qfq_end_date", "")) if audit.get("qfq_end_date") else None
        audit["_exit_date"] = audit.get("raw_end_date", "")
        audit["_exit_close_raw"] = float(r_end.close) if r_end is not None else np.nan
        audit["_exit_close_qfq"] = float(q_end.close) if q_end is not None else np.nan
        audit["_exit_allowed"] = bool(audit.get("raw_1210_present", False))
        entry_q = float(audit.get("entry_open_qfq", np.nan))
        q_end_close = float(audit.get("qfq_close_end_used", np.nan))
        q_common_ret = q_end_close / entry_q - 1 if np.isfinite(entry_q) and entry_q > 0 and np.isfinite(q_end_close) else np.nan
        tail_ret = 0.0
        if audit.get("qfq_stale_vs_raw_end", False):
            r_qend = scan.row_on(raw, audit.get("qfq_end_date", "")) if audit.get("qfq_end_date") else None
            if r_qend is not None and r_end is not None and float(r_qend.close) > 0:
                tail_ret = float(r_end.close) / float(r_qend.close) - 1
        total_last = ((1 + q_common_ret) * (1 + tail_ret) - 1
                      if np.isfinite(q_common_ret) else audit.get("qfq_ret_0911open_to_last", np.nan))
        audit["_total_ret_last_est"] = total_last
        audit["_total_ret_1210_est"] = (total_last if audit.get("raw_1210_present", False) else np.nan)
        audits[code] = audit
    pd.DataFrame([{k: v for k, v in a.items() if not isinstance(v, (list, dict))}
                  for a in audits.values()]).to_csv(
        OUT / "new_trade_tencent_audit.csv", index=False, encoding="utf-8-sig")

    summaries, legs = [], []
    for key, members in used.items():
        factor, direction, n_text = key.rsplit("|", 2)
        n = int(n_text)
        budget = 1_000_000.0 / n
        end_value = 0.0
        group_legs = []
        for rank, code in enumerate(members, 1):
            audit = audits.get(code, {})
            sim = simulate_strict_lot(audit, budget)
            end_value += sim["end_value"]
            row = {"group": key, "factor": factor, "direction": direction, "top_n": n,
                   "rank": rank, "code": code, **sim,
                   "execution_status_tencent": audit.get("execution_status", "no_tencent_data"),
                   "entry_open_raw": audit.get("entry_open_raw", np.nan),
                   "exit_close_raw": audit.get("_exit_close_raw", np.nan),
                   "total_ret_1210_est": audit.get("_total_ret_1210_est", np.nan),
                   "total_ret_last_est": audit.get("_total_ret_last_est", np.nan),
                   "qfq_ret_0911open_to_1210": audit.get("qfq_ret_0911open_to_1210", np.nan),
                   "qfq_ret_0911open_to_last": audit.get("qfq_ret_0911open_to_last", np.nan),
                   "adjustment_detected": audit.get("adjustment_detected", False),
                   "raw_end_date": audit.get("raw_end_date", "")}
            legs.append(row)
            group_legs.append(row)
        g = pd.DataFrame(group_legs)
        valid = g.qfq_ret_0911open_to_1210.dropna()
        valid_last = g.qfq_ret_0911open_to_last.dropna()
        summaries.append({
            "group": key, "n": n, "end_value": end_value, "net_return": end_value / 1_000_000 - 1,
            "bought": int((g.shares > 0).sum()), "sold_1210": int(g.sold_at_1210.sum()),
            "blocked_or_cash": int((g.shares <= 0).sum()),
            "qfq_1210_n": len(valid), "qfq_1210_mean": valid.mean() if len(valid) else np.nan,
            "qfq_1210_median": valid.median() if len(valid) else np.nan,
            "qfq_last_n": len(valid_last), "qfq_last_mean": valid_last.mean() if len(valid_last) else np.nan,
            "approx_corporate_action_n": int(g.approx_corporate_action.fillna(False).sum()),
            "champion_hits": sum(c in CHAMPIONS for c in members),
            "codes": ",".join(members),
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "new_trade_account_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(legs).to_csv(OUT / "new_trade_account_legs.csv", index=False, encoding="utf-8-sig")
    print(summary[["group", "net_return", "bought", "sold_1210", "blocked_or_cash",
                  "qfq_1210_n", "qfq_1210_mean", "qfq_1210_median", "approx_corporate_action_n"]].to_string(index=False))


if __name__ == "__main__":
    main()
