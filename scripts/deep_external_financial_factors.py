"""PIT 2026H1 financial factors using actual BaoStock publication dates.

Only the 2026Q2 profit-calendar endpoint is requested per stock.  Earlier
periods were certainly due before the signal, but their locally stored values
may be restated; this limitation is recorded.  Never reads 2026Q3 rows.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CACHE = OUT / "external_cache/profit_2026q2"
FIN_DIR = Path(r"D:\work\quant\stock_data\csv")
SIGNAL = pd.Timestamp("2026-09-10")
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
TOP_NS = (1, 3, 5, 10, 20, 50)
_BS = None


def bs_code(code: str) -> str:
    return ("sh." if code.startswith(("60", "68")) else "sz.") + code


def worker_init() -> None:
    global _BS
    import baostock as bs
    _BS = bs
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {result.error_msg}")


def fetch_one(code: str) -> dict:
    path = CACHE / f"{code}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    global _BS
    last = ""
    for attempt in range(3):
        try:
            rs = _BS.query_profit_data(code=bs_code(code), year=2026, quarter=2)
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0":
                raise RuntimeError(rs.error_msg)
            rec = {"code": code, "fields": rs.fields, "rows": rows,
                   "fetched_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat()}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
            return rec
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.4 * (attempt + 1))
            try:
                _BS.logout()
            except Exception:
                pass
            try:
                worker_init()
            except Exception:
                pass
    rec = {"code": code, "error": last}
    path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def num(value) -> float:
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_finance(code: str) -> pd.DataFrame:
    path = FIN_DIR / f"finance_{code}.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "日期" not in frame:
        return pd.DataFrame()
    # Duplicate Chinese column names are renamed by pandas; positional names
    # used below are present once at the beginning of these vendor files.
    frame["stat_date"] = pd.to_datetime(frame["日期"].astype(str), format="%Y%m%d", errors="coerce")
    frame = frame[frame.stat_date <= pd.Timestamp("2026-06-30")]
    frame = frame.drop_duplicates("stat_date", keep="first").set_index("stat_date")
    return frame


def value_at(fin: pd.DataFrame, date: str, column: str) -> float:
    if fin.empty or column not in fin.columns or pd.Timestamp(date) not in fin.index:
        return np.nan
    series = fin[column]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return num(series.get(pd.Timestamp(date)))


def build_row(code: str, rec: dict, close: float) -> dict:
    out = {"code": code}
    rows = rec.get("rows") or []
    if rec.get("error") or not rows:
        out["fin_data_status"] = "error" if rec.get("error") else "no_2026q2_row"
        return out
    fields = rec.get("fields") or []
    record = dict(zip(fields, rows[-1]))
    pub = pd.to_datetime(record.get("pubDate"), errors="coerce")
    out["fin_pub_date"] = str(pub.date()) if pd.notna(pub) else ""
    if pd.isna(pub) or pub > SIGNAL:
        out["fin_data_status"] = "not_public_by_signal"
        return out
    h1_np = num(record.get("netProfit"))
    eps_ttm_bs = num(record.get("epsTTM"))
    revenue = num(record.get("MBRevenue"))
    total_shares = num(record.get("totalShare"))
    fin = load_finance(code)
    fy_np = value_at(fin, "2025-12-31", "净利润")
    prior_h1_np = value_at(fin, "2025-06-30", "净利润")
    q1_np = value_at(fin, "2026-03-31", "净利润")
    prior_q1_np = value_at(fin, "2025-03-31", "净利润")
    prior_h1_rev = value_at(fin, "2025-06-30", "营业总收入")
    equity = value_at(fin, "2026-06-30", "股东权益合计(净资产)")
    ocf = value_at(fin, "2026-06-30", "经营现金流量净额")
    market_cap = close * total_shares if np.isfinite(close) and total_shares > 0 else np.nan
    ttm_np = h1_np + fy_np - prior_h1_np
    q2_np = h1_np - q1_np
    prior_q2_np = prior_h1_np - prior_q1_np
    yoy = h1_np / abs(prior_h1_np) - 1 if prior_h1_np > 0 else np.nan
    q2_yoy = q2_np / abs(prior_q2_np) - 1 if prior_q2_np > 0 else np.nan
    rev_yoy = revenue / prior_h1_rev - 1 if prior_h1_rev > 0 else np.nan
    out.update({
        "fin_data_status": "ok",
        "fin_report_age_days": (SIGNAL - pub).days,
        "fin_ep_ttm": ttm_np / market_cap if market_cap > 0 else np.nan,
        "fin_ep_ttm_bs": eps_ttm_bs / close if np.isfinite(close) and close > 0 and np.isfinite(eps_ttm_bs) else np.nan,
        "fin_bp_latest": equity / market_cap if market_cap > 0 else np.nan,
        "fin_h1_roe_avg_bs": num(record.get("roeAvg")),
        "fin_h1_net_margin_bs": num(record.get("npMargin")),
        "fin_h1_gross_margin_bs": num(record.get("gpMargin")),
        "fin_h1_yoy_net_profit": yoy,
        "fin_h1_yoy_revenue": rev_yoy,
        "fin_q2_single_yoy_net_profit": q2_yoy,
        "fin_q2_minus_q1_yoy_growth": q2_yoy - yoy,
        "fin_h1_ocf_to_net_profit": ocf / abs(h1_np) if h1_np != 0 else np.nan,
        "fin_loss_h1": float(h1_np < 0),
        "fin_total_share_log": np.log(total_shares) if total_shares > 0 else np.nan,
    })
    return out


def evaluate(signal: pd.DataFrame, forward: pd.DataFrame) -> pd.DataFrame:
    factors = [c for c in signal if c.startswith("fin_") and c not in {
        "fin_data_status", "fin_pub_date"}]
    rows = []
    for factor in factors:
        values = pd.to_numeric(signal[factor], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for direction in (1, -1):
            score = values * direction
            for n in TOP_NS:
                top = score.dropna().nlargest(n).index
                if len(top) < n:
                    continue
                ret = forward.raw_ret_0911open_to_last.reindex(top)
                blocked = forward.entry_open_at_limit_approx.reindex(top).fillna(False).astype(bool)
                action = forward.post_company_action_gap_flag.reindex(top).fillna(False).astype(bool)
                rr = ret[~blocked & ~action].dropna()
                rows.append({
                    "factor": factor, "direction": direction, "top_n": n,
                    "coverage": int(values.notna().sum()), "return_n": len(rr),
                    "mean_open_return": rr.mean(), "median_open_return": rr.median(),
                    "win_rate": (rr > 0).mean(),
                    "champion_hits": sum(c in CHAMPIONS for c in top),
                    "champion_codes": ",".join(c for c in top if c in CHAMPIONS),
                    "top_codes": ",".join(top),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str})
    base["code"] = base.code.str.zfill(6)
    eligible = base[base.eligible.fillna(False)].drop_duplicates("code").set_index("code")
    codes = eligible.index.tolist()
    if args.limit:
        codes = codes[:args.limit]
    records = []
    todo = []
    for code in codes:
        path = CACHE / f"{code}.json"
        if path.exists():
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                todo.append(code)
        else:
            todo.append(code)
    print(f"financial codes={len(codes)} cached={len(records)} todo={len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
            futures = {pool.submit(fetch_one, code): code for code in todo}
            for i, future in enumerate(as_completed(futures), 1):
                records.append(future.result())
                if i % 100 == 0 or i == len(todo):
                    print(f"fetched {i}/{len(todo)}", flush=True)
    # close is not in the factor CSV; use the signal panel at 09/10.
    panel = pd.read_pickle(OUT / "signal_panels.pkl")
    close = panel["close"].iloc[-1]
    rows = [build_row(rec["code"], rec, float(close.get(rec["code"], np.nan)))
            for rec in records if isinstance(rec, dict) and isinstance(rec.get("code"), str)]
    signal = pd.DataFrame(rows).drop_duplicates("code").set_index("code")
    signal.to_csv(OUT / "external_signal.csv", encoding="utf-8-sig")
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    screen = evaluate(signal, forward)
    screen.to_csv(OUT / "external_factor_screen.csv", index=False, encoding="utf-8-sig")
    summary = {
        "signal_date": str(SIGNAL.date()), "eligible_requested": len(codes),
        "financial_rows": len(signal), "status_counts": signal.fin_data_status.value_counts().to_dict(),
        "pit": "BaoStock 2026Q2 pubDate<=2026-09-10; Q3 never read; earlier local values may be restated",
        "coverage": {c: int(signal[c].notna().sum()) for c in signal if c.startswith("fin_")},
        "best_groups": screen.nlargest(30, "mean_open_return").to_dict("records") if not screen.empty else [],
        "champion_values": signal.reindex(CHAMPIONS).to_dict("index"),
    }
    (OUT / "external_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    print(summary["status_counts"], flush=True)
    if not screen.empty:
        print(screen.nlargest(20, "mean_open_return")[
            ["factor", "direction", "top_n", "coverage", "return_n", "mean_open_return", "champion_hits", "top_codes"]
        ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
