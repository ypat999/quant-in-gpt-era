"""Quantify official A-share manipulation cases around their alleged periods.

The official manipulation interval is known only after enforcement.  It is used
for retrospective behavioral description, never as a contemporaneous label.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts/manipulation_study"
DAILY = STUDY / "cache/daily"
CASES = STUDY / "cases_official_seed.csv"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,tradestatus,isST"


def bs_login():
    import baostock as bs
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(result.error_msg)
    return bs


def bs_code(code: str) -> str:
    return ("sh." if code.startswith(("60", "68", "90")) else "sz.") + code


def fetch_daily(bs, code: str, start: str, end: str, force: bool = False) -> pd.DataFrame:
    path = DAILY / f"{code}.csv"
    if path.exists() and not force:
        cached = pd.read_csv(path, parse_dates=["date"])
        # A cache created for another case/window must not truncate this request.
        if (not cached.empty and cached.date.min() <= pd.Timestamp(start) + pd.Timedelta(days=10)
                and cached.date.max() >= pd.Timestamp(end) - pd.Timedelta(days=10)):
            return cached
    rs = bs.query_history_k_data_plus(
        bs_code(code), FIELDS, start_date=start, end_date=end,
        frequency="d", adjustflag="2")
    if rs.error_code != "0":
        raise RuntimeError(f"{code}: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    df = pd.DataFrame(rows, columns=rs.fields)
    if df.empty:
        df = pd.DataFrame(columns=FIELDS.split(","))
    numeric = [c for c in FIELDS.split(",") if c not in ("date", "code")]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    time.sleep(.08)
    return df


def load_cases() -> pd.DataFrame:
    df = pd.read_csv(CASES, dtype={"stock_code": str, "code": str})
    if "stock_code" not in df and "code" in df:
        df["stock_code"] = df.code
    df["stock_code"] = df.stock_code.astype(str).str.extract(r"(\d{6})", expand=False)
    if "case_id" not in df.columns:
        df["case_id"] = ""
    missing_id = df.case_id.isna() | df.case_id.astype(str).str.strip().eq("")
    df.loc[missing_id, "case_id"] = (
        df.loc[missing_id, "stock_code"].fillna("unknown") + "_"
        + df.loc[missing_id, "decision_date"].astype(str).str[:10] + "_"
        + df.loc[missing_id, "manipulation_start"].astype(str).str[:10])
    for col in ("manipulation_start", "manipulation_end", "decision_date"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def fetch_all(cases: pd.DataFrame, force: bool = False) -> None:
    bs = bs_login()
    fetch_status = []
    try:
        for i, row in enumerate(cases.itertuples(index=False), 1):
            code = row.stock_code
            if not isinstance(code, str) or not code:
                continue
            start = row.manipulation_start
            end = row.manipulation_end
            if pd.isna(start) or pd.isna(end):
                center = getattr(row, "decision_date", pd.Timestamp("2024-01-01"))
                if pd.isna(center):
                    center = pd.Timestamp("2024-01-01")
                start = center - pd.Timedelta(days=900)
                end = center
            try:
                frame = fetch_daily(bs, code, str((start - pd.Timedelta(days=500)).date()),
                                    str((end + pd.Timedelta(days=180)).date()), force)
                fetch_status.append({"case_id": row.case_id, "code": code, "status": "ok", "rows": len(frame)})
            except Exception as exc:
                fetch_status.append({"case_id": row.case_id, "code": code, "status": "error",
                                     "error": f"{type(exc).__name__}: {exc}"[:300]})
            if i % 10 == 0:
                print("fetched", i, flush=True)
        for code, symbol in (("000300", "sh.000300"), ("000001", "sh.000001")):
            path = DAILY / f"index_{code}.csv"
            if path.exists() and not force:
                continue
            rs = bs.query_history_k_data_plus(symbol, "date,code,close,pctChg",
                                              start_date="2020-01-01", end_date="2026-12-11",
                                              frequency="d", adjustflag="2")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            idx = pd.DataFrame(rows, columns=rs.fields)
            idx.to_csv(path, index=False, encoding="utf-8-sig")
    finally:
        bs.logout()
    pd.DataFrame(fetch_status).to_csv(STUDY / "daily_fetch_status.csv", index=False, encoding="utf-8-sig")


def window_metrics(df: pd.DataFrame, benchmark: pd.DataFrame, start: pd.Timestamp,
                   end: pd.Timestamp, label: str, case_id: str) -> dict:
    empty = {"case_id": case_id, "window": label, "start": start, "end": end}
    if df.empty:
        return empty
    mask = (df.date >= start) & (df.date <= end) & (df.tradestatus.fillna(1) == 1)
    w = df[mask].copy()
    if w.empty:
        return empty
    ret = w.pctChg.fillna(0) / 100
    # Suspensions with no traded row are absent, not zero-return trading days.
    compound = float((1 + ret).prod() - 1)
    b = benchmark[(benchmark.date >= w.date.min()) & (benchmark.date <= w.date.max())]
    bret = b.pctChg.fillna(0) / 100 if "pctChg" in b else pd.Series(dtype=float)
    bcomp = float((1 + bret).prod() - 1) if len(bret) else np.nan
    close = w.close.dropna()
    preclose = w.preclose.dropna()
    base_price = float(preclose.iloc[0]) if len(preclose) else float(close.iloc[0])
    wealth = (1 + ret).cumprod()
    dd = float((wealth / wealth.cummax() - 1).min()) if len(wealth) else np.nan
    runup = float(close.max() / base_price - 1) if len(close) and base_price > 0 else np.nan
    pct = w.pctChg / 100
    is_st = w.isST.fillna(0).astype(bool) if "isST" in w else pd.Series(False, index=w.index)
    limit_pct = np.where(is_st, .05, np.where(w.code.astype(str).str.startswith(("sz.30", "sh.68")), .20, .10))
    near_up = pct.to_numpy() >= limit_pct - .006
    near_down = pct.to_numpy() <= -limit_pct + .006
    sealed = near_up & (w.close.to_numpy() >= w.high.to_numpy() * .998)
    down_sealed = near_down & (w.close.to_numpy() <= w.low.to_numpy() * 1.002)
    range_pct = ((w.high - w.low) / w.preclose).replace([np.inf, -np.inf], np.nan)
    close_loc = ((w.close - w.low) / (w.high - w.low)).replace([np.inf, -np.inf], np.nan)
    upper = ((w.high - w[["open", "close"]].max(axis=1)) / (w.high - w.low)).replace([np.inf, -np.inf], np.nan)
    amount = w.amount.replace(0, np.nan)
    turn = w.turn.replace(0, np.nan) / 100
    return {
        **empty, "first_date": w.date.min(), "last_date": w.date.max(), "n_sessions": len(w),
        "return": compound, "benchmark_return": bcomp,
        "excess_return": compound - bcomp if np.isfinite(bcomp) else np.nan,
        "daily_vol": pct.std(ddof=1), "max_drawdown": dd, "max_runup": runup,
        "amplitude_mean": range_pct.mean(), "amplitude_median": range_pct.median(),
        "close_location_mean": close_loc.mean(), "upper_shadow_mean": upper.mean(),
        "amount_median": amount.median(), "amount_mean": amount.mean(),
        "turnover_median": turn.median(), "turnover_mean": turn.mean(),
        "big_up5_days": int((pct >= .05).sum()), "big_down5_days": int((pct <= -.05).sum()),
        "limit_up_sealed_days": int(sealed.sum()), "limit_down_sealed_days": int(down_sealed.sum()),
        "limit_up_touch_approx_days": int(near_up.sum()),
        "positive_day_share": float((pct > 0).mean()),
        "zero_return_day_share": float((pct.abs() < 1e-8).mean()),
        "suspended_rows": int((df[(df.date >= start) & (df.date <= end)].tradestatus.fillna(1) != 1).sum()),
    }


def quantify(cases: pd.DataFrame, metric_name: str = "window_metrics",
             daily_name: str = "cases_daily") -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.read_csv(DAILY / "index_000300.csv", parse_dates=["date"])
    idx["pctChg"] = pd.to_numeric(idx.pctChg, errors="coerce")
    rows, daily_rows = [], []
    for case in cases.itertuples(index=False):
        code = case.stock_code
        if not isinstance(code, str) or not code:
            continue
        path = DAILY / f"{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        if df.empty or pd.isna(case.manipulation_start) or pd.isna(case.manipulation_end):
            continue
        case_id = getattr(case, "case_id", "") or f"{code}_{case.decision_date}"
        start, end = case.manipulation_start, case.manipulation_end
        pre_start = start - pd.Timedelta(days=150)
        pre_end = start - pd.Timedelta(days=1)
        rows.append(window_metrics(df, idx, pre_start, pre_end, "pre150cal", case_id))
        # Exact 60 observed sessions before start.
        before = df[(df.date < start) & (df.tradestatus.fillna(1) == 1)].tail(60)
        if len(before):
            rows.append(window_metrics(df, idx, before.date.min(), before.date.max(), "pre60", case_id))
        rows.append(window_metrics(df, idx, start, end, "full", case_id))
        period = df[(df.date >= start) & (df.date <= end) & (df.tradestatus.fillna(1) == 1)].sort_values("date")
        if len(period):
            for n, label in ((20, "first20"), (60, "first60"), (20, "last20")):
                chunk = period.head(n) if label.startswith("first") else period.tail(n)
                if len(chunk) >= min(n, 10):
                    rows.append(window_metrics(df, idx, chunk.date.min(), chunk.date.max(), label, case_id))
        if len(period) >= 15:
            third = len(period) // 3
            bounds = [(period.date.iloc[0], period.date.iloc[third - 1], "early"),
                      (period.date.iloc[third], period.date.iloc[2 * third - 1], "middle"),
                      (period.date.iloc[2 * third], period.date.iloc[-1], "late")]
            for s, e, label in bounds:
                rows.append(window_metrics(df, idx, s, e, label, case_id))
        # Post windows use the next observed sessions after official end.
        after = df[(df.date > end) & (df.tradestatus.fillna(1) == 1)].sort_values("date")
        for n in (5, 20, 60):
            if len(after) >= min(n, 5):
                chunk = after.head(n)
                rows.append(window_metrics(df, idx, chunk.date.min(), chunk.date.max(), f"post{n}", case_id))
        d = df.copy()
        d["case_id"] = case_id
        d["stock_code"] = code
        d["relative_day"] = np.nan
        d.loc[(d.date >= start) & (d.date <= end), "phase"] = "manipulation"
        d.loc[d.date < start, "phase"] = "pre"
        d.loc[d.date > end, "phase"] = "post"
        daily_rows.append(d[["case_id", "stock_code", "date", "phase", "open", "high", "low", "close",
                             "preclose", "volume", "amount", "turn", "pctChg", "tradestatus", "isST"]])
    metrics = pd.DataFrame(rows)
    daily = pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()
    metrics.to_csv(STUDY / f"{metric_name}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(STUDY / f"{daily_name}.csv", index=False, encoding="utf-8-sig")
    return metrics, daily


def summarize(metrics: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in metrics if c not in ("case_id", "window", "start", "end", "first_date", "last_date")]
    rows = []
    for window, g in metrics.groupby("window"):
        for col in numeric:
            x = pd.to_numeric(g[col], errors="coerce").dropna()
            if len(x) < 5:
                continue
            rows.append({"window": window, "metric": col, "n_cases": len(x),
                         "median": x.median(), "mean": x.mean(), "q25": x.quantile(.25),
                         "q75": x.quantile(.75), "positive_share": (x > 0).mean()})
    out = pd.DataFrame(rows, columns=["window", "metric", "n_cases", "median", "mean",
                                      "q25", "q75", "positive_share"])
    out.to_csv(STUDY / "window_summary.csv", index=False, encoding="utf-8-sig")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    if args.fetch:
        fetch_all(cases, args.force)
    metrics, _ = quantify(cases)
    summary = summarize(metrics, cases)
    print("cases", len(cases), "metric rows", len(metrics))
    full = summary[(summary.window == "full") & summary.metric.isin([
        "return", "excess_return", "daily_vol", "max_drawdown", "max_runup",
        "turnover_median", "amount_median", "amplitude_mean", "limit_up_sealed_days"])]
    print(full[["metric", "n_cases", "median", "q25", "q75", "positive_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
