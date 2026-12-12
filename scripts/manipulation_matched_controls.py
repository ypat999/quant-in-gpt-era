"""Select industry/size matched controls and fetch their same-window prices."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from manipulation_case_quant import STUDY, ROOT, DAILY, load_cases, fetch_all, quantify


def historical_industry() -> pd.DataFrame:
    path = ROOT / "artifacts/industry/industry_history_normalized.csv"
    df = pd.read_csv(path, dtype={"code": str})
    date_col = "update_date" if "update_date" in df.columns else "date"
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    code_col = "code" if "code" in df.columns else "code6"
    df["code"] = df[code_col].astype(str).str.extract(r"(\d{1,6})", expand=False).str.zfill(6)
    group_col = "industry_group" if "industry_group" in df.columns else "industry"
    return df.rename(columns={date_col: "industry_date", group_col: "industry_group"})[
        ["code", "industry_date", "industry_group"]].dropna()


def local_size(code: str, date: pd.Timestamp) -> float:
    path = Path(r"D:\work\quant\stock_data\csv") / f"daily_{code}.csv"
    if not path.exists():
        return np.nan
    try:
        df = pd.read_csv(path, usecols=["date", "close", "outstanding_share"], encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df.date.astype(str).str.slice(0, 10), errors="coerce")
        row = df[df.date <= date].dropna(subset=["close", "outstanding_share"]).tail(1)
        if row.empty:
            return np.nan
        return float(row.iloc[0].close * row.iloc[0].outstanding_share)
    except Exception:
        return np.nan


def main(fetch: bool = True):
    cases = load_cases()
    industry = historical_industry()
    all_codes = sorted({p.stem.split("_")[-1] for p in Path(r"D:\work\quant\stock_data\csv").glob("daily_*.csv")})
    sizes = {c: local_size(c, pd.Timestamp("2026-09-10")) for c in all_codes}  # fallback only
    rows = []
    for case in cases.itertuples(index=False):
        if not isinstance(case.stock_code, str) or pd.isna(case.manipulation_start):
            continue
        start = case.manipulation_start
        hist = industry[industry.industry_date <= start].sort_values("industry_date")
        latest_date = hist.industry_date.max() if len(hist) else pd.NaT
        if pd.isna(latest_date):
            continue
        snap = hist[hist.industry_date == latest_date].drop_duplicates("code", keep="last")
        group = snap.loc[snap.code == case.stock_code, "industry_group"]
        group_name = group.iloc[0] if len(group) else ""
        pool = snap.loc[snap.industry_group == group_name, "code"].tolist() if group_name else []
        if case.stock_code not in pool:
            pool = snap.code.tolist()
        target_size = local_size(case.stock_code, start)
        scored = []
        for code in pool:
            if code == case.stock_code:
                continue
            size = local_size(code, start)
            if not np.isfinite(size) or size <= 0 or not np.isfinite(target_size):
                continue
            distance = abs(np.log(size / target_size))
            # Prefer same board when industry/size distance is nearly tied.
            same_board = code[:2] == case.stock_code[:2]
            scored.append((distance - (0.05 if same_board else 0), code, size))
        scored.sort()
        for rank, (distance, code, size) in enumerate(scored[:5], 1):
            rows.append({"case_id": f"ctrl_{case.case_id}_{rank}", "source_case_id": case.case_id,
                         "control_rank": rank, "decision_date": case.decision_date,
                         "stock_code": code, "stock_name": "", "manipulation_start": start,
                         "manipulation_end": case.manipulation_end, "decision_no": "",
                         "official_url": "", "methods_summary": "matched_control_not_allegation",
                         "match_industry_date": latest_date, "size_distance_log": distance})
        print(case.case_id, "controls", min(5, len(scored)), "industry", group_name or "fallback", flush=True)
    controls = pd.DataFrame(rows)
    controls.to_csv(STUDY / "matched_controls.csv", index=False, encoding="utf-8-sig")
    if fetch and len(controls):
        fetch_all(controls)
    if len(controls):
        quantify(controls, "matched_control_metrics", "matched_control_daily")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-fetch", action="store_true")
    args = parser.parse_args()
    main(not args.no_fetch)
