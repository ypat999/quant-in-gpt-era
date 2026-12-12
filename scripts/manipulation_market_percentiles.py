"""Contemporaneous cross-sectional reference for case pre-60-day features.

Reads only data before each official manipulation start.  These are descriptive
market percentiles, not a model that knew which stocks would later be punished.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from manipulation_case_quant import STUDY, load_cases

DATA = Path(r"D:\work\quant\stock_data\csv")


def features(df: pd.DataFrame, start: pd.Timestamp) -> dict | None:
    d = df[df.date < start].tail(60)
    if len(d) < 40:
        return None
    c = d.close.to_numpy(float)
    if np.any(c <= 0):
        return None
    r = pd.Series(c).pct_change().replace([np.inf, -np.inf], np.nan)
    # Remove likely corporate-action breaks from volatility, not from raw path return separately.
    clean_r = r.where(r.abs() <= .35)
    amount = pd.to_numeric(d.amount, errors="coerce")
    turn = pd.to_numeric(d.turnover, errors="coerce")
    if turn.median() > 1.5:
        turn = turn / 100
    amplitude = ((d.high - d.low) / d.close.shift(1)).replace([np.inf, -np.inf], np.nan)
    return {"ret60": c[-1] / c[0] - 1, "vol60": clean_r.std(),
            "amplitude60": amplitude.mean(), "amount60_median": amount.median(),
            "turnover60_median": turn.median(),
            "up5_days60": int((clean_r >= .05).sum()),
            "absret_mean60": clean_r.abs().mean()}


def main():
    cases = load_cases()
    starts = sorted(cases.manipulation_start.dropna().unique())
    if not starts:
        return
    records = []
    for n, path in enumerate(DATA.glob("daily_*.csv"), 1):
        code = path.stem.split("_")[-1]
        try:
            df = pd.read_csv(path, usecols=["date", "open", "high", "low", "close", "amount", "turnover"],
                             encoding="utf-8-sig")
            df["date"] = pd.to_datetime(df.date.astype(str).str.slice(0, 10), errors="coerce")
            df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last").sort_values("date")
            for start in starts:
                if df.date.min() >= start or df.date.max() < start - pd.Timedelta(days=120):
                    continue
                f = features(df, pd.Timestamp(start))
                if f:
                    records.append({"start": pd.Timestamp(start), "code": code, **f})
        except Exception:
            continue
        if n % 1000 == 0:
            print("read", n, "records", len(records), flush=True)
    ref = pd.DataFrame(records)
    ref.to_csv(STUDY / "market_reference_pre60.csv", index=False, encoding="utf-8-sig")
    case_rows = []
    for case in cases.itertuples(index=False):
        if pd.isna(case.manipulation_start) or not isinstance(case.stock_code, str):
            continue
        group = ref[ref.start == case.manipulation_start]
        own = group[group.code == case.stock_code]
        if own.empty:
            continue
        row = {"case_id": case.case_id, "stock_code": case.stock_code, "start": case.manipulation_start,
               "reference_n": len(group)}
        for col in ("ret60", "vol60", "amplitude60", "amount60_median", "turnover60_median", "up5_days60"):
            row[col] = own.iloc[0][col]
            row[col + "_pct"] = group[col].rank(pct=True).loc[own.index[0]] if own.index[0] in group.index else np.nan
        case_rows.append(row)
    out = pd.DataFrame(case_rows)
    out.to_csv(STUDY / "case_pre60_market_percentiles.csv", index=False, encoding="utf-8-sig")
    print("reference", len(ref), "case rows", len(out))


if __name__ == "__main__":
    main()
