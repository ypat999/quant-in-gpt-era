"""Earlier-session financial value checks using only definitely-due reports.

2026-03-31: 2025Q3 is due by 2025-10-31.
2026-06-30/2026-07-31: 2026Q1 is due by 2026-04-30.
Local vendor values can be restated; this is not a full original-vintage test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
FIN_DIR = Path(r"D:\work\quant\stock_data\csv")


def value(fin: pd.DataFrame, date: str, col: str) -> float:
    if fin.empty or col not in fin or pd.Timestamp(date) not in fin.index:
        return np.nan
    s = fin[col]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s.get(pd.Timestamp(date)), errors="coerce")


def main() -> None:
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)]
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    calendar = panels["close"].index
    rows = []
    for requested, latest in [("2026-03-31", "2025q3"), ("2026-06-30", "2026q1"), ("2026-07-31", "2026q1")]:
        signal = calendar[calendar <= requested][-1]
        t = calendar.get_loc(signal)
        exit_pos = min(len(calendar) - 1, t + 40)
        for code in codes:
            path = FIN_DIR / f"finance_{code}.csv"
            if not path.exists():
                continue
            raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
            if "日期" not in raw:
                continue
            raw["stat_date"] = pd.to_datetime(raw["日期"].astype(str), format="%Y%m%d", errors="coerce")
            raw = raw.drop_duplicates("stat_date", keep="first").set_index("stat_date")
            if latest == "2025q3":
                ttm_np = (value(raw, "2025-09-30", "净利润") + value(raw, "2024-12-31", "净利润")
                          - value(raw, "2024-09-30", "净利润"))
                equity = value(raw, "2025-09-30", "股东权益合计(净资产)")
                margin = value(raw, "2025-09-30", "毛利率")
            else:
                ttm_np = (value(raw, "2026-03-31", "净利润") + value(raw, "2025-12-31", "净利润")
                          - value(raw, "2025-03-31", "净利润"))
                equity = value(raw, "2026-03-31", "股东权益合计(净资产)")
                margin = value(raw, "2026-03-31", "毛利率")
            close = panels["close"][code].iloc[t]
            shares = panels["outstanding_share"][code].iloc[t]
            cap = close * shares if np.isfinite(close) and close > 0 and np.isfinite(shares) and shares > 0 else np.nan
            entry = panels["open"][code].iloc[t + 1]
            exit_close = panels["close"][code].iloc[exit_pos]
            ret = exit_close / entry - 1 if np.isfinite(entry) and entry > 0 and np.isfinite(exit_close) else np.nan
            rows.append({"signal": signal, "code": code, "forward40": ret,
                         "ep": ttm_np / cap if np.isfinite(ttm_np) and cap > 0 else np.nan,
                         "bp": equity / cap if np.isfinite(equity) and cap > 0 else np.nan,
                         "gross_margin": margin / 100 if np.isfinite(margin) and margin > 1.5 else margin})
        print("computed", signal.date(), latest, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "financial_earlier_regime_values.csv", index=False, encoding="utf-8-sig")
    result = []
    qrows = []
    for date, group in frame.groupby("signal"):
        y = group.forward40
        for factor in ("ep", "bp", "gross_margin"):
            x = group[factor]
            observed = x.notna() & y.notna()
            if observed.sum() < 300:
                continue
            q = np.ceil(x[observed].rank(pct=True) * 5).clip(1, 5)
            for quintile in range(1, 6):
                idx = q[q == quintile].index
                rr = y.loc[idx]
                qrows.append({"signal": date, "factor": factor, "quintile": quintile,
                              "n": len(rr), "mean_return": rr.mean(), "median_return": rr.median()})
            for direction in (1, -1):
                for n in (20, 50):
                    idx = (x * direction).where(observed).nlargest(n).index
                    rr = y.loc[idx].dropna()
                    if len(rr) < n:
                        continue
                    result.append({"signal": date, "factor": factor, "direction": direction,
                                   "top_n": n, "mean_return": rr.mean(), "median_return": rr.median(),
                                   "baseline_mean": y.mean()})
    pd.DataFrame(result).to_csv(OUT / "financial_earlier_regime_check.csv", index=False, encoding="utf-8-sig")
    q = pd.DataFrame(qrows)
    q.to_csv(OUT / "financial_earlier_quintiles.csv", index=False, encoding="utf-8-sig")
    print(q.pivot_table(index=["signal", "factor"], columns="quintile", values="mean_return").round(4).to_string())


if __name__ == "__main__":
    main()
