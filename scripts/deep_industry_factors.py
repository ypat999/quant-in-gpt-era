"""PIT industry momentum/breadth using historical CSRC industry snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def main() -> None:
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)]
    industry = pd.read_csv(ROOT / "artifacts/industry/industry_history_normalized.csv", dtype=str)
    industry["code"] = industry.code6.str.zfill(6)
    industry["update_date"] = pd.to_datetime(industry.update_date, errors="coerce")
    industry = industry[industry.update_date <= "2026-09-10"].sort_values("update_date")
    latest = industry.groupby("code").tail(1).set_index("code")
    # Details may change naming across vintages; industry_group is stable enough
    # for a coarse CSRC grouping and avoids tiny custom concept groups.
    group = latest.industry_group.reindex(codes)
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    close = panels["close"].reindex(columns=codes)
    ret = close.pct_change(fill_method=None)
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(codes)
    rows = []
    signal = pd.DataFrame(index=codes)
    for window in (5, 20, 60):
        stock_mom = close.iloc[-1] / close.iloc[-1 - window] - 1
        stock_up = (close.iloc[-1] > close.iloc[-1 - window]).astype(float)
        temp = pd.DataFrame({"group": group, "mom": stock_mom, "up": stock_up})
        stats = temp.dropna(subset=["group"]).groupby("group").agg(
            **{f"ind_mom{window}": ("mom", "mean"),
               f"ind_breadth{window}": ("up", "mean"),
               f"ind_n{window}": ("mom", "size")})
        stats = stats[stats[f"ind_n{window}"] >= 5]
        for col in (f"ind_mom{window}", f"ind_breadth{window}"):
            signal[col] = group.map(stats[col])
        signal[f"stock_minus_ind_mom{window}"] = stock_mom - signal[f"ind_mom{window}"]
    signal["industry_group_pit"] = group
    signal.to_csv(OUT / "industry_signal.csv", encoding="utf-8-sig")
    screen = []
    for factor in [c for c in signal if c != "industry_group_pit"]:
        values = signal[factor]
        for direction in (1, -1):
            score = values * direction
            for n in (5, 20, 50):
                top = score.dropna().nlargest(n).index
                if len(top) < n:
                    continue
                rr = y.reindex(top).dropna()
                screen.append({"factor": factor, "direction": direction, "top_n": n,
                               "coverage": int(values.notna().sum()), "n": len(rr),
                               "mean_return": rr.mean(), "median_return": rr.median(),
                               "champion_hits": sum(c in CHAMPIONS for c in top),
                               "top_codes": ",".join(top)})
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / "industry_factor_screen.csv", index=False, encoding="utf-8-sig")
    summary = {
        "classification_snapshot_max": str(latest.update_date.max().date()),
        "classified_eligible": int(group.notna().sum()),
        "groups_used_min5": int(group.nunique()),
        "note": "Coarse historical industry_group; not current concept/theme membership.",
        "champion_industries": signal.reindex(CHAMPIONS)[["industry_group_pit"] + [c for c in signal if c.startswith("ind_")]].to_dict("index"),
    }
    (OUT / "industry_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    print(screen.nlargest(20, "mean_return")[
        ["factor", "direction", "top_n", "coverage", "n", "mean_return", "champion_hits", "top_codes"]
    ].to_string(index=False, max_colwidth=60))


if __name__ == "__main__":
    main()
