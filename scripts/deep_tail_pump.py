"""Late-session pump and next-day failure proxies from cached 5m features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def main():
    daily = pd.read_csv(OUT / "intraday_daily_features.csv", dtype={"code": str})
    daily["date"] = pd.to_datetime(daily.date)
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    calendar = panels["close"].index
    close = panels["close"]
    open_ = panels["open"]
    rows = []
    for code, group in daily.groupby("code"):
        if code not in close.columns:
            continue
        c = close[code]
        o = open_[code]
        recs = []
        for r in group.itertuples(index=False):
            if r.date not in calendar:
                continue
            pos = calendar.get_loc(r.date)
            if pos + 1 >= len(calendar):
                continue
            if not (np.isfinite(r.tail30_ret) and np.isfinite(r.tail_amount_share)):
                continue
            if r.tail30_ret < .01 or r.tail_amount_share < .15:
                continue
            c0, c1 = c.iloc[pos], c.iloc[pos + 1]
            o1 = o.iloc[pos + 1]
            if not all(np.isfinite(x) and x > 0 for x in (c0, c1, o1)):
                continue
            recs.append({"date": r.date, "tail_ret": r.tail30_ret,
                         "tail_share": r.tail_amount_share,
                         "next_overnight": o1 / c0 - 1,
                         "next_intraday": c1 / o1 - 1,
                         "next_close_ret": c1 / c0 - 1})
        out = {"code": code}
        if len(recs) >= 3:
            df = pd.DataFrame(recs)
            recent = df[df.date >= calendar[-1] - pd.Timedelta(days=10)]
            out.update({
                "tail_pump_event_n21": len(df),
                "tail_pump_next_overnight_mean": df.next_overnight.mean(),
                "tail_pump_next_intraday_mean": df.next_intraday.mean(),
                "tail_pump_next_close_mean": df.next_close_ret.mean(),
                "tail_pump_failure_rate": (df.next_intraday < 0).mean(),
                "tail_pump_gap_fade_rate": ((df.next_overnight > 0) & (df.next_intraday < 0)).mean(),
                "tail_pump_recent5_n": len(recent),
                "tail_pump_recent_overnight": recent.next_overnight.mean() if len(recent) else np.nan,
            })
        rows.append(out)
    signal = pd.DataFrame(rows).set_index("code")
    signal.to_csv(OUT / "tail_pump_signal.csv", encoding="utf-8-sig")

    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    eligible = base.index[base.eligible.fillna(False)]
    signal = signal.reindex(eligible)
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    labels = pd.read_csv(OUT / "manipulation_future_paths.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(eligible)
    path = labels.max_close_ret40.reindex(eligible)
    screen = []
    for factor in signal:
        if factor.endswith("_n21") or factor.endswith("_n"):
            continue
        x = signal[factor]
        for direction in (1, -1):
            for n in (10, 20, 50):
                valid = x.notna() & y.notna()
                if valid.sum() < n:
                    continue
                top = (x * direction).where(valid).nlargest(n).index
                rr = y.loc[top]
                hits = [c for c in top if c in CHAMPIONS]
                screen.append({"factor": factor, "direction": direction, "top_n": n,
                               "coverage": int(valid.sum()), "mean_return": rr.mean(),
                               "median_return": rr.median(), "max_close40_mean": path.loc[top].mean(),
                               "champion_hits": len(hits), "champion_codes": ",".join(hits),
                               "codes": ",".join(top)})
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / "tail_pump_screen.csv", index=False, encoding="utf-8-sig")
    summary = {"stocks_with_minutes": int(daily.code.nunique()), "stocks_with_3_tail_events": int(signal.tail_pump_event_n21.notna().sum()),
               "definition": "tail30_ret>=1% and tail30 amount share>=15%; next-day outcomes completed by 09/10; at least 3 events.",
               "warning": "Only 2981 mostly Shenzhen stocks and 21 days; tail pump can be normal closing execution/news, not manipulation."}
    (OUT / "tail_pump_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(screen):
        print(screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(20)[
            ["factor", "direction", "top_n", "coverage", "mean_return", "champion_hits", "champion_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
