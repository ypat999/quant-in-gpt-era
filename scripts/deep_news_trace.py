"""Historical news-response / pre-announcement trace factors.

At 2026-09-10, only events whose chosen post-event window has completed by the
signal close are used.  Thus future post-09/10 announcements or reactions never
become features.  These are event-study proxies, not insider-trading labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def main():
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    calendar = panels["close"].index
    t = len(calendar) - 1
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str})
    codes = base.loc[base.eligible.fillna(False), "code"].str.zfill(6).tolist()
    events = pd.read_csv(OUT / "announcement_events.csv", dtype={"code": str})
    events = events[events.in_eligible_4989.fillna(False)].copy()
    events["effective"] = pd.to_datetime(events.conservative_effective_date, errors="coerce")
    events = events.dropna(subset=["effective"])
    # Only records actually public by the signal date.
    events = events[events.effective <= calendar[-1]]
    type_masks = {
        "pos": events.is_positive_event.fillna(False),
        "neg": events.is_negative_event.fillna(False),
        "buyback": events.is_buyback.fillna(False),
        "increase": events.is_increase.fillna(False),
        "restructure": events.is_restructuring.fillna(False) | events.is_ma.fillna(False) | events.is_control_change.fillna(False),
        "preincrease": events.is_earnings_preincrease.fillna(False),
    }
    rows = []
    event_rows = []
    for code in codes:
        close = pd.to_numeric(panels["close"][code], errors="coerce").to_numpy(float)
        open_ = pd.to_numeric(panels["open"][code], errors="coerce").to_numpy(float)
        volume = pd.to_numeric(panels["volume"][code], errors="coerce").to_numpy(float)
        date_pos = {d: i for i, d in enumerate(calendar)}
        out = {"code": code}
        for family, mask in type_masks.items():
            ev = events[mask & (events.code == code)]
            for horizon in (5, 20):
                samples = []
                for event in ev.itertuples(index=False):
                    # First calendar session on/after conservative effective date.
                    pos = int(calendar.searchsorted(event.effective))
                    if pos >= len(calendar) or pos < 21 or pos + horizon > t:
                        continue
                    if (calendar[pos] - event.effective).days > 10:
                        continue
                    if not np.isfinite(close[pos]) or close[pos] <= 0:
                        continue
                    pre5 = close[pos - 1] / close[pos - 6] - 1 if close[pos - 6] > 0 else np.nan
                    pre20 = close[pos - 1] / close[pos - 21] - 1 if close[pos - 21] > 0 else np.nan
                    event_ret = close[pos] / close[pos - 1] - 1 if close[pos - 1] > 0 else np.nan
                    post = close[pos + horizon] / close[pos] - 1 if close[pos] > 0 else np.nan
                    pre_v = np.nanmean(volume[pos - 5:pos])
                    base_v = np.nanmean(volume[pos - 60:pos - 20])
                    vratio = pre_v / base_v if np.isfinite(pre_v + base_v) and base_v > 0 else np.nan
                    if not all(np.isfinite(x) for x in (pre5, pre20, event_ret, post)):
                        continue
                    rec = {"code": code, "family": family, "horizon": horizon,
                           "date": calendar[pos], "pre5": pre5, "pre20": pre20,
                           "event_ret": event_ret, "post_ret": post, "pre_vratio5": vratio,
                           "title": event.title}
                    samples.append(rec)
                    event_rows.append(rec)
                if not samples:
                    continue
                df = pd.DataFrame(samples)
                # Restrict to 90 calendar days before signal, but all responses complete.
                df = df[df.date >= calendar[-1] - pd.Timedelta(days=90)]
                if df.empty:
                    continue
                suffix = f"{family}{horizon}"
                out[f"news_{suffix}_n"] = len(df)
                out[f"news_{suffix}_pre5"] = df.pre5.mean()
                out[f"news_{suffix}_pre20"] = df.pre20.mean()
                out[f"news_{suffix}_pre_vratio5"] = df.pre_vratio5.mean()
                out[f"news_{suffix}_event_ret"] = df.event_ret.mean()
                out[f"news_{suffix}_post_ret"] = df.post_ret.mean()
                out[f"news_{suffix}_fade_after_run"] = np.mean(np.where(df.pre20 > 0, -df.post_ret, np.nan))
                out[f"news_{suffix}_pre_run_post_corr"] = df.pre20.corr(df.post_ret) if len(df) >= 4 and df.pre20.nunique() > 2 else np.nan
        rows.append(out)
    signal = pd.DataFrame(rows).set_index("code")
    signal.to_csv(OUT / "news_trace_signal.csv", encoding="utf-8-sig")
    event_frame = pd.DataFrame(event_rows).drop_duplicates(["code", "family", "horizon", "date", "title"])
    event_frame.to_csv(OUT / "news_trace_completed_events.csv", index=False, encoding="utf-8-sig")

    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(signal.index)
    blocked = forward.entry_open_at_limit_approx.reindex(signal.index).fillna(False).astype(bool)
    action = forward.post_company_action_gap_flag.reindex(signal.index).fillna(False).astype(bool)
    clean = ~blocked & ~action
    screen = []
    for factor in signal:
        if factor.endswith("_n") or not factor.startswith("news_"):
            continue
        x = signal[factor]
        if x.notna().sum() < 40 or x.nunique() < 8:
            continue
        for direction in (1, -1):
            for n in (10, 20, 50):
                valid = x.notna() & y.notna() & clean
                if valid.sum() < n:
                    continue
                top = (x * direction).where(valid).nlargest(n).index
                rr = y.loc[top]
                hits = [c for c in top if c in CHAMPIONS]
                screen.append({"factor": factor, "direction": direction, "top_n": n,
                               "coverage": int(x.notna().sum()), "n": len(rr),
                               "mean_return": rr.mean(), "median_return": rr.median(),
                               "champion_hits": len(hits), "champion_codes": ",".join(hits),
                               "top_codes": ",".join(top)})
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / "news_trace_screen.csv", index=False, encoding="utf-8-sig")
    summary = {"eligible": len(signal), "factor_count": len([c for c in signal if not c.endswith('_n')]),
               "completed_event_study_rows": len(event_frame),
               "note": "Only post-event windows completed by 2026-09-10 enter features. Sparse event history; missing means no eligible completed event, not zero response.",
               "top": screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(30).to_dict("records") if len(screen) else []}
    (OUT / "news_trace_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("signal", signal.shape, "events", len(event_frame), "screen", len(screen))
    if len(screen):
        print(screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(20)[
            ["factor", "direction", "top_n", "coverage", "mean_return", "champion_hits", "champion_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
