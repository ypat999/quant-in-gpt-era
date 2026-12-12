"""Sequential phase proxies: compression, spring/shakeout, breakout and failure.

These patterns are deliberately simple and public-data-only.  A spring or
shakeout can be normal liquidity provision, stop hunting, news reaction or data
noise; none proves manipulation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def sequence_features(open, high, low, close, volume, t):
    o, h, l, c, v = open, high, low, close, volume
    out = {}
    if t < 80:
        return out
    pc = np.concatenate(([np.nan], c[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = c / pc - 1
    good = np.isfinite(c) & np.isfinite(pc) & (np.abs(ret) <= .35)

    def slice_recent(w):
        return np.arange(max(1, t - w + 1), t + 1)

    for w in (20, 60):
        idx = slice_recent(w)
        recent10 = idx[-10:]
        prior = idx[:-10] if len(idx) > 15 else idx
        if len(prior) < 10:
            continue
        range10 = (np.nanmax(h[recent10]) - np.nanmin(l[recent10])) / c[t]
        range_prior = (np.nanmax(h[prior]) - np.nanmin(l[prior])) / c[t]
        vol10 = np.nanmean(v[recent10])
        vol_prior = np.nanmean(v[prior])
        close10 = (np.nanmax(c[recent10]) - np.nanmin(c[recent10])) / c[t]
        out[f"phase_range_contraction{w}"] = range10 / range_prior if range_prior > 1e-8 else np.nan
        out[f"phase_volume_dryup{w}"] = vol10 / vol_prior if vol_prior > 0 else np.nan
        out[f"phase_close_tightness10_{w}"] = close10
        # Higher lows: count adjacent rising lows over the last ten sessions.
        lows = l[recent10]
        valid_lows = lows[np.isfinite(lows)]
        out[f"phase_higher_low_share{w}"] = float(np.mean(np.diff(valid_lows) > 0)) if len(valid_lows) >= 6 else np.nan
        out[f"phase_close_location{w}"] = (c[t] - np.nanmin(l[idx])) / (np.nanmax(h[idx]) - np.nanmin(l[idx])) if np.nanmax(h[idx]) > np.nanmin(l[idx]) else np.nan
        # OBV-like signed volume slope normalized by total volume; daily return
        # sign is a crude proxy and does not identify buyer/seller initiated trades.
        signs = np.sign(ret[idx])
        obv = np.nancumsum(signs * v[idx])
        x = np.arange(len(obv))
        denom = np.nansum(v[idx])
        out[f"phase_obv_slope{w}"] = np.polyfit(x, obv, 1)[0] * len(idx) / denom if denom > 0 and len(obv) >= 10 else np.nan

    # False breakdown below the rolling prior-20-session low, recovered within
    # three sessions.  Only completed patterns by t are counted.
    springs = []
    shakeouts = []
    for i in range(max(41, t - 59), t + 1):
        if not good[i] or i < 21:
            continue
        prior_low = np.nanmin(l[i - 20:i])
        if not np.isfinite(prior_low) or prior_low <= 0:
            continue
        breakdown = l[i] < prior_low * .995 and c[i] >= prior_low
        recovered = False
        recover_j = None
        if l[i] < prior_low and c[i] < prior_low:
            for j in range(i + 1, min(t + 1, i + 4)):
                if c[j] >= prior_low:
                    recovered, recover_j = True, j
                    break
        if breakdown or recovered:
            springs.append(i if recover_j is None else recover_j)
        if pc[i] > 0:
            intraday_low_ret = l[i] / pc[i] - 1
            close_loc = (c[i] - l[i]) / (h[i] - l[i]) if h[i] > l[i] else np.nan
            lower_shadow = (min(o[i], c[i]) - l[i]) / (h[i] - l[i]) if h[i] > l[i] else np.nan
            if intraday_low_ret < -.03 and close_loc >= .7 and lower_shadow >= .35 and c[i] >= pc[i] * .98:
                shakeouts.append(i)
    out["phase_spring_count60"] = len(springs)
    out["phase_spring_recent10"] = sum(i >= t - 9 for i in springs)
    out["phase_spring_days_since"] = t - max(springs) if springs else 60
    out["phase_shakeout_count60"] = len(shakeouts)
    out["phase_shakeout_recent10"] = sum(i >= t - 9 for i in shakeouts)
    out["phase_shakeout_days_since"] = t - max(shakeouts) if shakeouts else 60

    # Latest completed breakout and failed breakout over 20/60-day highs.
    for w in (20, 60):
        breakout_age = np.nan
        failed_age = np.nan
        for i in range(max(w + 1, t - 59), t + 1):
            prior_high = np.nanmax(c[i - w:i])
            if not np.isfinite(prior_high) or prior_high <= 0:
                continue
            if c[i] > prior_high * 1.005 and ret[i] > .03 and v[i] > np.nanmedian(v[i - 60:i - 20]) * 1.3:
                breakout_age = t - i
                # Failure if close fell back below prior high within five days.
                for j in range(i + 1, min(t + 1, i + 6)):
                    if c[j] < prior_high * .99:
                        failed_age = t - j
                        break
        out[f"phase_breakout_age{w}"] = breakout_age if np.isfinite(breakout_age) else 60
        out[f"phase_failed_breakout_age{w}"] = failed_age if np.isfinite(failed_age) else 60
        out[f"phase_near_high{w}"] = c[t] / np.nanmax(c[t - w + 1:t + 1]) - 1
    return out


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)]
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    t = len(panels["close"].index) - 1
    rows = []
    for code in codes:
        arrays = {k: panels[k][code].to_numpy(float) for k in ("open", "high", "low", "close", "volume") if k in panels}
        rows.append({"code": code, **sequence_features(**arrays, t=t)})
    sig = pd.DataFrame(rows).set_index("code")
    sig.to_csv(OUT / "phase_sequence_signal.csv", encoding="utf-8-sig")
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    labels = pd.read_csv(OUT / "manipulation_future_paths.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(sig.index)
    path40 = labels.max_close_ret40.reindex(sig.index)
    pathall = labels.max_close_ret_all.reindex(sig.index)
    blocked = forward.entry_open_at_limit_approx.reindex(sig.index).fillna(False).astype(bool)
    action = forward.post_company_action_gap_flag.reindex(sig.index).fillna(False).astype(bool)
    clean = ~blocked & ~action
    rows = []
    for factor in sig:
        x = sig[factor]
        if x.notna().sum() < 300 or x.nunique() < 8:
            continue
        for direction in (1, -1):
            for n in (20, 50):
                valid = x.notna() & y.notna() & clean
                if valid.sum() < n:
                    continue
                top = (x * direction).where(valid).nlargest(n).index
                rr = y.loc[top]
                hits = [c for c in top if c in CHAMPIONS]
                rows.append({"factor": factor, "direction": direction, "top_n": n, "n": len(rr),
                             "mean_return": rr.mean(), "median_return": rr.median(),
                             "max_close40_mean": path40.loc[top].mean(),
                             "hit50_all": int((pathall.loc[top] >= .5).sum()),
                             "hit100_all": int((pathall.loc[top] >= 1).sum()),
                             "champion_hits": len(hits), "champion_codes": ",".join(hits),
                             "codes": ",".join(top)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "phase_sequence_screen.csv", index=False, encoding="utf-8-sig")
    summary = {"factors": len(sig.columns), "note": "Sequence proxies, not manipulation labels; ages are right-censored at 60.",
               "top_recall": res.sort_values(["champion_hits", "mean_return"], ascending=False).head(30).to_dict("records"),
               "best_path40": res[res.top_n == 50].nlargest(20, "max_close40_mean").to_dict("records")}
    (OUT / "phase_sequence_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("factors", len(sig.columns), "tests", len(res))
    print(res.sort_values(["champion_hits", "max_close40_mean"], ascending=False).head(30)[
        ["factor", "direction", "top_n", "mean_return", "max_close40_mean", "hit50_all", "champion_hits", "champion_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
