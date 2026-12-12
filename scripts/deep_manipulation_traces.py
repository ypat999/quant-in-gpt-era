"""Public-market proxies for manipulation-like behavior, not fraud labels.

All features at a signal date use data no later than that close.  Corporate
action gaps and impossible OHLC observations are excluded from event/rank
calculations where practical.  No future investigation, subsequent theme,
ownership narrative, or return enters a feature.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
TOP_NS = (3, 5, 10, 20, 50)


def clean(a):
    x = np.asarray(a, dtype=float)
    return np.where(np.isfinite(x) & (x > 0), x, np.nan)


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(b) & (np.abs(b) > 1e-12), a / b, np.nan)


def put(out, name, value, stage, definition):
    out[name] = value
    dictionary.append({"factor": name, "stage": stage, "definition": definition,
                       "interpretation": "行为痕迹代理，不是操纵/违法认定"})


dictionary: list[dict] = []


def compute_features(code: str, arrays: dict[str, np.ndarray], t: int, is_st: bool) -> dict:
    out: dict[str, float] = {}
    o, h, l, c = (clean(arrays[k]) for k in ("open", "high", "low", "close"))
    v = np.asarray(arrays["volume"], float)
    amt = np.asarray(arrays["amount"], float)
    turn = np.asarray(arrays.get("turnover", np.full(len(c), np.nan)), float)
    pc = np.concatenate(([np.nan], c[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = c / pc - 1
        overnight = o / pc - 1
        intraday = c / o - 1
        vwap = amt / v
    bad_action = ~np.isfinite(ret) | (np.abs(ret) > 0.35) | (np.abs(overnight) > 0.35)
    valid = np.isfinite(ret) & ~bad_action & np.isfinite(o) & np.isfinite(h) & np.isfinite(l)
    range_pct = safe_div(h - l, pc)
    close_loc = safe_div(c - l, h - l)
    upper_shadow = safe_div(h - np.maximum(o, c), h - l)
    lower_shadow = safe_div(np.minimum(o, c) - l, h - l)
    body_abs = np.abs(safe_div(c - o, o))
    notional = amt
    has_amt = np.isfinite(notional) & (notional > 0)
    if np.nanmedian(turn[np.isfinite(turn) & (turn > 0)]) > 1.5:
        turn = turn / 100.0

    def window_mask(w):
        lo = max(1, t - w + 1)
        idx = np.arange(lo, t + 1)
        return idx[valid[idx] & np.isfinite(v[idx]) & (v[idx] > 0)]

    def mean_at(x, idx, min_n=8):
        z = x[idx]
        z = z[np.isfinite(z)]
        return float(np.mean(z)) if len(z) >= min_n else np.nan

    def sum_at(x, idx, min_n=8):
        z = x[idx]
        z = z[np.isfinite(z)]
        return float(np.sum(z)) if len(z) >= min_n else np.nan

    # Baseline volume/turnover uses only the earlier 60 sessions.
    base_idx = np.arange(max(1, t - 79), max(2, t - 19))
    base_v = v[base_idx]
    base_v = base_v[np.isfinite(base_v) & (base_v > 0)]
    vbase = np.nanmedian(base_v[-60:]) if len(base_v) >= 20 else np.nan
    vratio = v / vbase if np.isfinite(vbase) and vbase > 0 else np.full(len(c), np.nan)

    for w in (20, 60):
        idx = window_mask(w)
        if len(idx) < max(10, w // 2):
            continue
        r = ret[idx]
        vr = vratio[idx]
        cl = close_loc[idx]
        us = upper_shadow[idx]
        ls = lower_shadow[idx]
        rp = range_pct[idx]
        ir = intraday[idx]
        op = overnight[idx]
        # Accumulation: muted price decline, lower shadows/closing resilience,
        # and volume expansion on down days without further price deterioration.
        down = r < 0
        up = r > 0
        down_vol_share = np.nansum(vr[down]) / np.nansum(vr) if np.nansum(vr) > 0 else np.nan
        for name, value, definition in [
            ("suppress_down_day_share", float(np.mean(down)), "收益为负交易日占比；只描述下跌频率，不等于打压。"),
            ("suppress_down_ret_sum", float(np.sum(r[down])), "窗口负收益之和；越负表示下跌压力越大。"),
            ("suppress_down_volume_share", float(down_vol_share), "下跌日相对成交量之和/全部相对成交量；高值可能是放量下跌，也可能是吸筹或出货。"),
            ("suppress_lower_shadow_mean", float(np.nanmean(ls)), "下影线占全日振幅比例均值；承接只是多种解释之一。"),
            ("suppress_close_location_mean", float(np.nanmean(cl)), "收盘在日内区间的位置，0最低、1最高。"),
            ("suppress_down_close_location", float(np.nanmean(cl[down])) if down.sum() >= 5 else np.nan, "下跌日收盘位置；下跌但收回低位上方可视为承接代理。"),
            ("suppress_down_range_mean", float(np.nanmean(rp[down])) if down.sum() >= 5 else np.nan, "下跌日振幅均值。"),
            ("suppress_overnight_gap_mean", float(np.nanmean(op)), "隔夜开盘收益均值，用于区分开盘压制与日内走势。"),
            ("suppress_intraday_ret_mean", float(np.nanmean(ir)), "日内开盘至收盘收益均值。"),
        ]:
            put(out, f"{name}{w}", value, "打压/吸筹", definition + f" 近{w}日。")
        # Volume-price divergence / possible wash trading: high activity with
        # little net progress, repeated reversals and large turnover.
        net_move = abs(float(np.prod(1 + r) - 1)) if len(r) else np.nan
        activity = float(np.nansum(vr)) / w
        path = float(np.nansum(np.abs(r)))
        efficiency = net_move / path if path > 1e-8 else np.nan
        high_activity = vr >= np.nanquantile(vr, 0.7) if np.isfinite(vr).sum() >= 10 else np.zeros(len(idx), bool)
        high_activity = np.asarray(high_activity, dtype=bool)
        stag = high_activity & (np.abs(r) < 0.015)
        reversal = np.zeros(len(idx), bool)
        for j in range(1, len(idx)):
            if np.isfinite(r[j - 1]) and np.isfinite(r[j]):
                reversal[j] = r[j - 1] * r[j] < 0 and abs(r[j] - r[j - 1]) >= 0.03
        put(out, f"wash_activity_per_move{w}", activity / (net_move + 0.05), "对倒疑似/高换手不推进",
            "相对成交量均值/(|区间累计收益|+0.05)；高值只表示大量交易但净推进小，不能识别对倒。")
        put(out, f"wash_path_efficiency{w}", efficiency, "对倒疑似/高换手不推进",
            "|区间累计收益|/日收益绝对值之和；低效率表示反复震荡，不是对倒证据。")
        put(out, f"wash_stall_day_share{w}", float(np.mean(stag)), "对倒疑似/高换手不推进",
            "相对成交量处于窗口70%分位以上且|日收益|<1.5%的交易日占比。")
        put(out, f"wash_reversal_day_share{w}", float(np.mean(reversal)), "对倒疑似/高换手不推进",
            "相邻有效日收益异号且差至少3个百分点的比例；可能是正常波动。")
        if np.isfinite(turn[idx]).sum() >= w // 2:
            put(out, f"wash_turnover_sum{w}", float(np.nansum(turn[idx])), "对倒疑似/高换手不推进",
                "窗口换手率之和；仅在原始turnover单位校准时使用。")
        # Markup/distribution: high volume, upper shadows and close weakness
        # after prior 20-day run-up.
        prior_idx = np.arange(max(1, idx[0] - 20), idx[0])
        prior_run = c[idx[0] - 1] / c[prior_idx[0] - 1] - 1 if len(prior_idx) >= 10 and idx[0] >= 2 else np.nan
        put(out, f"markup_prior_run20_{w}", prior_run, "拉抬/出货", f"窗口开始前20日累计收益（与{w}日事件窗口配套）。")
        put(out, f"distribute_upper_shadow{w}", float(np.nanmean(us)), "拉抬/出货", "上影线占振幅比例均值；冲高回落不等于出货。")
        put(out, f"distribute_high_volume_upper{w}", float(np.nanmean(us[high_activity])) if high_activity.sum() >= 5 else np.nan,
            "拉抬/出货", "高成交量日的上影线占比。")
        put(out, f"distribute_high_volume_close_loc{w}", float(np.nanmean(cl[high_activity])) if high_activity.sum() >= 5 else np.nan,
            "拉抬/出货", "高成交量日的收盘位置；低收可能是派发，也可能是正常换手。")
        put(out, f"distribute_volume_ret_corr{w}", float(pd.Series(vr).corr(pd.Series(r))) if np.isfinite(vr).sum() >= 10 else np.nan,
            "拉抬/出货", "相对成交量与当日收益相关；负相关可表示放量下跌，不能识别账户对倒。")
        # Consecutive limit-up behavior and post-limit reversal.
        pct = 0.05 if is_st else 0.20 if code.startswith(("30", "68")) else 0.10
        lp = np.floor(pc * (1 + pct) * 100 + 0.5 + 1e-8) / 100
        sealed = valid & np.isfinite(c) & (c >= lp - 0.001) & (h <= lp + 0.001)
        touched = valid & np.isfinite(h) & (h >= lp - 0.001)
        broken = touched & ~sealed
        put(out, f"markup_limit_count{w}", float(sealed[idx].sum()), "拉抬/涨停", "近似收盘涨停天数；ST历史状态未完全重建。")
        put(out, f"markup_broken_limit_count{w}", float(broken[idx].sum()), "拉抬/涨停", "盘中触板但未收封天数；日线无法得到开板次数。")
        post_rets = []
        for i in idx:
            if sealed[i] and i + 1 <= t and valid[i + 1]:
                post_rets.append(ret[i + 1])
        put(out, f"distribute_after_limit_ret{w}", float(np.mean(post_rets)) if len(post_rets) >= 3 else np.nan,
            "拉抬/出货", "窗口内封板事件的下一交易日收益均值；不含信号日尚无下一日的事件。")
        # Late-window deterioration after a run-up: possible distribution.
        if w == 60 and len(idx) >= 40:
            earlier_run = c[idx[-11]] / c[idx[0]] - 1 if c[idx[0]] > 0 else np.nan
            recent_cl = cl[-10:]
            recent_vr = vr[-10:]
            recent_ret = r[-10:]
            recent_cl = recent_cl[np.isfinite(recent_cl)]
            recent_vr = recent_vr[np.isfinite(recent_vr)]
            recent_ret = recent_ret[np.isfinite(recent_ret)]
            recent_close_loc = float(np.mean(recent_cl)) if len(recent_cl) >= 5 else np.nan
            recent_volume = float(np.mean(recent_vr)) if len(recent_vr) >= 5 else np.nan
            recent_down = float(np.mean(-recent_ret)) if len(recent_ret) >= 5 else np.nan
            put(out, "distribute_run_then_fade60", earlier_run * recent_close_loc, "拉抬/出货",
                "前50余日累计收益与近10日收盘位置乘积；只是‘前期上涨+近期弱收盘’的启发式。")
            put(out, "distribute_recent_volume_price60", recent_volume * recent_down,
                "拉抬/出货", "近10日相对量均值乘负收益均值；高值表示近期放量下跌。")

    # Pre-announcement leakage proxies use absolute residual returns relative
    # to own recent beta-free baseline; no announcement text is read here.
    for w in (5, 20):
        idx = window_mask(w)
        if len(idx) >= max(5, w // 2):
            absr = np.abs(ret[idx])
            baseline_abs = np.abs(ret[np.arange(max(1, t - 119), max(2, t - 19))])
            baseline_abs = baseline_abs[np.isfinite(baseline_abs)]
            med = np.nanmedian(baseline_abs) if len(baseline_abs) >= 30 else np.nan
            put(out, f"leak_absret_ratio{w}", float(np.nanmean(absr) / med) if np.isfinite(med) and med > 1e-6 else np.nan,
                "消息前异动", "近5/20日平均|日收益|/此前60-120日中位|日收益|；消息未知，不能区分内幕、题材或普通波动。")
            put(out, f"leak_overnight_abs{w}", float(np.nanmean(np.abs(overnight[idx]))),
                "消息前异动", "近窗平均|隔夜开盘收益|；可能反映公开信息和情绪，不是内幕交易识别。")
    return out


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str})
    base["code"] = base.code.str.zfill(6)
    eligible = base[base.eligible.fillna(False)].copy()
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    hist = pd.read_csv(OUT / "external_reference_20260910.csv", dtype={"code": str}) if (OUT / "external_reference_20260910.csv").exists() else pd.DataFrame()
    st_map = {}
    if len(hist):
        name_col = "name_historical_20260910" if "name_historical_20260910" in hist else hist.columns[-1]
        st_map = dict(zip(hist.code.str.zfill(6), hist[name_col].astype(str).str.upper().str.contains("ST")))
    rows = []
    for n, row in enumerate(eligible.itertuples(index=False), 1):
        code = row.code
        arrays = {}
        for field in ("open", "high", "low", "close", "volume", "amount", "turnover", "outstanding_share"):
            if field in panels:
                arrays[field] = panels[field][code].to_numpy(float)
        features = compute_features(code, arrays, len(arrays["close"]) - 1, bool(st_map.get(code, False)))
        rows.append({"code": code, **features})
        if n % 1000 == 0:
            print("computed", n, flush=True)
    signal = pd.DataFrame(rows).set_index("code")
    signal.to_csv(OUT / "manipulation_signal.csv", encoding="utf-8-sig")
    pd.DataFrame(dictionary).drop_duplicates("factor").to_csv(
        OUT / "manipulation_factor_dictionary.csv", index=False, encoding="utf-8-sig")

    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(signal.index)
    blocked = forward.entry_open_at_limit_approx.reindex(signal.index).fillna(False).astype(bool)
    action = forward.post_company_action_gap_flag.reindex(signal.index).fillna(False).astype(bool)
    clean = ~blocked & ~action
    screen = []
    selections = []
    for factor in signal:
        x = pd.to_numeric(signal[factor], errors="coerce")
        if x.notna().sum() < 300 or x.nunique(dropna=True) < 10:
            continue
        for direction in (1, -1):
            score = x * direction
            for n in TOP_NS:
                top = score.where(clean & y.notna()).nlargest(n).index
                rr = y.loc[top]
                if len(rr) < n:
                    continue
                hits = [c for c in top if c in CHAMPIONS]
                screen.append({"factor": factor, "direction": direction, "top_n": n,
                               "coverage": int(x.notna().sum()), "n": len(rr),
                               "mean_return": rr.mean(), "median_return": rr.median(),
                               "win_rate": (rr > 0).mean(), "champion_hits": len(hits),
                               "champion_codes": ",".join(hits), "top_codes": ",".join(top)})
                selections.extend([{"factor": factor, "direction": direction, "top_n": n,
                                    "rank": i, "code": c} for i, c in enumerate(top, 1)])
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / "manipulation_factor_screen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(OUT / "manipulation_top_selections.csv", index=False, encoding="utf-8-sig")
    champ = signal.reindex(CHAMPIONS)
    champ.to_csv(OUT / "manipulation_champion_values.csv", encoding="utf-8-sig")
    summary = {"signal_date": "2026-09-10", "eligible": len(signal), "factors": len(signal.columns),
               "screen_rows": len(screen), "warning": "All variables are non-unique behavior proxies; no account-level wash trading, collusion, insider or fraud identification.",
               "top_recall": screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(30).to_dict("records"),
               "best_mean_n20plus": screen[screen.top_n >= 20].nlargest(20, "mean_return").to_dict("records")}
    (OUT / "manipulation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("factors", len(signal.columns), "screen", len(screen))
    print(screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(25)[
        ["factor", "direction", "top_n", "n", "mean_return", "median_return", "champion_hits", "champion_codes"]].to_string(index=False))


if __name__ == "__main__":
    main()
