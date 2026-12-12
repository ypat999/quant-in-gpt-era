"""Recent full-market scan for observable manipulation-like daily traces.

This is a heuristic behavior screen, not a fraud detector and not a return
forecast.  Every feature at the scan date uses bars no later than that date.
Official enforcement intervals are not used by the scoring or stage classifier.

Local CSV prices are unadjusted.  Impossible/limit-inconsistent jumps are marked
as probable corporate-action/data problems and excluded from priority ranks.
Top candidates can optionally be re-fetched with BaoStock qfq for verification.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from manipulation_context import add_market_context, build_event_features, finalize_v2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/manipulation_recent_scan"
DATA = Path(r"D:\work\quant\stock_data\csv")
BENCHMARK = ROOT / "artifacts/manipulation_study/cache/daily/index_000300.csv"
INDUSTRY = ROOT / "artifacts/industry/industry_2026-12-04.csv"
FIELDS = ["date", "open", "high", "low", "close", "volume", "amount",
          "outstanding_share", "turnover"]
MIN_BARS = 120
MIN_AMOUNT20 = 20_000_000.0


def code_of(path: Path) -> str:
    match = re.fullmatch(r"daily_(\d{6})\.csv", path.name)
    return match.group(1) if match else ""


def board_of(code: str) -> str:
    if code.startswith("68"):
        return "科创板"
    if code.startswith(("30", "301")):
        return "创业板"
    return "沪深主板"


def general_limit(code: str) -> float:
    return 0.20 if code.startswith(("30", "68")) else 0.10


def display_limit(code: str, is_st: bool) -> float:
    if is_st and not code.startswith(("30", "68")):
        return 0.05
    return general_limit(code)


def floor_to_cent(price: float, ratio: float) -> float:
    if not np.isfinite(price) or price <= 0:
        return np.nan
    return float(np.floor(price * (1 + ratio) * 100 + 0.5 + 1e-8) / 100)


def load_reference() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    benchmark = pd.read_csv(BENCHMARK, parse_dates=["date"])
    benchmark["close"] = pd.to_numeric(benchmark.close, errors="coerce")
    benchmark = benchmark.dropna(subset=["date", "close"]).sort_values("date")
    asof = benchmark.date.max()
    industry = pd.DataFrame(columns=["code", "code_name", "industry", "updateDate"])
    if INDUSTRY.exists():
        industry = pd.read_csv(INDUSTRY, dtype=str)
        industry["code"] = industry.code.str.extract(r"(\d{6})", expand=False)
        industry = industry.dropna(subset=["code"]).drop_duplicates("code", keep="last")
        keep = [c for c in ["code", "code_name", "industry", "updateDate"] if c in industry]
        industry = industry[keep]
    return benchmark, industry, asof


def read_stock(path: Path, asof: pd.Timestamp) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    usecols = [c for c in FIELDS if c in header.columns]
    df = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig")
    if "date" not in df or "close" not in df:
        raise ValueError("missing date/close")
    df["date"] = pd.to_datetime(df.date.astype(str).str.slice(0, 10), errors="coerce")
    df = df.dropna(subset=["date"]).loc[lambda x: x.date <= asof]
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    for col in FIELDS:
        if col not in df:
            df[col] = np.nan
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def benchmark_return(benchmark: pd.DataFrame, base_date: pd.Timestamp,
                      end_date: pd.Timestamp) -> float:
    if pd.isna(base_date) or pd.isna(end_date):
        return np.nan
    dates = benchmark.date.to_numpy()
    closes = benchmark.close.to_numpy(dtype=float)
    i0 = int(np.searchsorted(dates, np.datetime64(base_date), side="right")) - 1
    i1 = int(np.searchsorted(dates, np.datetime64(end_date), side="right")) - 1
    if i0 < 0 or i1 <= i0 or i1 >= len(closes):
        return np.nan
    if not np.isfinite(closes[i0]) or not np.isfinite(closes[i1]) or closes[i0] <= 0:
        return np.nan
    return float(closes[i1] / closes[i0] - 1)


def benchmark_session_date(benchmark: pd.DataFrame, end_date: pd.Timestamp,
                           sessions_back: int) -> pd.Timestamp:
    """Date of the benchmark session n trading sessions before end_date."""
    dates = benchmark.date.to_numpy()
    i1 = int(np.searchsorted(dates, np.datetime64(end_date), side="right")) - 1
    i0 = i1 - sessions_back
    if i0 < 0 or i1 < 0:
        return pd.NaT
    return pd.Timestamp(dates[i0])


def window_metrics(d: pd.DataFrame, n: int,
                   target_base_date: pd.Timestamp | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    if len(d) <= n and pd.isna(target_base_date):
        return out
    if target_base_date is not None and pd.notna(target_base_date):
        base_positions = np.flatnonzero(d.date.to_numpy() <= np.datetime64(target_base_date))
        if len(base_positions) == 0:
            return out
        base_idx = int(base_positions[-1])
        base = d.iloc[base_idx]
        w = d.iloc[base_idx + 1:]
        if len(w) > n:
            w = w.iloc[-n:]
        out[f"sessions{n}_observed"] = int(len(w))
        out[f"base{n}_target_date"] = str(target_base_date.date())
        out[f"base{n}_observed_date"] = str(base.date.date())
    else:
        if len(d) <= n:
            return out
        base_idx = len(d) - n - 1
        base = d.iloc[base_idx]
        w = d.iloc[-n:]
    c0 = float(base.close)
    if not np.isfinite(c0) or c0 <= 0 or len(w) == 0:
        return out
    close = w.close.astype(float)
    ret = w.ret.astype(float)
    valid_ret = ret.dropna()
    out[f"ret{n}"] = float(close.iloc[-1] / c0 - 1)
    out[f"max_runup{n}"] = float(close.max() / c0 - 1)
    wealth = pd.concat([pd.Series([c0]), close.reset_index(drop=True)], ignore_index=True)
    out[f"max_drawdown{n}"] = float((wealth / wealth.cummax() - 1).min())
    out[f"vol{n}"] = float(valid_ret.std(ddof=1)) if len(valid_ret) >= max(8, n // 2) else np.nan
    out[f"amplitude{n}"] = float(w.amplitude.replace([np.inf, -np.inf], np.nan).mean())
    out[f"close_loc{n}"] = float(w.close_loc.mean())
    out[f"upper_shadow{n}"] = float(w.upper_shadow.mean())
    out[f"lower_shadow{n}"] = float(w.lower_shadow.mean())
    out[f"amount{n}_median"] = float(w.amount.median())
    out[f"turnover{n}_median"] = float(w.turnover.median())
    out[f"big_up5_{n}"] = int((ret >= .05).sum())
    out[f"big_down5_{n}"] = int((ret <= -.05).sum())
    out[f"up_day_share{n}"] = float((ret > 0).mean())
    down = ret < 0
    out[f"down_close_loc{n}"] = (float(w.loc[down, "close_loc"].mean())
                                  if int(down.sum()) >= 5 else np.nan)
    amount = w.amount.fillna(0)
    out[f"down_amount_share{n}"] = (float(amount[down].sum() / amount.sum())
                                     if amount.sum() > 0 else np.nan)
    q70 = amount.quantile(.70)
    high_activity = amount >= q70
    stall = high_activity & (ret.abs() < .015)
    out[f"stall_share{n}"] = float(stall.mean())
    prev_ret = ret.shift(1)
    reversal = (ret * prev_ret < 0) & ((ret - prev_ret).abs() >= .03)
    out[f"reversal_share{n}"] = float(reversal.mean())
    path = float(valid_ret.abs().sum())
    out[f"path_efficiency{n}"] = (abs(out[f"ret{n}"]) / path
                                   if path > 1e-8 else np.nan)
    high_amount = amount >= amount.quantile(.70)
    out[f"high_amount_close_loc{n}"] = (float(w.loc[high_amount, "close_loc"].mean())
                                         if int(high_amount.sum()) >= 5 else np.nan)
    return out


def stock_features(code: str, raw: pd.DataFrame, asof: pd.Timestamp,
                   benchmark: pd.DataFrame, name: str, industry_name: str) -> dict[str, Any]:
    is_st = "ST" in str(name).upper()
    is_delisting = "退" in str(name)
    rec: dict[str, Any] = {
        "code": code, "name": name or code, "industry": industry_name,
        "board": board_of(code), "is_st": is_st, "is_delisting_name": is_delisting,
        "list_date": str(raw.date.min().date()) if len(raw) else "",
        "bars_total": int(len(raw)), "asof": str(asof.date()),
    }
    if raw.empty:
        rec.update({"eligible": False, "exclude_reason": "无截至扫描日数据"})
        return rec

    session_dates = set(benchmark.loc[benchmark.date <= asof, "date"])
    # Only clean the recent window used for features.  The benchmark cache
    # starts in 2016, so counting all earlier stock history would be misleading.
    recent_cutoff = asof - pd.Timedelta(days=450)
    non_calendar = (raw.date >= recent_cutoff) & ~raw.date.isin(session_dates)
    rec["non_calendar_rows_removed"] = int(non_calendar.sum())
    if non_calendar.any():
        raw = raw.loc[~non_calendar].copy()

    # Zero-volume suspension rows are not treated as observed trading sessions.
    traded = raw[(raw.close > 0) & ((raw.volume.fillna(0) > 0) | (raw.amount.fillna(0) > 0))].copy()
    traded = traded.tail(180).reset_index(drop=True)
    rec["last_date"] = str(traded.date.iloc[-1].date()) if len(traded) else ""
    rec["stale_days"] = int((asof - traded.date.iloc[-1]).days) if len(traded) else 9999
    rec["bars_used"] = int(len(traded))
    if len(traded) < 3:
        rec.update({"eligible": False, "exclude_reason": "有效行情不足"})
        return rec

    d = traded
    d["ret"] = d.close / d.close.shift(1) - 1
    d["overnight"] = d.open / d.close.shift(1) - 1
    d["intraday"] = d.close / d.open - 1
    pc = d.close.shift(1)
    price_range = d.high - d.low
    safe_range = price_range.where(price_range > 1e-12)
    d["amplitude"] = (d.high - d.low) / pc
    d["close_loc"] = ((d.close - d.low) / safe_range).clip(0, 1)
    d["upper_shadow"] = ((d.high - d[["open", "close"]].max(axis=1)) / safe_range).clip(0, 1)
    d["lower_shadow"] = ((d[["open", "close"]].min(axis=1) - d.low) / safe_range).clip(0, 1)

    limit = display_limit(code, is_st)
    lp = [floor_to_cent(p, limit) for p in pc]
    lp = pd.Series(lp, index=d.index)
    touched = (d.high >= lp - .001) & lp.notna()
    sealed = touched & (d.close >= lp - .001) & (d.high <= lp + .001)
    broken = touched & ~sealed
    down_lp = pd.Series([floor_to_cent(p, -limit) for p in pc], index=d.index)
    down_touched = (d.low <= down_lp + .001) & down_lp.notna()
    down_sealed = down_touched & (d.close <= down_lp + .001) & (d.low >= down_lp - .001)
    d["limit_up_sealed"] = sealed
    d["limit_up_broken"] = broken
    d["limit_down_sealed"] = down_sealed

    action_limit = general_limit(code)
    bad_jump = (((d.ret.abs() > action_limit + .015) & d.ret.notna())
                | ((d.overnight.abs() > action_limit + .015) & d.overnight.notna()))
    rec["action_or_bad_jump60"] = bool(bad_jump.iloc[-61:].any())
    recent = d.iloc[-20:]
    bad_ohlc = ((recent.high + .001 < recent[["open", "close"]].max(axis=1))
                | (recent.low - .001 > recent[["open", "close"]].min(axis=1)))
    rec["bad_ohlc20"] = int(bad_ohlc.fillna(False).sum())
    if len(d) >= 61:
        gaps = d.date.diff().dt.days.iloc[-61:]
        rec["long_gap60"] = int((gaps > 10).sum())
    else:
        rec["long_gap60"] = 0

    last_session = d.date.iloc[-1]
    target_dates = {
        n: benchmark_session_date(benchmark, last_session, n)
        for n in (5, 10, 20, 60)
    }
    for n in (5, 10, 20, 60):
        rec.update(window_metrics(d, n, target_dates[n]))

    base20_positions = (np.flatnonzero(d.date.to_numpy()
                                      <= np.datetime64(target_dates[20]))
                        if pd.notna(target_dates[20]) else np.array([], dtype=int))
    b20 = int(base20_positions[-1]) if len(base20_positions) else len(d) - 21
    if b20 >= 20:
        base = d.iloc[max(0, b20 - 60):b20]
        base_amount = float(base.amount.median())
        base_turnover = float(base.turnover.median())
        rec["base60_amount_median"] = base_amount
        rec["base60_turnover_median"] = base_turnover
        rec["amount_ratio20"] = (rec.get("amount20_median", np.nan) / base_amount
                                  if base_amount > 0 else np.nan)
        rec["amount_ratio5"] = (float(d.amount.iloc[-5:].mean()) / base_amount
                                 if base_amount > 0 else np.nan)
        rec["turnover_ratio20"] = (rec.get("turnover20_median", np.nan) / base_turnover
                                    if base_turnover > 0 else np.nan)
        rel_amount = d.amount / base_amount if base_amount > 0 else d.amount * np.nan
        rec["wash_activity_per_move20"] = (
            float(rel_amount.iloc[-20:].mean()) / (abs(rec.get("ret20", np.nan)) + .05)
            if np.isfinite(rec.get("ret20", np.nan)) else np.nan)

    close = d.close
    for n in (5, 10, 20, 60):
        if len(d) >= n:
            rec[f"ma{n}"] = float(close.iloc[-n:].mean())
    if len(d) >= 25:
        ma20_series = close.rolling(20).mean()
        rec["ma20_slope5"] = float(ma20_series.iloc[-1] / ma20_series.iloc[-6] - 1)
    if len(d) >= 70:
        ma60_series = close.rolling(60).mean()
        rec["ma60_slope10"] = float(ma60_series.iloc[-1] / ma60_series.iloc[-11] - 1)
    if len(d) >= 60:
        rec["distance_high60"] = float(close.iloc[-1] / d.high.iloc[-60:].max() - 1)
        rec["support_low20"] = float(d.low.iloc[-20:].min())
        vol60 = rec.get("vol60", np.nan)
        rec["vol_ratio10_60"] = (rec.get("vol10", np.nan) / vol60
                                  if np.isfinite(vol60) and vol60 > 0 else np.nan)
        rec["limit_up20"] = int(d.limit_up_sealed.iloc[-20:].sum())
        rec["broken_limit20"] = int(d.limit_up_broken.iloc[-20:].sum())
        rec["limit_down20"] = int(d.limit_down_sealed.iloc[-20:].sum())

    if np.isfinite(rec.get("ret20", np.nan)):
        bret = benchmark_return(benchmark, target_dates[20], d.date.iloc[-1])
        rec["benchmark20"] = bret
        rec["excess20"] = rec["ret20"] - bret if np.isfinite(bret) else np.nan
    if np.isfinite(rec.get("ret60", np.nan)):
        bret = benchmark_return(benchmark, target_dates[60], d.date.iloc[-1])
        rec["benchmark60"] = bret
        rec["excess60"] = rec["ret60"] - bret if np.isfinite(bret) else np.nan

    shares = float(d.outstanding_share.iloc[-1]) if "outstanding_share" in d else np.nan
    rec["close"] = float(close.iloc[-1])
    rec["float_mv_proxy_yi"] = (rec["close"] * shares / 1e8
                                 if np.isfinite(shares) and shares > 0 else np.nan)
    rec["amount20_median_yi"] = rec.get("amount20_median", np.nan) / 1e8
    rec["turnover20_median_pct"] = rec.get("turnover20_median", np.nan) * 100
    rec["recent_down_pressure"] = (max(-rec.get("ret10", 0), 0)
                                    * rec.get("amount_ratio5", np.nan))

    reasons = []
    if len(d) < MIN_BARS:
        reasons.append("不足120个有效交易日")
    if rec["close"] < 1.5:
        reasons.append("股价低于1.5元")
    if rec.get("amount20_median", 0) < MIN_AMOUNT20:
        reasons.append("20日成交额中位数低于2000万元")
    if rec["stale_days"] > 7:
        reasons.append("已停牌或行情超过7日未更新")
    if rec["action_or_bad_jump60"]:
        reasons.append("近60日存在除权/数据异常跳空，待复权复核")
    if rec["bad_ohlc20"]:
        reasons.append("近20日OHLC逻辑异常")
    if rec.get("sessions20_observed", 20) < 18:
        reasons.append("近20个市场交易日有效记录不足18日")
    if rec.get("sessions60_observed", 60) < 50:
        reasons.append("近60个市场交易日有效记录不足50日")
    if not np.isfinite(rec.get("ret60", np.nan)):
        reasons.append("缺少60日收益")
    rec["eligible"] = len(reasons) == 0
    rec["exclude_reason"] = ";".join(reasons)
    return rec


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [
        "amount20_median", "amount_ratio20", "amount_ratio5", "turnover20_median",
        "turnover_ratio20", "excess20", "max_runup20", "close_loc20", "big_up5_20",
        "up_day_share20", "ma20_slope5", "wash_activity_per_move20",
        "path_efficiency20", "stall_share20", "reversal_share20", "down_close_loc20",
        "lower_shadow20", "vol_ratio10_60", "vol20", "amplitude20", "upper_shadow20",
        "close_loc5", "down_amount_share20", "recent_down_pressure", "ret60",
        "ret5", "max_runup5", "distribution_score", "support_score",
    ]
    for col in numeric_cols:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    rankable = out.eligible.fillna(False)
    percentile_cache: dict[str, pd.Series] = {}

    def pct(col: str, inverse: bool = False) -> pd.Series:
        key = col + ("__inv" if inverse else "")
        if key in percentile_cache:
            return percentile_cache[key]
        if col not in out:
            return pd.Series(np.nan, index=out.index)
        s = out[col].where(rankable)
        ranks = s.rank(pct=True) * 100
        if inverse:
            ranks = 100 - ranks
        ranks = ranks.clip(0, 100)
        percentile_cache[key] = ranks
        return ranks

    # Absolute turnover/liquidity is only a minor component: large caps should
    # not look manipulative merely because their yuan volume is high.  The main
    # activity signal is expansion relative to the stock's own prior 60 sessions.
    out["activity_score"] = (
        .35 * pct("amount_ratio20") + .20 * pct("amount_ratio5")
        + .25 * pct("turnover_ratio20") + .20 * pct("turnover20_median")
    )
    out["markup_score"] = (
        .25 * pct("excess20") + .20 * pct("max_runup20")
        + .15 * pct("close_loc20") + .10 * pct("big_up5_20")
        + .10 * pct("up_day_share20") + .20 * pct("ma20_slope5")
    )
    out["churn_score"] = (
        .30 * pct("wash_activity_per_move20")
        + .25 * pct("path_efficiency20", inverse=True)
        + .20 * pct("stall_share20") + .25 * pct("reversal_share20")
    )
    out["support_score"] = (
        .25 * pct("down_close_loc20") + .20 * pct("lower_shadow20")
        + .25 * pct("close_loc20") + .15 * pct("vol_ratio10_60", inverse=True)
        + .15 * pct("amount_ratio20", inverse=True)
    )
    out["distribution_score"] = (
        .20 * pct("vol20") + .15 * pct("upper_shadow20")
        + .15 * pct("close_loc5", inverse=True) + .20 * pct("down_amount_share20")
        + .15 * pct("amount_ratio5") + .15 * pct("recent_down_pressure")
    )
    out["trace_score"] = .45 * out.markup_score + .35 * out.activity_score + .20 * out.churn_score
    out["launch_score"] = (
        .30 * out.activity_score + .30 * out.markup_score + .15 * out.support_score
        + .10 * pct("ret60", inverse=True) + .15 * (100 - out.distribution_score)
    )
    out["base_watch_score"] = (
        .30 * out.support_score + .25 * (100 - out.distribution_score)
        + .15 * pct("excess20") + .15 * pct("ma20_slope5")
        + .15 * pct("amount_ratio5")
    )
    out["pre_launch_score"] = (
        .30 * out.support_score + .25 * (100 - out.distribution_score)
        + .20 * pct("amount_ratio5") + .15 * pct("close_loc5")
        + .10 * pct("ma20_slope5")
    )

    # Industry context is descriptive only; it is not a manipulation score input.
    if "industry" in out and out.ret20.notna().any():
        industry_median = out[rankable].groupby("industry").ret20.median()
        industry_n = out[rankable].groupby("industry").ret20.count()
        out["industry_ret20_median"] = out.industry.map(industry_median)
        out["industry_n"] = out.industry.map(industry_n)
        out["relative_industry20"] = out.ret20 - out.industry_ret20_median

    stages, codes, bases = [], [], []
    for r in out.itertuples(index=False):
        if not bool(getattr(r, "eligible", False)):
            stages.append("未纳入排名")
            codes.append("X")
            bases.append(getattr(r, "exclude_reason", ""))
            continue

        def v(name: str, default: float = np.nan) -> float:
            value = getattr(r, name, default)
            return float(value) if pd.notna(value) else default

        ret20, ret10, ret60 = v("ret20"), v("ret10"), v("ret60")
        runup20, runup60 = v("max_runup20"), v("max_runup60")
        dd20, dd60 = v("max_drawdown20"), v("max_drawdown60")
        close, ma20, ma60 = v("close"), v("ma20"), v("ma60")
        slope20 = v("ma20_slope5")
        loc5, loc20 = v("close_loc5"), v("close_loc20")
        upper20 = v("upper_shadow20")
        ar20, ar5 = v("amount_ratio20"), v("amount_ratio5")
        dist = v("distribution_score", 50)
        trace = v("trace_score", 50)
        big_down = getattr(r, "big_down5_20", 0)

        breakdown = ((ret20 <= -.12 or (dd60 <= -.28 and ret20 < 0))
                     and close < ma20 and slope20 < -.01)
        high_position = ret60 >= .25 or runup60 >= .35
        fading = ((ret10 <= -.05 or loc5 <= .42 or upper20 >= .32 or big_down >= 2)
                  and (ar5 >= 1.15 or ar20 >= 1.10))
        high_divergence = high_position and fading and dd20 <= -.05

        extended = (ret20 >= .30 or runup20 >= .35 or v("ret5") >= .20
                    or int(getattr(r, "limit_up20", 0)) >= 3)
        early_standard = (
            .015 <= ret20 <= .25 and runup20 >= .07 and v("excess20") > 0
            and (ar20 >= 1.15 or ar5 >= 1.25) and loc20 >= .50
            and close >= ma20 * .97 and ret60 <= .45 and dd60 >= -.25 and dist < 72
            and not extended
        )
        early_reversal = (
            ret20 >= -.03 and v("ret5") >= .05 and v("max_runup5") >= .07
            and loc5 >= .55 and ar5 >= 1.4 and close > ma20
            and ret60 <= .45 and dd60 >= -.25 and dist < 72
            and not extended
        )
        early = early_standard or early_reversal

        trend = (ret60 >= .12 and close > ma20 and slope20 > 0
                 and loc20 >= .50 and dd20 > -.12 and not extended)
        base = (
            -.08 <= ret20 <= .12 and -.20 <= ret60 <= .30 and runup60 < .40
            and close >= ma60 * .94 and loc20 >= .50 and dd20 >= -.12
            and slope20 >= -.015 and dist < 65
            and (v("vol_ratio10_60") <= .90 or ar20 <= 1.05 or ar5 >= 1.20)
            and (trace >= 45 or v("support_score") >= 60 or ar5 >= 1.20)
        )

        if breakdown:
            stage, code = "退潮/破位", "E"
            reason = f"20日{ret20:+.1%}，60日最大回撤{dd60:.1%}，MA20下行且收盘低于MA20"
        elif high_divergence:
            stage, code = "高位分歧/派发风险", "D"
            reason = f"60日收益{ret60:+.1%}或最大涨幅{runup60:.1%}，近期放量/弱收盘，20日回撤{dd20:.1%}"
        elif extended:
            stage, code = "短线加速/过热", "H"
            reason = f"20日{ret20:+.1%}、最大涨幅{runup20:.1%}、近5日{v('ret5'):+.1%}或20日涨停较多，已不符合启动前低延伸条件"
        elif early:
            stage, code = "初段启动观察", "B"
            reason = f"20日{ret20:+.1%}、超额{v('excess20'):+.1%}，20日最大涨幅{runup20:.1%}，量比20={ar20:.2f}，收盘位置{loc20:.2f}"
        elif trend:
            stage, code = "趋势中段/强势延续", "C"
            reason = f"60日{ret60:+.1%}，收盘在MA20上方，MA20近5日{slope20:+.1%}，20日收盘位置{loc20:.2f}"
        elif base:
            stage, code = "启动前蓄势观察", "A"
            reason = f"20日{ret20:+.1%}，未深度破位，收盘位置{loc20:.2f}，量比20={ar20:.2f}，波动/量能呈收敛或再点火"
        else:
            stage, code = "无清晰阶段特征", "F"
            reason = f"20日{ret20:+.1%}，60日{ret60:+.1%}，未满足固定阶段条件"
        stages.append(stage)
        codes.append(code)
        bases.append(reason)

    out["stage_code"] = codes
    out["stage"] = stages
    out["stage_reason"] = bases
    out["industry_short"] = out.get("industry", pd.Series("", index=out.index)).fillna("").astype(str).str.replace(
        r"^[A-Z]\d+", "", regex=True)
    if "industry" in out:
        early_b = out.stage_code.eq("B") & rankable
        industry_b_count = out[early_b].groupby("industry").size()
        out["industry_early_n"] = out.industry.map(industry_b_count).fillna(0).astype(int)
        out["industry_early_share"] = out.industry_early_n / out.industry_n.replace(0, np.nan)
        out["industry_context"] = "一般/行业样本不足"
        out.loc[out.industry_early_n >= 5, "industry_context"] = "同行业初段标的较多，板块共振/风格共振较强"
        out.loc[(out.industry_early_n <= 2) & (out.relative_industry20 >= .10),
                "industry_context"] = "相对行业独立走强，但不能据此认定个股操纵"
    out["main_list"] = (out.eligible.fillna(False) & ~out.is_st.fillna(False)
                        & ~out.is_delisting_name.fillna(False))
    out["priority_score"] = np.select(
        [out.stage_code.eq("B"), out.stage_code.eq("A"), out.stage_code.eq("C")],
        [out.launch_score, out.pre_launch_score, out.launch_score], default=np.nan)
    out["priority_score"] = pd.to_numeric(out.priority_score, errors="coerce")
    out["case_combo_alert"] = (
        out.eligible.fillna(False) & (out.excess20 > 0)
        & (out.max_runup20 >= .10) & (out.amount_ratio20 >= 1.5)
        & ~out.action_or_bad_jump60.fillna(False)
    )
    out["elastic_watch_profile"] = (
        out.main_list.fillna(False) & out.stage_code.isin(["A", "B"])
        & out.float_mv_proxy_yi.between(0, 200, inclusive="right")
        & (out.turnover20_median_pct >= 1.5)
        & (out.amount20_median_yi >= .50)
        & (out.ret60 <= .45)
        & (out.max_drawdown60 >= -.30)
        & (out.distribution_score < 65)
    )

    out["priority_tier"] = "非重点"
    # B means activity and relative strength have already appeared.  A is only
    # a quiet pre-launch watchlist and must not outrank confirmed early triggers.
    early_b = out.main_list & out.stage_code.eq("B")
    base_a = out.main_list & out.stage_code.eq("A")
    out.loc[early_b & (out.priority_score >= 65) & (out.trace_score >= 55)
            & (out.amount_ratio20 >= 1.3) & (out.close >= out.ma20)
            & (out.close_loc5 >= .55) & (out.distribution_score < 55),
            "priority_tier"] = "优先观察-初段启动"
    out.loc[early_b & ~out.priority_tier.str.startswith("优先")
            & (out.priority_score >= 55), "priority_tier"] = "次级观察-初段启动"
    reignite = (base_a & (out.amount_ratio5 >= 1.25) & (out.close_loc5 >= .60)
                & (out.priority_score >= 65))
    out.loc[reignite, "priority_tier"] = "优先观察-蓄势再点火"
    out.loc[base_a & ~reignite & (out.priority_score >= 62), "priority_tier"] = "观察-蓄势"
    out.loc[out.main_list & out.stage_code.eq("C") & (out.trace_score >= 65),
            "priority_tier"] = "中段跟踪"
    out.loc[out.stage_code.eq("H"), "priority_tier"] = "加速/过热，不按启动前追高"
    out.loc[out.stage_code.eq("D"), "priority_tier"] = "高位风险，不宜按启动前处理"
    out.loc[out.stage_code.eq("E"), "priority_tier"] = "退潮/破位风险"
    out.loc[out.is_st.fillna(False) & out.stage_code.isin(["A", "B", "H"]),
            "priority_tier"] = "ST/风险名单单列"

    out["trace_rank"] = out.trace_score.where(out.eligible.fillna(False)).rank(
        ascending=False, method="min")
    early_rankable = out.main_list & out.stage_code.isin(["A", "B"])
    out["priority_rank"] = out.priority_score.where(early_rankable).rank(
        ascending=False, method="min")
    return out


def verify_qfq(df: pd.DataFrame, asof: pd.Timestamp, limit: int) -> pd.DataFrame:
    """Verify only candidates that could be displayed as priorities."""
    verified_pool = (df.priority_tier.str.startswith(("优先观察", "次级观察", "中段跟踪"), na=False)
                      | df.elastic_watch_profile.fillna(False))
    candidates = df[verified_pool]
    candidates = candidates.sort_values(["priority_score", "trace_score"], ascending=False).head(limit)
    if candidates.empty:
        return pd.DataFrame()
    try:
        import baostock as bs
    except ImportError:
        return pd.DataFrame([{"code": "", "status": "baostock unavailable"}])

    login = bs.login()
    if login.error_code != "0":
        return pd.DataFrame([{"code": "", "status": f"login failed: {login.error_msg}"}])
    rows = []
    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,tradestatus,isST"
    start = (asof - pd.Timedelta(days=430)).date().isoformat()
    end = asof.date().isoformat()
    cache = OUT / "cache_qfq"
    cache.mkdir(parents=True, exist_ok=True)
    calendar = pd.read_csv(BENCHMARK, parse_dates=["date"])
    try:
        for n, code in enumerate(candidates.code, 1):
            bs_code = ("sh." if code.startswith(("60", "68")) else "sz.") + code
            path = cache / f"{code}.csv"
            frame = None
            if path.exists():
                cached = pd.read_csv(path, parse_dates=["date"])
                if not cached.empty and cached.date.max() >= asof - pd.Timedelta(days=7):
                    frame = cached
            if frame is None:
                rs = bs.query_history_k_data_plus(bs_code, fields, start_date=start,
                                                  end_date=end, frequency="d", adjustflag="2")
                if rs.error_code != "0":
                    rows.append({"code": code, "status": f"error: {rs.error_msg}"})
                    continue
                data = []
                while rs.next():
                    data.append(rs.get_row_data())
                frame = pd.DataFrame(data, columns=rs.fields)
                if not frame.empty:
                    for col in frame.columns:
                        if col not in ("date", "code"):
                            frame[col] = pd.to_numeric(frame[col], errors="coerce")
                    frame["date"] = pd.to_datetime(frame.date)
                    frame.to_csv(path, index=False, encoding="utf-8-sig")
                time.sleep(.08)
            if frame is None or frame.empty:
                rows.append({"code": code, "status": "empty"})
                continue
            frame = frame[frame.date <= asof].sort_values("date")
            if "tradestatus" in frame:
                traded_q = frame[(frame.tradestatus == 1) & (frame.close > 0)].copy()
            else:
                traded_q = frame[frame.close > 0].copy()
            close = traded_q.close.astype(float)
            last_qdate = traded_q.date.iloc[-1]
            qreturns = {}
            for window_n in (20, 60):
                target = benchmark_session_date(calendar, last_qdate, window_n)
                positions = (np.flatnonzero(traded_q.date.to_numpy()
                                           <= np.datetime64(target))
                             if pd.notna(target) else np.array([], dtype=int))
                if len(positions):
                    base_close = float(close.iloc[int(positions[-1])])
                    qreturns[window_n] = float(close.iloc[-1] / base_close - 1)
                else:
                    qreturns[window_n] = np.nan
            rows.append({"code": code, "status": "ok", "qfq_last_date": str(last_qdate.date()),
                         "qfq_close": close.iloc[-1], "qfq_ret20": qreturns[20],
                         "qfq_ret60": qreturns[60]})
            if n % 10 == 0:
                print("verified qfq", n, flush=True)
    finally:
        bs.logout()
    return pd.DataFrame(rows)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--as-of", default="", help="default: latest benchmark date")
    parser.add_argument("--verify", action="store_true", help="qfq verify top priority candidates")
    parser.add_argument("--verify-limit", type=int, default=40)
    parser.add_argument("--rescore", action="store_true",
                        help="reuse scan_all.csv raw features and rebuild stages/scores")
    parser.add_argument("--from-features", action="store_true",
                        help="reuse features_raw.csv and rebuild stages/scores")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    benchmark, industry, benchmark_asof = load_reference()
    asof = pd.Timestamp(args.as_of) if args.as_of else benchmark_asof
    industry_map = industry.set_index("code") if not industry.empty else pd.DataFrame()
    started = time.time()
    errors = []
    if args.from_features:
        df = pd.read_csv(OUT / "features_raw.csv", dtype={"code": str, "name": str},
                         low_memory=False)
        if "asof" in df and df["asof"].notna().any():
            asof = pd.Timestamp(str(df["asof"].dropna().iloc[0])[:10])
        selected = list(df.code)
        df = add_scores(df)
    elif args.rescore:
        df = pd.read_csv(OUT / "scan_all.csv", dtype={"code": str, "name": str},
                         low_memory=False)
        if "asof" in df and df["asof"].notna().any():
            asof = pd.Timestamp(str(df["asof"].dropna().iloc[0])[:10])
        selected = list(df.code)
        df = add_scores(df)
    else:
        files = sorted(args.data_dir.glob("daily_*.csv"))
        selected = []
        for path in files:
            code = code_of(path)
            # Shanghai/Shenzhen ordinary A shares; B shares, funds and Beijing exchange
            # codes are outside this scan because of different limits/data continuity.
            if code.startswith(("00", "30", "60", "68")):
                selected.append((path, code))

        records = []
        for n, (path, code) in enumerate(selected, 1):
            name, industry_name = code, ""
            if code in industry_map.index:
                row = industry_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                name = str(row.get("code_name", code))
                industry_name = str(row.get("industry", ""))
            try:
                raw = read_stock(path, asof)
                records.append(stock_features(code, raw, asof, benchmark, name, industry_name))
            except Exception as exc:  # keep one bad file from stopping the scan
                errors.append({"code": code, "error": f"{type(exc).__name__}: {exc}"[:300]})
            if n % 500 == 0:
                print("scanned", n, "elapsed", round(time.time() - started, 1), flush=True)

        df = pd.DataFrame(records)
        df.to_csv(OUT / "features_raw.csv", index=False, encoding="utf-8-sig")
        df = add_scores(df)

    # Persist the observable raw-feature snapshot before optional external qfq
    # verification, so a later merge/format failure never requires rereading all
    # 5,000 local files.
    df.to_csv(OUT / "scan_all.csv", index=False, encoding="utf-8-sig")

    verification_path = OUT / "candidate_qfq_verification.csv"
    verification = pd.DataFrame()
    if args.verify:
        verification = verify_qfq(df, asof, args.verify_limit)
        if not verification.empty and "code" in verification:
            verification.to_csv(verification_path, index=False, encoding="utf-8-sig")
    elif verification_path.exists():
        verification = pd.read_csv(verification_path, dtype={"code": str})

    if not verification.empty and "code" in verification:
        good = verification[verification.status == "ok"].drop_duplicates("code")
        if not good.empty:
            cols = ["code", "qfq_last_date", "qfq_close", "qfq_ret20", "qfq_ret60"]
            old = [c for c in cols[1:] + ["qfq_discrepancy20", "qfq_discrepancy60",
                                          "qfq_mismatch"] if c in df.columns]
            if old:
                df = df.drop(columns=old)
            df = df.merge(good[cols], on="code", how="left")
            df["qfq_discrepancy20"] = (df.qfq_ret20 - df.ret20).abs()
            df["qfq_discrepancy60"] = (df.qfq_ret60 - df.ret60).abs()
            # Small differences are expected around dividends.  Only a very
            # large unresolved return mismatch blocks candidate presentation.
            mismatch = (df.qfq_discrepancy20 > .12) | (df.qfq_discrepancy60 > .20)
            df["qfq_mismatch"] = mismatch.fillna(False)
            df.loc[df.qfq_mismatch, "eligible"] = False
            df.loc[df.qfq_mismatch, "main_list"] = False
            df.loc[df.qfq_mismatch, "exclude_reason"] += ";前复权与未复权收益严重不一致，需人工核查"
            df.loc[df.qfq_mismatch & df.stage_code.isin(["A", "B", "C", "H"]),
                   "priority_tier"] = "复权收益待复核"
            df.loc[df.qfq_mismatch, "priority_rank"] = np.nan

    df["above_ma20"] = (df.close > df.ma20)
    df["ma20_slope_positive"] = df.ma20_slope5 > 0
    df["stronger_than_industry"] = df.relative_industry20 > 0
    df["distance_support20"] = df.close / df.support_low20 - 1
    invalidation = {
        "A": "放量跌破近20日低点或MA60；若持续缩量，则仅维持蓄势观察，不等于即将启动",
        "B": "收盘跌破MA20且短期不能收回，或跌破近20日低点；放量长上影/下跌则降级为分歧或退潮",
        "C": "跌破MA20且MA20转下，或出现放量长阴、20日最大回撤继续扩大",
        "H": "已过热，不适用启动前失效条件；重点观察高位放量、弱收盘和跌破MA20",
        "D": "若继续放量下跌并跌破MA20/阶段低点，进入退潮组",
        "E": "重新站回MA20且缩量止跌前，不按启动前处理",
        "F": "无明确阶段信号，等待放量转强或波动收敛",
        "X": "数据、流动性、停牌或复权原因未纳入排名",
    }
    df["invalidation_rule"] = df.stage_code.map(invalidation).fillna("")

    # v2: market/industry context and visible title-event risk.  No positive
    # announcement surprise or manipulation motive is inferred from keywords.
    df = add_market_context(df, benchmark)
    event_features = build_event_features(df, benchmark)
    if not event_features.empty:
        df = df.merge(event_features, on="code", how="left", validate="one_to_one")
    df = finalize_v2(df)
    df["method_version"] = "v2_market_industry_event_risk"

    # Keep codes as six-digit text in CSV.
    first_cols = [
        "code", "name", "industry", "industry_short", "board", "asof", "last_date", "close", "stage",
        "stage_code", "method_version", "v2_tier", "v2_score", "v2_rank", "v2_environment_score",
        "setup_type_v2", "event_archetype", "overhang_penalty", "event_catalyst_near_launch",
        "capital_motive_or_supply_flag", "market_regime", "market_score", "industry_tailwind",
        "industry_score", "relative_industry5", "priority_tier", "priority_score", "trace_score", "launch_score",
        "base_watch_score", "pre_launch_score", "activity_score", "markup_score", "churn_score",
        "support_score", "distribution_score", "case_combo_alert", "elastic_watch_profile",
        "core_watch", "ret5", "ret10", "ret20", "ret60",
        "excess20", "excess60", "max_runup20", "max_runup60", "max_drawdown20",
        "max_drawdown60", "amount20_median_yi", "amount_ratio20", "amount_ratio5",
        "turnover20_median_pct", "turnover_ratio20", "close_loc5", "close_loc20",
        "upper_shadow20", "vol20", "vol_ratio10_60", "limit_up20", "broken_limit20",
        "limit_down20", "distance_high60", "ma20", "ma60", "ma20_slope5",
        "support_low20", "float_mv_proxy_yi", "industry_ret20_median",
        "relative_industry20", "industry_n", "stage_reason", "trace_rank",
        "priority_rank", "above_ma20", "ma20_slope_positive", "stronger_than_industry",
        "distance_support20", "invalidation_rule", "eligible", "main_list", "is_st", "stale_days",
        "sessions20_observed", "sessions60_observed", "base20_target_date",
        "base20_observed_date", "non_calendar_rows_removed",
        "action_or_bad_jump60", "long_gap60", "bad_ohlc20", "list_date", "bars_total",
        "bars_used", "exclude_reason",
    ]
    if "qfq_ret20" in df:
        first_cols += ["qfq_last_date", "qfq_close", "qfq_ret20", "qfq_ret60",
                       "qfq_discrepancy20", "qfq_discrepancy60", "qfq_mismatch"]
    remaining = [c for c in df.columns if c not in first_cols]
    df = df[[c for c in first_cols if c in df.columns] + remaining]
    df = df.sort_values(["eligible", "priority_score", "trace_score"],
                        ascending=[False, False, False], na_position="last")
    df.to_csv(OUT / "scan_all.csv", index=False, encoding="utf-8-sig")

    watch = df[df.main_list & df.stage_code.isin(["A", "B", "C", "D", "E", "H"])].copy()
    watch = watch.sort_values(["stage_code", "priority_score", "trace_score"],
                              ascending=[True, False, False])
    watch.to_csv(OUT / "stage_watchlist.csv", index=False, encoding="utf-8-sig")

    priorities = df[df.priority_tier.str.startswith(
        ("优先观察", "次级观察", "观察-蓄势", "中段跟踪"), na=False)].copy()
    priorities = priorities.sort_values(["priority_tier", "priority_score"],
                                        ascending=[True, False])
    priorities.to_csv(OUT / "priority_candidates.csv", index=False, encoding="utf-8-sig")

    focus = df[df.priority_tier.str.startswith("优先观察", na=False)
               | (df.elastic_watch_profile.fillna(False) & df.stage_code.eq("B"))].copy()
    focus["focus_group"] = np.where(focus.priority_tier.str.startswith("优先观察", na=False),
                                    "规则优先", "弹性初段补充")
    focus = focus.sort_values(["focus_group", "priority_score", "trace_score"],
                              ascending=[True, False, False])
    focus.to_csv(OUT / "focus_candidates.csv", index=False, encoding="utf-8-sig")

    elastic = df[df.elastic_watch_profile.fillna(False)].copy()
    elastic = elastic.sort_values(["stage_code", "trace_score"], ascending=[True, False])
    elastic.to_csv(OUT / "elastic_watchlist.csv", index=False, encoding="utf-8-sig")

    # Narrow deterministic review set.  These are not buy recommendations and
    # the thresholds are research triage choices, not calibrated probabilities.
    core_rule = df.core_v2.fillna(False) if "core_v2" in df else (
        df.main_list.fillna(False)
        & df.stage_code.isin(["A", "B"])
        & df.elastic_watch_profile.fillna(False)
        & (df.close_loc20 >= .52)
        & (df.distribution_score < 58)
        & (df.ret20 <= .25)
        & (df.ret60 <= .35)
        & (df.max_drawdown60 >= -.25)
    )
    df["core_watch"] = core_rule
    core = df[core_rule].copy()
    core["core_group"] = np.where(core.stage_code.eq("B"), "初段启动", "蓄势再点火")
    core["combo_bonus"] = core.case_combo_alert.fillna(False).astype(int) * 5
    core["core_rank_score"] = core.v2_score + core.combo_bonus
    core = core.sort_values(["stage_code", "core_rank_score", "trace_score"],
                            ascending=[True, False, False])
    core.to_csv(OUT / "core_watchlist.csv", index=False, encoding="utf-8-sig")
    review_columns = [
        "code", "name", "industry_short", "close", "stage", "v2_tier", "setup_type_v2",
        "event_archetype", "core_group", "core_rank_score", "v2_score", "trace_score",
        "overhang_penalty", "case_combo_alert", "event_catalyst_near_launch",
        "capital_motive_or_supply_flag", "market_regime", "industry_tailwind",
        "ret5", "ret20", "ret60", "qfq_ret20", "qfq_ret60", "max_runup20", "max_drawdown60",
        "amount20_median_yi", "amount_ratio20", "amount_ratio5",
        "turnover20_median_pct", "close_loc5", "close_loc20",
        "distribution_score", "float_mv_proxy_yi", "relative_industry20",
        "industry_early_n", "support_low20", "ma20",
        "evt_reduction_active30", "evt_pledge_supplement30", "evt_unlock90",
        "evt_equity_placement90", "evt_restructure90", "evt_latest_catalyst_date",
        "evt_pending_after_close", "evt_pending_risk", "evt_pending_titles", "evt_links",
        "invalidation_rule", "stage_reason",
    ]
    review = core[[c for c in review_columns if c in core.columns]]
    review.to_csv(OUT / "review_top.csv", index=False, encoding="utf-8-sig")

    alert_probe_path = ROOT / "artifacts/manipulation_study/alert_probe.csv"
    historical_reference = {}
    if alert_probe_path.exists():
        probe = pd.read_csv(alert_probe_path)
        combo = probe[probe.rule.eq("combo_excess_runup_activity")]
        if not combo.empty:
            row = combo.iloc[0]
            historical_reference = {
                "rule": "excess20>0 + max_runup20>=10% + amount_ratio20>=1.5",
                "case_alerts": int(row.case_alerts), "case_n": int(row.case_n),
                "case_rate": float(row.case_rate),
                "matched_control_alerts": int(row.control_alerts),
                "matched_control_n": int(row.control_n),
                "matched_control_rate": float(row.control_rate),
                "warning": "历史处罚案件与匹配对照均非全市场随机样本；比值不是精确率或误报率",
            }

    errors_df = pd.DataFrame(errors)
    if not errors_df.empty:
        errors_df.to_csv(OUT / "scan_errors.csv", index=False, encoding="utf-8-sig")

    stage_counts = df.groupby(["stage_code", "stage"], dropna=False).size().reset_index(name="n")
    summary = {
        "asof": asof,
        "benchmark_last_date": benchmark_asof,
        "data_dir": str(args.data_dir),
        "universe": "沪深主板、创业板、科创板普通A股；不含北交所、B股、基金和可转债",
        "files_matched": len(selected),
        "records": len(df),
        "eligible": int(df.eligible.fillna(False).sum()),
        "main_eligible": int(df.main_list.sum()),
        "priority_candidates": len(priorities),
        "focus_candidates": len(focus),
        "elastic_watchlist": len(elastic),
        "core_watchlist": len(core),
        "method_version": "v2_market_industry_event_risk",
        "market_context": {
            "regime": str(df.market_regime.iloc[0]) if "market_regime" in df and len(df) else "",
            "score": float(df.market_score.iloc[0]) if "market_score" in df and len(df) else None,
            "ret20": float(df.market_ret20.iloc[0]) if "market_ret20" in df and len(df) else None,
            "breadth20_pct": float(df.market_breadth20_pct.iloc[0]) if "market_breadth20_pct" in df and len(df) else None,
        },
        "event_context": {
            "coverage": str(df.evt_coverage.iloc[0]) if "evt_coverage" in df and len(df) else "missing",
            "scope": "近90日14个关键词的公告标题子集；不是全量公告或PDF正文",
            "near_launch_catalyst_codes": int(df.event_catalyst_near_launch.fillna(False).sum()) if "event_catalyst_near_launch" in df else 0,
            "capital_or_supply_flag_codes": int(df.capital_motive_or_supply_flag.fillna(False).sum()) if "capital_motive_or_supply_flag" in df else 0,
            "reduction_active30_codes": int((pd.to_numeric(df.evt_reduction_active30, errors="coerce").fillna(0) > 0).sum()) if "evt_reduction_active30" in df else 0,
            "formal_investigation90_codes": int((pd.to_numeric(df.evt_formal_investigation90, errors="coerce").fillna(0) > 0).sum()) if "evt_formal_investigation90" in df else 0,
            "regulatory90_codes": int((pd.to_numeric(df.evt_regulatory90, errors="coerce").fillna(0) > 0).sum()) if "evt_regulatory90" in df else 0,
            "pending_risk_codes": int((pd.to_numeric(df.evt_pending_risk, errors="coerce").fillna(0) > 0).sum()) if "evt_pending_risk" in df else 0,
            "positive_announcement_bonus": False,
        },
        "setup_counts": df.setup_type_v2.value_counts().to_dict() if "setup_type_v2" in df else {},
        "v2_tier_counts": df.v2_tier.value_counts().to_dict() if "v2_tier" in df else {},
        "case_combo_alerts_current_market": int(df.case_combo_alert.fillna(False).sum()),
        "case_combo_alerts_current_main": int((df.case_combo_alert.fillna(False)
                                                & df.main_list.fillna(False)).sum()),
        "historical_first20_reference": historical_reference,
        "scan_errors": len(errors),
        "elapsed_seconds": round(time.time() - started, 2),
        "stage_counts": stage_counts.to_dict("records"),
        "score_method": {
            "activity": "相对此前60日的20日/5日成交额与换手放大为主，绝对换手水平仅占20%；横截面百分位",
            "markup": "20日超额、最大涨幅、收盘位置、大涨天数、上涨日占比和MA20斜率",
            "churn": "高成交但净推进小、停滞日、反转日和低路径效率；不是对倒识别",
            "support": "下跌日收盘位置、下影线、整体收盘位置、波动/量能收敛；不是吸筹证明",
            "distribution": "波动、上影线、近5日弱收盘、下跌日成交占比、放量和近10日放量下跌",
            "trace": "45% markup + 35% activity + 20% churn；只表示日线行为相似性",
            "launch": "30% activity + 30% markup + 15% support + 10%未过度延伸 + 15%非distribution",
            "pre_launch": "30% support + 25%非distribution + 20%近5日放量 + 15%近5日收盘位置 + 10% MA20斜率",
            "case_combo_alert": "excess20>0、max_runup20>=10%、amount_ratio20>=1.5；源于此前36案探索性规则，不是概率模型",
        },
        "important_limitations": [
            "评分未经全市场滚动样本校准为上涨概率，高分不等于未来大幅拉升。",
            "普通热门股、题材股、指数成分股和事件驱动股票也可得到高分。",
            "无法从日线区分对倒、合谋、内幕、正常题材交易或散户换手。",
            "阶段规则只使用当前及历史日线；不是官方操纵阶段，也不含未来调查信息。",
            "本地价格未复权；近60日异常跳空已排除优先排名，重点候选另做前复权复核。",
            "名称和行业来自2026-12-04附近快照，仅用于展示；历史ST状态未完整重建。",
            "2000万元成交额、1.5元价格和120交易日门槛会排除低流动性、新股和部分困境标的。",
            "当前停牌股不进入优先名单；复牌补涨/补跌和一字板可成交性未建模。",
        ],
        "top_priority_codes": priorities.head(40)[["code", "name", "stage", "priority_score"]].to_dict("records")
        if not priorities.empty else [],
    }
    (OUT / "scan_summary.json").write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps(jsonable({k: v for k, v in summary.items() if k not in ("top_priority_codes", "score_method")}),
                     ensure_ascii=False, indent=2))
    show = priorities.head(30)
    if not show.empty:
        cols = ["code", "name", "stage", "priority_tier", "priority_score", "trace_score",
                "ret20", "ret60", "amount_ratio20", "industry"]
        print(show[cols].to_string(index=False))


if __name__ == "__main__":
    main()
