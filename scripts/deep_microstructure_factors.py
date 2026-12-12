"""Internal new-factor research for the 2026-09-10 signal cross-section.

Only data through the signal date are used to construct factors.  Post-signal
fields are used exclusively as forward labels/execution diagnostics.  The
research is a single in-sample, two-direction screen, not a strategy validation.

Outputs are deliberately prefixed ``internal_``.  The script never writes the
existing factor/report/external artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
DISCOVERY = ROOT / "artifacts/deep_factor_discovery"
PREV = ROOT / "artifacts/three_month_double"
PANELS_PATH = DISCOVERY / "signal_panels.pkl"
ELIGIBLE_PATH = DISCOVERY / "signal_factor_values_all.csv"
FORWARD_PATH = DISCOVERY / "forward_returns_local.csv"
SCAN_PATH = PREV / "stock_local_scan.csv"
VERIFIED_PATH = PREV / "stock_top_verified.csv"
HISTORICAL_NAMES_PATH = DISCOVERY / "external_reference_20260910.csv"
MARKET_INDEX_PATH = ROOT / "artifacts/theme_factor_backtest/external/market_index.csv"
RAW_DIR = Path(r"D:\work\quant\stock_data\csv")
SIGNAL = pd.Timestamp("2026-09-10")
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
TOP_NS = (1, 3, 5, 10, 20, 50)
WINDOWS = (20, 60, 120)
VWAP_LOW = 0.25
VWAP_HIGH = 4.0
ACTION_GAP = 0.35
EPS = 1e-12

FACTOR_ORDER: list[str] = []
DEFINITIONS: dict[str, dict[str, str]] = {}


def put(
    out: dict[str, Any],
    name: str,
    value: Any,
    category: str,
    definition: str,
    *,
    evaluate: bool = True,
) -> None:
    out[name] = float(value) if value is not None and np.isfinite(value) else np.nan
    if name not in DEFINITIONS:
        DEFINITIONS[name] = {"category": category, "definition": definition}
        if evaluate:
            FACTOR_ORDER.append(name)


def clean_positive(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def parse_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def asof_share_record(code: str, target: pd.Timestamp, calendar: pd.DatetimeIndex,
                      signal_pos: int) -> dict[str, Any]:
    """Read only <= signal rows for the 252-session share baseline/last change."""
    path = RAW_DIR / f"daily_{code}.csv"
    result = {
        "shares_lag252": np.nan,
        "share_baseline_date252": "",
        "share_days_since_change": np.nan,
        "share_last_change_date": "",
        "share_history_read_ok": False,
    }
    if not path.exists():
        return result
    try:
        use = ["date", "outstanding_share"]
        frame = pd.read_csv(path, usecols=use, encoding="utf-8-sig")
        # ISO strings compare correctly and avoid parsing post-signal dates.
        frame = frame.loc[frame["date"].astype(str).str.slice(0, 10) <= SIGNAL.strftime("%Y-%m-%d")]
        if frame.empty:
            return result
        dates = pd.to_datetime(frame["date"], errors="coerce")
        shares = pd.to_numeric(frame["outstanding_share"], errors="coerce")
        good = dates.notna() & np.isfinite(shares) & (shares > 0)
        dates = pd.DatetimeIndex(dates[good])
        shares = shares[good].to_numpy(dtype=float)
        if len(shares) == 0:
            return result
        order = np.argsort(dates.to_numpy())
        dates, shares = dates[order], shares[order]
        result["share_history_read_ok"] = True

        pos = int(dates.searchsorted(target, side="right") - 1)
        if pos >= 0:
            result["shares_lag252"] = float(shares[pos])
            result["share_baseline_date252"] = str(dates[pos].date())

        if len(shares) >= 2:
            prev = shares[:-1]
            change = np.abs(shares[1:] / prev - 1.0) > 1e-6
            change_idx = np.flatnonzero(change) + 1
            if len(change_idx):
                last_date = dates[int(change_idx[-1])]
                cal_pos = int(calendar.searchsorted(last_date, side="right") - 1)
                if cal_pos >= 0:
                    age = max(0, signal_pos - cal_pos)
                    result["share_days_since_change"] = float(age)
                result["share_last_change_date"] = str(last_date.date())
        return result
    except Exception:
        return result


def weighted_quantiles(costs: np.ndarray, weights: np.ndarray,
                       qs: tuple[float, float] = (0.1, 0.9)) -> tuple[float, float]:
    order = np.argsort(costs)
    sorted_cost = costs[order]
    cumulative = np.cumsum(weights[order])
    cumulative = cumulative / cumulative[-1]
    values = np.interp(qs, cumulative, sorted_cost,
                       left=sorted_cost[0], right=sorted_cost[-1])
    return float(values[0]), float(values[1])


def chip_distribution(
    code: str,
    close: np.ndarray,
    typical: np.ndarray,
    cost: np.ndarray,
    turnover: np.ndarray,
    action: np.ndarray,
    t: int,
    window: int,
    out: dict[str, Any],
) -> None:
    prefix = f"chip{window}"
    lo = t - window + 1
    hi = t + 1
    invalid_action = bool(np.any(action[lo:hi]))
    current_close = close[t]

    common = (
        f"{window}个交易日；历史成交日i的筹码存续权重 w_i=turnover_i*prod(1-turnover_j, j>i)，"
        "即由该日之后至0910的换手逐步衰减，并在窗口内有效成交日中归一化；"
        "成本=amount/volume（异常时HLC典型价）。"
    )
    if invalid_action or not np.isfinite(current_close) or current_close <= 0:
        for suffix, definition in (
            ("profit_ratio", common + "成本<=0910收盘价的权重占比；疑似公司行动窗口置缺失。"),
            ("trapped_ratio", common + "成本>0910收盘价的权重占比；疑似公司行动窗口置缺失。"),
            ("cost_deviation", common + "0910收盘/加权平均成本-1。"),
            ("cost_hhi20bins", common + "成本区间20个等宽价格箱的权重平方和。"),
            ("cost_top3bin_share", common + "20个成本箱中权重最大的3箱合计占比。"),
            ("cost_width_10_90", common + "加权10%与90%成本分位之差/0910收盘价。"),
        ):
            put(out, f"{prefix}_{suffix}", np.nan, "筹码/持仓成本", definition)
        return

    valid = np.isfinite(turnover[lo:hi]) & (turnover[lo:hi] >= 0) & np.isfinite(cost[lo:hi])
    tt = np.clip(turnover[lo:hi][valid], 0.0, 1.0)
    cc = cost[lo:hi][valid]
    min_days = max(5, window // 4)
    if len(tt) < min_days or len(cc) != len(tt):
        for suffix in ("profit_ratio", "trapped_ratio", "cost_deviation",
                       "cost_hhi20bins", "cost_top3bin_share", "cost_width_10_90"):
            put(out, f"{prefix}_{suffix}", np.nan, "筹码/持仓成本", common)
        return

    # Survival is AFTER the historical cost day, through the signal date.  The
    # final day has no later turnover, hence survival_after=1.  Using prior
    # turnover would incorrectly emphasize old, already-replaced chips.
    survival_after = np.concatenate((np.cumprod(1.0 - tt[::-1])[::-1][1:], [1.0]))
    weights = tt * survival_after
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 1e-10 or np.count_nonzero(weights > 0) < 3:
        for suffix in ("profit_ratio", "trapped_ratio", "cost_deviation",
                       "cost_hhi20bins", "cost_top3bin_share", "cost_width_10_90"):
            put(out, f"{prefix}_{suffix}", np.nan, "筹码/持仓成本", common)
        return

    weights = weights / total
    profit = float(weights[cc <= current_close].sum())
    trapped = float(weights[cc > current_close].sum())
    mean_cost = float(np.dot(cc, weights))
    deviation = current_close / mean_cost - 1.0 if mean_cost > 0 else np.nan

    cmin, cmax = float(cc.min()), float(cc.max())
    if cmax - cmin <= max(1e-10, cmin * 1e-8):
        hist = np.array([1.0])
    else:
        bins = np.linspace(cmin, cmax + max(1e-10, cmax * 1e-10), 21)
        hist, _ = np.histogram(cc, bins=bins, weights=weights)
        hist = hist[hist > 0]
    shares_hist = hist / hist.sum()
    hhi = float(np.sum(shares_hist ** 2))
    top3 = float(np.sort(shares_hist)[-3:].sum())
    q10, q90 = weighted_quantiles(cc, weights)
    width = (q90 - q10) / current_close

    values = {
        "profit_ratio": profit,
        "trapped_ratio": trapped,
        "cost_deviation": deviation,
        "cost_hhi20bins": hhi,
        "cost_top3bin_share": top3,
        "cost_width_10_90": width,
    }
    definitions = {
        "profit_ratio": common + "成本<=0910收盘价的权重占比。",
        "trapped_ratio": common + "成本>0910收盘价的权重占比。",
        "cost_deviation": common + "0910收盘/加权平均成本-1。",
        "cost_hhi20bins": common + "成本区间20个等宽价格箱的权重平方和，越高越集中。",
        "cost_top3bin_share": common + "权重最大的3个成本箱合计占比。",
        "cost_width_10_90": common + "加权10%至90%成本分位宽度，除以0910收盘价。",
    }
    for suffix, value in values.items():
        put(out, f"{prefix}_{suffix}", value, "筹码/持仓成本", definitions[suffix])


def corwin_schultz_pairs(high: np.ndarray, low: np.ndarray,
                         action: np.ndarray) -> np.ndarray:
    t = len(high)
    spread = np.full(t, np.nan)
    const = 3.0 - 2.0 * math.sqrt(2.0)
    for i in range(1, t):
        h0, h1 = high[i - 1], high[i]
        l0, l1 = low[i - 1], low[i]
        if not (np.isfinite(h0) and np.isfinite(l0) and np.isfinite(h1) and np.isfinite(l1)):
            continue
        if min(h0, h1, l0, l1) <= 0 or h0 < l0 or h1 < l1:
            continue
        if h0 / l0 > 2.0 or h1 / l1 > 2.0:
            continue
        if action[i - 1] or action[i]:
            continue
        beta = math.log(h0 / l0) ** 2 + math.log(h1 / l1) ** 2
        hh, ll = max(h0, h1), min(l0, l1)
        if hh <= 0 or ll <= 0 or hh / ll > 4.0:
            continue
        gamma = math.log(hh / ll) ** 2
        alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / const - math.sqrt(gamma / const)
        try:
            raw = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
        except OverflowError:
            raw = np.nan
        if np.isfinite(raw):
            spread[i] = max(0.0, raw)
    return spread


def limit_events(code: str, open_: np.ndarray, high: np.ndarray, low: np.ndarray,
                 close: np.ndarray, prev_close: np.ndarray, action: np.ndarray,
                 t: int, out: dict[str, Any], is_st_signal: bool) -> None:
    if is_st_signal:
        pct = 0.05
    elif code.startswith(("30", "68")):
        pct = 0.20
    else:
        pct = 0.10
    n = len(close)
    sealed = np.zeros(n, dtype=bool)
    touched = np.zeros(n, dtype=bool)
    broken = np.zeros(n, dtype=bool)
    valid_event = np.zeros(n, dtype=bool)
    limit_price = np.full(n, np.nan)

    for i in range(1, n):
        pc = prev_close[i]
        if not (np.isfinite(pc) and pc > 0 and np.isfinite(close[i]) and close[i] > 0):
            continue
        if action[i] or not np.isfinite(close[i - 1]) or close[i - 1] <= 0:
            continue
        lp = math.floor(pc * (1.0 + pct) * 100.0 + 0.5 + 1e-8) / 100.0
        limit_price[i] = lp
        valid_event[i] = True
        # A traded high/close above the permitted rounded limit is impossible;
        # tolerate 0.001 yuan for vendor/rounding noise but reject price spikes.
        invalid_high_spike = ((np.isfinite(high[i]) and high[i] > lp + 0.001)
                              or close[i] > lp + 0.001)
        if invalid_high_spike:
            continue
        close_valid = lp - 1e-6 <= close[i] <= lp + 0.001
        high_valid = ((np.isfinite(high[i]) and lp - 0.001 <= high[i] <= lp + 0.001)
                      or close_valid)
        is_touch = bool(high_valid)
        is_seal = bool(is_touch and close_valid)
        touched[i] = is_touch
        sealed[i] = is_seal
        broken[i] = bool(is_touch and not is_seal)

    run = np.zeros(n, dtype=float)
    for i in range(1, n):
        if sealed[i]:
            run[i] = run[i - 1] + 1.0

    for window in (60, 120):
        lo = max(1, t - window + 1)
        hi = t + 1
        ages = np.flatnonzero(sealed[lo:hi]) + lo
        if len(ages):
            last_age = float(t - int(ages[-1]))
            observed = 1.0
        else:
            last_age = float(window)  # right-censored: no event in window
            observed = 0.0
        if window == 60:
            put(out, "limit_max_consecutive60", float(np.max(run[lo:hi])) if hi > lo else 0.0,
                "涨跌停状态事件", f"近60个交易日最大连续收盘涨停高度；按0910历史名称近似阈值{pct:.0%}，历史窗口ST变动无PIT名单。连续序列可延续至窗口前。")
            put(out, "limit_count60", float(sealed[lo:hi].sum()),
                "涨跌停状态事件", f"近60日收盘封住近似涨停价的天数；30/68为20%，其余按0910历史ST名称取5%或10%，窗口内ST状态变化未还原。")
            put(out, "limit_touch_count60", float(touched[lo:hi].sum()),
                "涨跌停状态事件", "近60日盘中达到近似涨停价的天数。")
            put(out, "limit_broken_days60", float(broken[lo:hi].sum()),
                "涨跌停状态事件", "近60日盘中触及涨停但收盘未封的天数；日线只能近似炸板天数，不能识别日内开板次数。")
            put(out, "limit_last_age60", last_age,
                "涨跌停状态事件", "最近收盘涨停距信号日的交易日数，0=0910；60表示窗口内未出现的右截尾值。")
            put(out, "limit_last_observed60", observed,
                "涨跌停状态事件", "近60日是否出现收盘涨停；用于区分真实年龄与60日截尾。")

            next_returns: list[float] = []
            for i in range(lo, min(t, t) + 1):
                if i >= t or not sealed[i] or i + 1 > t:
                    continue
                j = i + 1
                if np.isfinite(close[i]) and close[i] > 0 and np.isfinite(close[j]) and close[j] > 0:
                    if not action[j]:
                        next_returns.append(float(close[j] / close[i] - 1.0))
            put(out, "limit_next_day_mean60",
                float(np.mean(next_returns)) if next_returns else np.nan,
                "涨跌停状态事件", "近60日涨停事件的下一交易日收盘收益均值；只使用0910及之前已完成的下一日，0910涨停无下一日故剔除。")
            put(out, "limit_next_day_winrate60",
                float(np.mean(np.asarray(next_returns) > 0)) if next_returns else np.nan,
                "涨跌停状态事件", "近60日涨停后已完成下一交易日收益为正的比例；无事件为缺失而非0。")
            put(out, "limit_next_day_n60", float(len(next_returns)),
                "涨跌停状态事件", "涨停后一日收益均值的有效事件数；属于样本量诊断，不作alpha。", evaluate=False)
        else:
            put(out, "limit_last_age120", last_age,
                "涨跌停状态事件", "最近收盘涨停距信号日交易日数；120为窗口内未出现的右截尾值。")


def residual_delay_factors(r: np.ndarray, market: np.ndarray, t: int,
                            out: dict[str, Any]) -> None:
    residual_names = ("resid_car60_sum", "resid_car60_compound", "resid_ir60",
                      "resid_down_car60", "resid_up_car60")
    delay_names = ("delay_abs_share60", "delay_signed_ratio60", "lag_beta_sum60")
    est_idx = np.arange(t - 119, t - 59)
    eval_idx = np.arange(t - 59, t + 1)
    est_valid = np.isfinite(r[est_idx]) & np.isfinite(market[est_idx])
    ye, me = r[est_idx][est_valid], market[est_idx][est_valid]
    if len(ye) < 40:
        for name in residual_names:
            put(out, name, np.nan, "残差/延迟信息",
                "前60个交易日估计CAPM、最近60日计算样本外残差；估计窗有效观测不足40。")
        alpha = beta = np.nan
    else:
        xm, ym = float(me.mean()), float(ye.mean())
        var = float(np.sum((me - xm) ** 2))
        if var <= 1e-12:
            for name in residual_names:
                put(out, name, np.nan, "残差/延迟信息", "CAPM估计窗市场收益方差为0。")
            alpha = beta = np.nan
        else:
            beta = float(np.sum((me - xm) * (ye - ym)) / var)
            alpha = ym - beta * xm
            y = r[eval_idx]
            m0_eval = market[eval_idx]
            valid = np.isfinite(y) & np.isfinite(m0_eval)
            yv, m0v = y[valid], m0_eval[valid]
            if len(yv) < 40:
                for name in residual_names:
                    put(out, name, np.nan, "残差/延迟信息", "残差评价窗有效观测不足40。")
            else:
                # No intercept/beta re-fitting in the evaluation window: otherwise
                # residual sum and CAR are mechanically zero for every stock.
                resid = yv - alpha - beta * m0v
                car_sum = float(resid.sum())
                car_compound = float(np.prod(1.0 + resid) - 1.0)
                std = float(resid.std(ddof=1)) if len(resid) >= 2 else np.nan
                ir = float(resid.mean() / std * math.sqrt(252.0)) if std > 1e-12 else np.nan
                down = m0v < 0
                up = m0v > 0
                down_car = float(resid[down].sum()) if down.sum() >= 8 else np.nan
                up_car = float(resid[up].sum()) if up.sum() >= 8 else np.nan
                put(out, "resid_car60_sum", car_sum, "残差/延迟信息",
                    "用0910之前第120至第61个交易日的至少40个有效日估计CAPM alpha/beta，在最近60日计算样本外日残差之和；不使用评价窗重新拟合。市场为全市场等权相邻交易日收益，剔除|raw收益|>35%的疑似公司行动日。")
                put(out, "resid_car60_compound", car_compound, "残差/延迟信息",
                    "上述前定alpha/beta得到的最近60日样本外日残差，按(1+eps)复利后的累计异常收益。")
                put(out, "resid_ir60", ir, "残差/延迟信息",
                    "最近60日样本外CAPM残差均值/残差标准差*sqrt(252)，年化信息比率；参数来自此前60日。")
                put(out, "resid_down_car60", down_car, "残差/延迟信息",
                    "最近60日中市场等权收益<0日期的样本外CAPM残差之和；至少8个下行日，否则缺失。")
                put(out, "resid_up_car60", up_car, "残差/延迟信息",
                    "最近60日中市场等权收益>0日期的样本外CAPM残差之和；至少8个上行日，否则缺失。")

    lo = t - 59
    idx = eval_idx
    m0 = market[idx]
    m1 = market[idx - 1]
    m2 = market[idx - 2]
    y = r[idx]
    valid = np.isfinite(y) & np.isfinite(m0) & np.isfinite(m1) & np.isfinite(m2)
    n = int(valid.sum())
    if n < 40:
        for name in delay_names:
            put(out, name, np.nan, "残差/延迟信息", "60日全市场等权滞后回归；有效观测不足。")
        return

    yv = y[valid]
    X = np.column_stack((np.ones(n), m0[valid], m1[valid], m2[valid]))
    if n < 45 or np.linalg.matrix_rank(X) < 4:
        for name in ("delay_abs_share60", "delay_signed_ratio60", "lag_beta_sum60"):
            put(out, name, np.nan, "残差/延迟信息", "60日市场当日及滞后1-2日三因子OLS；观测/秩不足。")
        return
    try:
        coef = np.linalg.lstsq(X, yv, rcond=None)[0]
        b0, b1, b2 = float(coef[1]), float(coef[2]), float(coef[3])
        lag_sum = b1 + b2
        abs_den = abs(b0) + abs(b1) + abs(b2)
        abs_share = (abs(b1) + abs(b2)) / abs_den if abs_den > 1e-10 else np.nan
        total = b0 + b1 + b2
        signed_ratio = lag_sum / total if abs(total) >= 0.05 else np.nan
        put(out, "delay_abs_share60", abs_share, "残差/延迟信息",
            "60日 r_t=a+b0*m_t+b1*m_{t-1}+b2*m_{t-2}；(|b1|+|b2|)/(|b0|+|b1|+|b2|)，越大表示延迟反应占比越高。")
        put(out, "delay_signed_ratio60", signed_ratio, "残差/延迟信息",
            "(b1+b2)/(b0+b1+b2)；仅当|总beta|>=0.05时保留，避免分母接近0的极端值。")
        put(out, "lag_beta_sum60", lag_sum, "残差/延迟信息",
            "市场滞后1日与2日beta之和；作为价格延迟的有符号辅助度量。")
    except np.linalg.LinAlgError:
        for name in ("delay_abs_share60", "delay_signed_ratio60", "lag_beta_sum60"):
            put(out, name, np.nan, "残差/延迟信息", "60日滞后市场beta回归失败。")


def compute_stock(
    code: str,
    arrays: dict[str, np.ndarray],
    market: np.ndarray,
    share_record: dict[str, Any],
    historical_name: str = "",
) -> tuple[dict[str, Any], dict[str, float]]:
    out: dict[str, Any] = {}
    close = clean_positive(arrays["close"])
    high = clean_positive(arrays["high"])
    low = clean_positive(arrays["low"])
    open_ = clean_positive(arrays["open"])
    volume = arrays["volume"].astype(float)
    amount = arrays["amount"].astype(float)
    raw_turnover = arrays["turnover"].astype(float)
    original_turnover = raw_turnover.copy()
    shares = clean_positive(arrays["outstanding_share"])
    t = len(close) - 1

    typical = np.where(np.isfinite(high) & np.isfinite(low), (high + low + close) / 3.0, close)
    typical = np.where(np.isfinite(typical) & (typical > 0) & np.isfinite(close) & (close > 0)
                       & (typical / close >= VWAP_LOW) & (typical / close <= VWAP_HIGH),
                       typical, close)

    candidate_vwap = np.isfinite(amount) & (amount > 0) & np.isfinite(volume) & (volume > 0)
    vwap = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap[candidate_vwap] = amount[candidate_vwap] / volume[candidate_vwap]
    vwap_ok = (
        np.isfinite(vwap) & (vwap > 0) & np.isfinite(typical) & (typical > 0)
        & np.isfinite(close) & (close > 0)
        & (vwap / typical >= VWAP_LOW) & (vwap / typical <= VWAP_HIGH)
        & (vwap / close >= VWAP_LOW) & (vwap / close <= VWAP_HIGH)
    )
    vwap_anomaly = candidate_vwap & ~vwap_ok
    cost = np.where(vwap_ok, vwap, typical)

    close_ff = pd.Series(close).ffill().to_numpy()
    previous_close_actual = np.concatenate(([np.nan], close[:-1]))
    prev_close = np.concatenate(([np.nan], close_ff[:-1]))
    consecutive_close = np.isfinite(close) & np.isfinite(previous_close_actual)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = close / previous_close_actual - 1.0
    r = np.where(consecutive_close, r, np.nan)
    action_open = np.isfinite(open_) & np.isfinite(prev_close) & (prev_close > 0) & (
        np.abs(open_ / prev_close - 1.0) > ACTION_GAP)
    action_close = np.isfinite(r) & (np.abs(r) > ACTION_GAP)
    action = action_open | action_close
    # Exclude likely corporate-action/data-error and post-suspension multi-day
    # returns from daily covariance, BVC and residual regressions.
    r = np.where(action_close, np.nan, r)

    raw_good = np.isfinite(raw_turnover) & (raw_turnover >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_ratio = raw_turnover / (volume / shares)
    positive_raw = raw_good & (raw_turnover > 0)
    ratio_med = float(np.nanmedian(raw_ratio[positive_raw])) if positive_raw.any() else np.nan
    raw_med = float(np.median(raw_turnover[positive_raw])) if positive_raw.any() else np.nan
    # Some vendor files use percent for turnover.  Convert only a systematic
    # percent scale (median>1.5 and ratio~100), not isolated >100% observations.
    turnover_percent_scaled = bool(np.isfinite(raw_med) and raw_med > 1.5
                                   and np.isfinite(ratio_med) and 50 <= ratio_med <= 200)
    if turnover_percent_scaled:
        raw_turnover = raw_turnover / 100.0
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_ratio = raw_turnover / (volume / shares)
    raw_good = np.isfinite(raw_turnover) & (raw_turnover >= 0)
    calibration_mask = (raw_good & np.isfinite(raw_ratio) & (raw_ratio > 0)
                        & (raw_turnover <= 1.0) & (volume > 0))
    if calibration_mask.sum() >= 20:
        volume_turnover_scale = float(np.median(raw_ratio[calibration_mask]))
        if not np.isfinite(volume_turnover_scale) or not (0.01 <= volume_turnover_scale <= 100.0):
            volume_turnover_scale = 1.0
    else:
        volume_turnover_scale = 1.0
    inferred_turnover = volume / shares * volume_turnover_scale
    turnover = raw_turnover.copy()
    turnover = np.where(raw_good, turnover, np.nan)
    needs_infer = ~np.isfinite(turnover)
    turnover[needs_infer] = inferred_turnover[needs_infer]
    turnover = np.where(np.isfinite(turnover) & (turnover >= 0), np.clip(turnover, 0.0, 1.0), np.nan)

    # Data-quality diagnostics, deliberately not alpha factors.
    audit: dict[str, float] = {}
    for window in (20, 60, 120):
        lo = t - window + 1
        denom = int(candidate_vwap[lo:t + 1].sum())
        invalid = int(vwap_anomaly[lo:t + 1].sum())
        audit[f"vwap_candidate_days{window}"] = float(denom)
        audit[f"vwap_invalid_days{window}"] = float(invalid)
        put(out, f"vwap_invalid_ratio{window}", invalid / denom if denom else np.nan,
            "数据质量", "amount/volume相对HLC典型价及0910前当日收盘任一不在0.25-4的异常比例；分母为amount与volume均为正的天数。",
            evaluate=False)
    put(out, "turnover_clipped_days120",
        float(np.sum(np.nan_to_num(turnover[t - 119:t + 1], nan=0.0) >= 1.0 - 1e-12)),
        "数据质量", "近120日校准后换手率达到1并被截顶的天数；系统百分数换手会先除以100，缺失值由成交量/股本校准推断。", evaluate=False)
    put(out, "turnover_raw_gt1_days120",
        float(np.sum(np.nan_to_num(original_turnover[t - 119:t + 1], nan=0.0) > 1.0)),
        "数据质量", "近120日输入turnover>1的天数；可能是百分数单位或异常值，不等于最终clip天数。", evaluate=False)
    put(out, "turnover_percent_scaled", float(turnover_percent_scaled),
        "数据质量", "若原始正换手率中位数>1.5且其与成交量/股本之比中位数在50-200，则视为百分数单位并整体除以100。", evaluate=False)
    put(out, "chip_suspect_action_days120", float(action[t - 119:t + 1].sum()),
        "数据质量", "近120日开盘或收盘相对前收出现>35%断层的天数；相应筹码窗口置缺失。", evaluate=False)

    for window in WINDOWS:
        chip_distribution(code, close, typical, cost, turnover, action, t, window, out)

    # Roll implied spread from negative first-order return autocovariance.
    for window in (20, 60):
        lo = t - window + 1
        rr = r[lo:t + 1]
        x, y = rr[:-1], rr[1:]
        pairs = np.isfinite(x) & np.isfinite(y)
        min_pairs = max(8, window // 2)
        if pairs.sum() >= min_pairs:
            xv, yv = x[pairs], y[pairs]
            cov = float(np.sum((xv - xv.mean()) * (yv - yv.mean())) / (len(xv) - 1))
            spread = 2.0 * math.sqrt(max(-cov, 0.0))
        else:
            spread = np.nan
        put(out, f"roll_spread{window}", spread, "微观交易成本/订单流",
            f"近{window}日相邻日收益一阶自协方差cov；Roll价差=2*sqrt(max(-cov,0))，仅保留负自协方差部分，疑似行动日收益剔除。")

    cs = corwin_schultz_pairs(high, low, action)
    const_note = "Corwin-Schultz两日高低价价差，每日负值截0后取窗口均值；剔除异常高低价和行动断层日。"
    for window in (20, 60):
        values = cs[t - window + 1:t + 1]
        values = values[np.isfinite(values)]
        min_days = max(8, window // 2)
        put(out, f"cs_spread{window}", float(values.mean()) if len(values) >= min_days else np.nan,
            "微观交易成本/订单流", const_note + f"近{window}日至少{min_days}个有效两日估计。")

    # BVC/VPIN: normal-CDF signed volume; anomalous VWAP-unit days are excluded.
    r_series = pd.Series(r)
    sigma = r_series.rolling(20, min_periods=12).std(ddof=1).shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = r / sigma
        buy_fraction = ndtr(z)
    signed_daily = 2.0 * buy_fraction - 1.0
    flow_ok = (np.isfinite(volume) & (volume > 0) & np.isfinite(signed_daily)
               & np.isfinite(sigma) & (sigma > 1e-10) & ~vwap_anomaly & ~action)

    for window in (20, 60):
        lo = t - window + 1
        mask = flow_ok[lo:t + 1]
        vv = volume[lo:t + 1][mask]
        ss = signed_daily[lo:t + 1][mask]
        min_days = max(10, window // 2)
        if len(vv) >= min_days and vv.sum() > 0:
            net = float(np.sum(vv * ss) / vv.sum())
            vpin = float(np.sum(vv * np.abs(ss)) / vv.sum())
            mean_abs = float(np.mean(np.abs(ss)))
            mean_signed = float(np.mean(ss))
            if len(ss) >= 8 and np.std(ss[:-1]) > 1e-10 and np.std(ss[1:]) > 1e-10:
                autocorr = float(np.corrcoef(ss[:-1], ss[1:])[0, 1])
            else:
                autocorr = np.nan
        else:
            net = vpin = mean_abs = mean_signed = autocorr = np.nan
        put(out, f"vpin_abs_imbalance{window}", vpin, "微观交易成本/订单流",
            f"近{window}日 BVC: 买量=V*Phi(r/sigma_prev20)，卖量=V*(1-Phi)；sum(V*|2Phi-1|)/sum(V)，为VPIN式绝对失衡近似。VWAP异常日剔除。")
        put(out, f"bvc_mean_abs_imbalance{window}", mean_abs, "微观交易成本/订单流",
            f"近{window}日逐日|买量-卖量|/(买量+卖量)的等权均值。")
        put(out, f"bvc_signed_imbalance{window}", net, "微观交易成本/订单流",
            f"近{window}日 sum(V*(2Phi-1))/sum(V)，总量加权签名失衡。")
        put(out, f"bvc_signed_mean{window}", mean_signed, "微观交易成本/订单流",
            f"近{window}日逐日签名失衡(2Phi-1)的等权均值。")
        put(out, f"bvc_imbalance_autocorr{window}", autocorr, "微观交易成本/订单流",
            f"近{window}日有效交易日BVC签名失衡的lag-1自相关，衡量失衡持续性；至少8对且双方均有方差。")

    historical_st_known = bool(historical_name)
    is_st_signal = bool(historical_st_known and "ST" in historical_name.upper())
    if is_st_signal:
        limit_pct_assumed = 0.05
    elif code.startswith(("30", "68")):
        limit_pct_assumed = 0.20
    else:
        limit_pct_assumed = 0.10
    out["is_st_20260910"] = float(is_st_signal)
    out["st_status_known_20260910"] = float(historical_st_known)
    out["limit_pct_assumed_20260910"] = limit_pct_assumed
    limit_events(code, open_, high, low, close, prev_close, action, t, out, is_st_signal)

    # Share supply: forward-fill only to avoid treating missing vendor rows as changes.
    shares_ff = pd.Series(shares).ffill().to_numpy()
    prev_shares = np.concatenate(([np.nan], shares_ff[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        share_step = shares_ff / prev_shares - 1.0
    share_expand = np.isfinite(share_step) & (share_step > 1e-6)

    for window in (20, 60, 120):
        base_pos = t - window
        base = shares_ff[base_pos] if base_pos >= 0 else np.nan
        current = shares_ff[t]
        change = current / base - 1.0 if np.isfinite(base) and base > 0 and np.isfinite(current) else np.nan
        put(out, f"share_change{window}", change, "股本供给",
            f"当前outstanding_share/{window}个交易日前outstanding_share-1；缺失股本先前向填充。可能是流通股而非总股本，也可能是送转/除权。")

    lo60 = t - 59
    steps60 = share_step[lo60:t + 1]
    expand60 = share_expand[lo60:t + 1]
    observed60 = np.isfinite(share_step[lo60:t + 1])
    if np.isfinite(shares_ff[t]) and observed60.sum() >= 40:
        put(out, "share_expanded60", float(expand60.any()), "股本供给",
            "近60日是否出现(outstanding_share/前一有效股本-1)>1e-6；只表示记录中的股本扩张。")
        put(out, "share_expansion_max_step60",
            float(np.nanmax(np.where(expand60, steps60, np.nan))) if expand60.any() else 0.0,
            "股本供给", "近60日单次股本扩张的最大环比幅度；无扩张记0，缺失不伪造扩张。")
    else:
        put(out, "share_expanded60", np.nan, "股本供给", "近60日股本环比有效观测不足40或当前股本缺失。")
        put(out, "share_expansion_max_step60", np.nan, "股本供给", "近60日股本环比有效观测不足40。")
    change_idx = np.flatnonzero(np.isfinite(share_step) & (np.abs(share_step) > 1e-6))
    recent_idx = change_idx[change_idx >= lo60]
    put(out, "share_change_count60", float(len(recent_idx)) if observed60.sum() >= 40 else np.nan,
        "股本供给", "近60日有效股本环比变化次数（含扩张和收缩）；有效观测不足40为缺失。")
    if np.isfinite(shares_ff[t]) and observed60.sum() >= 40:
        if len(change_idx):
            age60 = float(t - int(change_idx[-1]))
        else:
            age60 = np.nan  # no observed change anywhere in the 250-day panel
        put(out, "share_days_since_change60_censored", age60, "股本供给",
            "面板内最近一次股本变化距信号日交易日数；若整个250日面板均无变化则缺失，另用share_no_change250_censored=1表示右截尾。")
        put(out, "share_no_change250_censored", float(len(change_idx) == 0), "股本供给",
            "250日面板内是否未观察到任何股本变化；1表示最近变化年龄至少覆盖面板历史，不能把真实年龄当作60或0。")
        action_with_change = bool(np.any(action[recent_idx])) if len(recent_idx) else False
        put(out, "share_change_with_action_gap60", float(action_with_change), "股本供给",
            "近60日股本变化日是否同时出现>35%价格断层；用于提示送转/除权或数据错误可能，不据此宣称真实供给扩张。")
    else:
        put(out, "share_days_since_change60_censored", np.nan, "股本供给", "近60日股本有效观测不足。")
        put(out, "share_no_change250_censored", np.nan, "股本供给", "近60日股本有效观测不足，无法判断面板内是否无变化。")
        put(out, "share_change_with_action_gap60", np.nan, "股本供给", "近60日股本有效观测不足。")

    put(out, "share_change252", np.nan, "股本供给",
        "当前股本/截至252个交易日前（目标日约2025-08下旬）最近有效股本-1；从原始CSV只读<=2026-09-10的数据。")
    if np.isfinite(share_record.get("shares_lag252", np.nan)) and np.isfinite(shares_ff[t]):
        out["share_change252"] = float(shares_ff[t] / share_record["shares_lag252"] - 1.0)
    put(out, "share_days_since_last_change", share_record.get("share_days_since_change", np.nan),
        "股本供给", "原始<=信号日历史中最近一次有效股本变化至信号日的全市场交易日数；无可用变化记录则缺失。")
    # Non-alpha audit strings/values.
    out["shares_lag252"] = share_record.get("shares_lag252", np.nan)
    out["share_baseline_date252"] = share_record.get("share_baseline_date252", "")
    out["share_last_change_date"] = share_record.get("share_last_change_date", "")

    residual_delay_factors(r, market, t, out)
    return out, audit


def load_returns(codes: list[str]) -> pd.DataFrame:
    scan = pd.read_csv(SCAN_PATH, dtype={"code": str}, encoding="utf-8-sig")
    scan["code"] = scan["code"].str.zfill(6)
    scan = scan.drop_duplicates("code").set_index("code")

    if not FORWARD_PATH.exists():
        raise FileNotFoundError(f"缺少 {FORWARD_PATH}；请先生成开盘/收盘前瞻收益文件")
    forward = pd.read_csv(FORWARD_PATH, dtype={"code": str}, encoding="utf-8-sig")
    forward["code"] = forward["code"].str.zfill(6)
    forward = forward.drop_duplicates("code").set_index("code")
    required = [
        "raw_ret_0911open_to_last", "raw_ret_0910close_to_last",
        "entry_open_at_limit_approx", "entry_one_word_limit_approx",
        "post_company_action_gap_flag",
    ]
    missing = [c for c in required if c not in forward.columns]
    if missing:
        raise ValueError(f"forward_returns_local.csv 缺少字段: {missing}")

    ret = pd.DataFrame(index=codes)
    ret["ret_close_local"] = pd.to_numeric(scan["local_ret_0910_to_last"], errors="coerce").reindex(codes)
    ret["ret_close_raw_forward"] = pd.to_numeric(forward["raw_ret_0910close_to_last"], errors="coerce").reindex(codes)
    ret["ret_open_raw"] = pd.to_numeric(forward["raw_ret_0911open_to_last"], errors="coerce").reindex(codes)
    for col in ("entry_open_at_limit_approx", "entry_one_word_limit_approx",
                "post_company_action_gap_flag"):
        ret[col] = parse_bool(forward[col].reindex(codes))
    ret["entry_date"] = forward.get("entry_date", pd.Series(index=codes, dtype=str)).reindex(codes).fillna("")
    ret["entry_open_gap"] = pd.to_numeric(forward.get("entry_open_gap", pd.Series(index=codes)), errors="coerce").reindex(codes)
    ret["open_blocked_approx"] = ret["entry_open_at_limit_approx"] | ret["entry_one_word_limit_approx"]
    ret["open_executable_approx"] = ret["ret_open_raw"].notna() & ~ret["open_blocked_approx"]

    if VERIFIED_PATH.exists():
        verified = pd.read_csv(VERIFIED_PATH, dtype={"code": str}, encoding="utf-8-sig")
        verified["code"] = verified["code"].str.zfill(6)
        verified = verified.drop_duplicates("code").set_index("code")
        ret["ret_open_qfq_verified"] = pd.to_numeric(
            verified["qfq_ret_0911open_to_1210"], errors="coerce").reindex(codes)
    else:
        ret["ret_open_qfq_verified"] = np.nan
    return ret


def spearman(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    frame = pd.concat([x, y], axis=1).dropna()
    n = len(frame)
    if n < 30:
        return np.nan, n
    xr = frame.iloc[:, 0].rank(method="average").to_numpy()
    yr = frame.iloc[:, 1].rank(method="average").to_numpy()
    if np.std(xr) <= 1e-12 or np.std(yr) <= 1e-12:
        return np.nan, n
    return float(np.corrcoef(xr, yr)[0, 1]), n


def return_stats(codes: list[str], returns: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(returns.reindex(codes), errors="coerce").dropna()
    if len(values):
        array = values.to_numpy(dtype=float)
        return {
            "n": int(len(array)),
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "win_rate": float(np.mean(array > 0)),
        }
    return {"n": 0, "mean": np.nan, "median": np.nan, "win_rate": np.nan}


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def read_share_records(codes: list[str], calendar: pd.DatetimeIndex,
                       target: pd.Timestamp, workers: int) -> dict[str, dict[str, Any]]:
    signal_pos = int(calendar.get_loc(SIGNAL))
    records: dict[str, dict[str, Any]] = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(asof_share_record, code, target, calendar, signal_pos): code
                   for code in codes}
        for i, future in enumerate(as_completed(futures), 1):
            code = futures[future]
            try:
                records[code] = future.result()
            except Exception:
                records[code] = {}
            if i % 500 == 0:
                print(f"share history {i}/{len(codes)} elapsed={time.time()-started:.1f}s", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8, help="raw share-history reader workers")
    parser.add_argument("--limit", type=int, default=0, help="debug: limit eligible codes; outputs are partial")
    args = parser.parse_args()
    started = time.time()
    DISCOVERY.mkdir(parents=True, exist_ok=True)

    panels = pd.read_pickle(PANELS_PATH)
    close_panel = panels["close"]
    calendar = pd.DatetimeIndex(close_panel.index)
    if calendar[-1] != SIGNAL:
        raise ValueError(f"面板最后日期为{calendar[-1]}，不是{SIGNAL}")

    eligible_frame = pd.read_csv(ELIGIBLE_PATH, dtype={"code": str}, encoding="utf-8-sig")
    eligible_frame["code"] = eligible_frame["code"].str.zfill(6)
    eligible_frame = eligible_frame.drop_duplicates("code").set_index("code")
    eligible_mask = eligible_frame["eligible"].fillna(False).astype(bool)
    codes = eligible_frame.index[eligible_mask].tolist()
    if args.limit > 0:
        codes = codes[:args.limit]
    print(f"eligible={len(codes)} panel={close_panel.shape} signal={calendar[-1].date()}", flush=True)
    if not args.limit and len(codes) != 4989:
        print(f"WARNING: expected 4989 eligible codes, got {len(codes)}", flush=True)

    # Calendar for 252 sessions comes from the existing index, strictly <= signal.
    index_dates = pd.read_csv(MARKET_INDEX_PATH, parse_dates=["date"])["date"]
    full_calendar = pd.DatetimeIndex(index_dates.loc[index_dates <= SIGNAL]).drop_duplicates().sort_values()
    full_calendar = full_calendar.union(calendar).sort_values()
    if len(full_calendar) < 253:
        raise ValueError("交易日历不足以定位252个交易日前")
    target_252 = full_calendar[-253]
    print(f"252-session target={target_252.date()}", flush=True)
    share_records = read_share_records(codes, full_calendar, target_252, args.workers)

    # Equal-weight market return from all panel stocks.  Only adjacent actual
    # closes count; a first print after suspension is not a one-day market return.
    close_all = clean_positive(close_panel.to_numpy(dtype=float))
    close_df = pd.DataFrame(close_all, index=close_panel.index, columns=close_panel.columns)
    previous_actual = close_df.shift(1)
    returns_all = close_df / previous_actual - 1.0
    returns_all = returns_all.where(close_df.notna() & previous_actual.notna())
    returns_all = returns_all.where(returns_all.abs() <= ACTION_GAP)
    market = returns_all.mean(axis=1, skipna=True).to_numpy(dtype=float)
    market_count = returns_all.notna().sum(axis=1).to_numpy()
    market[market_count < 100] = np.nan
    print(f"market equal-weight mean last60={np.nanmean(market[-60:]):.6f}", flush=True)

    historical_names = pd.Series("", index=codes, dtype=str)
    if HISTORICAL_NAMES_PATH.exists():
        ref = pd.read_csv(HISTORICAL_NAMES_PATH, dtype=str, encoding="utf-8-sig")
        code_col = "code" if "code" in ref.columns else ref.columns[0]
        name_col = "code_name" if "code_name" in ref.columns else "name"
        raw_ref_code = ref[code_col].astype(str)
        ref_code = raw_ref_code.str.extract(r"(\d{6})$", expand=False)
        ref_prefix = raw_ref_code.str.extract(r"^([a-zA-Z]+)\.", expand=False).str.lower()
        # Six-digit codes overlap across exchanges (e.g. sh.000001 index and
        # sz.000001 stock).  Never collapse them by suffix alone.
        expected_prefix = pd.Series(
            np.where(ref_code.str.startswith(("60", "68")), "sh",
                     np.where(ref_code.str.startswith(("00", "30")), "sz", "")),
            index=ref.index)
        ref = ref.assign(_code=ref_code, _prefix=ref_prefix)
        ref = ref.dropna(subset=["_code"])
        ref = ref.loc[(expected_prefix != "") & (ref["_prefix"] == expected_prefix)]
        ref = ref.drop_duplicates("_code")
        name_map = ref.set_index("_code")[name_col].fillna("").astype(str)
        historical_names = name_map.reindex(codes).fillna("")
        print(f"historical 20260910 names matched={(historical_names != '').sum()}/{len(codes)} "
              f"ST={historical_names.str.upper().str.contains('ST').sum()}", flush=True)
    else:
        print(f"WARNING: historical names missing: {HISTORICAL_NAMES_PATH}", flush=True)

    field_names = ("open", "high", "low", "close", "volume", "amount",
                   "outstanding_share", "turnover")
    rows: dict[str, dict[str, Any]] = {}
    totals = {"vwap_candidate_days120": 0.0, "vwap_invalid_days120": 0.0}
    compute_started = time.time()
    for i, code in enumerate(codes, 1):
        arrays = {}
        for field in field_names:
            if field in panels and code in panels[field].columns:
                arrays[field] = panels[field][code].reindex(calendar).to_numpy(dtype=float)
            else:
                arrays[field] = np.full(len(calendar), np.nan)
        try:
            values, audit = compute_stock(code, arrays, market, share_records.get(code, {}),
                                          str(historical_names.get(code, "")))
        except Exception as exc:
            values = {name: np.nan for name in FACTOR_ORDER}
            values["_compute_error"] = str(exc)
            audit = {}
        rows[code] = values
        for key in totals:
            totals[key] += audit.get(key, 0.0)
        if i % 500 == 0 or i == len(codes):
            print(f"computed {i}/{len(codes)} elapsed={time.time()-compute_started:.1f}s", flush=True)

    values_frame = pd.DataFrame.from_dict(rows, orient="index")
    values_frame.index.name = "code"
    for name in FACTOR_ORDER:
        if name not in values_frame:
            values_frame[name] = np.nan
    returns = load_returns(codes)
    names = eligible_frame["name_current_not_pit"].reindex(codes).fillna("") if "name_current_not_pit" in eligible_frame else pd.Series("", index=codes)

    signal = values_frame.copy()
    signal.insert(0, "champion_future_expost", [c in CHAMPIONS for c in signal.index])
    signal.insert(0, "name_historical_20260910", historical_names)
    signal.insert(0, "name_current_not_pit", names)
    for col in returns.columns:
        signal[col] = returns[col]
    signal["eligible"] = True
    signal.index.name = "code"

    # IC and coverage use the eligible cross-section only.
    ic_rows: dict[str, dict[str, Any]] = {}
    for factor in FACTOR_ORDER:
        x = pd.to_numeric(signal[factor], errors="coerce")
        ic_open, n_open = spearman(x, signal["ret_open_raw"])
        executable_x = x.where(signal["open_executable_approx"])
        ic_exec, n_exec = spearman(executable_x, signal["ret_open_raw"])
        ic_close, n_close = spearman(x, signal["ret_close_local"])
        ic_qfq, n_qfq = spearman(x, signal["ret_open_qfq_verified"])
        ic_rows[factor] = {
            "coverage": float(x.notna().mean()),
            "n_valid": int(x.notna().sum()),
            "ic_spearman": ic_open,
            "ic_spearman_open": ic_open,
            "ic_spearman_open_exec": ic_exec,
            "ic_spearman_close": ic_close,
            "ic_spearman_qfq_aux": ic_qfq,
            "ic_n_open": n_open,
            "ic_n_open_exec": n_exec,
            "ic_n_close": n_close,
            "ic_n_qfq_aux": n_qfq,
        }

    screen_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    ranks_raw = signal[FACTOR_ORDER].rank(pct=True, method="average")

    for factor in FACTOR_ORDER:
        values = pd.to_numeric(signal[factor], errors="coerce")
        valid_codes = values.dropna().index.tolist()
        for direction in (1, -1):
            ordered = sorted(valid_codes, key=lambda c: (-direction * float(values[c]), c))
            for n in TOP_NS:
                if len(ordered) < n:
                    continue
                top = ordered[:n]
                scores = {c: direction * float(values[c]) for c in top}
                cutoff_score = scores[top[-1]]
                all_valid_scores = direction * values.dropna()
                cutoff_tie_n = int((all_valid_scores.to_numpy(dtype=float) == cutoff_score).sum())

                open_all = return_stats(top, signal["ret_open_raw"])
                close_all = return_stats(top, signal["ret_close_local"])
                qfq_all = return_stats(top, signal["ret_open_qfq_verified"])
                blocked = [c for c in top if bool(signal.loc[c, "open_blocked_approx"])]
                missing_open = [c for c in top if pd.isna(signal.loc[c, "ret_open_raw"])]
                open_return_codes = [c for c in top if pd.notna(signal.loc[c, "ret_open_raw"])]
                open_exec_codes = [c for c in top if bool(signal.loc[c, "open_executable_approx"])]
                local_return_codes = [c for c in top if pd.notna(signal.loc[c, "ret_close_local"])]
                open_exec = return_stats(open_exec_codes, signal["ret_open_raw"])
                champions = [c for c in top if c in CHAMPIONS]
                champions_with_open = [c for c in champions if pd.notna(signal.loc[c, "ret_open_raw"])]
                champions_exec = [c for c in champions if bool(signal.loc[c, "open_executable_approx"])]
                blocked_stats = return_stats(blocked, signal["ret_open_raw"])

                row = {
                    "factor": factor,
                    "category": DEFINITIONS[factor]["category"],
                    "definition": DEFINITIONS[factor]["definition"],
                    "direction": direction,
                    "direction_label": "high_raw" if direction == 1 else "low_raw",
                    "top_n": n,
                    **ic_rows[factor],
                    "directed_ic_open": direction * ic_rows[factor]["ic_spearman_open"]
                        if np.isfinite(ic_rows[factor]["ic_spearman_open"]) else np.nan,
                    "directed_ic_open_exec": direction * ic_rows[factor]["ic_spearman_open_exec"]
                        if np.isfinite(ic_rows[factor]["ic_spearman_open_exec"]) else np.nan,
                    "n_selected": n,
                    "open_n": open_all["n"],
                    "open_mean_return": open_all["mean"],
                    "open_median_return": open_all["median"],
                    "open_win_rate": open_all["win_rate"],
                    "open_exec_n": open_exec["n"],
                    "open_exec_mean_return": open_exec["mean"],
                    "open_exec_median_return": open_exec["median"],
                    "open_exec_win_rate": open_exec["win_rate"],
                    "open_blocked_n": len(blocked),
                    "open_blocked_mean_return_not_executable": blocked_stats["mean"],
                    "open_missing_n": len(missing_open),
                    "local_n": close_all["n"],
                    "local_mean_return": close_all["mean"],
                    "local_median_return": close_all["median"],
                    "local_win_rate": close_all["win_rate"],
                    "qfq_aux_n": qfq_all["n"],
                    "qfq_aux_open_mean_return": qfq_all["mean"],
                    "qfq_aux_open_median_return": qfq_all["median"],
                    "qfq_aux_open_win_rate": qfq_all["win_rate"],
                    "champion_hits": len(champions),
                    "champion_hit_codes": ",".join(champions),
                    "champion_hits_with_open_return": len(champions_with_open),
                    "champion_hits_executable": len(champions_exec),
                    "top_codes": ",".join(top),
                    "open_return_codes": ",".join(open_return_codes),
                    "open_exec_codes": ",".join(open_exec_codes),
                    "local_return_codes": ",".join(local_return_codes),
                    "blocked_open_codes": ",".join(blocked),
                    "missing_open_codes": ",".join(missing_open),
                    "cutoff_directed_score": cutoff_score,
                    "cutoff_tie_n_eligible": cutoff_tie_n,
                    "tie_warning": cutoff_tie_n > n,
                }
                screen_rows.append(row)

                for rank, code in enumerate(top, 1):
                    selection_rows.append({
                        "factor": factor,
                        "direction": direction,
                        "direction_label": row["direction_label"],
                        "top_n": n,
                        "rank": rank,
                        "code": code,
                        "name_current_not_pit": signal.loc[code, "name_current_not_pit"],
                        "name_historical_20260910": signal.loc[code, "name_historical_20260910"],
                        "is_st_20260910": signal.loc[code, "is_st_20260910"],
                        "raw_factor_value": float(values[code]),
                        "raw_percentile_high": float(ranks_raw.loc[code, factor]),
                        "directed_score": scores[code],
                        "champion_future_expost": code in CHAMPIONS,
                        "ret_open_raw": signal.loc[code, "ret_open_raw"],
                        "ret_close_local": signal.loc[code, "ret_close_local"],
                        "ret_open_qfq_verified": signal.loc[code, "ret_open_qfq_verified"],
                        "entry_date": signal.loc[code, "entry_date"],
                        "entry_open_gap": signal.loc[code, "entry_open_gap"],
                        "entry_open_at_limit_approx": signal.loc[code, "entry_open_at_limit_approx"],
                        "entry_one_word_limit_approx": signal.loc[code, "entry_one_word_limit_approx"],
                        "open_blocked_approx": signal.loc[code, "open_blocked_approx"],
                        "open_executable_approx": signal.loc[code, "open_executable_approx"],
                        "post_company_action_gap_flag": signal.loc[code, "post_company_action_gap_flag"],
                    })

    screen = pd.DataFrame(screen_rows)
    if not screen.empty:
        screen = screen.sort_values(
            ["open_mean_return", "open_n", "champion_hits", "factor", "direction", "top_n"],
            ascending=[False, False, False, True, True, True], na_position="last")
        screen["search_rank_open_all"] = np.arange(1, len(screen) + 1)
        screen = screen.sort_values(
            ["open_exec_mean_return", "open_exec_n", "champion_hits", "factor", "direction", "top_n"],
            ascending=[False, False, False, True, True, True], na_position="last")
        screen["search_rank_open_executable"] = np.arange(1, len(screen) + 1)
        screen["search_rank_open"] = screen["search_rank_open_executable"]
        screen = screen.sort_values(["factor", "direction", "top_n"])
    selections = pd.DataFrame(selection_rows)

    champion_rows = []
    for code in CHAMPIONS:
        if code not in signal.index:
            continue
        for factor in FACTOR_ORDER:
            champion_rows.append({
                "code": code,
                "name_current_not_pit": signal.loc[code, "name_current_not_pit"],
                "name_historical_20260910": signal.loc[code, "name_historical_20260910"],
                "is_st_20260910": signal.loc[code, "is_st_20260910"],
                "limit_pct_assumed_20260910": signal.loc[code, "limit_pct_assumed_20260910"],
                "factor": factor,
                "category": DEFINITIONS[factor]["category"],
                "value": signal.loc[code, factor],
                "percentile_high_raw": ranks_raw.loc[code, factor],
                "rank_high_raw": int(signal[factor].rank(ascending=False, method="min").loc[code])
                    if pd.notna(signal.loc[code, factor]) else np.nan,
                "ret_open_raw": signal.loc[code, "ret_open_raw"],
                "ret_close_local": signal.loc[code, "ret_close_local"],
                "open_blocked_approx": signal.loc[code, "open_blocked_approx"],
            })
    champions_frame = pd.DataFrame(champion_rows)

    definitions_frame = pd.DataFrame([
        {"factor": name, **DEFINITIONS[name], "evaluated_as_alpha": name in FACTOR_ORDER}
        for name in DEFINITIONS
    ])

    # Write only internal_* result files (plus the explicitly requested forward file
    # is read/reused, never rewritten here).
    signal.reset_index().to_csv(DISCOVERY / "internal_signal.csv", index=False,
                                encoding="utf-8-sig", float_format="%.10g")
    screen.to_csv(DISCOVERY / "internal_factor_screen.csv", index=False,
                  encoding="utf-8-sig", float_format="%.10g")
    selections.to_csv(DISCOVERY / "internal_top_selections.csv", index=False,
                      encoding="utf-8-sig", float_format="%.10g")
    champions_frame.to_csv(DISCOVERY / "internal_champion_values.csv", index=False,
                           encoding="utf-8-sig", float_format="%.10g")
    definitions_frame.to_csv(DISCOVERY / "internal_factor_dictionary.csv", index=False,
                             encoding="utf-8-sig")

    # Compact, evidence-bounded summary and best lists.
    valid_open = screen.dropna(subset=["open_mean_return"]).copy() if not screen.empty else pd.DataFrame()
    best_open = valid_open.sort_values(
        ["open_mean_return", "open_n"], ascending=[False, False]).head(30)
    executable = valid_open[valid_open["open_exec_n"] > 0].copy()
    best_executable = executable.sort_values(
        ["open_exec_mean_return", "open_exec_n"], ascending=[False, False]).head(30)
    best_close = screen.dropna(subset=["local_mean_return"]).sort_values(
        ["local_mean_return", "local_n"], ascending=[False, False]).head(20)
    best_n50 = screen[(screen["top_n"] == 50) & screen["open_exec_mean_return"].notna()].sort_values(
        ["open_exec_mean_return", "open_exec_n"], ascending=[False, False]).head(30)
    non_tied_all = executable[~executable["tie_warning"].fillna(False).astype(bool)]
    best_executable_non_tied = non_tied_all.sort_values(
        ["open_exec_mean_return", "open_exec_n"], ascending=[False, False]).head(30)
    champion_hits = screen[screen["champion_hits"] > 0].sort_values(
        ["champion_hits", "top_n", "open_mean_return"], ascending=[False, True, False]).head(30)
    ic_table = screen.drop_duplicates("factor").copy()
    ic_table["abs_ic_open"] = ic_table["ic_spearman_open"].abs()
    strongest_ic = (ic_table.sort_values("abs_ic_open", ascending=False)
                    .groupby("category", sort=False).head(5))

    def slim_records(frame: pd.DataFrame, kind: str) -> list[dict[str, Any]]:
        cols = ["factor", "category", "direction", "top_n", "coverage", "n_selected",
                "open_n", "open_mean_return", "open_median_return", "open_win_rate",
                "open_exec_n", "open_exec_mean_return", "open_blocked_n",
                "local_n", "local_mean_return", "local_median_return", "local_win_rate",
                "qfq_aux_n", "qfq_aux_open_mean_return", "champion_hits",
                "champion_hit_codes", "cutoff_tie_n_eligible", "tie_warning", "top_codes"]
        if kind == "executable":
            cols = [c for c in cols if c not in ("open_mean_return",)] + ["open_mean_return"]
        cols = [c for c in cols if c in frame.columns]
        return frame[cols].to_dict("records")

    champ_return = signal.loc[[c for c in CHAMPIONS if c in signal.index], [
        "name_current_not_pit", "name_historical_20260910", "is_st_20260910",
        "limit_pct_assumed_20260910", "ret_open_raw", "ret_close_local", "ret_open_qfq_verified",
        "entry_open_at_limit_approx", "entry_one_word_limit_approx", "open_executable_approx",
        "post_company_action_gap_flag"]]
    vwap120 = pd.to_numeric(signal["vwap_invalid_ratio120"], errors="coerce")
    summary = {
        "study": "internal_new_factors_chip_microstructure_limit_share_residual",
        "signal_date": str(calendar[-1].date()),
        "labels": {
            "primary": "raw_ret_0911open_to_last from forward_returns_local.csv; local last date mostly 2026-12-08; main screen rank uses open_exec_mean_return",
            "open_all_vs_executable": "open_mean_return includes every TopN code with an open label, including blocked opens; open_exec_mean_return excludes approximate open-limit/one-word blocks but may have fewer than N actual returns",
            "close": "stock_local_scan.local_ret_0910_to_last (0910 close to local last), also reported as local_mean_return/median/win_rate",
            "qfq_aux": "stock_top_verified.qfq_ret_0911open_to_1210, only verified subset",
            "execution": "open_blocked_approx=open at approximate limit-up or one-word limit; executable stats exclude these and missing open returns; no fees/slippage",
            "warning": "raw unadjusted forward returns can be distorted by post-signal corporate actions; post_company_action_gap_flag is retained",
        },
        "universe": {
            "panel_codes": int(close_panel.shape[1]),
            "eligible_requested": 4989,
            "eligible_computed": len(codes),
            "limit_debug": args.limit,
            "champions_in_universe": [c for c in CHAMPIONS if c in signal.index],
        },
        "counts": {
            "alpha_factors": len(FACTOR_ORDER),
            "screen_rows": len(screen),
            "selection_rows": len(selections),
            "champion_value_rows": len(champions_frame),
        },
        "cross_section_baseline": {
            "open_mean_return": float(signal["ret_open_raw"].mean()),
            "open_median_return": float(signal["ret_open_raw"].median()),
            "open_win_rate": float((signal["ret_open_raw"] > 0).mean()),
            "open_exec_mean_return": float(signal.loc[signal["open_executable_approx"], "ret_open_raw"].mean()),
            "close_mean_return": float(signal["ret_close_local"].mean()),
            "close_median_return": float(signal["ret_close_local"].median()),
            "close_win_rate": float((signal["ret_close_local"] > 0).mean()),
            "note": "Same eligible universe and local endpoints; not an investable index and no costs.",
        },
        "return_coverage": {
            "open_n": int(signal["ret_open_raw"].notna().sum()),
            "close_n": int(signal["ret_close_local"].notna().sum()),
            "qfq_aux_n": int(signal["ret_open_qfq_verified"].notna().sum()),
            "open_blocked_n": int(signal["open_blocked_approx"].sum()),
            "open_executable_approx_n": int(signal["open_executable_approx"].sum()),
            "post_action_gap_n": int(signal["post_company_action_gap_flag"].sum()),
        },
        "vwap_audit": {
            "window": 120,
            "candidate_days": int(totals["vwap_candidate_days120"]),
            "invalid_days": int(totals["vwap_invalid_days120"]),
            "invalid_ratio_pooled": totals["vwap_invalid_days120"] / totals["vwap_candidate_days120"]
                if totals["vwap_candidate_days120"] else None,
            "per_stock_median_invalid_ratio": float(vwap120.median()) if vwap120.notna().any() else None,
            "stocks_invalid_ratio_gt_0_05": int((vwap120 > 0.05).sum()),
            "stocks_invalid_ratio_gt_0_20": int((vwap120 > 0.20).sum()),
            "rule": "VWAP/typical and VWAP/close must both be in [0.25,4]; invalid cost days use HLC typical, and invalid BVC/VPIN days are excluded",
        },
        "limit_event_audit": {
            "name_source": "external_reference_20260910.csv code_name, historical as of 2026-09-10",
            "historical_name_coverage": float((historical_names != "").mean()),
            "st_count_20260910": int(historical_names.str.upper().str.contains("ST").sum()),
            "rule": "0910 historical name containing ST =>5%; 30/68 non-ST=>20%; all others=>10%.",
            "warning": "Only the 2026-09-10 ST snapshot is available; ST status changes during the preceding 60/120 days are not PIT-reconstructed, so historical limit-up, consecutive-board and broken-board events remain approximate. Missing historical name is recorded as unknown and uses the board baseline, not evidence of non-ST status.",
        },
        "share_audit": {
            "target_252_session_date": str(target_252.date()),
            "share252_coverage": float(signal["share_change252"].notna().mean()),
            "share_history_read_ok_n": int(signal["shares_lag252"].notna().sum()),
            "likely_float_not_total": True,
            "warning": "outstanding_share may be float shares; changes can reflect lockup expiry, placements, bonus issues, splits or vendor revisions, not only net supply",
        },
        "definitions": DEFINITIONS,
        "strongest_abs_ic_by_category": strongest_ic[[
            "factor", "category", "coverage", "ic_spearman_open",
            "ic_spearman_open_exec", "ic_spearman_close", "ic_n_open"]].to_dict("records"),
        "best_open_topn_in_sample": slim_records(best_open, "open"),
        "best_all_executable_open_topn_in_sample": slim_records(best_executable, "executable"),
        "best_non_tied_executable_open_topn_in_sample": slim_records(best_executable_non_tied, "executable"),
        "best_top50_executable_open_in_sample": slim_records(best_n50, "executable"),
        "best_close_topn_in_sample": slim_records(best_close, "close"),
        "top_champion_recall_rows": slim_records(champion_hits, "champions"),
        "champion_returns": jsonable(champ_return.to_dict("index")),
        "interpretation_limits": [
            "Single cross-section and same data used to search both directions and all N; maximum top-group returns are selected in-sample and not replicable performance estimates.",
            "Zero-inflated event factors produce large tied low-raw groups; code-order tie breaking is only deterministic and those groups have no economic ordering.",
            "Only the 2026-09-10 historical-name/ST snapshot is modeled; ST changes during the prior 60/120 days are unavailable, so event history is approximate. Current names are display-only and never determine thresholds.",
            "Daily OHLC cannot identify actual intraday limit-open counts, order submissions, VPIN buckets or true effective spreads.",
            "Unadjusted raw prices and share series retain corporate-action risk; >35% gap detection is a coarse flag, not a complete adjustment audit.",
            "Most local labels end 2026-12-08, while qfq verified labels through 2026-12-10 cover only a selected subset.",
            "No transaction costs, slippage, limit-up fill probability or capacity analysis; open_executable_approx is not a tradable return guarantee.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (DISCOVERY / "internal_summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] factors={len(FACTOR_ORDER)} screen={len(screen)} selections={len(selections)} "
          f"elapsed={time.time()-started:.1f}s", flush=True)
    if not best_open.empty:
        cols = ["factor", "direction", "top_n", "open_n", "open_mean_return",
                "open_exec_n", "open_exec_mean_return", "open_blocked_n",
                "local_mean_return", "champion_hits", "top_codes"]
        print(best_open.head(15)[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
