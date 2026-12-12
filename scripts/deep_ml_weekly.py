"""Frozen, point-in-time weekly ML research for the 2026-09-10 universe.

Features are cross-sectional ranks of daily open/close/amount characteristics.
The model is trained once on labels whose exit date is strictly before
2026-09-10.  Test-period outcomes never affect parameters, feature selection,
or later training.  Local prices are unadjusted; externally verified returns
are kept separate and missing outcomes are never converted to zero.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
HIST_PATH = ROOT / "artifacts/three_month_double/stock_weekly_histories.pkl"
PANEL_PATH = ROOT / "artifacts/deep_factor_discovery/signal_panels.pkl"
VERIFIED_PATH = ROOT / "artifacts/three_month_double/stock_top_verified.csv"
TENCENT_DAILY_PATH = ROOT / "artifacts/three_month_double/stock_tencent_daily.csv"
CACHE_PATH = ROOT / "artifacts/three_month_double/stock_tencent_cache.json"
SCAN_PATH = ROOT / "artifacts/three_month_double/stock_local_scan.csv"
CALENDAR_PATH = ROOT / "artifacts/theme_factor_backtest/external/market_index.csv"
OUT = ROOT / "artifacts/deep_factor_discovery"

TEST_START = pd.Timestamp("2026-09-10")
TRAIN_EXIT_CUTOFF = pd.Timestamp("2026-09-10")  # strict: exit < cutoff
TRAIN_SIGNAL_START = pd.Timestamp("2025-12-01")
CALENDAR_START = pd.Timestamp("2025-09-01")
DATA_END = pd.Timestamp("2026-12-10")
MIN_AMOUNT20 = 20_000_000.0
MIN_SIGNAL_COVERAGE = 500
JUMP_THRESHOLD = 0.35
TOP_NS = (1, 3, 5, 20)
DOUBLES = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
# Conservative approximate full-turnover cost: buy 8.1bp + sell 13.1bp.
ROUND_TRIP_COST = 0.00212

MODEL_PARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.05,
    "max_iter": 250,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "l2_regularization": 5.0,
    "early_stopping": False,
    "random_state": 20261211,
}

FEATURES = [
    "ret_1d", "mom_3d", "mom_5d", "mom_10d", "mom_20d", "mom_60d",
    "mom_20d_skip5", "mom_60d_skip20",
    "ma5_dev", "ma10_dev", "ma20_dev", "ma60_dev",
    "close_pos20", "close_pos60", "path_eff20", "path_eff60",
    "vol20", "vol60", "downside_vol20", "downside_vol60",
    "skew20", "skew60", "max_ret20", "max_ret60", "up_day_ratio20",
    "abs_overnight_mean20", "amount_log20", "amount_ratio1_20",
    "amount_ratio5_20", "amount_ratio5_60", "amount_change5",
    "amount_cv20", "amount_hhi20", "amount_hhi60", "amihud20",
    "overnight_mean5", "overnight_mean20", "intraday_mean5",
    "intraday_mean20", "ret_amount_corr20",
]

FEATURE_DEFINITIONS = {
    "ret_1d": "close/ffill(close,30).shift(1)-1",
    "mom_3d": "close_c/close_c.shift(3)-1; close_c=close.ffill(30)",
    "mom_5d": "close_c/close_c.shift(5)-1",
    "mom_10d": "close_c/close_c.shift(10)-1",
    "mom_20d": "close_c/close_c.shift(20)-1",
    "mom_60d": "close_c/close_c.shift(60)-1",
    "mom_20d_skip5": "close_c.shift(5)/close_c.shift(25)-1",
    "mom_60d_skip20": "close_c.shift(20)/close_c.shift(80)-1",
    "ma5_dev": "close_c/MA5-1",
    "ma10_dev": "close_c/MA10-1",
    "ma20_dev": "close_c/MA20-1",
    "ma60_dev": "close_c/MA60-1",
    "close_pos20": "(close-min(close_c,20))/(max(close_c,20)-min(close_c,20))",
    "close_pos60": "(close-min(close_c,60))/(max(close_c,60)-min(close_c,60))",
    "path_eff20": "abs(mom20)/sum(abs(daily_ret),20)",
    "path_eff60": "abs(mom60)/sum(abs(daily_ret),60)",
    "vol20": "std(daily_ret,20,ddof=0)",
    "vol60": "std(daily_ret,60,ddof=0)",
    "downside_vol20": "sqrt(mean(min(daily_ret,0)^2,20))",
    "downside_vol60": "sqrt(mean(min(daily_ret,0)^2,60))",
    "skew20": "skew(daily_ret,20)",
    "skew60": "skew(daily_ret,60)",
    "max_ret20": "max(daily_ret,20)",
    "max_ret60": "max(daily_ret,60)",
    "up_day_ratio20": "mean(daily_ret>0,20), missing returns excluded",
    "abs_overnight_mean20": "mean(abs(open/prev_close_c-1),20)",
    "amount_log20": "log(mean(amount,20))",
    "amount_ratio1_20": "amount/mean(amount,20)",
    "amount_ratio5_20": "mean(amount,5)/mean(amount,20)",
    "amount_ratio5_60": "mean(amount,5)/mean(amount,60)",
    "amount_change5": "mean(amount,5)/mean(amount,5).shift(5)-1",
    "amount_cv20": "std(amount,20)/mean(amount,20)",
    "amount_hhi20": "sum(amount^2,20)/sum(amount,20)^2",
    "amount_hhi60": "sum(amount^2,60)/sum(amount,60)^2",
    "amihud20": "mean(abs(daily_ret)/amount,20)*1e8",
    "overnight_mean5": "mean(open/prev_close_c-1,5)",
    "overnight_mean20": "mean(open/prev_close_c-1,20)",
    "intraday_mean5": "mean(close/open-1,5)",
    "intraday_mean20": "mean(close/open-1,20)",
    "ret_amount_corr20": "rolling corr(daily_ret,amount,20)",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize_code(value: Any) -> str:
    text = str(value).strip().lower()
    if "." in text:
        text = text.split(".")[0]
    if text.startswith(("sh", "sz", "bj")):
        text = text[2:]
    return text.zfill(6)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            (k.strftime("%Y-%m-%d") if isinstance(k, pd.Timestamp) else str(k)): json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return None
    except (TypeError, ValueError):
        pass
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def load_calendar() -> pd.DatetimeIndex:
    frame = pd.read_csv(CALENDAR_PATH, usecols=["date"], dtype={"date": str})
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], errors="coerce").dropna())
    # The index cache ends on 12/04; these sessions were separately verified
    # by the parent research task and are present in some local stock files.
    dates = dates.union(pd.to_datetime([
        "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10",
    ]))
    calendar = pd.DatetimeIndex(sorted(dates.unique()))
    return calendar[(calendar >= CALENDAR_START) & (calendar <= DATA_END) &
                    (calendar.weekday < 5)]


def load_market_panels(calendar: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    log("loading 2025 signal panel and 2026 weekly histories")
    base = pd.read_pickle(PANEL_PATH)
    fields = ("open", "close", "amount")
    base_panels: dict[str, pd.DataFrame] = {}
    for field in fields:
        panel = base[field].copy()
        panel.columns = [normalize_code(c) for c in panel.columns]
        panel = panel.loc[:, ~panel.columns.duplicated(keep="last")]
        panel.index = pd.to_datetime(panel.index)
        panel = panel[~panel.index.duplicated(keep="last")].sort_index()
        base_panels[field] = panel.reindex(calendar)

    histories = pd.read_pickle(HIST_PATH)
    per_field: dict[str, dict[str, pd.Series]] = {f: {} for f in fields}
    noncalendar_rows = 0
    duplicate_rows = 0
    for raw_code, frame in histories.items():
        code = normalize_code(raw_code)
        index = pd.to_datetime(frame.index, errors="coerce")
        valid_index = index.notna()
        if not valid_index.all():
            frame = frame.loc[valid_index].copy()
            index = index[valid_index]
        noncalendar_rows += int((~index.isin(calendar)).sum())
        duplicate_rows += int(index.duplicated().sum())
        for field in fields:
            if field not in frame.columns:
                continue
            values = pd.to_numeric(frame[field], errors="coerce")
            series = pd.Series(values.to_numpy(), index=index, name=field)
            series = series[~series.index.duplicated(keep="last")].sort_index()
            per_field[field][code] = series

    panels: dict[str, pd.DataFrame] = {}
    for field in fields:
        hist_panel = pd.DataFrame(per_field[field]).sort_index().reindex(calendar)
        combined = hist_panel.combine_first(base_panels[field])
        combined = combined.reindex(index=calendar, columns=sorted(combined.columns))
        if not combined.index.equals(calendar):
            raise AssertionError(f"{field} index alignment failed: {combined.index[:3]}")
        if field == "close" and int(combined.loc[TEST_START].notna().sum()) < MIN_SIGNAL_COVERAGE:
            raise AssertionError("09/10 cross-section coverage failed after panel alignment")
        combined = combined.replace([np.inf, -np.inf], np.nan)
        if field in ("open", "close"):
            combined = combined.where(combined > 0)
        else:
            combined = combined.where(combined >= 0)
        panels[field] = combined
    meta = {
        "hist_codes": len(histories),
        "union_codes": len(panels["close"].columns),
        "weekend_or_noncalendar_hist_rows_removed": noncalendar_rows,
        "duplicate_hist_rows_removed": duplicate_rows,
        "panel_actual_start": str(base_panels["close"].dropna(how="all").index.min().date()),
        "panel_actual_end": str(base_panels["close"].dropna(how="all").index.max().date()),
    }
    log(f"panels ready: {panels['close'].shape}; {meta}")
    return panels, meta


def compute_feature_panels(panels: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    log("computing point-in-time daily features")
    open_ = panels["open"]
    close = panels["close"]
    amount = panels["amount"]
    close_c = close.ffill(limit=30)

    def ret(n: int) -> pd.DataFrame:
        return close_c / close_c.shift(n) - 1.0

    daily_ret = ret(1)
    overnight = open_ / close_c.shift(1) - 1.0
    intraday = close / open_ - 1.0

    def rolling(frame: pd.DataFrame, window: int, min_periods: int | None = None):
        if min_periods is None:
            min_periods = max(5, window // 3)
        return frame.rolling(window, min_periods=min_periods)

    def momentum_features() -> dict[str, pd.DataFrame]:
        out = {
            "ret_1d": daily_ret,
            "mom_3d": ret(3), "mom_5d": ret(5), "mom_10d": ret(10),
            "mom_20d": ret(20), "mom_60d": ret(60),
            "mom_20d_skip5": close_c.shift(5) / close_c.shift(25) - 1.0,
            "mom_60d_skip20": close_c.shift(20) / close_c.shift(80) - 1.0,
        }
        for window in (5, 10, 20, 60):
            ma = rolling(close_c, window).mean()
            out[f"ma{window}_dev"] = close_c / ma - 1.0
        for window in (20, 60):
            low = rolling(close_c, window).min()
            high = rolling(close_c, window).max()
            out[f"close_pos{window}"] = (close - low) / (high - low).replace(0, np.nan)
            denominator = rolling(daily_ret.abs(), window).sum()
            out[f"path_eff{window}"] = out[f"mom_{window}d"].abs() / denominator.replace(0, np.nan)
        return out

    out = momentum_features()
    for window in (20, 60):
        out[f"vol{window}"] = rolling(daily_ret, window).std(ddof=0)
        downside_sq = daily_ret.clip(upper=0.0) ** 2
        out[f"downside_vol{window}"] = np.sqrt(rolling(downside_sq, window).mean())
        out[f"skew{window}"] = rolling(daily_ret, window).skew()
        out[f"max_ret{window}"] = rolling(daily_ret, window).max()
    up_day = (daily_ret > 0).where(daily_ret.notna())
    out["up_day_ratio20"] = rolling(up_day, 20, 15).mean()
    out["abs_overnight_mean20"] = rolling(overnight.abs(), 20, 15).mean()

    amount20 = rolling(amount, 20, 15).mean()
    amount5 = rolling(amount, 5, 4).mean()
    amount60 = rolling(amount, 60, 40).mean()
    out["amount_log20"] = np.log(amount20.replace(0, np.nan))
    out["amount_ratio1_20"] = amount / amount20.replace(0, np.nan)
    out["amount_ratio5_20"] = amount5 / amount20.replace(0, np.nan)
    out["amount_ratio5_60"] = amount5 / amount60.replace(0, np.nan)
    out["amount_change5"] = amount5 / amount5.shift(5).replace(0, np.nan) - 1.0
    out["amount_cv20"] = rolling(amount, 20, 15).std(ddof=0) / amount20.replace(0, np.nan)
    for window in (20, 60):
        sum_sq = rolling(amount ** 2, window, 15 if window == 20 else 40).sum()
        sum_amount = rolling(amount, window, 15 if window == 20 else 40).sum()
        out[f"amount_hhi{window}"] = sum_sq / sum_amount.replace(0, np.nan) ** 2
    out["amihud20"] = rolling(
        daily_ret.abs() / amount.replace(0, np.nan), 20, 15
    ).mean() * 1e8
    out["overnight_mean5"] = rolling(overnight, 5, 4).mean()
    out["overnight_mean20"] = rolling(overnight, 20, 15).mean()
    out["intraday_mean5"] = rolling(intraday, 5, 4).mean()
    out["intraday_mean20"] = rolling(intraday, 20, 15).mean()
    out["ret_amount_corr20"] = rolling(daily_ret, 20, 15).corr(amount)

    missing = [name for name in FEATURES if name not in out]
    if missing:
        raise RuntimeError(f"missing feature panels: {missing}")
    out = {name: out[name].replace([np.inf, -np.inf], np.nan) for name in FEATURES}

    jump = ((daily_ret.abs() > JUMP_THRESHOLD) |
            (overnight.abs() > JUMP_THRESHOLD) |
            (intraday.abs() > JUMP_THRESHOLD))
    formation_jump = rolling(jump.astype(float), 60, 1).max().fillna(0.0) > 0
    aux = {
        "amount20": amount20,
        "amount_count20": rolling(amount, 20, 1).count(),
        "formation_jump60": formation_jump,
        "jump": jump,
        "daily_ret": daily_ret,
        "intraday": intraday,
        "overnight": overnight,
    }
    return out, aux


def make_weekly_schedule(calendar: pd.DatetimeIndex) -> list[pd.Timestamp]:
    weeks: dict[tuple[int, int], list[pd.Timestamp]] = {}
    for date in calendar:
        iso = date.isocalendar()
        key = (int(iso.year), int(iso.week))
        weeks.setdefault(key, []).append(date)
    regular = [days[-1] for _, days in sorted(weeks.items())]
    # The final partial week has no completed next-week exit in this dataset;
    # it is an audit endpoint, not a usable weekly training/test signal.
    regular = [d for d in regular if d < DATA_END]
    # 9/10 is the requested anchor and replaces 9/11 as that week's signal.
    # This avoids a one-day holding period between two signals in the same week.
    return [TEST_START if d == pd.Timestamp("2026-09-11") else d for d in regular]


def exclusion_reasons(
    close_row: pd.Series,
    open_row: pd.Series,
    amount_row: pd.Series,
    amount20_row: pd.Series,
    amount_count_row: pd.Series,
    jump_row: pd.Series,
) -> pd.Series:
    reasons = pd.Series("", index=close_row.index, dtype=object)
    checks = [
        (close_row.isna(), "no_signal_close"),
        (close_row.notna() & (close_row < 1.0), "price_below_1"),
        (~(open_row > 0), "missing_signal_open"),
        (~(amount_row > 0), "no_signal_amount"),
        (amount20_row.isna() | (amount20_row < MIN_AMOUNT20), "amount20_below_20m_or_missing"),
        (amount_count_row.fillna(0) < 15, "fewer_than_15_amount_obs20"),
        (jump_row.fillna(False), "formation_abs_jump_gt35pct"),
    ]
    for mask, label in checks:
        reasons.loc[mask.fillna(False).to_numpy()] = (
            reasons.loc[mask.fillna(False).to_numpy()] + ";" + label
        ).str.lstrip(";")
    return reasons


def build_signal_frame(
    signal_date: pd.Timestamp,
    next_signal_date: pd.Timestamp | None,
    calendar: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    features: dict[str, pd.DataFrame],
    aux: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    open_, close, amount = panels["open"], panels["close"], panels["amount"]
    codes = close.columns
    if signal_date not in close.index:
        raise KeyError(f"signal date absent from calendar: {signal_date}")
    i = int(calendar.get_loc(signal_date))
    entry_date = calendar[i + 1] if i + 1 < len(calendar) else pd.NaT
    exit_date = pd.NaT
    exit_i = None
    if next_signal_date is not None and next_signal_date in calendar:
        j = int(calendar.get_loc(next_signal_date))
        if j + 1 < len(calendar):
            exit_i = j + 1
            exit_date = calendar[exit_i]

    close_row = close.loc[signal_date]
    open_row = open_.loc[signal_date]
    amount_row = amount.loc[signal_date]
    amount20_row = aux["amount20"].loc[signal_date].reindex(codes)
    amount_count_row = aux["amount_count20"].loc[signal_date].reindex(codes)
    jump_row = aux["formation_jump60"].loc[signal_date].reindex(codes)
    reasons = exclusion_reasons(close_row, open_row, amount_row, amount20_row,
                                amount_count_row, jump_row)
    eligible = reasons.eq("") & close_row.notna()

    raw_features = pd.DataFrame(
        {name: panel.loc[signal_date].reindex(codes) for name, panel in features.items()},
        index=codes,
    )
    x = raw_features.loc[eligible].rank(axis=0, pct=True, method="average") - 0.5
    x = x.reindex(codes)

    frame = x.copy()
    frame.insert(0, "code", codes)
    frame["signal_date"] = signal_date
    frame["next_signal_date"] = next_signal_date
    frame["entry_date"] = entry_date
    frame["exit_date"] = exit_date
    frame["close_signal_raw"] = close_row
    frame["amount20"] = amount20_row
    frame["eligible"] = eligible
    frame["exclusion_reason"] = reasons

    entry_open = open_.loc[entry_date].reindex(codes) if pd.notna(entry_date) else pd.Series(np.nan, index=codes)
    exit_open = open_.loc[exit_date].reindex(codes) if pd.notna(exit_date) else pd.Series(np.nan, index=codes)
    entry_amount = amount.loc[entry_date].reindex(codes) if pd.notna(entry_date) else pd.Series(np.nan, index=codes)
    exit_amount = amount.loc[exit_date].reindex(codes) if pd.notna(exit_date) else pd.Series(np.nan, index=codes)
    open_valid = (entry_open > 0) & (exit_open > 0)
    execution_valid = open_valid & (entry_amount > 0) & (exit_amount > 0)
    open_ratio = exit_open / entry_open - 1.0
    frame["entry_open_raw"] = entry_open
    frame["exit_open_raw"] = exit_open
    frame["entry_amount"] = entry_amount
    frame["exit_amount"] = exit_amount
    frame["fwd_open_only_return"] = open_ratio.where(open_valid)
    frame["fwd_ret"] = open_ratio.where(execution_valid)
    frame["return_execution_valid"] = execution_valid

    if exit_i is not None:
        # The position is sold at the exit open.  Include entry/exit overnight
        # gaps and all completed sessions strictly between them, but not the
        # exit session's close/open path after the sale.
        if exit_i > i + 1:
            completed_close_ret = aux["daily_ret"].iloc[i + 1:exit_i].abs()
            completed_intraday = aux["intraday"].iloc[i + 1:exit_i].abs()
            intraday_between = completed_close_ret.combine(completed_intraday, np.fmax)
        else:
            intraday_between = pd.DataFrame(index=calendar[0:0], columns=codes, dtype=float)
        overnight_window = aux["overnight"].iloc[i + 1:exit_i + 1].abs()
        path_jump = ((intraday_between > JUMP_THRESHOLD).reindex(columns=codes).max(axis=0) |
                     (overnight_window > JUMP_THRESHOLD).max(axis=0))
        future_jump = path_jump.reindex(codes).fillna(False)
        max_future_abs_ret = pd.concat([
            intraday_between.max(axis=0), overnight_window.max(axis=0)
        ], axis=1).max(axis=0).reindex(codes)
    else:
        future_jump = pd.Series(np.nan, index=codes, dtype=object)
        max_future_abs_ret = pd.Series(np.nan, index=codes)
    abs_label_jump = (open_ratio.abs() > JUMP_THRESHOLD).where(open_ratio.notna())
    frame["future_path_jump_flag"] = future_jump
    frame["label_abs_return_gt35_flag"] = abs_label_jump
    frame["max_future_abs_daily_ret"] = max_future_abs_ret
    anomaly = (future_jump.astype("boolean") | abs_label_jump.astype("boolean"))
    frame["label_anomaly_flag"] = anomaly
    frame["train_clean_label"] = (
        frame["fwd_ret"].notna() & (anomaly == False)  # noqa: E712 - nullable boolean tri-state
    )

    coverage = int(close_row.notna().sum())
    meta = {
        "signal_date": signal_date,
        "next_signal_date": next_signal_date,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "coverage_with_close": coverage,
        "eligible": int(eligible.sum()),
        "formation_jump_excluded": int((eligible.eq(False) & jump_row.fillna(False)).sum()),
    }
    return frame, meta


def train_model(
    schedule: list[pd.Timestamp],
    calendar: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    features: dict[str, pd.DataFrame],
    aux: dict[str, Any],
) -> tuple[HistGradientBoostingRegressor, pd.DataFrame, dict[str, Any]]:
    log("building weekly training samples; all exits must be strictly before 2026-09-10")
    samples: list[pd.DataFrame] = []
    by_date: list[dict[str, Any]] = []
    exclusion_totals = {
        "eligible_rows": 0,
        "missing_or_untradable_forward": 0,
        "abs_label_gt35": 0,
        "future_path_jump": 0,
        "clean_rows": 0,
    }
    for pos, signal_date in enumerate(schedule):
        if signal_date < TRAIN_SIGNAL_START or signal_date >= TEST_START:
            continue
        next_date = schedule[pos + 1] if pos + 1 < len(schedule) else None
        frame, meta = build_signal_frame(signal_date, next_date, calendar, panels, features, aux)
        exit_date = meta["exit_date"]
        if pd.isna(exit_date) or exit_date >= TRAIN_EXIT_CUTOFF:
            meta["used_for_training"] = False
            meta["skip_reason"] = "exit_missing_or_not_strictly_before_cutoff"
            by_date.append(meta)
            continue
        eligible = frame[frame["eligible"]].copy()
        valid = eligible["fwd_ret"].notna()
        anomaly_abs = eligible["label_abs_return_gt35_flag"].fillna(False)
        anomaly_path = eligible["future_path_jump_flag"].fillna(False)
        clean = eligible[valid & ~anomaly_abs & ~anomaly_path].copy()
        if clean.empty:
            meta["used_for_training"] = False
            meta["skip_reason"] = "no_clean_labels"
            by_date.append(meta)
            continue
        clean["target_rank"] = clean["fwd_ret"].rank(pct=True, method="average") - 0.5
        keep = ["code", "signal_date", "exit_date", "fwd_ret", "target_rank"] + FEATURES
        samples.append(clean[keep])
        exclusion_totals["eligible_rows"] += int(len(eligible))
        exclusion_totals["missing_or_untradable_forward"] += int((~valid).sum())
        exclusion_totals["abs_label_gt35"] += int((valid & anomaly_abs).sum())
        exclusion_totals["future_path_jump"] += int((valid & ~anomaly_abs & anomaly_path).sum())
        exclusion_totals["clean_rows"] += int(len(clean))
        meta.update({
            "used_for_training": True,
            "valid_forward": int(valid.sum()),
            "clean_rows": int(len(clean)),
            "max_exit_date": exit_date,
        })
        by_date.append(meta)

    if not samples:
        raise RuntimeError("no training samples satisfy the strict 2026-09-10 exit cutoff")
    train = pd.concat(samples, ignore_index=True)
    max_exit = pd.to_datetime(train["exit_date"]).max()
    if not max_exit < TRAIN_EXIT_CUTOFF:
        raise AssertionError(f"leakage: max training exit {max_exit}")
    if not (pd.to_datetime(train["signal_date"]) < TEST_START).all():
        raise AssertionError("leakage: training signal on/after test start")

    # Equal total weight per signal date, normalized to mean one.
    date_sizes = train.groupby("signal_date")["code"].transform("size")
    weights = 1.0 / date_sizes.astype(float)
    weights *= len(train) / weights.sum()
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    log(f"fitting frozen HGB: rows={len(train)}, dates={train.signal_date.nunique()}, "
        f"first={train.signal_date.min().date()}, last={train.signal_date.max().date()}, "
        f"max_exit={max_exit.date()}")
    model.fit(train[FEATURES], train["target_rank"], sample_weight=weights.to_numpy())
    diagnostics = {
        "train_rows": int(len(train)),
        "train_dates": int(train["signal_date"].nunique()),
        "train_codes": int(train["code"].nunique()),
        "train_first_signal": train["signal_date"].min(),
        "train_last_signal": train["signal_date"].max(),
        "train_first_exit": train["exit_date"].min(),
        "train_max_exit": max_exit,
        "train_rows_2025": int((train["signal_date"] < "2026-01-01").sum()),
        "train_rows_2026": int((train["signal_date"] >= "2026-01-01").sum()),
        "target": "within-date percentile rank of clean next-week open-to-open return minus 0.5",
        "sample_weight": "1/n_clean_date, normalized to mean 1",
        "label_exit_rule": "next weekly signal's next real trading day open; amount>0 required",
        "strict_exit_cutoff": TRAIN_EXIT_CUTOFF,
        "exclusion_counts": exclusion_totals,
        "by_signal_date": by_date,
        "leakage_assertions_passed": True,
    }
    return model, train, diagnostics


def load_names() -> pd.Series:
    if not SCAN_PATH.exists():
        return pd.Series(dtype=str)
    scan = pd.read_csv(SCAN_PATH, dtype={"code": str})
    scan["code"] = scan["code"].map(normalize_code)
    return scan.drop_duplicates("code").set_index("code")["name_current_not_pit"]


def load_external_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    verified = pd.DataFrame()
    if VERIFIED_PATH.exists():
        verified = pd.read_csv(VERIFIED_PATH, dtype={"code": str})
        verified["code"] = verified["code"].map(normalize_code)
        verified = verified.drop_duplicates("code").set_index("code")
    tencent = pd.DataFrame()
    if TENCENT_DAILY_PATH.exists():
        tencent = pd.read_csv(TENCENT_DAILY_PATH, dtype={"code": str})
        tencent["code"] = tencent["code"].map(normalize_code)
        tencent["date"] = pd.to_datetime(tencent["date"], errors="coerce")
        tencent = tencent[tencent["adj"].eq("qfq")]
    # The daily CSV contains only the 1,007 names fetched for earlier checks;
    # the full 2,014-code JSON cache can fill additional Top20 members.
    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            extra: list[pd.DataFrame] = []
            for key, payload in cache.items():
                parts = key.split("|")
                if len(parts) < 2 or parts[1] != "qfq":
                    continue
                code = normalize_code(parts[0])
                rows = payload.get("rows", []) if isinstance(payload, dict) else []
                if not rows:
                    continue
                # Some qfq rows carry a seventh corporate-action dictionary.
                clean_rows = [row[:6] for row in rows if len(row) >= 6]
                frame = pd.DataFrame(clean_rows,
                                      columns=["date", "open", "close", "high", "low", "volume_lots"])
                frame["code"] = code
                extra.append(frame[["code", "date", "open", "close"]])
            if extra:
                cached = pd.concat(extra, ignore_index=True)
                cached["date"] = pd.to_datetime(cached["date"], errors="coerce")
                cached["open"] = pd.to_numeric(cached["open"], errors="coerce")
                cached["close"] = pd.to_numeric(cached["close"], errors="coerce")
                tencent = pd.concat([tencent, cached], ignore_index=True)
                tencent = tencent.drop_duplicates(["code", "date"], keep="first")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            log(f"WARNING: could not read optional Tencent JSON cache: {exc}")
    return verified, tencent


def external_oneoff_details(
    needed_codes: set[str],
    close: pd.DataFrame,
    open_: pd.DataFrame,
    verified: pd.DataFrame,
    tencent: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    entry_date = pd.Timestamp("2026-09-11")
    exit_target = pd.Timestamp("2026-12-10")
    tencent_groups = ({code: group for code, group in tencent.groupby("code", sort=False)}
                      if len(tencent) else {})
    for code in sorted(needed_codes):
        out: dict[str, Any] = {"code": code}
        close_series = close[code].loc[:DATA_END].dropna() if code in close.columns else pd.Series(dtype=float)
        entry_open = np.nan
        if code in open_.columns and entry_date in open_.index:
            entry_open = open_.at[entry_date, code]
        last_date = close_series.index[-1] if len(close_series) else pd.NaT
        last_close = float(close_series.iloc[-1]) if len(close_series) else np.nan
        close_1210 = np.nan
        if code in close.columns and exit_target in close.index:
            value = close.at[exit_target, code]
            close_1210 = float(value) if pd.notna(value) else np.nan
        out.update({
            "oneoff_entry_0911_open_raw": entry_open,
            "local_last_date": last_date,
            "local_last_close_raw": last_close,
            "local_ret_0911open_to_lastclose": (
                last_close / entry_open - 1.0 if pd.notna(entry_open) and entry_open > 0 and pd.notna(last_close)
                else np.nan
            ),
            "local_1210_close_raw": close_1210,
            "local_ret_0911open_to_1210close": (
                close_1210 / entry_open - 1.0 if pd.notna(entry_open) and entry_open > 0 and pd.notna(close_1210)
                else np.nan
            ),
        })

        verified_ret = np.nan
        verified_raw_ret = np.nan
        out["verified_company_action_status"] = "not_in_verified_audit"
        if code in verified.index:
            v = verified.loc[code]
            if isinstance(v, pd.DataFrame):
                v = v.iloc[0]
            value = pd.to_numeric(pd.Series([v.get("qfq_ret_0911open_to_1210", np.nan)]),
                                  errors="coerce").iloc[0]
            raw_value = pd.to_numeric(pd.Series([v.get("raw_ret_0911open_to_1210", np.nan)]),
                                      errors="coerce").iloc[0]
            verified_ret = float(value) if pd.notna(value) else np.nan
            verified_raw_ret = float(raw_value) if pd.notna(raw_value) else np.nan
            action_value = v.get("company_action_flag", np.nan)
            out.update({
                "verified_name": v.get("name_current_not_pit", ""),
                "verified_qfq_ret_0911open_to_1210": verified_ret,
                "verified_raw_ret_0911open_to_1210": verified_raw_ret,
                "verified_qfq_end_date": v.get("qfq_end_date", ""),
                "verified_buyable_0911": v.get("buyable_0911", np.nan),
                "verified_company_action_flag": action_value,
                "verified_company_action_status": (
                    "flag_true" if action_value is True or str(action_value).lower() == "true"
                    else "flag_false" if action_value is False or str(action_value).lower() == "false"
                    else "unknown"
                ),
                "verified_adjustment_detected": v.get("adjustment_detected", np.nan),
                "verified_execution_status": v.get("execution_status", ""),
            })
        else:
            out["verified_qfq_ret_0911open_to_1210"] = np.nan
            out["verified_raw_ret_0911open_to_1210"] = np.nan

        fallback_ret = np.nan
        if code in tencent_groups:
            stock = tencent_groups[code].set_index("date").sort_index()
            if entry_date in stock.index and exit_target in stock.index:
                entry = pd.to_numeric(pd.Series([stock.at[entry_date, "open"]]), errors="coerce").iloc[0]
                exit_close = pd.to_numeric(pd.Series([stock.at[exit_target, "close"]]), errors="coerce").iloc[0]
                if pd.notna(entry) and entry > 0 and pd.notna(exit_close):
                    fallback_ret = float(exit_close / entry - 1.0)
        out["tencent_daily_qfq_ret_0911open_to_1210"] = fallback_ret
        if pd.notna(verified_ret):
            final_ret, source = verified_ret, "verified_qfq_csv"
        elif pd.notna(verified_raw_ret):
            final_ret, source = verified_raw_ret, "verified_raw_only_unadjusted"
        elif pd.notna(fallback_ret):
            final_ret, source = fallback_ret, "tencent_qfq_cache_unadjudicated"
        else:
            final_ret, source = np.nan, "missing_external_1210"
        out["external_1210_ret"] = final_ret
        out["external_1210_source"] = source
        status = out.get("verified_company_action_status", "unknown")
        out["external_suspect_company_action"] = (
            True if status == "flag_true" else False if status == "flag_false" else pd.NA
        )
        rows.append(out)
    return pd.DataFrame(rows)


def finite_mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if len(values) else np.nan


def list_string(values: Any, fmt: str | None = None) -> str:
    items = []
    for value in values:
        if fmt:
            items.append(fmt.format(value) if pd.notna(value) else "")
        else:
            items.append(str(value))
    return ";".join(items)


def compound_rows(rows: list[dict[str, Any]], column: str, require_complete: bool = False) -> dict[str, Any]:
    returns = []
    included_dates = []
    skipped = 0
    completeness_flag = "all_complete_raw" if column == "complete_raw_equal_mean" else "all_complete_clean"
    for row in rows:
        if require_complete and not row.get(completeness_flag, False):
            skipped += 1
            continue
        value = row.get(column, np.nan)
        if pd.notna(value) and value > -1:
            returns.append(float(value))
            included_dates.append(row["signal_date"])
        else:
            skipped += 1
    if not returns:
        return {"return": np.nan, "n_periods_included": 0, "n_periods_skipped": skipped,
                "included_signal_dates": []}
    equity = float(np.prod([1.0 + r for r in returns]))
    return {"return": equity - 1.0, "equity": equity, "n_periods_included": len(returns),
            "n_periods_skipped": skipped, "included_signal_dates": included_dates}


def build_champion_summary(champion_rows: list[dict[str, Any]], test_dates: list[pd.Timestamp]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    regular_rows = [r for r in champion_rows if not r.get("partial_snapshot", False)]
    for code in DOUBLES:
        own = [r for r in regular_rows if r["code"] == code]
        eligible_ranks = [r["rank"] for r in own if pd.notna(r.get("rank"))]
        first_by_n = {}
        for n in TOP_NS:
            hits = [r for r in own if pd.notna(r.get("rank")) and r["rank"] <= n]
            hits = sorted(hits, key=lambda r: r["signal_date"])
            first_by_n[str(n)] = (
                {"signal_date": hits[0]["signal_date"], "rank": hits[0]["rank"]} if hits else None
            )
        on0910 = next((r for r in own if r["signal_date"] == TEST_START), None)
        summary[code] = {
            "name": on0910.get("name", "") if on0910 else "",
            "on_0910": on0910,
            "best_rank_across_weeks": min(eligible_ranks) if eligible_ranks else None,
            "first_selected_by_n": first_by_n,
            "selected_dates_by_n": {
                str(n): [r["signal_date"] for r in own
                         if pd.notna(r.get("rank")) and r["rank"] <= n]
                for n in TOP_NS
            },
        }
    union_recall = {}
    for n in TOP_NS:
        codes = {r["code"] for r in regular_rows
                 if pd.notna(r.get("rank")) and r["rank"] <= n}
        union_recall[str(n)] = {
            "unique_codes_ever_selected": sorted(codes),
            "count": len(codes),
            "union_recall_of_8": len(codes & set(DOUBLES)) / len(DOUBLES),
            "selected_double_codes": sorted(codes & set(DOUBLES)),
        }
    return {"per_champion": summary, "union_recall": union_recall,
            "test_dates_considered": test_dates}


def main() -> None:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    calendar = load_calendar()
    panels, data_meta = load_market_panels(calendar)
    features, aux = compute_feature_panels(panels)
    schedule = make_weekly_schedule(calendar)
    names = load_names()
    verified, tencent = load_external_returns()

    model, train, train_meta = train_model(schedule, calendar, panels, features, aux)
    test_dates = [d for d in schedule if d >= TEST_START]
    # 12/08 is an extra partial-week snapshot because most local files end there.
    partial_date = pd.Timestamp("2026-12-08")
    if partial_date not in test_dates:
        test_dates.append(partial_date)
    # Include 12/10 explicitly as the requested endpoint; with zero local
    # cross-section it will be reported as unavailable, never backfilled.
    if DATA_END not in test_dates:
        test_dates.append(DATA_END)
    test_dates = sorted(test_dates)
    schedule_set = set(schedule)

    prediction_rows: list[pd.DataFrame] = []
    result_rows: list[dict[str, Any]] = []
    champion_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    signal_meta: list[dict[str, Any]] = []
    first_predictions: pd.DataFrame | None = None
    first_frame: pd.DataFrame | None = None
    if "qfq_ret_0911open_to_1210" in verified.columns:
        verified_qfq_numeric = pd.to_numeric(verified["qfq_ret_0911open_to_1210"], errors="coerce")
        verified_qfq_map = verified_qfq_numeric.groupby(level=0).first()
    else:
        verified_qfq_map = pd.Series(dtype=float)

    for signal_date in test_dates:
        coverage = int(panels["close"].loc[signal_date].notna().sum())
        scheduled_week_end = signal_date in schedule_set
        partial = signal_date == partial_date and not scheduled_week_end
        next_date: pd.Timestamp | None = None
        if scheduled_week_end:
            pos = schedule.index(signal_date)
            next_date = schedule[pos + 1] if pos + 1 < len(schedule) else None
        if coverage < MIN_SIGNAL_COVERAGE:
            meta = {"signal_date": signal_date, "coverage_with_close": coverage,
                    "status": "no_cross_section_data", "scheduled_week_end": scheduled_week_end}
            signal_meta.append(meta)
            coverage_rows.append(meta)
            log(f"skip {signal_date.date()}: coverage={coverage}")
            for n in TOP_NS:
                result_rows.append({
                    "section": "weekly", "signal_date": signal_date, "top_n": n,
                    "status": "no_cross_section_data", "snapshot_type": "scheduled_week_end",
                    "n_selected": 0, "n_valid": 0, "n_missing": n,
                    "include_in_compound": False,
                })
            continue

        frame, meta = build_signal_frame(signal_date, next_date, calendar, panels, features, aux)
        eligible = frame[frame["eligible"]].copy()
        if eligible.empty:
            raise RuntimeError(f"no eligible stocks at {signal_date}")
        eligible["score"] = model.predict(eligible[FEATURES])
        eligible = eligible.sort_values(["score", "code"], ascending=[False, True])
        eligible["rank"] = np.arange(1, len(eligible) + 1, dtype=int)
        eligible["score_pct"] = eligible["score"].rank(pct=True, method="average")
        eligible["name_current_not_pit"] = eligible["code"].map(names)
        eligible["is_double"] = eligible["code"].isin(DOUBLES)
        eligible["verified_qfq_ret_0911open_to_1210"] = eligible["code"].map(verified_qfq_map)
        eligible["verified_long_horizon_basis"] = np.where(
            eligible["verified_qfq_ret_0911open_to_1210"].notna(),
            "fixed_2026-09-11_open_to_2026-12-10_close_not_weekly_label",
            "",
        )
        eligible["snapshot_type"] = "partial_data_cutoff" if partial else "weekly_signal"
        eligible["include_in_compound"] = not partial
        prediction_rows.append(eligible)
        if signal_date == TEST_START:
            first_predictions = eligible.copy()
            first_frame = frame.copy()

        valid_ic = eligible["fwd_ret"].notna() & eligible["score"].notna()
        rank_ic = np.nan
        rank_ic_clean = np.nan
        if valid_ic.sum() >= 30:
            rank_ic = float(eligible.loc[valid_ic, ["score", "fwd_ret"]].corr(method="spearman").iloc[0, 1])
            clean_ic = valid_ic & ~eligible["label_anomaly_flag"].fillna(True)
            if clean_ic.sum() >= 30:
                rank_ic_clean = float(eligible.loc[clean_ic, ["score", "fwd_ret"]].corr(method="spearman").iloc[0, 1])
        meta.update({"status": "predicted", "rows_predicted": len(eligible),
                     "rank_ic_all_valid": rank_ic, "rank_ic_clean": rank_ic_clean,
                     "partial_snapshot": partial})
        signal_meta.append(meta)
        log(f"{signal_date.date()} {'partial' if partial else 'weekly'}: "
            f"eligible={len(eligible)}, IC={rank_ic:.4f}" if pd.notna(rank_ic)
            else f"{signal_date.date()}: eligible={len(eligible)}, IC=NA")

        for code in DOUBLES:
            if code in eligible.index:
                r = eligible.loc[code]
                champion_rows.append({
                    "code": code, "name": r["name_current_not_pit"], "signal_date": signal_date,
                    "eligible": True, "rank": int(r["rank"]), "score": r["score"],
                    "fwd_ret": r["fwd_ret"], "label_anomaly_flag": r["label_anomaly_flag"],
                    "partial_snapshot": partial,
                })
            elif code in frame.index:
                r = frame.loc[code]
                champion_rows.append({
                    "code": code, "name": names.get(code, ""), "signal_date": signal_date,
                    "eligible": False, "rank": None, "score": None,
                    "exclusion_reason": r["exclusion_reason"], "fwd_ret": r["fwd_ret"],
                    "label_anomaly_flag": r["label_anomaly_flag"], "partial_snapshot": partial,
                })

        for n in TOP_NS:
            top = eligible.head(n).copy()
            valid = top["fwd_ret"].notna()
            anomalies = top["label_anomaly_flag"].fillna(False)
            clean = valid & ~anomalies
            verified_long = top["verified_qfq_ret_0911open_to_1210"]
            gross_valid = finite_mean(top.loc[valid, "fwd_ret"])
            gross_clean = finite_mean(top.loc[clean, "fwd_ret"])
            all_complete_raw = bool(valid.all())
            all_complete_clean = bool(clean.all())
            result_rows.append({
                "section": "weekly",
                "signal_date": signal_date,
                "next_signal_date": next_date,
                "entry_date": meta["entry_date"],
                "exit_date": meta["exit_date"],
                "top_n": n,
                "status": "partial_snapshot" if partial else "ok",
                "snapshot_type": "partial_data_cutoff" if partial else "weekly_signal",
                "include_in_compound": not partial,
                "codes": list_string(top["code"]),
                "names": list_string(top["name_current_not_pit"].fillna("")),
                "ranks": list_string(top["rank"]),
                "scores": list_string(top["score"], "{:.8f}"),
                "forward_returns": list_string(top["fwd_ret"], "{:.6f}"),
                "n_selected": int(len(top)),
                "n_valid": int(valid.sum()),
                "n_missing": int((~valid).sum()),
                "n_anomaly": int((valid & anomalies).sum()),
                "n_clean": int(clean.sum()),
                "n_verified_0911_to_1210": int(verified_long.notna().sum()),
                "verified_0911_to_1210_returns": list_string(verified_long, "{:.6f}"),
                "verified_0911_to_1210_available_mean_not_weekly_return": finite_mean(verified_long),
                "portfolio_gross_valid_mean": gross_valid,
                "portfolio_gross_clean_mean": gross_clean,
                "portfolio_net_valid_mean": gross_valid - ROUND_TRIP_COST if pd.notna(gross_valid) else np.nan,
                "portfolio_net_clean_mean": gross_clean - ROUND_TRIP_COST if pd.notna(gross_clean) else np.nan,
                "all_complete_raw": all_complete_raw,
                "all_complete_clean": all_complete_clean,
                "complete_raw_equal_mean": float(top["fwd_ret"].mean()) if all_complete_raw else np.nan,
                "complete_clean_equal_mean": float(top.loc[clean, "fwd_ret"].mean()) if all_complete_clean else np.nan,
                "rank_ic_all_valid": rank_ic,
                "rank_ic_clean": rank_ic_clean,
                "champion_hits": int(top["is_double"].sum()),
                "champion_codes": list_string(top.loc[top["is_double"], "code"]),
                "champion_recall_of_8": float(top["is_double"].sum() / len(DOUBLES)),
            })

    if not prediction_rows:
        raise RuntimeError("no test predictions produced")
    predictions = pd.concat(prediction_rows, ignore_index=True)

    # One-off 9/10 buy-and-hold-to-12/10 close audit for Top20, champions,
    # and every verified code.  Missing external values stay NaN.
    if first_predictions is None:
        raise RuntimeError("missing 9/10 predictions")
    needed = (set(first_predictions.head(max(TOP_NS))["code"]) | set(DOUBLES) |
              set(verified.index))
    external = external_oneoff_details(needed, panels["close"], panels["open"], verified, tencent)
    ext_map = external.set_index("code")
    oneoff_columns = [c for c in external.columns if c != "code"]
    first_mask = predictions["signal_date"].eq(TEST_START)
    first_codes = predictions.loc[first_mask, "code"]
    for col in oneoff_columns:
        if col not in predictions.columns:
            if pd.api.types.is_datetime64_any_dtype(external[col]):
                predictions[col] = pd.NaT
            elif pd.api.types.is_numeric_dtype(external[col]) and not pd.api.types.is_bool_dtype(external[col]):
                predictions[col] = np.nan
            else:
                predictions[col] = pd.Series([pd.NA] * len(predictions), dtype="object")
        mapping = ext_map[col] if col in ext_map else pd.Series(dtype=object)
        values = first_codes.map(mapping)
        if col in predictions.columns:
            values = values.combine_first(predictions.loc[first_mask, col])
        predictions.loc[first_mask, col] = values.to_numpy()

    # One-off TopN portfolio rows.
    first = first_predictions.copy()
    oneoff_summaries: dict[str, Any] = {}
    for n in TOP_NS:
        top = first.head(n).copy()
        details = top[["code", "name_current_not_pit", "rank", "score"]].merge(
            external, on="code", how="left", suffixes=("", "_ext")
        )
        local = details["local_ret_0911open_to_lastclose"]
        verified_ret = details["verified_qfq_ret_0911open_to_1210"]
        external_ret = details["external_1210_ret"]
        action_status = details["verified_company_action_status"].astype("string")
        n_local = int(local.notna().sum())
        n_verified = int(verified_ret.notna().sum())
        n_external = int(external_ret.notna().sum())
        n_suspect = int((action_status == "flag_true").sum())
        n_action_unverified = int((action_status != "flag_false").sum())
        summary = {
            "top_n": n,
            "codes": top["code"].tolist(),
            "local_n": n_local,
            "local_missing": int(n - n_local),
            "local_equal_mean_to_each_last_date": finite_mean(local),
            "verified_n": n_verified,
            "verified_missing": int(n - n_verified),
            "verified_equal_mean_0911open_to_1210close": finite_mean(verified_ret),
            "external_n": n_external,
            "external_missing": int(n - n_external),
            "external_equal_mean_0911open_to_1210close": finite_mean(external_ret),
            "external_complete_topn": n_external == n,
            "n_company_action_flags": n_suspect,
            "n_company_action_unverified_or_not_audited": n_action_unverified,
            "round_trip_cost_assumption": ROUND_TRIP_COST,
            "external_net_equal_mean": (
                finite_mean(external_ret) - ROUND_TRIP_COST if pd.notna(finite_mean(external_ret)) else np.nan
            ),
        }
        oneoff_summaries[str(n)] = summary
        result_rows.append({
            "section": "oneoff_0910_to_1210",
            "signal_date": TEST_START,
            "entry_date": pd.Timestamp("2026-09-11"),
            "exit_date": pd.Timestamp("2026-12-10"),
            "top_n": n,
            "status": "external_partial" if n_external < n else "external_complete",
            "codes": list_string(top["code"]),
            "names": list_string(top["name_current_not_pit"].fillna("")),
            "ranks": list_string(top["rank"]),
            "scores": list_string(top["score"], "{:.8f}"),
            "forward_returns": list_string(external_ret, "{:.6f}"),
            "local_last_returns": list_string(local, "{:.6f}"),
            "verified_1210_returns": list_string(verified_ret, "{:.6f}"),
            "n_selected": n,
            "n_valid": n_external,
            "n_missing": n - n_external,
            "n_verified": n_verified,
            "n_local": n_local,
            "n_anomaly": n_suspect,
            "portfolio_gross_valid_mean": finite_mean(external_ret),
            "portfolio_gross_clean_mean": np.nan,
            "complete_raw_equal_mean": finite_mean(external_ret) if n_external == n else np.nan,
            "champion_hits": int(top["is_double"].sum()),
            "champion_codes": list_string(top.loc[top["is_double"], "code"]),
            "champion_recall_of_8": float(top["is_double"].sum() / len(DOUBLES)),
            "include_in_compound": False,
        })

    results = pd.DataFrame(result_rows)
    # Put common columns first, preserving a readable wide audit table.
    preferred = [
        "section", "signal_date", "next_signal_date", "entry_date", "exit_date", "top_n",
        "status", "snapshot_type", "include_in_compound", "codes", "names", "ranks", "scores",
        "forward_returns", "n_selected", "n_valid", "n_missing", "n_anomaly", "n_clean",
        "portfolio_gross_valid_mean", "portfolio_gross_clean_mean", "portfolio_net_valid_mean",
        "portfolio_net_clean_mean", "all_complete_raw", "all_complete_clean",
        "complete_raw_equal_mean", "complete_clean_equal_mean", "rank_ic_all_valid",
        "rank_ic_clean", "champion_hits", "champion_codes", "champion_recall_of_8",
        "local_last_returns", "verified_1210_returns", "n_verified", "n_local",
    ]
    results = results.reindex(columns=preferred + [c for c in results.columns if c not in preferred])
    predictions.to_csv(OUT / "ml_weekly_predictions.csv", index=False, encoding="utf-8-sig")
    results.to_csv(OUT / "ml_results.csv", index=False, encoding="utf-8-sig")

    weekly_results = [r for r in result_rows if r["section"] == "weekly"]
    compound_metrics: dict[str, Any] = {}
    for n in TOP_NS:
        rows = [r for r in weekly_results
                if r.get("top_n") == n and r.get("include_in_compound") and r.get("status") != "no_cross_section_data"]
        rows = sorted(rows, key=lambda r: r["signal_date"])
        valid_series = [r["portfolio_gross_valid_mean"] for r in rows if pd.notna(r.get("portfolio_gross_valid_mean"))]
        clean_series = [r["portfolio_gross_clean_mean"] for r in rows if pd.notna(r.get("portfolio_gross_clean_mean"))]
        ic_values = [r.get("rank_ic_all_valid", np.nan) for r in rows]
        ic_values = [float(x) for x in ic_values if pd.notna(x)]
        first_incomplete = next((r["signal_date"] for r in rows if not r.get("all_complete_clean", False)), None)
        compound_metrics[str(n)] = {
            "n_scheduled_periods": len(rows),
            "mean_of_available_period_returns_raw": float(np.mean(valid_series)) if valid_series else np.nan,
            "mean_of_available_period_returns_clean": float(np.mean(clean_series)) if clean_series else np.nan,
            "positive_period_rate_available_raw": (
                float(np.mean([x > 0 for x in valid_series])) if valid_series else np.nan
            ),
            "compound_raw_valid_reweighted": compound_rows(rows, "portfolio_gross_valid_mean"),
            "compound_clean_valid_reweighted": compound_rows(rows, "portfolio_gross_clean_mean"),
            "compound_net_valid_reweighted": compound_rows(rows, "portfolio_net_valid_mean"),
            "compound_raw_complete_periods_only": compound_rows(rows, "complete_raw_equal_mean", True),
            "compound_clean_complete_periods_only": compound_rows(rows, "complete_clean_equal_mean", True),
            "first_period_not_complete_clean": first_incomplete,
            "rank_ic_mean": float(np.mean(ic_values)) if ic_values else np.nan,
            "rank_ic_std": float(np.std(ic_values, ddof=1)) if len(ic_values) > 1 else np.nan,
            "rank_ic_n": len(ic_values),
            "warning": ("valid-reweighted compounds omit missing/anomalous legs and are not continuous "
                        "tradable NAV; complete-period metrics omit incomplete weeks, not zero returns"),
        }

    observed_compound = {
        n: compound_metrics[str(n)]["compound_raw_valid_reweighted"]["return"] for n in TOP_NS
    }
    finite_compound = {n: v for n, v in observed_compound.items() if pd.notna(v)}
    best_n = max(finite_compound, key=lambda n: finite_compound[n]) if finite_compound else None
    oneoff_external_means = {
        n: oneoff_summaries[str(n)]["external_equal_mean_0911open_to_1210close"] for n in TOP_NS
    }
    oneoff_local_means = {
        n: oneoff_summaries[str(n)]["local_equal_mean_to_each_last_date"] for n in TOP_NS
    }
    over100_weekly = {str(n): bool(pd.notna(v) and v > 1.0) for n, v in observed_compound.items()}
    over100_oneoff = {str(n): bool(pd.notna(v) and v > 1.0) for n, v in oneoff_external_means.items()}
    selected_member_doubles = predictions[
        predictions["is_double"] & (predictions["rank"] <= max(TOP_NS)) &
        predictions["fwd_ret"].notna() & (predictions["fwd_ret"] >= 1.0)
    ]
    any_top20_double_100pct = bool(len(selected_member_doubles))

    champion_summary = build_champion_summary(champion_rows, [d for d in test_dates if d != partial_date])
    end_coverage = {}
    for date in calendar:
        if date >= pd.Timestamp("2026-11-25"):
            end_coverage[str(date.date())] = int(panels["close"].loc[date].notna().sum())

    summary = {
        "research_design": {
            "objective": "strict time-series weekly ML; no test-label tuning or post-cutoff training",
            "model": "HistGradientBoostingRegressor trained once and frozen",
            "model_params": MODEL_PARAMS,
            "feature_count": len(FEATURES),
            "features": FEATURES,
            "feature_definitions": FEATURE_DEFINITIONS,
            "feature_transform": "within-signal-date percentile rank minus 0.5 among eligible stocks",
            "universe_filters": {
                "signal_close_min": 1.0,
                "signal_amount_must_be_positive": True,
                "amount20_min_yuan": MIN_AMOUNT20,
                "amount20_min_observations": 15,
                "formation_lookback_sessions": 60,
                "formation_abs_jump_threshold": JUMP_THRESHOLD,
                "formation_jump_types": ["close/prev_close_c", "open/prev_close_c", "close/open"],
            },
            "weekly_label": "exit_open(next weekly signal's next real session)/entry_open(signal next session)-1",
            "training_label_cleaning": [
                "entry/exit open>0 and amount>0",
                "abs(open-to-open label)<=35%",
                "no daily close-close, overnight, or intraday abs jump>35% in holding window",
            ],
            "test_label_policy": "future anomalies flagged, not used for selection; missing remains NaN",
            "cost": "primary gross; optional net subtracts fixed 0.00212 per full-turnover period",
            "do_not_use_for_selection": ["DOUBLES list", "test returns", "best_test_topn_ex_post"],
        },
        "data": {
            **data_meta,
            "calendar_start": calendar.min(),
            "calendar_end": calendar.max(),
            "calendar_sessions": len(calendar),
            "local_unadjusted_prices": True,
            "end_date_coverage": end_coverage,
            "local_1210_coverage": end_coverage.get("2026-12-10", 0),
            "local_1209_coverage": end_coverage.get("2026-12-09", 0),
            "local_1208_coverage": end_coverage.get("2026-12-08", 0),
            "verified_rows": int(len(verified)),
            "tencent_qfq_daily_codes": int(tencent["code"].nunique()) if len(tencent) else 0,
        },
        "training": train_meta,
        "test": {
            "first_signal": TEST_START,
            "scheduled_signals": [d for d in test_dates if d in set(schedule)],
            "extra_partial_snapshot": partial_date,
            "signal_metadata": signal_meta,
            "prediction_rows": int(len(predictions)),
            "eligible_predictions_by_date": predictions.groupby("signal_date").size().to_dict(),
            "weekly_topn": compound_metrics,
            "oneoff_0910": oneoff_summaries,
            "best_test_topn_ex_post": {
                "top_n": best_n,
                "compound_raw_valid_reweighted": observed_compound.get(best_n, np.nan) if best_n else np.nan,
                "warning": "argmax of observed test outcomes; descriptive only, not a frozen strategy choice",
            },
            "any_weekly_compound_over_100pct": any(over100_weekly.values()),
            "weekly_compound_over_100pct_by_n": over100_weekly,
            "any_oneoff_external_mean_over_100pct": any(over100_oneoff.values()),
            "oneoff_external_mean_over_100pct_by_n": over100_oneoff,
            "any_top20_champion_weekly_return_at_least_100pct": any_top20_double_100pct,
            "top20_champion_weekly_100pct_rows": selected_member_doubles[[
                "signal_date", "code", "rank", "fwd_ret", "label_anomaly_flag"
            ]].to_dict("records") if len(selected_member_doubles) else [],
        },
        "champion_recall": champion_summary,
        "limitations": [
            "Local OHLC/amount are unadjusted; splits, dividends and other corporate actions can distort returns.",
            "Only a subset has externally verified qfq/audit data; missing 12/10 outcomes are NaN, not zero.",
            "Training spans roughly 2025-12 through 2026-08 signals and one main market regime; effective weekly dates are few.",
            "Current stock histories and the 9/10 panel inherit survivorship/coverage selection; no historical ST, suspension-limit, industry, or size-neutral universe.",
            "Open-to-open gross returns assume fills at exact opens with positive amount; limit-up/down executability and taxes beyond a simple cost approximation are not fully modeled.",
            "Most local files end 2026-12-08, 43 end 12/09, and none provide a cross-section for 12/10; therefore the scheduled 12/10 signal and labels exiting after 12/10 are unavailable.",
            "The 12/08 predictions are an explicitly labelled partial-week snapshot, not the true final weekly signal.",
            "Test-period 'best TopN' is ex-post reporting only and must not be interpreted as parameter selection or evidence of future alpha.",
        ],
        "runtime_seconds": time.time() - started,
    }
    write_json(OUT / "ml_summary.json", summary)
    log(f"done in {time.time() - started:.1f}s; train rows={len(train)}; predictions={len(predictions)}")
    for n in TOP_NS:
        metric = compound_metrics[str(n)]["compound_raw_valid_reweighted"]["return"]
        oneoff = oneoff_summaries[str(n)]["external_equal_mean_0911open_to_1210close"]
        log(f"Top{n}: weekly available compound={metric}; oneoff verified/external mean={oneoff}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
