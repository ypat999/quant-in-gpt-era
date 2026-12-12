"""Five-minute intraday factors for the 2026-09-10 cross-section.

Only aggregated daily features are cached; raw minute bars are never stored.
BaoStock is queried with adjustflag=3 (unadjusted prices).  Downloads use
spawned processes because each worker owns one BaoStock connection.

Example:
    python scripts/deep_intraday_factors.py --budget-seconds 1080
    python scripts/deep_intraday_factors.py --evaluate-only
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures as cf
import json
import math
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from concurrent.futures.process import BrokenProcessPool

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "deep_factor_discovery"
CACHE = OUT / "intraday_cache"
DAILY_DIR = CACHE / "daily"
STATUS_DIR = CACHE / "status"
SIGNAL_PATH = OUT / "signal_factor_values_all.csv"
RETURN_PATH = OUT / "forward_returns_local.csv"

START_DATE = "2026-08-13"
END_DATE = "2026-09-10"
FEATURE_VERSION = "intraday_v1"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
TOP_NS = (1, 3, 5, 10, 20, 50)
MIN_DAYS = 5

DAILY_BASE = [
    "open30_ret", "tail30_ret", "morning_ret", "afternoon_ret",
    "open_amount_share", "tail_amount_share", "tail_open_vol_ratio",
    "volume_hhi", "ret_skew5m", "ret_kurt5m", "realized_vol5m",
    "max_abs5m_ret", "jump_count_2pct", "max_drawdown", "drawdown_repair",
    "close_vwap_dev", "tail_reversal", "early_up_tail_down_flag",
]
DAILY_COLUMNS = ["code", "date", "n_bars"] + DAILY_BASE

MEAN_SPECS = {
    "open30_ret": "im_open30_ret_mean",
    "tail30_ret": "im_tail30_ret_mean",
    "morning_ret": "im_morning_ret_mean",
    "afternoon_ret": "im_afternoon_ret_mean",
    "open_amount_share": "im_open_amount_share_mean",
    "tail_amount_share": "im_tail_amount_share_mean",
    "tail_open_vol_ratio": "im_tail_open_vol_ratio_mean",
    "volume_hhi": "im_volume_hhi_mean",
    "ret_skew5m": "im_ret_skew5m_mean",
    "ret_kurt5m": "im_ret_kurt5m_mean",
    "realized_vol5m": "im_realized_vol5m_mean",
    "jump_count_2pct": "im_jump_count2pct_mean",
    "max_drawdown": "im_max_drawdown_mean",
    "drawdown_repair": "im_drawdown_repair_mean",
    "close_vwap_dev": "im_close_vwap_dev_mean",
    "tail_reversal": "im_tail_reversal_mean",
}
CHANGE_SPECS = {
    "open30_ret": "im_open30_ret_chg5_20",
    "tail30_ret": "im_tail30_ret_chg5_20",
    "tail_amount_share": "im_tail_amount_share_chg5_20",
    "volume_hhi": "im_volume_hhi_chg5_20",
    "realized_vol5m": "im_realized_vol5m_chg5_20",
    "close_vwap_dev": "im_close_vwap_dev_chg5_20",
}
EXTRA_FACTORS = [
    "im_max_abs5m_ret_max20",
    "im_max_drawdown_worst20",
    "im_open30_tail30_corr20",
    "im_early_up_tail_down_rate",
]
FACTOR_COLUMNS = list(MEAN_SPECS.values()) + list(CHANGE_SPECS.values()) + EXTRA_FACTORS

FACTOR_DEFINITIONS = {
    "im_open30_ret_mean": "mean of first six-bar open to sixth-close return, decimal",
    "im_tail30_ret_mean": "mean of last six-bar open to last close return, decimal",
    "im_morning_ret_mean": "mean morning first-open to 11:30-bar-close return, decimal",
    "im_afternoon_ret_mean": "mean afternoon first-open to 15:00-bar-close return, decimal",
    "im_open_amount_share_mean": "mean opening six-bar amount / daily amount, fraction",
    "im_tail_amount_share_mean": "mean final six-bar amount / daily amount, fraction",
    "im_tail_open_vol_ratio_mean": "mean final-six volume / opening-six volume, ratio",
    "im_volume_hhi_mean": "mean sum[(bar volume / daily volume)^2], 1/48 baseline",
    "im_ret_skew5m_mean": "mean within-day close-to-close 5m return sample skewness",
    "im_ret_kurt5m_mean": "mean within-day close-to-close 5m Fisher excess kurtosis",
    "im_realized_vol5m_mean": "mean sqrt(sum(within-day squared 5m returns)), decimal/day",
    "im_jump_count2pct_mean": "mean daily count of absolute within-day 5m returns >= 2%",
    "im_max_drawdown_mean": "mean worst close-to-running-peak intraday drawdown, <=0",
    "im_drawdown_repair_mean": "mean (close-trough)/(peak-before-trough); no drawdown=1",
    "im_close_vwap_dev_mean": "mean close / (daily amount/daily volume)-1, decimal",
    "im_tail_reversal_mean": "mean[-sign(open30 return)*tail30 return], positive=opposite directions",
    "im_max_abs5m_ret_max20": "maximum daily absolute within-day 5m return in window, decimal",
    "im_max_drawdown_worst20": "minimum daily intraday drawdown in window, decimal",
    "im_open30_tail30_corr20": "across-day Pearson correlation of open30 and tail30 returns",
    "im_early_up_tail_down_rate": "among open30-up days, fraction with tail30<0; >=3 such days",
    "im_open30_ret_chg5_20": "nonmissing mean among final 5 sessions minus latest-20-session mean, decimal",
    "im_tail30_ret_chg5_20": "nonmissing mean among final 5 sessions minus latest-20-session mean, decimal",
    "im_tail_amount_share_chg5_20": "final-5-session mean minus latest-20-session mean, fraction",
    "im_volume_hhi_chg5_20": "final-5-session mean minus latest-20-session mean",
    "im_realized_vol5m_chg5_20": "final-5-session mean minus latest-20-session mean, decimal/day",
    "im_close_vwap_dev_chg5_20": "final-5-session mean minus latest-20-session mean, decimal",
}


def ensure_dirs() -> None:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_DIR.mkdir(parents=True, exist_ok=True)


def symbol_for(code: str) -> str:
    if code.startswith(("60", "68")):
        return f"sh.{code}"
    if code.startswith(("00", "30")):
        return f"sz.{code}"
    raise ValueError(f"unsupported code prefix: {code}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def status_path(code: str) -> Path:
    return STATUS_DIR / f"{code}.json"


def daily_path(code: str) -> Path:
    return DAILY_DIR / f"{code}.csv"


def read_status(code: str) -> dict | None:
    path = status_path(code)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_complete(code: str) -> bool:
    status = read_status(code)
    if not status or status.get("version") != FEATURE_VERSION or not status.get("success"):
        return False
    if status.get("start_date") != START_DATE or status.get("end_date") != END_DATE:
        return False
    rows = int(status.get("rows") or 0)
    return rows == 0 or daily_path(code).exists()


def init_worker() -> None:
    socket.setdefaulttimeout(45)
    import baostock as bs

    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {result.error_code} {result.error_msg}")
    atexit.register(lambda: bs.logout())


def compute_daily(raw: pd.DataFrame, code: str) -> pd.DataFrame:
    """Convert one stock's minute bars to one row per trading date."""
    required = ["date", "time", "open", "high", "low", "close", "volume", "amount"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"missing BaoStock columns: {missing}")
    frame = raw.copy()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["date"] = frame["date"].astype(str).str.slice(0, 10)
    digits = frame["time"].astype(str).str.extract(r"(\d{14})", expand=False)
    frame["dt"] = pd.to_datetime(digits, format="%Y%m%d%H%M%S", errors="coerce")
    frame = frame.dropna(subset=["date", "dt", "open", "close"])
    frame = frame[(frame["date"] >= START_DATE) & (frame["date"] <= END_DATE)]
    frame = frame[(frame["open"] > 0) & (frame["close"] > 0)]
    frame = frame.sort_values(["date", "dt"]).drop_duplicates(["date", "dt"], keep="last")

    rows: list[dict] = []
    for date, group in frame.groupby("date", sort=True):
        group = group.sort_values("dt")
        n = len(group)
        row: dict = {c: np.nan for c in DAILY_BASE}
        row.update({"code": code, "date": date, "n_bars": n})
        if n < 12:
            rows.append(row)
            continue

        opens = group["open"].to_numpy(dtype=float)
        closes = group["close"].to_numpy(dtype=float)
        volumes = group["volume"].to_numpy(dtype=float)
        amounts = group["amount"].to_numpy(dtype=float)
        first6 = slice(0, 6)
        last6 = slice(n - 6, n)
        open_volume = float(np.nansum(volumes[first6]))
        tail_volume = float(np.nansum(volumes[last6]))
        total_volume = float(np.nansum(volumes))
        total_amount = float(np.nansum(amounts))

        row["open30_ret"] = closes[5] / opens[0] - 1.0
        row["tail30_ret"] = closes[-1] / opens[-6] - 1.0
        if total_amount > 0:
            row["open_amount_share"] = float(np.nansum(amounts[first6])) / total_amount
            row["tail_amount_share"] = float(np.nansum(amounts[last6])) / total_amount
        if open_volume > 0:
            row["tail_open_vol_ratio"] = tail_volume / open_volume
        if total_volume > 0:
            shares = volumes / total_volume
            row["volume_hhi"] = float(np.nansum(shares * shares))

        times = group["dt"].dt.time
        morning = group[times <= datetime.strptime("11:30:00", "%H:%M:%S").time()]
        afternoon = group[times >= datetime.strptime("13:00:00", "%H:%M:%S").time()]
        if len(morning) >= 6:
            row["morning_ret"] = float(morning["close"].iloc[-1] / morning["open"].iloc[0] - 1)
        if len(afternoon) >= 6:
            row["afternoon_ret"] = float(afternoon["close"].iloc[-1] / afternoon["open"].iloc[0] - 1)

        # The first close-to-close return inside a day is 09:35->09:40;
        # no overnight return is mixed into the five-minute distribution.
        returns = pd.Series(closes).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        returns = returns.dropna().to_numpy(dtype=float)
        if len(returns) >= 8:
            series = pd.Series(returns)
            if series.std(ddof=1) > 0:
                row["ret_skew5m"] = float(series.skew())
                row["ret_kurt5m"] = float(series.kurt())
            row["realized_vol5m"] = float(np.sqrt(np.sum(returns * returns)))
            row["max_abs5m_ret"] = float(np.max(np.abs(returns)))
            row["jump_count_2pct"] = int(np.sum(np.abs(returns) >= 0.02))

        peaks = np.maximum.accumulate(closes)
        drawdowns = closes / peaks - 1.0
        trough_i = int(np.argmin(drawdowns))
        peak_i = int(np.argmax(closes[: trough_i + 1]))
        peak = float(closes[peak_i])
        trough = float(closes[trough_i])
        row["max_drawdown"] = float(drawdowns[trough_i])
        denominator = peak - trough
        if denominator > 1e-12:
            row["drawdown_repair"] = (closes[-1] - trough) / denominator
        elif row["max_drawdown"] >= -1e-12:
            row["drawdown_repair"] = 1.0

        vwap = total_amount / total_volume if total_volume > 0 else np.nan
        if np.isfinite(vwap) and vwap > 0:
            row["close_vwap_dev"] = closes[-1] / vwap - 1.0

        if np.isfinite(row["open30_ret"]) and np.isfinite(row["tail30_ret"]):
            early = float(row["open30_ret"])
            tail = float(row["tail30_ret"])
            row["tail_reversal"] = -np.sign(early) * tail
            if early > 0:
                row["early_up_tail_down_flag"] = float(tail < 0)
        rows.append(row)

    return pd.DataFrame(rows, columns=DAILY_COLUMNS)


def relogin() -> None:
    import baostock as bs

    try:
        bs.logout()
    except Exception:
        pass
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"relogin failed: {result.error_code} {result.error_msg}")


def download_one(code: str) -> dict:
    ensure_dirs()
    started = time.monotonic()
    last_error = ""
    import baostock as bs

    # Initial query plus at most three retries (four total attempts).
    for attempt in range(1, 5):
        try:
            result = bs.query_history_k_data_plus(
                symbol_for(code),
                "date,time,open,high,low,close,volume,amount",
                start_date=START_DATE,
                end_date=END_DATE,
                frequency="5",
                adjustflag="3",
            )
            if result.error_code != "0":
                raise RuntimeError(f"query {result.error_code}: {result.error_msg}")
            rows: list[list[str]] = []
            while result.next():
                rows.append(result.get_row_data())
            if not rows:
                daily = pd.DataFrame(columns=DAILY_COLUMNS)
                raw_rows = 0
            else:
                raw = pd.DataFrame(rows, columns=result.fields)
                raw_rows = len(raw)
                daily = compute_daily(raw, code)
            tmp = daily_path(code).with_suffix(".csv.tmp")
            daily.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, daily_path(code))
            payload = {
                "code": code, "version": FEATURE_VERSION, "success": True,
                "start_date": START_DATE, "end_date": END_DATE,
                "attempts": attempt, "raw_rows": raw_rows, "rows": len(daily),
                "days": int(daily["date"].nunique()) if len(daily) else 0,
                "first_date": str(daily["date"].min()) if len(daily) else None,
                "last_date": str(daily["date"].max()) if len(daily) else None,
                "updated_at": utc_now(), "error": None,
                "elapsed_sec": round(time.monotonic() - started, 3),
            }
            atomic_json(status_path(code), payload)
            return {"code": code, "ok": True, "rows": len(daily), "days": payload["days"],
                    "attempt": attempt, "elapsed": payload["elapsed_sec"]}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < 4:
                time.sleep(0.6 * attempt)
                try:
                    relogin()
                except Exception as login_exc:
                    last_error += f"; relogin {type(login_exc).__name__}: {login_exc}"
    payload = {
        "code": code, "version": FEATURE_VERSION, "success": False,
        "start_date": START_DATE, "end_date": END_DATE,
        "attempts": 4, "updated_at": utc_now(), "error": last_error,
        "elapsed_sec": round(time.monotonic() - started, 3),
    }
    atomic_json(status_path(code), payload)
    return {"code": code, "ok": False, "error": last_error,
            "elapsed": payload["elapsed_sec"]}


def run_download(codes: list[str], workers: int, budget_seconds: float) -> dict:
    ensure_dirs()
    pending = [c for c in codes if not is_complete(c)]
    skipped = len(codes) - len(pending)
    print(f"[download] universe={len(codes)} cached={skipped} pending={len(pending)} "
          f"workers={workers} budget={budget_seconds:.0f}s", flush=True)
    if not pending:
        return {"universe": len(codes), "cached": skipped, "attempted": 0,
                "succeeded": 0, "failed": 0, "stopped_by_budget": False}

    started = time.monotonic()
    deadline = started + budget_seconds
    succeeded = failed = interrupted = attempted = 0
    stopped_by_budget = False
    by_code = {c: i for i, c in enumerate(codes)}
    # Champion codes are already first; preserve the requested deterministic order.
    pending.sort(key=by_code.__getitem__)
    ctx = __import__("multiprocessing").get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                initializer=init_worker) as pool:
        futures: dict[cf.Future, str] = {}
        iterator = iter(pending)
        exhausted = False
        last_print = started

        def submit_more() -> None:
            nonlocal exhausted, stopped_by_budget
            while not exhausted and len(futures) < workers * 2:
                if time.monotonic() >= deadline:
                    stopped_by_budget = True
                    return
                try:
                    code = next(iterator)
                except StopIteration:
                    exhausted = True
                    return
                futures[pool.submit(download_one, code)] = code

        submit_more()
        while futures:
            if time.monotonic() >= deadline and not stopped_by_budget:
                stopped_by_budget = True
                for future in futures:
                    future.cancel()
                # BaoStock socket calls can ignore future.cancel() and even
                # socket timeouts.  Terminate blocked workers so the context
                # manager's shutdown cannot wait forever past the budget.
                for worker in tuple(getattr(pool, "_processes", {}).values()):
                    try:
                        worker.terminate()
                    except Exception:
                        pass
            done, _ = cf.wait(futures, timeout=2.0, return_when=cf.FIRST_COMPLETED)
            for future in done:
                code = futures.pop(future)
                if future.cancelled():
                    continue
                attempted += 1
                try:
                    result = future.result()
                    if result["ok"]:
                        succeeded += 1
                    else:
                        failed += 1
                        print(f"[download] FAIL {code}: {result.get('error')}", flush=True)
                except Exception as exc:
                    error = f"worker future: {type(exc).__name__}: {exc}"
                    if stopped_by_budget and is_complete(code):
                        succeeded += 1
                        continue
                    if stopped_by_budget and isinstance(exc, (BrokenProcessPool,
                                                              ConnectionResetError, EOFError)):
                        interrupted += 1
                        print(f"[download] INTERRUPTED {code}: budget stop; remains pending", flush=True)
                        continue
                    failed += 1
                    print(f"[download] FAIL {code}: {error}", flush=True)
                    try:
                        atomic_json(status_path(code), {
                            "code": code, "version": FEATURE_VERSION, "success": False,
                            "start_date": START_DATE, "end_date": END_DATE,
                            "attempts": 0, "updated_at": utc_now(), "error": error,
                        })
                    except Exception:
                        pass
            now = time.monotonic()
            if now - last_print >= 15 or attempted % 50 == 0 and done:
                elapsed = now - started
                rate = attempted / elapsed if elapsed else 0
                remaining = len(pending) - attempted
                eta = remaining / rate if rate > 0 else float("nan")
                print(f"[download] finished={attempted}/{len(pending)} ok={succeeded} "
                      f"failed={failed} elapsed={elapsed:.0f}s rate={rate:.2f}/s "
                      f"eta={eta:.0f}s running={len(futures)}", flush=True)
                last_print = now
            if not stopped_by_budget:
                submit_more()
            elif all(f.done() for f in futures):
                for future in list(futures):
                    if future.done():
                        # Consume results through the normal path on the next iteration only
                        # if already in done; avoid losing exceptions during cancellation.
                        pass
                if not done:
                    # Wait for the running queries; keep consuming completed futures.
                    continue
            if stopped_by_budget and all(f.done() for f in futures):
                # The loop will process completed futures; break once dictionary drains.
                pass

    elapsed = time.monotonic() - started
    incomplete_after = sum(1 for code in codes if not is_complete(code))
    print(f"[download] done attempted={attempted} ok={succeeded} failed={failed} "
          f"elapsed={elapsed:.1f}s stopped_by_budget={stopped_by_budget} "
          f"incomplete={incomplete_after}", flush=True)
    return {"universe": len(codes), "cached": skipped, "attempted": attempted,
            "succeeded": succeeded, "failed": failed,
            "incomplete_after_run": incomplete_after,
            "pending_after_run": incomplete_after,
            "elapsed_sec": round(elapsed, 2), "stopped_by_budget": stopped_by_budget}


def aggregate_daily(codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    final_rows: list[dict] = []
    daily_frames: list[pd.DataFrame] = []
    statuses: list[dict] = []
    for code in codes:
        status = read_status(code)
        if status:
            statuses.append(status)
        if not is_complete(code):
            continue
        path = daily_path(code)
        if status and int(status.get("rows") or 0) == 0:
            continue
        try:
            daily = pd.read_csv(path, dtype={"code": str})
        except Exception as exc:
            print(f"[aggregate] skip unreadable {code}: {exc}", flush=True)
            continue
        if daily.empty:
            continue
        daily["date"] = daily["date"].astype(str)
        daily = daily.sort_values("date").drop_duplicates("date", keep="last")
        daily_frames.append(daily)
        n_all_days = int(daily["date"].nunique())
        first_date = daily["date"].min()
        last_date = daily["date"].max()
        # The requested span contains 21 sessions for the sample stock.  All
        # sessions remain in the optional daily file; final 20d factors use
        # the latest 20 sessions so "5d minus 20d" has a consistent horizon.
        daily = daily.tail(20).copy()
        row: dict = {"code": code, "n_days": n_all_days,
                     "n_window_days": int(daily["date"].nunique()),
                     "first_date": first_date, "last_date": last_date}
        valid_open = daily["open30_ret"].notna() if "open30_ret" in daily else pd.Series(False, index=daily.index)
        row["n_valid_days"] = int(valid_open.sum())

        for source, target in MEAN_SPECS.items():
            values = pd.to_numeric(daily[source], errors="coerce").dropna()
            row[target] = float(values.mean()) if len(values) >= MIN_DAYS else np.nan

        last20 = daily.tail(20)
        max_values = pd.to_numeric(last20["max_abs5m_ret"], errors="coerce").dropna()
        row["im_max_abs5m_ret_max20"] = (float(max_values.max()) if len(max_values) >= MIN_DAYS else np.nan)
        dd_values = pd.to_numeric(last20["max_drawdown"], errors="coerce").dropna()
        row["im_max_drawdown_worst20"] = (float(dd_values.min()) if len(dd_values) >= MIN_DAYS else np.nan)

        paired = last20[["open30_ret", "tail30_ret"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(paired) >= 8 and paired["open30_ret"].std() > 0 and paired["tail30_ret"].std() > 0:
            row["im_open30_tail30_corr20"] = float(paired["open30_ret"].corr(paired["tail30_ret"]))
        else:
            row["im_open30_tail30_corr20"] = np.nan

        up_flags = pd.to_numeric(daily["early_up_tail_down_flag"], errors="coerce").dropna()
        row["im_early_up_tail_down_rate"] = float(up_flags.mean()) if len(up_flags) >= 3 else np.nan

        for source, target in CHANGE_SPECS.items():
            values = pd.to_numeric(daily[source], errors="coerce")
            recent = values.tail(5).dropna()
            full = values.dropna()
            if len(recent) >= 3 and len(full) >= MIN_DAYS:
                row[target] = float(recent.mean() - full.mean())
            else:
                row[target] = np.nan
        final_rows.append(row)

    signal = pd.DataFrame(final_rows)
    if signal.empty:
        signal = pd.DataFrame(columns=["code", "n_days", "first_date", "last_date"] + FACTOR_COLUMNS)
    all_daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame(columns=DAILY_COLUMNS)

    unsuccessful = [s for s in statuses if not s.get("success")]
    interrupted = [s for s in unsuccessful if any(token in str(s.get("error") or "")
                    for token in ("BrokenProcessPool", "ConnectionResetError", "EOFError"))]
    failed = [s for s in unsuccessful if s not in interrupted]
    successful = [s for s in statuses if s.get("success")]
    observed_dates = sorted(all_daily["date"].unique().tolist()) if len(all_daily) else []
    metadata = {
        "status_records": len(statuses),
        "successful_query_status": len(successful),
        "failed_status": len(failed),
        "worker_interrupted_status": len(interrupted),
        "worker_interrupted_codes": [s.get("code") for s in interrupted],
        "empty_query_success": sum(1 for s in successful if int(s.get("rows") or 0) == 0),
        "successful_with_retries": sum(1 for s in successful if int(s.get("attempts") or 1) > 1),
        "attempt_distribution": {str(k): sum(1 for s in statuses if s.get("attempts") == k)
                                 for k in sorted({s.get("attempts") for s in statuses if s.get("attempts") is not None})},
        "stocks_with_daily_rows": int(signal["code"].nunique()) if len(signal) else 0,
        "stocks_with_any_factor": int(signal[FACTOR_COLUMNS].notna().any(axis=1).sum()) if len(signal) else 0,
        "daily_feature_rows": int(len(all_daily)),
        "observed_trading_days": len(observed_dates),
        "observed_dates": observed_dates,
        "median_days_per_stock": float(signal["n_days"].median()) if len(signal) else None,
        "median_n_bars": float(all_daily["n_bars"].median()) if len(all_daily) else None,
        "full_48_bar_day_fraction": float((all_daily["n_bars"] == 48).mean()) if len(all_daily) else None,
        "failure_codes": [s.get("code") for s in failed],
    }
    query_seconds = np.array([float(s.get("elapsed_sec")) for s in successful
                              if s.get("elapsed_sec") is not None], dtype=float)
    if len(query_seconds):
        metadata["query_elapsed_sec_median"] = float(np.median(query_seconds))
        metadata["query_elapsed_sec_p95"] = float(np.quantile(query_seconds, 0.95))
    return signal, all_daily, metadata


def as_bool(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)

    def convert(value) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if pd.isna(value):
            return False
        return str(value).strip().lower() in {"1", "1.0", "true", "t", "yes", "y"}

    return series.reindex(index).map(convert)


def evaluate(signal: pd.DataFrame, universe: pd.DataFrame, returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    codes = universe["code"].tolist()
    names = universe.set_index("code")["name_current_not_pit"].to_dict() if "name_current_not_pit" in universe else {}
    signal = signal.drop_duplicates("code", keep="last").set_index("code")
    signal = signal.reindex(codes)
    ret = returns.drop_duplicates("code", keep="last").set_index("code").reindex(codes)

    open_limit = as_bool(ret.get("entry_open_at_limit_approx"), ret.index)
    one_word = as_bool(ret.get("entry_one_word_limit_approx"), ret.index)
    unbuyable_open = open_limit | one_word
    post_action = as_bool(ret.get("post_company_action_gap_flag"), ret.index)
    flags = pd.DataFrame({
        "unbuyable_open": unbuyable_open,
        "post_company_action": post_action,
    }, index=ret.index)

    percentiles = signal[FACTOR_COLUMNS].rank(pct=True, method="average")
    observed = signal[FACTOR_COLUMNS].notna().any(axis=1)
    observed_n = int(observed.sum())
    screen_rows: list[dict] = []
    selection_rows: list[dict] = []
    labels = {
        "open_to_last": "raw_ret_0911open_to_last",
        "close_to_last": "raw_ret_0910close_to_last",
    }

    for factor in FACTOR_COLUMNS:
        values = pd.to_numeric(signal[factor], errors="coerce")
        coverage = float(values.notna().mean())
        factor_n = int(values.notna().sum())
        for direction in (1, -1):
            score = values * direction
            ranking = pd.DataFrame({"code": codes, "score": score.to_numpy()})
            ranking = ranking.dropna(subset=["score"]).sort_values(
                ["score", "code"], ascending=[False, True], kind="mergesort")
            for top_n in TOP_NS:
                if len(ranking) < top_n:
                    continue
                chosen = ranking.head(top_n).copy()
                top_codes = chosen["code"].tolist()
                champion_codes = [c for c in top_codes if c in CHAMPIONS]
                for rank, item in enumerate(chosen.itertuples(index=False), 1):
                    code = item.code
                    selection_rows.append({
                        "factor": factor, "direction": direction, "top_n": top_n,
                        "rank": rank, "code": code, "name": names.get(code),
                        "factor_value": values.get(code), "factor_percentile_high": percentiles.loc[code, factor],
                        "score_direction_adjusted": item.score,
                        "main_return_open_to_last": ret["raw_ret_0911open_to_last"].get(code, np.nan),
                        "aux_return_close_to_last": ret["raw_ret_0910close_to_last"].get(code, np.nan),
                        "unbuyable_open": bool(flags.loc[code, "unbuyable_open"]),
                        "post_company_action_gap": bool(flags.loc[code, "post_company_action"]),
                        "champion": code in CHAMPIONS,
                    })

                for label_name, return_col in labels.items():
                    returns_all = pd.to_numeric(ret[return_col], errors="coerce")
                    valid = returns_all.reindex(top_codes)
                    masks = {
                        "raw": pd.Series(True, index=top_codes),
                        "no_open_limit": ~unbuyable_open.reindex(top_codes),
                        "clean": (~unbuyable_open.reindex(top_codes) &
                                  ~post_action.reindex(top_codes)),
                    }
                    if label_name == "close_to_last":
                        # The auxiliary label starts at the 09/10 close, so
                        # clean_no_action is its economically aligned filter;
                        # next-open limit samples are still shown for audit.
                        masks["clean_no_action"] = ~post_action.reindex(top_codes)
                    for sample, extra_mask in masks.items():
                        use = valid.notna() & extra_mask.fillna(False)
                        sample_codes = valid.index[use].tolist()
                        sample_returns = valid.loc[use]
                        n = int(len(sample_returns))
                        mean_ret = float(sample_returns.mean()) if n else np.nan
                        median_ret = float(sample_returns.median()) if n else np.nan
                        win_rate = float((sample_returns > 0).mean()) if n else np.nan
                        screen_rows.append({
                            "label": label_name, "sample": sample, "factor": factor,
                            "direction": direction, "top_n": top_n,
                            "coverage": coverage,
                            "coverage_within_observed": factor_n / observed_n if observed_n else np.nan,
                            "factor_n": factor_n,
                            "n_selected": len(top_codes), "n": n,
                            "mean_return": mean_ret, "median_return": median_ret,
                            "win_rate": win_rate,
                            "champion_hit": len(champion_codes),
                            "champion_codes": ",".join(champion_codes),
                            "champion_hit_after_filters": sum(c in CHAMPIONS for c in sample_codes),
                            "champion_codes_after_filters": ",".join(c for c in sample_codes if c in CHAMPIONS),
                            "top_codes": ",".join(top_codes),
                            "sample_codes": ",".join(sample_codes),
                            "excluded_unbuyable_open": int(unbuyable_open.reindex(top_codes).fillna(False).sum()),
                            "excluded_post_action": int(post_action.reindex(top_codes).fillna(False).sum()),
                        })

    screen = pd.DataFrame(screen_rows)
    selections = pd.DataFrame(selection_rows)

    champion_rows: list[dict] = []
    for code in CHAMPIONS:
        for factor in FACTOR_COLUMNS:
            value = pd.to_numeric(signal.get(factor), errors="coerce").get(code, np.nan)
            pct = percentiles.loc[code, factor] if code in percentiles.index else np.nan
            champion_rows.append({
                "code": code, "name": names.get(code), "factor": factor,
                "value": value, "percentile_high": pct,
                "universe_factor_n": int(signal[factor].notna().sum()),
                "universe_n": len(codes),
                "main_return_open_to_last": ret["raw_ret_0911open_to_last"].get(code, np.nan),
                "aux_return_close_to_last": ret["raw_ret_0910close_to_last"].get(code, np.nan),
                "unbuyable_open": bool(flags.loc[code, "unbuyable_open"]) if code in flags.index else None,
                "post_company_action_gap": bool(flags.loc[code, "post_company_action"]) if code in flags.index else None,
            })
    champions = pd.DataFrame(champion_rows)

    benchmark_rows: list[dict] = []
    for label_name, return_col in labels.items():
        all_returns = pd.to_numeric(ret[return_col], errors="coerce")
        label_masks = {
            "raw": pd.Series(True, index=ret.index),
            "no_open_limit": ~unbuyable_open,
            "clean": ~unbuyable_open & ~post_action,
        }
        if label_name == "close_to_last":
            label_masks["clean_no_action"] = ~post_action
        for sample, flag_mask in label_masks.items():
            use = observed & all_returns.notna() & flag_mask
            values = all_returns[use]
            benchmark_rows.append({
                "label": label_name, "sample": sample, "n": int(len(values)),
                "mean_return": float(values.mean()) if len(values) else np.nan,
                "median_return": float(values.median()) if len(values) else np.nan,
                "win_rate": float((values > 0).mean()) if len(values) else np.nan,
            })

    board_rows = []
    for board, prefixes in {
        "SH_main_60": ("60",), "STAR_68": ("68",),
        "SZ_main_00": ("00",), "ChiNext_30": ("30",),
    }.items():
        board_codes = [c for c in codes if c.startswith(prefixes)]
        board_observed = [c for c in board_codes if bool(observed.get(c, False))]
        board_rows.append({"board": board, "eligible_n": len(board_codes),
                           "observed_n": len(board_observed),
                           "coverage": len(board_observed) / len(board_codes) if board_codes else np.nan})

    eval_meta = {
        "universe_n": len(codes),
        "observed_factor_n": observed_n,
        "observed_factor_fraction": observed_n / len(codes),
        "benchmark_all_observed_equal_weight": benchmark_rows,
        "board_coverage": board_rows,
        "main_label_n": int(pd.to_numeric(ret["raw_ret_0911open_to_last"], errors="coerce").notna().sum()),
        "aux_label_n": int(pd.to_numeric(ret["raw_ret_0910close_to_last"], errors="coerce").notna().sum()),
        "unbuyable_open_n": int(unbuyable_open.sum()),
        "post_company_action_n": int(post_action.sum()),
        "clean_rule_main": "valid label AND not next-open/one-word limit AND not post_company_action_gap_flag",
        "clean_rule_aux": "valid label AND not post_company_action_gap_flag; next-open limit not an 09/10-close entry filter",
        "coverage_denominator": len(codes),
        "percentile": "average rank among nonmissing factor values in the current signal file; high=larger raw value",
        "return_units": "decimal simple raw return, not annualized and not dividend-adjusted",
        "selection": "factor ranked within all eligible codes; both raw directions; fixed top N before return filtering",
        "warning": "In-sample top-group maxima are exploratory, not stable alpha or an executable backtest.",
        "partial_coverage_warning": "If coverage is partial, downloads followed champions then sorted codes; unreached stocks are not random and exchange/board composition can be biased. TopN is only among observed nonmissing values.",
    }
    return screen, selections, champions, eval_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="limit prioritized universe for a smoke run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget-seconds", type=float, default=1080)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.workers != 4:
        print(f"[config] workers={args.workers}; requested production default is 4", flush=True)

    universe = pd.read_csv(SIGNAL_PATH, dtype={"code": str}, encoding="utf-8-sig")
    universe["code"] = universe["code"].str.zfill(6)
    eligible = universe[universe["eligible"].fillna(False).astype(bool)].copy()
    eligible = eligible.drop_duplicates("code", keep="last").sort_values("code")
    remaining = [c for c in eligible["code"].tolist() if c not in CHAMPIONS]
    codes = CHAMPIONS + remaining
    if args.limit and args.limit > 0:
        codes = codes[: args.limit]
    eligible = eligible.set_index("code").reindex(codes).reset_index()
    returns = pd.read_csv(RETURN_PATH, dtype={"code": str}, encoding="utf-8-sig")
    returns["code"] = returns["code"].str.zfill(6)

    started = time.monotonic()
    previous_summary_path = OUT / "intraday_summary.json"
    previous_summary = {}
    if previous_summary_path.exists():
        try:
            previous_summary = json.loads(previous_summary_path.read_text(encoding="utf-8"))
        except Exception:
            previous_summary = {}
    download_meta = (previous_summary.get("download") or {"skipped": True}) if args.evaluate_only else {"skipped": True}
    if not args.evaluate_only:
        download_meta = run_download(codes, args.workers, args.budget_seconds)
        if args.download_only:
            print("[download-only] skipping aggregation/evaluation", flush=True)
            return

    signal, daily, data_meta = aggregate_daily(codes)
    signal = eligible[["code", "name_current_not_pit"]].merge(
        signal, on="code", how="left")
    label_cols = ["code", "raw_ret_0911open_to_last", "raw_ret_0910close_to_last",
                  "entry_open_at_limit_approx", "entry_one_word_limit_approx",
                  "post_company_action_gap_flag"]
    signal = signal.merge(returns[label_cols], on="code", how="left")

    day_counts = signal.set_index("code")["n_days"]
    any_factor = signal[FACTOR_COLUMNS].notna().any(axis=1)
    any_factor.index = signal["code"]

    def coverage_status(code: str) -> str:
        status = read_status(code)
        if status and not status.get("success"):
            error_text = str(status.get("error") or "")
            if any(token in error_text for token in ("BrokenProcessPool", "ConnectionResetError", "EOFError")):
                return "interrupted_pending_retry"
            return "failed"
        if not is_complete(code):
            return "pending"
        if int(status.get("rows") or 0) == 0:
            return "empty_query"
        if pd.isna(day_counts.get(code)):
            return "unreadable_or_missing_daily"
        if not bool(any_factor.get(code, False)):
            return "insufficient_valid_days"
        return "ok"

    signal["coverage_status"] = [coverage_status(c) for c in signal["code"]]
    signal["cache_update_utc"] = [
        (read_status(c) or {}).get("updated_at") for c in signal["code"]]
    front = ["code", "name_current_not_pit", "coverage_status", "n_days", "n_window_days",
             "n_valid_days", "first_date", "last_date"]
    signal = signal[front + [c for c in signal.columns if c not in front + ["cache_update_utc"]] + ["cache_update_utc"]]
    signal.to_csv(OUT / "intraday_signal.csv", index=False, encoding="utf-8-sig")
    if len(daily):
        daily.to_csv(OUT / "intraday_daily_features.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=DAILY_COLUMNS).to_csv(
            OUT / "intraday_daily_features.csv", index=False, encoding="utf-8-sig")

    screen, selections, champions, eval_meta = evaluate(signal, eligible, returns)
    screen.to_csv(OUT / "intraday_factor_screen.csv", index=False, encoding="utf-8-sig")
    selections.to_csv(OUT / "intraday_top_selections.csv", index=False, encoding="utf-8-sig")
    champions.to_csv(OUT / "intraday_champion_values.csv", index=False, encoding="utf-8-sig")

    status_rows = []
    for code in codes:
        status = read_status(code)
        if status and not status.get("success"):
            error_text = str(status.get("error") or "")
            kind = ("worker_interrupted" if any(token in error_text for token in
                    ("BrokenProcessPool", "ConnectionResetError", "EOFError"))
                    else "failed")
            status_rows.append({"code": code, "kind": kind, "attempts": status.get("attempts"),
                                "error": error_text, "updated_at": status.get("updated_at")})
    failures = pd.DataFrame(status_rows, columns=["code", "kind", "attempts", "error", "updated_at"])
    failures.to_csv(OUT / "intraday_failures.csv", index=False, encoding="utf-8-sig")

    coverage = {c: float(signal[c].notna().mean()) for c in FACTOR_COLUMNS}
    best = screen[(screen["label"] == "open_to_last") & (screen["sample"] == "clean")].copy()
    best = best.sort_values(["mean_return", "median_return"], ascending=False).head(15)
    best_large = screen[(screen["label"] == "open_to_last") &
                        (screen["sample"] == "clean") & (screen["top_n"] >= 10)].copy()
    best_large = best_large.sort_values(
        ["mean_return", "median_return"], ascending=False).head(15)
    status_counts = signal["coverage_status"].value_counts(dropna=False).to_dict()
    data_meta["coverage_status_counts"] = {str(k): int(v) for k, v in status_counts.items()}
    data_meta["pending_or_failed_or_empty"] = int((signal["coverage_status"] != "ok").sum())
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/deep_intraday_factors.py",
        "feature_version": FEATURE_VERSION,
        "requested_start_date": START_DATE,
        "requested_end_date": END_DATE,
        "as_of_date": END_DATE,
        "adjustflag": "3 = BaoStock unadjusted 5-minute OHLCV",
        "price_volume_units": "OHLC in raw CNY/share; volume in shares; amount in CNY; returns and ratios decimal",
        "universe": "signal_factor_values_all.csv eligible=1; champions prioritized",
        "download": download_meta,
        "download_budget_sec": args.budget_seconds if not args.evaluate_only else 1080,
        "single_stock_preflight": {
            "code": "002242", "date_span": "2026-08-13..2026-09-10",
            "days": 21, "raw_rows": 1008, "query_sec": 0.428,
        },
        "data_coverage": data_meta,
        "evaluation": eval_meta,
        "factor_count": len(FACTOR_COLUMNS),
        "factor_coverage_fraction": coverage,
        "factor_definitions": FACTOR_DEFINITIONS,
        "cache": str(CACHE.relative_to(ROOT)),
        "local_aggregation_evaluation_sec": round(time.monotonic() - started, 2),
        "total_wall_clock_note": "For a download run, add download.elapsed_sec; cached evaluate-only time is local aggregation/evaluation only.",
        "best_in_sample_main_clean": json.loads(best.to_json(orient="records")),
        "best_in_sample_main_clean_top10plus": json.loads(best_large.to_json(orient="records")),
        "blockers": [],
    }
    if data_meta["failed_status"] or data_meta["worker_interrupted_status"] or download_meta.get("stopped_by_budget"):
        summary["blockers"].append("Partial coverage: budget stop and/or failed/interrupted downloads; rerun resumes cache. BrokenProcessPool states remain retryable and are not security-specific query failures.")
    if data_meta["stocks_with_any_factor"] < len(codes):
        summary["blockers"].append("Some stocks have no cached minutes or fewer than MIN_DAYS valid sessions; see failures/status and n_days.")
    (OUT / "intraday_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"[aggregate] stocks={len(signal)} daily_rows={len(daily)} "
          f"days={data_meta['observed_trading_days']} failed={data_meta['failed_status']} "
          f"any_factor={data_meta['stocks_with_any_factor']}", flush=True)
    print("[screen] best main-open clean in-sample rows (not stable alpha):", flush=True)
    print(best[["factor", "direction", "top_n", "n", "mean_return", "median_return",
                "win_rate", "champion_hit", "top_codes"]].head(12).to_string(index=False), flush=True)
    print(f"[output] {OUT / 'intraday_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
