"""2026-09-10 -> 2026-12-10 A股独立复核。

仅写 artifacts/three_month_double/stock_*。本地 CSV 为未复权数据；腾讯 qfq/raw
用于复核收益、公司行动与 2026-09-11 开盘可成交性。信号严格截止 2026-09-10。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "three_month_double"
DATA = Path(r"D:\work\quant\stock_data\csv")
IFIND = OUT / "ifind_top50.csv"
SIGNAL_DATE = "2026-09-10"
ENTRY_DATE = "2026-09-11"
END_DATE = "2026-12-10"
FETCH_START = "2026-08-01"
CAPITAL = 1_000_000.0
COMMISSION_RATE = 0.0003
MIN_COMMISSION = 5.0
STAMP_DUTY_RATE = 0.0005
TRANSFER_RATE = 0.00001
SLIPPAGE_RATE = 0.0005
TOP_NS = (1, 3, 5, 10, 20)
FACTORS = (
    "mom20", "mom60", "mom120_20", "rev5", "max21", "downside_vol60",
    "amihud20", "vol_scaled_mom", "stable_mom",
)
INDEX_CODE = "000001"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
QFETCH_URLS = (
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
    "?param={symbol},day,{start},{end},160,qfq",
    "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    "?param={symbol},day,{start},{end},160,qfq",
)
RAW_URLS = (
    "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"
    "?param={symbol},day,{start},{end},160",
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/kline/kline"
    "?param={symbol},day,{start},{end},160",
)


def code_of(path: Path) -> str:
    m = re.fullmatch(r"daily_(\d{6})\.csv", path.name)
    return m.group(1) if m else ""


def symbol_of(code: str) -> str:
    return ("sh" if code.startswith("6") else "sz") + code


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (float,)):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return str(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(name: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(
        json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_csv(name: str, df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def read_csv_code(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, dtype={"code": str}, encoding="utf-8-sig")


def safe_ratio(a: float, b: float) -> float:
    return float(a / b - 1.0) if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def limit_price(prev_close: float, pct: float) -> float:
    # 交易所最小价位为分，四舍五入（half-up），不是银行家舍入。
    return float(
        (Decimal(str(prev_close)) * Decimal(str(1 + pct))).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    )


def factor_values(hist: pd.DataFrame) -> dict[str, float]:
    close = hist["close"].to_numpy(dtype=float)
    amount = hist["amount"].to_numpy(dtype=float) if "amount" in hist else np.array([])
    n = len(close)
    out = {k: np.nan for k in FACTORS}
    if n < 7 or not np.all(np.isfinite(close[-7:])) or np.any(close[-7:] <= 0):
        return out

    def ret_back(k: int) -> float:
        return safe_ratio(close[-1], close[-1 - k]) if n > k else np.nan

    mom20 = ret_back(20)
    mom60 = ret_back(60)
    out["mom20"] = mom20
    out["mom60"] = mom60
    out["rev5"] = -ret_back(5)
    if n >= 121:
        # t-20 收盘 / t-120 收盘 - 1，跳过最近20个交易日。
        out["mom120_20"] = safe_ratio(close[-21], close[-121])

    rets = close[1:] / close[:-1] - 1.0
    if len(rets) >= 21:
        out["max21"] = -float(np.max(rets[-21:]))
    if len(rets) >= 60:
        r60 = rets[-60:]
        downside = np.minimum(r60, 0.0)
        out["downside_vol60"] = -float(np.sqrt(np.mean(downside ** 2)))
        sd60 = float(np.std(r60, ddof=1))
        out["stable_mom"] = float(np.mean(r60) / sd60) if sd60 > 1e-12 else np.nan
    if len(rets) >= 20:
        r20 = rets[-20:]
        sd20 = float(np.std(r20, ddof=1))
        vol20_annual = sd20 * math.sqrt(252)
        out["vol_scaled_mom"] = mom20 / vol20_annual if vol20_annual > 1e-12 else np.nan
        if len(amount) == n:
            # 收益 r_i 与成交额 amount_i 对齐；只取最后20个交易日。
            rr = close[-20:] / close[-21:-1] - 1.0
            aa = amount[-20:]
            valid = np.isfinite(rr) & np.isfinite(aa) & (aa > 0)
            if valid.sum() >= 10:
                out["amihud20"] = float(np.mean(np.abs(rr[valid]) / aa[valid]))
    return out


def scan_local(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    files = sorted(data_dir.glob("daily_*.csv"))
    records: list[dict[str, Any]] = []
    gap_events: list[dict[str, Any]] = []
    read_errors: list[dict[str, str]] = []
    selected_paths = [
        p for p in files
        if (c := code_of(p)) and c.startswith(("00", "30", "60", "68"))
    ]
    started = time.time()
    for num, path in enumerate(selected_paths, 1):
        code = code_of(path)
        try:
            header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
            wanted = ["date", "open", "high", "low", "close", "volume", "amount"]
            usecols = [c for c in wanted if c in header.columns]
            df = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig")
            if "date" not in df or "close" not in df:
                raise ValueError("missing date/close")
            df["date"] = df["date"].astype(str).str.slice(0, 10)
            df = df[(df["date"] <= END_DATE) & (df["date"] >= "1990-01-01")]
            parsed_dates = pd.to_datetime(df["date"], errors="coerce")
            df = df[parsed_dates.dt.weekday < 5]
            df = df.drop_duplicates("date", keep="last").sort_values("date")
            for col in ("open", "high", "low", "close", "volume", "amount"):
                if col not in df:
                    df[col] = np.nan
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if df.empty:
                continue
            dates = df["date"].to_numpy()
            pos = int(np.searchsorted(dates, SIGNAL_DATE))
            has_signal = pos < len(dates) and dates[pos] == SIGNAL_DATE
            hist = df.iloc[: pos + 1] if has_signal else df.iloc[:pos]
            signal_row = df.iloc[pos] if has_signal else None
            last = df.iloc[-1]
            first_date = str(df["date"].iloc[0])
            rec: dict[str, Any] = {
                "code": code,
                "first_date": first_date,
                "last_date_local": str(last["date"]),
                "bars_total_local": int(len(df)),
                "bars_on_0910": int(len(hist)),
                "listed_years_on_0910": (
                    pd.Timestamp(SIGNAL_DATE) - pd.Timestamp(first_date)
                ).days / 365.25,
                "has_0910_bar": bool(has_signal),
                "close_0910": float(signal_row["close"]) if has_signal else np.nan,
                "volume_0910": float(signal_row["volume"]) if has_signal else np.nan,
                "amount_0910": float(signal_row["amount"]) if has_signal else np.nan,
                "close_last_local": float(last["close"]),
                "has_post_0910_bar": bool(has_signal and str(last["date"]) > SIGNAL_DATE),
            }
            if has_signal:
                h20 = hist.tail(20)
                amount20 = float(h20["amount"].mean()) if h20["amount"].notna().any() else np.nan
                traded = bool(
                    np.isfinite(signal_row["volume"]) and signal_row["volume"] > 0
                    and (not np.isfinite(signal_row["amount"]) or signal_row["amount"] > 0)
                )
                rec.update({
                    "amount20": amount20,
                    "traded_0910": traded,
                    "price_ge_1": bool(rec["close_0910"] >= 1.0),
                    "amount20_ge_20m": bool(np.isfinite(amount20) and amount20 >= 20_000_000),
                    "history_ge_120": bool(len(hist) >= 120),
                    "eligible_scan": bool(
                        rec["close_0910"] >= 1 and np.isfinite(amount20)
                        and amount20 >= 20_000_000 and len(hist) >= 120
                    ),
                    "eligible_ex_ante": bool(
                        rec["close_0910"] >= 1 and np.isfinite(amount20)
                        and amount20 >= 20_000_000 and len(hist) >= 120 and traded
                    ),
                })
                rec.update(factor_values(hist))
                # 形成期异常缺口只作质量标记，不用未来信息，也不擅自改变资格。
                hgap = hist.tail(121).copy()
                if len(hgap) >= 2:
                    prev = hgap["close"].shift(1)
                    gaps = (hgap["open"] / prev - 1.0).abs()
                    rec["formation_max_abs_gap"] = float(gaps.max())
                    rec["formation_gap_flag"] = bool((gaps > 0.35).any())
                else:
                    rec["formation_max_abs_gap"] = np.nan
                    rec["formation_gap_flag"] = False

                post = df.iloc[pos + 1:]
                local_ret = safe_ratio(last["close"], signal_row["close"]) if len(post) else np.nan
                rec["local_ret_0910_to_last"] = local_ret
                if len(post):
                    prev_close = df["close"].iloc[pos:-1].to_numpy(dtype=float)
                    opens = post["open"].to_numpy(dtype=float)
                    gaps = opens / prev_close - 1.0
                    valid = np.isfinite(gaps)
                    abs_gaps = np.abs(gaps)
                    abs_gaps[~valid] = np.nan
                    if np.isfinite(abs_gaps).any():
                        gi = int(np.nanargmax(abs_gaps))
                        rec["max_abs_overnight_gap"] = float(abs_gaps[gi])
                        rec["max_signed_overnight_gap"] = float(gaps[gi])
                        rec["max_gap_date"] = str(post["date"].iloc[gi])
                    else:
                        rec["max_abs_overnight_gap"] = np.nan
                        rec["max_signed_overnight_gap"] = np.nan
                        rec["max_gap_date"] = ""
                    event_idx = np.where(valid & (np.abs(gaps) > 0.35))[0]
                    rec["gap_event_count"] = int(len(event_idx))
                    rec["company_action_gap_flag"] = bool(len(event_idx))
                    for ei in event_idx:
                        gap_events.append({
                            "code": code,
                            "date": str(post["date"].iloc[ei]),
                            "prev_close_raw": float(prev_close[ei]),
                            "open_raw": float(opens[ei]),
                            "close_raw": float(post["close"].iloc[ei]),
                            "overnight_gap_raw": float(gaps[ei]),
                            "local_ret_0910_to_last": local_ret,
                        })
                else:
                    rec.update({
                        "local_ret_0910_to_last": np.nan,
                        "max_abs_overnight_gap": np.nan,
                        "max_signed_overnight_gap": np.nan,
                        "max_gap_date": "", "gap_event_count": 0,
                        "company_action_gap_flag": False,
                    })
            else:
                rec.update({
                    "amount20": np.nan, "traded_0910": False,
                    "price_ge_1": False, "amount20_ge_20m": False,
                    "history_ge_120": bool(len(hist) >= 120),
                    "eligible_scan": False, "eligible_ex_ante": False,
                    "local_ret_0910_to_last": np.nan,
                    "max_abs_overnight_gap": np.nan,
                    "max_signed_overnight_gap": np.nan,
                    "max_gap_date": "", "gap_event_count": 0,
                    "company_action_gap_flag": False,
                })
                rec.update({k: np.nan for k in FACTORS})
                rec["formation_max_abs_gap"] = np.nan
                rec["formation_gap_flag"] = False
            records.append(rec)
        except Exception as exc:  # 单只坏文件不能中断全市场扫描。
            read_errors.append({"code": code, "error": f"{type(exc).__name__}: {exc}"})
        if num % 500 == 0:
            print(f"local scan {num}/{len(selected_paths)}", flush=True)

    scan = pd.DataFrame(records)
    # 当前名称仅用于展示和近似 ST 判断，不是 2026-09-10 的 PIT 名称。
    try:
        names = pd.read_csv(data_dir / "stock_list.csv", dtype=str, encoding="utf-8-sig")
        name_map = dict(zip(names["code"], names["name"]))
    except Exception:
        name_map = {}
    scan["name_current_not_pit"] = scan["code"].map(name_map).fillna("")
    scan["local_raw_double"] = scan["local_ret_0910_to_last"] >= 1.0
    scan["suspect_double_ge80pct"] = scan["local_ret_0910_to_last"] >= 0.8
    ranked = scan[scan["local_ret_0910_to_last"].notna()].copy()
    ranked = ranked.sort_values(["local_ret_0910_to_last", "code"], ascending=[False, True])
    ranked["local_rank_all"] = np.arange(1, len(ranked) + 1)
    scan = scan.merge(ranked[["code", "local_rank_all"]], on="code", how="left")
    eligible_ranked = ranked[ranked["eligible_scan"]].copy()
    eligible_ranked["local_rank_eligible"] = np.arange(1, len(eligible_ranked) + 1)
    scan = scan.merge(eligible_ranked[["code", "local_rank_eligible"]], on="code", how="left")
    scan = scan.sort_values(["local_rank_all", "code"], na_position="last")
    gaps = pd.DataFrame(gap_events)
    errors = pd.DataFrame(read_errors)
    write_csv("stock_local_scan.csv", scan)
    write_csv("stock_local_top100.csv", scan.nsmallest(100, "local_rank_all"))
    write_csv("stock_local_suspect_doubles.csv", scan[scan["suspect_double_ge80pct"]])
    write_csv("stock_local_gap_events.csv", gaps)
    write_csv("stock_local_read_errors.csv", errors)
    summary = {
        "data_dir": str(data_dir),
        "ordinary_files": len(selected_paths),
        "scanned_rows": len(scan),
        "read_errors": len(read_errors),
        "has_0910_bar": int(scan["has_0910_bar"].sum()),
        "eligible_scan": int(scan["eligible_scan"].sum()),
        "eligible_ex_ante": int(scan["eligible_ex_ante"].sum()),
        "raw_doubles": int(scan["local_raw_double"].sum()),
        "suspect_ge80pct": int(scan["suspect_double_ge80pct"].sum()),
        "gap_event_count": len(gaps),
        "gap_flagged_stocks": int(scan["company_action_gap_flag"].sum()),
        "last_date_distribution": scan["last_date_local"].value_counts().head(15).to_dict(),
        "elapsed_seconds": round(time.time() - started, 2),
        "factor_definitions": {
            "mom20": "close[t]/close[t-20]-1",
            "mom60": "close[t]/close[t-60]-1",
            "mom120_20": "close[t-20]/close[t-120]-1",
            "rev5": "-(close[t]/close[t-5]-1)",
            "max21": "-max(daily_ret last 21)",
            "downside_vol60": "-sqrt(mean(min(ret,0)^2)) over last 60 returns",
            "amihud20": "mean(abs(ret_i)/amount_i), last 20 aligned bars; raw yuan",
            "vol_scaled_mom": "mom20/(std(ret,20,ddof=1)*sqrt(252))",
            "stable_mom": "mean(ret,60)/std(ret,60,ddof=1)",
        },
    }
    write_json("stock_scan_summary.json", summary)
    print("scan summary", json.dumps(to_jsonable(summary), ensure_ascii=False)[:1200], flush=True)
    return scan, gaps, summary


def build_ex_ante(scan: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], list[str]]]:
    eligible = scan[scan["eligible_ex_ante"]].copy()
    frames: list[pd.DataFrame] = []
    selections: dict[tuple[str, str], list[str]] = {}
    for factor in FACTORS:
        for direction, ascending in (("high", False), ("low", True)):
            valid = eligible[np.isfinite(eligible[factor])].copy()
            valid = valid.sort_values([factor, "code"], ascending=[ascending, True])
            codes = valid["code"].tolist()
            selections[(factor, direction)] = codes[:20]
            for n in TOP_NS:
                chosen = valid.head(n).copy()
                chosen["factor"] = factor
                chosen["direction"] = direction
                chosen["top_n"] = n
                chosen["rank"] = np.arange(1, len(chosen) + 1)
                frames.append(chosen[[
                    "factor", "direction", "top_n", "rank", "code", "name_current_not_pit",
                    factor, "close_0910", "amount20", "bars_on_0910", "listed_years_on_0910",
                    "formation_gap_flag", "formation_max_abs_gap",
                ]].rename(columns={factor: "factor_value"}))
    candidates = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    cols = [
        "code", "name_current_not_pit", "close_0910", "amount20", "bars_on_0910",
        "listed_years_on_0910", "traded_0910", "formation_gap_flag",
        "formation_max_abs_gap", *FACTORS,
    ]
    values = eligible[cols].sort_values("code")
    write_csv("stock_ex_ante_factor_values.csv", values)
    write_csv("stock_ex_ante_candidates.csv", candidates)
    return values, candidates, selections


def cache_path() -> Path:
    return OUT / "stock_tencent_cache.json"


def load_cache() -> dict[str, Any]:
    path = cache_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict[str, Any]) -> None:
    tmp = OUT / "stock_tencent_cache.tmp"
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_path())


def fetch_one(code: str, adj: str) -> tuple[str, str, str, list[list[Any]], str]:
    symbol = symbol_of(code)
    urls = QFETCH_URLS if adj == "qfq" else RAW_URLS
    last_err = ""
    for attempt in range(3):
        base = urls[min(attempt, len(urls) - 1)]
        url = base.format(symbol=symbol, start=FETCH_START, end=END_DATE)
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT, "Referer": f"https://gu.qq.com/{symbol}/gp"},
                timeout=(8, 25),
            )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            payload = resp.json()
            if payload.get("code") != 0:
                raise RuntimeError(f"code={payload.get('code')} msg={payload.get('msg')}")
            data = payload.get("data", {}).get(symbol, {})
            rows = data.get("qfqday") if adj == "qfq" else None
            source_key = "qfqday"
            if rows is None:
                rows = data.get("day")
                source_key = "day"
            if not rows:
                raise RuntimeError("empty rows")
            return code, adj, source_key, rows, url.split("/")[2]
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(0.4 * (attempt + 1) + random.random() * 0.2)
    return code, adj, "error", [], last_err


def fetch_market_data(codes: set[str], workers: int) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = load_cache()
    jobs: list[tuple[str, str]] = []
    for code in sorted(codes):
        if code == INDEX_CODE:
            continue
        for adj in ("qfq", "raw"):
            key = f"{code}|{adj}|{FETCH_START}|{END_DATE}"
            if key not in cache:
                jobs.append((code, adj))
    # 交易日历使用 000001，也纳入普通股票请求。
    for adj in ("qfq", "raw"):
        key = f"{INDEX_CODE}|{adj}|{FETCH_START}|{END_DATE}"
        if key not in cache:
            jobs.append((INDEX_CODE, adj))
    statuses: list[dict[str, Any]] = []
    print(f"Tencent requests pending: {len(jobs)}; cached keys: {len(cache)}", flush=True)
    done = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_one, c, a): (c, a) for c, a in jobs}
            for fut in as_completed(futures):
                code, adj = futures[fut]
                done += 1
                try:
                    c, a, source_key, rows, detail = fut.result()
                except Exception as exc:
                    statuses.append({"code": code, "adj": adj, "ok": False, "error": str(exc)[:300]})
                    continue
                key = f"{code}|{adj}|{FETCH_START}|{END_DATE}"
                if rows:
                    cache[key] = {
                        "fetched_at": datetime.now().isoformat(timespec="seconds"),
                        "source_key": source_key,
                        "rows": rows,
                    }
                    statuses.append({
                        "code": code, "adj": adj, "ok": True, "rows": len(rows),
                        "source_key": source_key, "host": detail, "error": "",
                    })
                else:
                    statuses.append({"code": code, "adj": adj, "ok": False, "error": detail})
                if done % 25 == 0:
                    save_cache(cache)
                    print(f"Tencent completed {done}/{len(jobs)}", flush=True)
    save_cache(cache)
    # 为本次请求（含缓存）写状态，便于复核缺失。
    all_pairs = [(c, a) for c in sorted(codes | {INDEX_CODE}) for a in ("qfq", "raw")]
    status_map = {(s["code"], s["adj"]): s for s in statuses}
    output_status = []
    for code, adj in all_pairs:
        key = f"{code}|{adj}|{FETCH_START}|{END_DATE}"
        cached = key in cache
        st = status_map.get((code, adj), {})
        output_status.append({
            "code": code, "adj": adj, "ok": cached or bool(st.get("ok")),
            "from_cache": cached and (code, adj) not in status_map,
            "rows": len(cache.get(key, {}).get("rows", [])),
            "source_key": cache.get(key, {}).get("source_key", ""),
            "error": "" if cached else st.get("error", "not_fetched"),
        })
    write_csv("stock_tencent_fetch_status.csv", pd.DataFrame(output_status))

    daily_frames = []
    for key, obj in cache.items():
        try:
            code, adj, start, end = key.split("|")
        except ValueError:
            continue
        if start != FETCH_START or end != END_DATE:
            continue
        rows = obj.get("rows", [])
        for row in rows:
            if len(row) >= 6:
                daily_frames.append({
                    "code": code, "adj": adj, "date": row[0],
                    "open": row[1], "close": row[2], "high": row[3],
                    "low": row[4], "volume_lots": row[5],
                })
    if daily_frames:
        daily = pd.DataFrame(daily_frames)
        for col in ("open", "close", "high", "low", "volume_lots"):
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
        daily = daily.drop_duplicates(["code", "adj", "date"], keep="last")
        daily = daily.sort_values(["code", "adj", "date"])
        write_csv("stock_tencent_daily.csv", daily)
    return cache


def cache_frame(cache: dict[str, Any], code: str, adj: str) -> pd.DataFrame:
    key = f"{code}|{adj}|{FETCH_START}|{END_DATE}"
    rows = cache.get(key, {}).get("rows", [])
    if not rows:
        return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume_lots"])
    df = pd.DataFrame([r[:6] for r in rows], columns=["date", "open", "close", "high", "low", "volume_lots"])
    for col in ("open", "close", "high", "low", "volume_lots"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def row_on(df: pd.DataFrame, date: str) -> pd.Series | None:
    if df.empty:
        return None
    m = df["date"] == date
    return df.loc[m].iloc[0] if m.any() else None


def last_row_on_or_before(df: pd.DataFrame, date: str) -> pd.Series | None:
    if df.empty:
        return None
    sub = df[df["date"] <= date]
    return sub.iloc[-1] if len(sub) else None


def trading_calendar(cache: dict[str, Any]) -> list[str]:
    raw = cache_frame(cache, INDEX_CODE, "raw")
    dates = raw[(raw["date"] >= SIGNAL_DATE) & (raw["date"] <= END_DATE)]["date"].tolist()
    if dates:
        return dates
    # 后备：用本地平安银行交易日。
    df = pd.read_csv(DATA / f"daily_{INDEX_CODE}.csv", encoding="utf-8-sig")
    dates = df[(df["date"] >= SIGNAL_DATE) & (df["date"] <= END_DATE)]["date"].astype(str).tolist()
    return dates


def st_limit_pct(code: str, name: str) -> float:
    if code.startswith(("30", "68")):
        return 0.20
    if "ST" in str(name).upper():
        return 0.05
    return 0.10


def execution_status_at(
    code: str, name: str, qfq: pd.DataFrame, raw: pd.DataFrame,
    signal_date: str, entry_date: str,
) -> dict[str, Any]:
    """近似判断指定下一交易日开盘能否买入；不使用开盘之后的信息做决定。"""
    r_entry = row_on(raw, entry_date)
    q_entry = row_on(qfq, entry_date)
    pct = st_limit_pct(code, name)
    base = {
        "signal_date": signal_date, "entry_date": entry_date,
        "entry_open_raw": np.nan, "entry_open_qfq": np.nan,
        "entry_high_raw": np.nan, "entry_low_raw": np.nan, "entry_close_raw": np.nan,
        "entry_volume_lots": np.nan, "prev_close_raw_signal_or_prior": np.nan,
        "prev_close_qfq_signal_or_prior": np.nan,
        "prev_close_raw_0910_or_prior": np.nan, "prev_close_qfq_0910_or_prior": np.nan,
        "entry_open_gap_qfq": np.nan, "limit_pct_assumed": pct,
        "limit_price_10_raw": np.nan, "limit_price_5_raw": np.nan,
        "open_at_limit_up": False, "open_at_limit_down": False,
        "one_word_limit": False, "possible_st_open_limit": False,
        "buyable": False, "buyable_0911": False,
        "execution_note": "ST历史状态无PIT名单；板块涨跌停为近似，开盘涨停保守排除",
    }
    if r_entry is None or q_entry is None:
        status = "no_entry_bar_suspended_or_missing"
        base.update({"execution_status": status, "buyable": False, "buyable_0911": False})
        return base
    pos = int(raw.index[raw["date"] == entry_date][0])
    prev_raw = raw.iloc[pos - 1] if pos > 0 else None
    qpos = int(qfq.index[qfq["date"] == entry_date][0])
    prev_q = qfq.iloc[qpos - 1] if qpos > 0 else None
    prev_q_close = float(prev_q["close"]) if prev_q is not None else np.nan
    open_q = float(q_entry["open"])
    gap_q = safe_ratio(open_q, prev_q_close)
    volume = float(r_entry["volume_lots"]) if np.isfinite(r_entry["volume_lots"]) else 0.0
    raw_prev = float(prev_raw["close"]) if prev_raw is not None else np.nan
    raw_open = float(r_entry["open"])
    limit10 = limit_price(raw_prev, 0.10) if np.isfinite(raw_prev) else np.nan
    limit5 = limit_price(raw_prev, 0.05) if np.isfinite(raw_prev) else np.nan
    limit_assumed = limit_price(raw_prev, pct) if np.isfinite(raw_prev) else np.nan
    # 若开盘相对前收的raw/qfq比例明显不同，则可能除权，不能拿未复权前收直接算涨跌停。
    ratio_change = (
        (open_q / raw_open) / (prev_q_close / raw_prev) - 1.0
        if np.isfinite(raw_open) and np.isfinite(raw_prev) and raw_open > 0 and raw_prev > 0
        else np.nan
    )
    corporate_action_at_entry = bool(np.isfinite(ratio_change) and abs(ratio_change) > 0.003)
    if corporate_action_at_entry and np.isfinite(gap_q):
        at_assumed = bool(gap_q >= pct - 0.006)
        at_down = bool(gap_q <= -pct + 0.006)
    else:
        at_assumed = bool(np.isfinite(limit_assumed) and raw_open >= limit_assumed - 0.001)
        down_price = limit_price(raw_prev, -pct) if np.isfinite(raw_prev) else np.nan
        at_down = bool(np.isfinite(down_price) and raw_open <= down_price + 0.001)
    high, low, close = float(r_entry["high"]), float(r_entry["low"]), float(r_entry["close"])
    one_word = bool(
        np.isfinite(raw_open) and abs(high - raw_open) < 0.001
        and abs(low - raw_open) < 0.001 and abs(close - raw_open) < 0.001
        and np.isfinite(gap_q) and gap_q >= pct - 0.006
    )
    current_st = "ST" in str(name).upper() and not code.startswith(("30", "68"))
    # 当前名称非ST且开盘已明显高于+5.5%，则当日不可能受5% ST涨停约束。
    possible_st = bool(
        not code.startswith(("30", "68")) and not current_st and np.isfinite(limit5)
        and raw_open >= limit5 - 0.001 and np.isfinite(gap_q) and 0.045 <= gap_q <= 0.055
    )
    if volume <= 0:
        buyable, status = False, "zero_volume_on_entry"
    elif at_assumed or one_word:
        buyable, status = False, "open_at_limit_up_conservative_block"
    elif possible_st:
        buyable, status = False, "possible_historical_5pct_ST_limit_unconfirmed_conservative_block"
    else:
        buyable, status = True, "normal_open_not_at_limit_approx"
    base.update({
        "entry_open_raw": raw_open, "entry_open_qfq": open_q,
        "entry_high_raw": high, "entry_low_raw": low, "entry_close_raw": close,
        "entry_volume_lots": volume,
        "prev_close_raw_signal_or_prior": raw_prev,
        "prev_close_qfq_signal_or_prior": prev_q_close,
        "prev_close_raw_0910_or_prior": raw_prev,
        "prev_close_qfq_0910_or_prior": prev_q_close,
        "entry_open_gap_qfq": gap_q,
        "limit_price_10_raw": limit10, "limit_price_5_raw": limit5,
        "corporate_action_at_entry": corporate_action_at_entry,
        "open_at_limit_up": bool(at_assumed or one_word), "open_at_limit_down": at_down,
        "one_word_limit": one_word, "possible_st_open_limit": possible_st,
        "buyable": buyable, "buyable_0911": buyable, "execution_status": status,
    })
    return base


def execution_status(
    code: str, name: str, qfq: pd.DataFrame, raw: pd.DataFrame
) -> dict[str, Any]:
    return execution_status_at(code, name, qfq, raw, SIGNAL_DATE, ENTRY_DATE)


def audit_stock(
    code: str,
    qfq: pd.DataFrame,
    raw: pd.DataFrame,
    scan_row: pd.Series,
    ifind_row: pd.Series | None,
    calendar: list[str],
    membership: dict[str, bool],
) -> dict[str, Any]:
    name = str(scan_row.get("name_current_not_pit", ""))
    out: dict[str, Any] = {"code": code, "name_current_not_pit": name, **membership}
    if ifind_row is not None:
        out.update({
            "ifind_rank": ifind_row.get("rank"),
            "ifind_name": ifind_row.get("name"),
            "ifind_ret_qfq": ifind_row.get("ifind_ret_qfq"),
        })
    else:
        out.update({"ifind_rank": np.nan, "ifind_name": "", "ifind_ret_qfq": np.nan})
    out["local_ret_0910_to_last"] = scan_row.get("local_ret_0910_to_last", np.nan)
    out["local_last_date"] = scan_row.get("last_date_local", "")
    out["local_gap_flag"] = scan_row.get("company_action_gap_flag", False)
    out["local_gap_count"] = scan_row.get("gap_event_count", 0)
    out["local_max_abs_gap"] = scan_row.get("max_abs_overnight_gap", np.nan)
    out.update(execution_status(code, name, qfq, raw))

    q0 = row_on(qfq, SIGNAL_DATE)
    r0 = row_on(raw, SIGNAL_DATE)
    q0909 = row_on(qfq, "2026-09-09")
    q_end = last_row_on_or_before(qfq, END_DATE)
    r_end = last_row_on_or_before(raw, END_DATE)
    q1210 = row_on(qfq, END_DATE)
    r1210 = row_on(raw, END_DATE)
    q911 = row_on(qfq, ENTRY_DATE)
    r911 = row_on(raw, ENTRY_DATE)
    out.update({
        "qfq_rows": len(qfq), "raw_rows": len(raw),
        "qfq_start_present": q0 is not None, "raw_start_present": r0 is not None,
        "qfq_end_date": str(q_end["date"]) if q_end is not None else "",
        "raw_end_date": str(r_end["date"]) if r_end is not None else "",
        "qfq_1210_present": q1210 is not None, "raw_1210_present": r1210 is not None,
    })
    # 9/10 到最后可得日（通常是12/10；停牌/退市时早于12/10）。
    if q0 is not None and q_end is not None:
        out["qfq_close_end_date"] = q_end["date"]
        out["qfq_close_end_used"] = float(q_end["close"])
        out["qfq_ret_0910_to_last"] = safe_ratio(q_end["close"], q0["close"])
    else:
        out.update({"qfq_close_end_date": "", "qfq_close_end_used": np.nan, "qfq_ret_0910_to_last": np.nan})
    if r0 is not None and r_end is not None:
        out["raw_close_end_date"] = r_end["date"]
        out["raw_close_end_used"] = float(r_end["close"])
        out["raw_ret_0910_to_last"] = safe_ratio(r_end["close"], r0["close"])
    else:
        out.update({"raw_close_end_date": "", "raw_close_end_used": np.nan, "raw_ret_0910_to_last": np.nan})
    # 严格到12/10的收益；缺12/10 bar 时留空，不用last冒充。
    for adj, start, end, prefix in (
        ("qfq", q0, q1210, "qfq"), ("raw", r0, r1210, "raw")
    ):
        out[f"{prefix}_ret_0910_to_1210"] = (
            safe_ratio(end["close"], start["close"]) if start is not None and end is not None else np.nan
        )
    for prefix, entry, end in (("qfq", q911, q_end), ("raw", r911, r_end)):
        out[f"{prefix}_ret_0911open_to_last"] = (
            safe_ratio(end["close"], entry["open"]) if entry is not None and end is not None else np.nan
        )
    for prefix, entry, end in (("qfq", q911, q1210), ("raw", r911, r1210)):
        out[f"{prefix}_ret_0911open_to_1210"] = (
            safe_ratio(end["close"], entry["open"]) if entry is not None and end is not None else np.nan
        )
    out["qfq_minus_raw_close_ret_pp"] = 100 * (
        out["qfq_ret_0910_to_last"] - out["raw_ret_0910_to_last"]
        if np.isfinite(out["qfq_ret_0910_to_last"]) and np.isfinite(out["raw_ret_0910_to_last"])
        else np.nan
    )
    out["qfq_minus_raw_open_ret_pp"] = 100 * (
        out["qfq_ret_0911open_to_last"] - out["raw_ret_0911open_to_last"]
        if np.isfinite(out["qfq_ret_0911open_to_last"]) and np.isfinite(out["raw_ret_0911open_to_last"])
        else np.nan
    )
    # qfq/raw 必须取完全相同的交易日；一只缺12/10、另一只不缺时不能混比。
    r_for_adj = row_on(raw, str(q_end["date"])) if q_end is not None else None
    adj_change = np.nan
    adj_end_date = str(q_end["date"]) if q_end is not None else ""
    if q0 is not None and r0 is not None and q_end is not None and r_for_adj is not None:
        ratio0 = float(q0["close"]) / float(r0["close"]) if r0["close"] else np.nan
        ratio1 = float(q_end["close"]) / float(r_for_adj["close"]) if r_for_adj["close"] else np.nan
        adj_change = ratio1 / ratio0 - 1.0 if np.isfinite(ratio0) and np.isfinite(ratio1) and ratio0 else np.nan
    out["adjustment_factor_change_0910_to_end"] = adj_change
    out["adjustment_factor_end_date"] = adj_end_date
    out["adjustment_detected"] = bool(np.isfinite(adj_change) and abs(adj_change) > 0.001)
    # 腾讯qfq偶发滞后一日：12/10 raw已更新而qfq未更新时，用raw计算最后一日收益并标注。
    out["qfq_stale_vs_raw_end"] = bool(
        r_end is not None and q_end is not None and str(r_end["date"]) > str(q_end["date"])
    )
    if out["qfq_stale_vs_raw_end"] and r1210 is not None and q0 is not None and r0 is not None:
        out["qfq_ret_0910_to_1210"] = safe_ratio(r1210["close"], r0["close"])
        out["qfq_ret_0911open_to_1210"] = safe_ratio(r1210["close"], r911["open"]) if r911 is not None else np.nan
        out["qfq_ret_0910_to_last"] = safe_ratio(r1210["close"], r0["close"])
        out["qfq_ret_0911open_to_last"] = safe_ratio(r1210["close"], r911["open"]) if r911 is not None else np.nan
        out["return_1210_basis"] = "raw_same_day_no_adjustment_after_last_common_qfq"
    else:
        out["return_1210_basis"] = "qfq"

    # 用 raw 检查9/10后的隔夜缺口；这只是公司行动/无涨跌幅限制复牌线索。
    gap_dates: list[str] = []
    gaps: list[float] = []
    if not raw.empty and r0 is not None:
        rsort = raw.reset_index(drop=True)
        positions = rsort.index[rsort["date"] == SIGNAL_DATE].tolist()
        if positions:
            p0 = positions[0]
            for i in range(p0 + 1, len(rsort)):
                prev_c = rsort.loc[i - 1, "close"]
                gap = safe_ratio(rsort.loc[i, "open"], prev_c)
                if np.isfinite(gap) and abs(gap) > 0.35:
                    gap_dates.append(str(rsort.loc[i, "date"]))
                    gaps.append(gap)
    out["tencent_raw_gap_dates_gt35"] = ";".join(gap_dates)
    out["tencent_raw_gaps_gt35"] = ";".join(f"{x:.4f}" for x in gaps)
    out["tencent_raw_gap_flag"] = bool(gap_dates)
    qr_diff = abs(out["qfq_minus_raw_close_ret_pp"]) > 2.0 if np.isfinite(out["qfq_minus_raw_close_ret_pp"]) else False
    out["company_action_flag"] = bool(
        out["adjustment_detected"] or out["tencent_raw_gap_flag"] or qr_diff
        or out.get("possible_st_open_limit", False) is False and False  # 不把ST误判为公司行动
    )
    out["company_action_note"] = (
        "qfq/raw复权因子变化或raw开盘缺口>35%；仅为行动/复牌线索，未逐只核对公告"
        if out["company_action_flag"] else "未发现>35% raw缺口或显著qfq/raw差异"
    )

    actual_dates = set(raw[(raw["date"] >= SIGNAL_DATE) & (raw["date"] <= END_DATE)]["date"])
    missing = [d for d in calendar if d not in actual_dates]
    out["missing_trading_days_0910_1210"] = len(missing)
    out["missing_dates"] = ";".join(missing)
    if r0 is not None and np.isfinite(scan_row.get("close_0910", np.nan)):
        out["local_vs_tencent_raw_0910_diff"] = safe_ratio(
            r0["close"], scan_row["close_0910"]
        )
    else:
        out["local_vs_tencent_raw_0910_diff"] = np.nan
    local_last = str(scan_row.get("last_date_local", ""))
    rlocal = row_on(raw, local_last)
    if rlocal is not None and np.isfinite(scan_row.get("close_last_local", np.nan)):
        out["local_vs_tencent_raw_last_diff"] = safe_ratio(
            rlocal["close"], scan_row["close_last_local"]
        )
    else:
        out["local_vs_tencent_raw_last_diff"] = np.nan
    mismatches = [
        x for x in (out["local_vs_tencent_raw_0910_diff"], out["local_vs_tencent_raw_last_diff"])
        if np.isfinite(x) and abs(x) > 0.02
    ]
    out["local_tencent_mismatch_gt2pct"] = bool(mismatches)
    out["data_quality_note"] = "; ".join(filter(None, [
        "" if q0 is not None else "缺qfq 9/10",
        "" if q1210 is not None else "缺qfq 12/10 bar（可能停牌/退市/数据未更新）",
        "" if not out["local_tencent_mismatch_gt2pct"] else "本地与腾讯raw价格差异>2%",
        "" if not out["company_action_flag"] else "有公司行动/异常缺口线索",
    ]))
    if ifind_row is not None and np.isfinite(out["qfq_ret_0910_to_last"]):
        out["ifind_minus_tencent_ret"] = float(ifind_row["ifind_ret_qfq"]) - out["qfq_ret_0910_to_last"]
    else:
        out["ifind_minus_tencent_ret"] = np.nan
    out["qfq_ret_0909_to_1210"] = (
        safe_ratio(q1210["close"], q0909["close"])
        if q0909 is not None and q1210 is not None else np.nan
    )
    if ifind_row is not None and np.isfinite(out["qfq_ret_0909_to_1210"]):
        out["ifind_minus_tencent_0909_ret"] = (
            float(ifind_row["ifind_ret_qfq"]) - out["qfq_ret_0909_to_1210"]
        )
    else:
        out["ifind_minus_tencent_0909_ret"] = np.nan
    return out


def simulate_leg(audit: dict[str, Any], budget: float) -> dict[str, Any]:
    """返回一只股票从9/11开盘到12/10估值的期末价值。

    无公司行动时用真实 raw 价格、100股整数手和最低5元佣金；有行动时无法从日线
    还原股份/红利，改用 qfq 分数份额近似，并明确标记。期末无12/10 bar时只估值、
    不扣卖出费用，也不声称已卖出。涨停/无bar/零成交量时空仓保留预算现金。
    """
    result: dict[str, Any] = {
        "budget": budget, "shares": 0.0, "buy_notional": 0.0,
        "buy_commission": 0.0, "sell_commission": 0.0, "stamp_duty": 0.0,
        "transfer_fee": 0.0, "cash_after_buy": budget, "end_value": budget,
        "net_ret": 0.0, "sold_at_1210": False, "approx_corporate_action": False,
        "simulation_status": "blocked_keep_cash",
    }
    if not audit.get("buyable_0911", False):
        result["simulation_status"] = str(audit.get("execution_status", "blocked_keep_cash"))
        return result
    action = bool(audit.get("company_action_flag", False))
    entry = audit.get("entry_open_qfq" if action else "entry_open_raw", np.nan)
    # 退出价格从审计字段无法得到，调用方附加内部价格。
    exit_date = audit.get("_exit_date", "")
    exit_close = audit.get("_exit_close_qfq" if action else "_exit_close_raw", np.nan)
    if not np.isfinite(entry) or entry <= 0:
        result["simulation_status"] = "missing_entry_price_keep_cash"
        return result
    buy_fill = entry * (1 + SLIPPAGE_RATE)
    approx = action  # 异常缺口即使没有复权因子变化，也不做实际股本断言；仍按raw整手并标记。
    # 对仅有无涨跌幅限制缺口、但qfq/raw因子未变的情况，raw整手买卖在没有送转时仍可成立。
    approx = bool(audit.get("adjustment_detected", False))
    result["approx_corporate_action"] = approx
    if approx:
        # 分数份额近似：买入把预算扣除比例费用后尽量投入；最低佣金仍计入。
        notional = budget / (1 + COMMISSION_RATE + TRANSFER_RATE)
        shares = notional / buy_fill
        commission = max(MIN_COMMISSION, notional * COMMISSION_RATE)
        transfer = notional * TRANSFER_RATE
        total = notional + commission + transfer
        # 最低佣金导致的小额超支从投资额中再缩减。
        if total > budget:
            notional = max(0.0, notional - (total - budget))
            shares = notional / buy_fill
            commission = max(MIN_COMMISSION, notional * COMMISSION_RATE)
            transfer = notional * TRANSFER_RATE
        cash = max(0.0, budget - notional - commission - transfer)
        result.update({"shares": shares, "buy_notional": notional, "buy_commission": commission,
                       "transfer_fee": transfer, "cash_after_buy": cash})
    else:
        shares = math.floor(budget / (buy_fill * 100 * (1 + COMMISSION_RATE + TRANSFER_RATE))) * 100
        while shares > 0:
            notional = shares * buy_fill
            commission = max(MIN_COMMISSION, notional * COMMISSION_RATE)
            transfer = notional * TRANSFER_RATE
            if notional + commission + transfer <= budget + 1e-8:
                break
            shares -= 100
        if shares <= 0:
            result["simulation_status"] = "cannot_afford_100_shares_keep_cash"
            return result
        notional = shares * buy_fill
        commission = max(MIN_COMMISSION, notional * COMMISSION_RATE)
        transfer = notional * TRANSFER_RATE
        cash = budget - notional - commission - transfer
        result.update({"shares": shares, "buy_notional": notional, "buy_commission": commission,
                       "transfer_fee": transfer, "cash_after_buy": cash})
    if not np.isfinite(exit_close) or exit_close <= 0:
        # 至少保留按最后可得收盘估值；若完全缺失，保守按买入价估值。
        exit_close = entry
        exit_date = ""
    if exit_date == END_DATE and bool(audit.get("_exit_allowed", audit.get("qfq_1210_present", True))):
        sell_fill = exit_close * (1 - SLIPPAGE_RATE)
        sell_notional = shares * sell_fill
        sell_commission = max(MIN_COMMISSION, sell_notional * COMMISSION_RATE)
        stamp = sell_notional * STAMP_DUTY_RATE
        sell_transfer = sell_notional * TRANSFER_RATE
        end_value = cash + sell_notional - sell_commission - stamp - sell_transfer
        result.update({
            "sell_commission": sell_commission, "stamp_duty": stamp,
            "transfer_fee": result["transfer_fee"] + sell_transfer,
            "end_value": end_value, "sold_at_1210": True,
            "simulation_status": "bought_0911_sold_1210_qfq_approx" if approx else "bought_0911_sold_1210",
        })
    else:
        # 停牌/无12/10 bar：按最后可得bar市值计价，保留持仓，不收卖出费用。
        end_value = cash + shares * exit_close
        result.update({
            "end_value": end_value, "sold_at_1210": False,
            "simulation_status": "bought_0911_still_open_or_stale_last_mark_no_sell_fee",
        })
    result["net_ret"] = end_value / budget - 1 if budget > 0 else np.nan
    return result


def portfolio_rows(
    selections: dict[tuple[str, str], list[str]],
    audits: dict[str, dict[str, Any]],
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    candidate_idx = {
        (r.factor, r.direction, int(r.top_n), int(r.rank)): r
        for r in candidates.itertuples(index=False)
    }
    summaries: list[dict[str, Any]] = []
    legs: list[dict[str, Any]] = []

    def simulate_group(factor: str, direction: str, n: int, codes: list[str], budget: float,
                       weighting: str, ranks: dict[str, int]) -> tuple[float, list[dict[str, Any]]]:
        total_end = 0.0
        group_legs = []
        for code in codes:
            audit = audits.get(code, {})
            sim = simulate_leg(audit, budget)
            total_end += sim["end_value"]
            group_legs.append({
                "factor": factor, "direction": direction, "top_n": n,
                "weighting": weighting, "code": code, "rank": ranks.get(code, np.nan),
                **{k: audit.get(k) for k in (
                    "name_current_not_pit", "execution_status", "buyable_0911",
                    "entry_open_raw", "entry_open_qfq", "entry_open_gap_qfq",
                    "limit_pct_assumed", "open_at_limit_up", "one_word_limit",
                    "possible_st_open_limit", "qfq_ret_0911open_to_1210",
                    "qfq_ret_0911open_to_last", "raw_ret_0911open_to_1210",
                    "raw_ret_0911open_to_last", "company_action_flag",
                    "adjustment_detected", "missing_trading_days_0910_1210",
                    "qfq_end_date", "qfq_1210_present",
                )},
                **sim,
            })
        return total_end, group_legs

    for (factor, direction), ranked_codes in selections.items():
        for n in TOP_NS:
            codes = ranked_codes[:n]
            # candidates 中有 rank，建立代码到 rank 的映射。
            ranks = {}
            for rank, code in enumerate(codes, 1):
                ranks[code] = rank
            budget = CAPITAL / n
            end_value, group_legs = simulate_group(
                factor, direction, n, codes, budget, "cash_for_blocked", ranks
            )
            legs.extend(group_legs)
            buyable_codes = [c for c in codes if audits.get(c, {}).get("buyable_0911", False)]
            buyable_set = set(buyable_codes)
            buyable_legs = [x for x in group_legs if x["code"] in buyable_set]
            gross_vals = []
            for c in codes:
                a = audits.get(c, {})
                if c in buyable_set:
                    v = a.get("qfq_ret_0911open_to_last", np.nan)
                    gross_vals.append(v if np.isfinite(v) else 0.0)
                else:
                    gross_vals.append(0.0)
            gross = float(np.mean(gross_vals)) if gross_vals else np.nan
            if buyable_codes:
                end_b, legs_b = simulate_group(
                    factor, direction, n, buyable_codes, CAPITAL / len(buyable_codes),
                    "buyable_reweighted", ranks
                )
                # 次要口径的 legs 也保存，top_n 仍为原N，weighting区分。
                legs.extend(legs_b)
                net_b = end_b / CAPITAL - 1
            else:
                net_b = np.nan
            first = group_legs[0] if group_legs else {}
            summaries.append({
                "factor": factor, "direction": direction, "top_n": n,
                "selection_count": len(codes), "buyable_count": len(buyable_codes),
                "blocked_or_missing_count": n - len(buyable_codes),
                "target_exit_count": sum(bool(x.get("sold_at_1210")) for x in group_legs),
                "unsold_stale_count": sum(
                    bool(x.get("buyable_0911")) and not bool(x.get("sold_at_1210"))
                    for x in group_legs
                ),
                "corporate_action_approx_count": sum(bool(x.get("approx_corporate_action")) for x in group_legs),
                "initial_capital": CAPITAL, "cash_budget_per_slot": budget,
                "gross_qfq_equal_weight_cash_for_blocked": gross,
                "net_ret_cash_for_blocked": end_value / CAPITAL - 1,
                "ending_value_cash_for_blocked": end_value,
                "net_ret_buyable_reweighted": net_b,
                "doubled_net_cash_for_blocked": bool(end_value / CAPITAL - 1 >= 1.0),
                "signal_date": SIGNAL_DATE, "entry_date": ENTRY_DATE, "target_exit_date": END_DATE,
                "cost_assumption": "commission 3bp min5; sell stamp5bp; transfer1bp both; slippage5bp each side; 100-share lots",
            })
    summary = pd.DataFrame(summaries)
    summary = summary.sort_values("net_ret_cash_for_blocked", ascending=False).reset_index(drop=True)
    summary["rank_by_net_ret"] = np.arange(1, len(summary) + 1)
    legs_df = pd.DataFrame(legs)
    # 合并候选因子值，便于复核排名。
    if not candidates.empty and not legs_df.empty:
        cv = candidates[[
            "factor", "direction", "top_n", "rank", "factor_value", "close_0910",
            "amount20", "bars_on_0910", "formation_gap_flag",
        ]].copy()
        cv["rank"] = cv["rank"].astype(int)
        legs_df["rank"] = legs_df["rank"].astype(int)
        legs_df = legs_df.merge(cv, on=["factor", "direction", "top_n", "rank"], how="left")
    write_csv("stock_ex_ante_buyhold.csv", summary)
    write_csv("stock_ex_ante_portfolio_legs.csv", legs_df)
    best = summary.iloc[0].to_dict() if len(summary) else {}
    best_buyable = (
        summary[summary["net_ret_buyable_reweighted"].notna()]
        .sort_values("net_ret_buyable_reweighted", ascending=False).head(1)
    )
    extra = {
        "portfolio_count": len(summary),
        "best_cash_for_blocked": best,
        "best_buyable_reweighted": best_buyable.iloc[0].to_dict() if len(best_buyable) else {},
        "any_portfolio_doubled": bool(summary["doubled_net_cash_for_blocked"].any()),
        "weekly_rotation": "未做；不能据此声称周频轮动有效或无效",
    }
    return summary, legs_df, extra


def report(
    scan: pd.DataFrame,
    candidates: pd.DataFrame,
    audits: dict[str, dict[str, Any]],
    summary: pd.DataFrame,
    ex_ante_extra: dict[str, Any],
    ifind50: pd.DataFrame,
) -> dict[str, Any]:
    verified = pd.DataFrame(list(audits.values()))
    if not verified.empty:
        verified = verified.sort_values(
            ["ifind_rank", "qfq_ret_0910_to_last"], ascending=[True, False], na_position="last"
        )
    write_csv("stock_top_verified.csv", verified)
    doubles = verified[verified["qfq_ret_0910_to_last"] >= 1.0].copy() if not verified.empty else pd.DataFrame()
    if not doubles.empty:
        doubles = doubles.sort_values("qfq_ret_0910_to_last", ascending=False)
    write_csv("stock_verified_doubles.csv", doubles)

    cal = trading_calendar(load_cache())
    top8_codes = ifind50.head(8)["code"].tolist()
    rank_map = dict(zip(ifind50["code"], ifind50["rank"]))

    def mean_col(codes: list[str], col: str, buyable_only: bool = False) -> tuple[float, int]:
        vals = []
        for c in codes:
            a = audits.get(c)
            if not a or (buyable_only and not a.get("buyable_0911", False)):
                continue
            v = a.get(col, np.nan)
            if np.isfinite(v):
                vals.append(float(v))
        return (float(np.mean(vals)) if vals else np.nan), len(vals)

    groups: list[dict[str, Any]] = []
    definitions = [
        ("ifind_original_top8_all", top8_codes, False),
        ("ifind_original_top8_buyable_members", top8_codes, True),
    ]
    buyable_first8: list[str] = []
    for r in ifind50.itertuples(index=False):
        a = audits.get(r.code)
        if a and a.get("buyable_0911", False) and np.isfinite(a.get("qfq_ret_0911open_to_1210", np.nan)):
            buyable_first8.append(r.code)
        if len(buyable_first8) == 8:
            break
    definitions.append(("first8_buyable_in_ifind50_expost_selection", buyable_first8, False))
    for label, codes, buyable_only in definitions:
        row: dict[str, Any] = {
            "group": label, "codes": ";".join(codes), "code_count": len(codes),
            "ex_post_selection_warning": "事后按涨幅/可成交状态选样，不是9月事前策略",
        }
        for col in (
            "qfq_ret_0910_to_1210", "qfq_ret_0910_to_last",
            "qfq_ret_0911open_to_1210", "qfq_ret_0911open_to_last",
            "raw_ret_0911open_to_1210",
        ):
            row[col + "_equal_mean"], row[col + "_n"] = mean_col(codes, col, buyable_only)
        groups.append(row)
    post = pd.DataFrame(groups)
    write_csv("stock_post_top8_summary.csv", post)

    exact_double = verified["qfq_ret_0910_to_1210"] >= 1.0 if not verified.empty else pd.Series(dtype=bool)
    last_double = verified["qfq_ret_0910_to_last"] >= 1.0 if not verified.empty else pd.Series(dtype=bool)
    in_ifind50 = verified["in_ifind50"] if "in_ifind50" in verified else pd.Series(False, index=verified.index)
    key = {
        "as_of": END_DATE,
        "local_ordinary_stocks_scanned": len(scan),
        "local_raw_doubles": int(scan["local_raw_double"].sum()),
        "local_suspect_ge80pct": int(scan["suspect_double_ge80pct"].sum()),
        "local_gap_flagged_stocks": int(scan["company_action_gap_flag"].sum()),
        "verified_universe": len(verified),
        "verified_qfq_doubles_to_last": int(last_double.fillna(False).sum()),
        "verified_qfq_doubles_exact_1210": int(exact_double.fillna(False).sum()),
        "ifind50_verified_qfq_doubles_to_last": int((last_double & in_ifind50.fillna(False)).sum()),
        "extra_qfq_doubles_outside_ifind50": int((last_double & ~in_ifind50.fillna(False)).sum()),
        "verified_note": "核验池=iFinD前50∪本地Top100∪本地>=80%可疑∪异常缺口∪事前候选；不是对5490只全部拉取qfq后的全市场穷尽计数",
        "trading_calendar_days_0910_1210": len(cal),
        "candidate_membership_rows": len(candidates),
        "unique_ex_ante_candidate_codes": int(candidates["code"].nunique()) if not candidates.empty else 0,
        "post_top8": groups,
        "ex_ante": ex_ante_extra,
        "limitations": [
            "本地未复权且多数止于2026-12-08/09，本地raw收益不能直接作为真实持有收益",
            "腾讯日线与涨跌停状态为近似；缺少PIT ST名单、逐笔成交、排队位置和公告级公司行动核验",
            "9/11开盘涨停保守排除；可能误判少数5% ST或复牌无涨跌幅限制股票",
            "12/10无bar的期末停牌/退市股票仅按最后收盘估值，未假设12/10卖出",
            "最佳因子/TopN是同一三段样本内从90组中挑出的最大值，存在选择偏差，不是样本外证据",
            "当前名称仅用于展示/近似ST，不是历史名称；未做行业、市值中性化",
        ],
    }
    write_json("stock_key_results.json", key)
    print("KEY_RESULTS " + json.dumps(to_jsonable(key), ensure_ascii=False), flush=True)
    return key


def run_online(scan: pd.DataFrame, workers: int) -> None:
    ifind = pd.read_csv(IFIND, dtype={"code": str}, encoding="utf-8-sig")
    ifind50 = ifind.head(50).copy()
    values, candidates, selections = build_ex_ante(scan)
    top100_codes = set(scan.nsmallest(100, "local_rank_all")["code"])
    suspect_codes = set(scan.loc[
        (scan["suspect_double_ge80pct"]) | (scan["company_action_gap_flag"]), "code"
    ])
    ifind_codes = set(ifind50["code"])
    candidate_codes = set(candidates["code"]) if not candidates.empty else set()
    codes = top100_codes | suspect_codes | ifind_codes | candidate_codes
    codes.discard("")
    fetch_market_data(codes, workers)
    cache = load_cache()
    calendar = trading_calendar(cache)
    scan_idx = scan.set_index("code", drop=False)
    ifind_idx = ifind50.set_index("code", drop=False)
    audits: dict[str, dict[str, Any]] = {}
    for code in sorted(codes):
        qfq = cache_frame(cache, code, "qfq")
        raw = cache_frame(cache, code, "raw")
        if code not in scan_idx.index:
            continue
        srow = scan_idx.loc[code]
        if isinstance(srow, pd.DataFrame):
            srow = srow.iloc[0]
        irow = ifind_idx.loc[code] if code in ifind_idx.index else None
        if isinstance(irow, pd.DataFrame):
            irow = irow.iloc[0]
        audit = audit_stock(
            code, qfq, raw, srow, irow, calendar,
            {
                "in_ifind50": code in ifind_codes,
                "in_local_top100": code in top100_codes,
                "in_local_suspect_or_gap": code in suspect_codes,
                "in_ex_ante_candidates": code in candidate_codes,
            },
        )
        # 模拟所需的内部退出价：严格12/10优先，否则最后可得日。
        qend = last_row_on_or_before(qfq, END_DATE)
        rend = last_row_on_or_before(raw, END_DATE)
        r1210 = row_on(raw, END_DATE)
        q1210 = row_on(qfq, END_DATE)
        exit_date = qend["date"] if qend is not None else (rend["date"] if rend is not None else "")
        exit_q = float(qend["close"]) if qend is not None else np.nan
        exit_r = float(rend["close"]) if rend is not None else np.nan
        exit_allowed = bool(q1210 is not None)
        if audit.get("qfq_stale_vs_raw_end") and r1210 is not None and qend is not None:
            r_common = row_on(raw, str(qend["date"]))
            if r_common is not None and r_common["close"] > 0:
                factor = float(qend["close"]) / float(r_common["close"])
                exit_q = float(r1210["close"]) * factor
                exit_r = float(r1210["close"])
                exit_date = END_DATE
                exit_allowed = True
        if r1210 is not None:
            prev = raw[raw["date"] < END_DATE]
            prev_close = float(prev.iloc[-1]["close"]) if len(prev) else np.nan
            pct = st_limit_pct(code, audit.get("name_current_not_pit", ""))
            down_limit = limit_price(prev_close, -pct) if np.isfinite(prev_close) else np.nan
            one_word_down = bool(
                np.isfinite(down_limit) and r1210["open"] <= down_limit + 0.001
                and abs(r1210["high"] - r1210["open"]) < 0.001
                and abs(r1210["low"] - r1210["open"]) < 0.001
                and abs(r1210["close"] - r1210["open"]) < 0.001
            )
            if one_word_down:
                exit_allowed = False
                exit_date = str(rend["date"]) if rend is not None else exit_date
                exit_q = float(qend["close"]) if qend is not None else exit_q
                exit_r = float(rend["close"]) if rend is not None else exit_r
        audit["_exit_date"] = exit_date
        audit["_exit_close_qfq"] = exit_q
        audit["_exit_close_raw"] = exit_r
        audit["_exit_allowed"] = exit_allowed
        audits[code] = audit
    summary, legs, ex_ante_extra = portfolio_rows(selections, audits, candidates)
    report(scan, candidates, audits, summary, ex_ante_extra, ifind50)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "scan", "online"), default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "scan"):
        scan, _, _ = scan_local(args.data_dir)
    else:
        scan = read_csv_code("stock_local_scan.csv")
    if args.phase == "scan":
        # 仅扫描阶段也生成事前候选，便于先审阅；不进行任何在线请求。
        build_ex_ante(scan)
        return
    run_online(scan, args.workers)


if __name__ == "__main__":
    main()
