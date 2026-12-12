"""PIT feasibility and one-date screen for margin / LHB / holder-count data.

Signal cutoff: 2026-09-10 inclusive.  The 2026-09-11 open labels are the main
target; the 2026-09-10 close labels are auxiliary.  Only exchange endpoints are
used for market data.  Eastmoney and akshare are deliberately not used.

Outputs are restricted to ``leverage_*`` and ``exchange_*`` in
``artifacts/deep_factor_discovery``.  This is a single-date exploratory screen,
not an independently validated trading strategy.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SIGNAL = pd.Timestamp("2026-09-10")
WINDOW_START = pd.Timestamp("2026-06-01")
DEFAULT_MARGIN_START = "2026-05-06"
DOUBLES = ["002242", "002086", "002164", "301313", "300949",
           "000530", "301395", "300829"]
MAIN_RET = "raw_ret_0911open_to_last"
AUX_RET = "raw_ret_0910close_to_last"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/130.0 Safari/537.36")
SSE_MARGIN = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
SSE_LHB_INQUIRY = "https://query.sse.com.cn/commonSoaQuery.do"
SSE_LHB_MAIN_DAILY = ("https://query.sse.com.cn/marketdata/tradedata/"
                      "queryAllTradeOpenDate.do")
SSE_LHB_STAR_DAILY = ("https://query.sse.com.cn/marketdata/tradedata/"
                      "queryKCBTradeInfo.do")
SZSE_REPORT = "https://www.szse.cn/api/report/ShowReport"
SZSE_DATA = SZSE_REPORT + "/data"
SINA_HOLDER_SAMPLE = ("https://vip.stock.finance.sina.com.cn/corp/go.php/"
                      "vCI_StockHolderAmount/code/002242/type/amount.phtml")

REQUEST_SAMPLES: list[dict[str, Any]] = []


def record_request(name: str, url: str, params: dict[str, Any], status: int | None,
                   rows: int | None, detail: str = "") -> None:
    # No cookies or authorization headers are recorded.
    REQUEST_SAMPLES.append({
        "name": name, "url": url, "params": params, "http_status": status,
        "rows": rows, "detail": detail[:1000],
    })


def request_with_retry(session: requests.Session, name: str, url: str, *,
                       params: dict[str, Any] | None = None,
                       referer: str = "", timeout: float = 25,
                       binary: bool = False, attempts: int = 3):
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if referer:
        headers["Referer"] = referer
    last_error = ""
    for attempt in range(1, attempts + 1):
        status = None
        try:
            response = session.get(url, params=params, headers=headers,
                                   timeout=timeout)
            status = response.status_code
            if status == 200:
                record_request(name, response.url.split("?")[0], params or {},
                               status, None, f"attempt={attempt}; bytes={len(response.content)}")
                return response.content if binary else response
            last_error = f"HTTP {status}: {response.text[:300]}"
            if status not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:500]}"
        if attempt < attempts:
            time.sleep(0.4 * attempt)
    record_request(name, url, params or {}, status, 0,
                   f"FAILED after {attempts}: {last_error}")
    raise RuntimeError(f"{name}: {last_error}")


def clean_number(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().replace(",", "").replace("，", "")
    text = text.replace("元", "").replace("股", "").replace("份", "")
    text = re.sub(r"\s+", "", text)
    if text in {"", "-", "--", "None", "nan", "null"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalize_code(value: Any) -> str:
    text = re.sub(r"\D", "", str(value))
    return text[-6:].zfill(6) if text else ""


def is_eligible_code(code: str) -> bool:
    return code.startswith(("00", "30", "60", "68"))


def parse_date(value: Any) -> pd.Timestamp:
    text = str(value or "")
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 8:
        return pd.to_datetime(digits[:8], errors="coerce")
    return pd.to_datetime(text, errors="coerce")


def load_local_inputs():
    signal = pd.read_csv(OUT / "signal_factor_values_all.csv",
                         dtype={"code": str})
    signal["code"] = signal.code.map(normalize_code)
    signal = signal.drop_duplicates("code").set_index("code")
    eligible_mask = signal["eligible"].astype(str).str.lower().isin(
        ["true", "1", "1.0"])
    eligible_codes = signal.index[eligible_mask]

    returns = pd.read_csv(OUT / "forward_returns_local.csv",
                          dtype={"code": str})
    returns["code"] = returns.code.map(normalize_code)
    returns = returns.drop_duplicates("code").set_index("code")

    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    calendar = pd.DatetimeIndex(pd.to_datetime(panels["close"].index))
    calendar = calendar[calendar <= SIGNAL].unique().sort_values()
    if calendar.max() != SIGNAL:
        raise ValueError(f"Panel calendar does not end at {SIGNAL.date()}: {calendar.max()}")
    return signal, eligible_codes, returns, panels, calendar


# ---------------------------------------------------------------------------
# Margin data
# ---------------------------------------------------------------------------

def fetch_sse_margin(session: requests.Session, start: str) -> pd.DataFrame:
    referer = "https://www.sse.com.cn/market/othersdata/margin/detail/"
    base = {
        "isPagination": "true", "beginDate": start.replace("-", ""),
        "endDate": "20260910", "tabType": "mxtype", "detailsDate": "",
        "stockCode": "", "pageHelp.pageSize": "2000",
        "pageHelp.pageNo": "1", "pageHelp.beginPage": "1",
        "pageHelp.cacheSize": "1", "pageHelp.endPage": "1",
    }
    first = request_with_retry(session, "sse_margin_page1", SSE_MARGIN,
                               params=base, referer=referer, timeout=45)
    payload = first.json()
    page = payload.get("pageHelp") or {}
    rows = list(page.get("data") or [])
    page_count = int(page.get("pageCount") or 1)
    total = page.get("total")
    for page_no in range(2, page_count + 1):
        params = dict(base)
        params.update({"pageHelp.pageNo": str(page_no),
                       "pageHelp.beginPage": str(page_no),
                       "pageHelp.endPage": str(page_no)})
        response = request_with_retry(
            session, f"sse_margin_page{page_no}", SSE_MARGIN,
            params=params, referer=referer, timeout=45)
        block = (response.json().get("pageHelp") or {}).get("data") or []
        rows.extend(block)
        time.sleep(0.05)
    record_request("sse_margin_complete", SSE_MARGIN,
                   {"start": start, "end": "2026-09-10"}, 200, len(rows),
                   f"reported_total={total}; pages={page_count}")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["date", "code", "rzye", "rzmre"])
    out = pd.DataFrame({
        "date": frame["opDate"].map(parse_date),
        "code": frame["stockCode"].map(normalize_code),
        "rzye": frame["rzye"].map(clean_number),
        "rzmre": frame["rzmre"].map(clean_number),
        "exchange": "SSE",
    })
    return out


def fetch_szse_margin(session: requests.Session, calendar: pd.DatetimeIndex,
                      start: pd.Timestamp) -> pd.DataFrame:
    referer = "https://www.szse.cn/disclosure/margin/margin/index.html"
    dates = calendar[(calendar >= start) & (calendar <= SIGNAL)]
    frames = []
    for i, date in enumerate(dates, 1):
        date_text = date.strftime("%Y-%m-%d")
        params = {"SHOWTYPE": "xlsx", "CATALOGID": "1837_xxpl",
                  "TABKEY": "tab2", "txtDate": date_text}
        content = request_with_retry(
            session, f"szse_margin_{date_text}", SZSE_REPORT,
            params=params, referer=referer, timeout=35, binary=True)
        if not content.startswith(b"PK"):
            raise RuntimeError(f"SZSE margin {date_text}: not XLSX")
        raw = pd.read_excel(io.BytesIO(content), dtype=str)
        if raw.empty or "证券代码" not in raw.columns:
            raise RuntimeError(f"SZSE margin {date_text}: missing code column")
        out = pd.DataFrame({
            "date": date,
            "code": raw["证券代码"].map(normalize_code),
            "rzye": raw.get("融资余额(元)", pd.Series(dtype=str)).map(clean_number),
            "rzmre": raw.get("融资买入额(元)", pd.Series(dtype=str)).map(clean_number),
            "exchange": "SZSE",
        })
        frames.append(out)
        if i % 20 == 0:
            print(f"SZSE margin {i}/{len(dates)}", flush=True)
        time.sleep(0.04)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_or_fetch_margin(session, calendar, start: str, refresh: bool):
    path = OUT / "exchange_margin_daily.csv"
    start_ts = pd.Timestamp(start)
    if path.exists() and not refresh:
        cached = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
        cached["code"] = cached.code.map(normalize_code)
        if (cached.date.max() >= SIGNAL and cached.date.min() <= start_ts
                and not cached.empty):
            print(f"margin cache {len(cached)} rows", flush=True)
            return cached, {"source": "cache", "rows": len(cached)}
    errors = {}
    frames = []
    try:
        sse = fetch_sse_margin(session, start)
        frames.append(sse)
        print("SSE margin", len(sse), flush=True)
    except Exception as exc:
        errors["SSE"] = str(exc)
        print("SSE margin ERROR", exc, flush=True)
    try:
        szse = fetch_szse_margin(session, calendar, start_ts)
        frames.append(szse)
        print("SZSE margin", len(szse), flush=True)
    except Exception as exc:
        errors["SZSE"] = str(exc)
        print("SZSE margin ERROR", exc, flush=True)
    if not frames:
        return pd.DataFrame(), {"source": "failed", "errors": errors}
    margin = pd.concat(frames, ignore_index=True)
    margin = margin.dropna(subset=["date", "code"])
    margin = margin[(margin.date >= start_ts) & (margin.date <= SIGNAL)]
    margin = margin[margin.code.map(is_eligible_code)]
    margin = margin.drop_duplicates(["date", "code", "exchange"], keep="last")
    # If a code ever appears in both feeds, retain the last non-null observation.
    margin = margin.sort_values(["date", "code", "exchange"])
    margin = margin.drop_duplicates(["date", "code"], keep="last")
    margin.to_csv(path, index=False, encoding="utf-8-sig")
    return margin, {"source": "exchange", "rows": len(margin), "errors": errors}


def build_margin_factors(margin: pd.DataFrame, eligible_codes, panels,
                         calendar) -> pd.DataFrame:
    dates = calendar[(calendar >= margin.date.min()) & (calendar <= SIGNAL)]
    rzye = margin.pivot(index="date", columns="code", values="rzye").reindex(dates)
    rzmre = margin.pivot(index="date", columns="code", values="rzmre").reindex(dates)
    rzye = rzye.reindex(columns=eligible_codes)
    rzmre = rzmre.reindex(columns=eligible_codes)
    amount = panels["amount"].reindex(index=dates, columns=eligible_codes)
    float_value = panels["float_value"].reindex(index=dates, columns=eligible_codes)

    bal_ffill = rzye.ffill(limit=10)
    # Changes may use a carried base for temporarily missing older sessions,
    # but the signal-day balance itself must be an official same-day row.
    balance_signal = rzye.loc[SIGNAL]
    amount20 = amount.rolling(20, min_periods=15).mean()
    amount5 = amount.rolling(5, min_periods=4).mean()
    buy20 = rzmre.rolling(20, min_periods=15).mean()
    buy5 = rzmre.rolling(5, min_periods=4).mean()
    crowding = rzye / float_value.replace(0, np.nan)
    crowding_base20 = (bal_ffill.shift(20) /
                       float_value.shift(20).replace(0, np.nan))

    factors = {
        "margin_balance_chg20": balance_signal / bal_ffill.shift(20).loc[SIGNAL].replace(0, np.nan) - 1,
        "margin_balance_chg60": balance_signal / bal_ffill.shift(60).loc[SIGNAL].replace(0, np.nan) - 1,
        "margin_buy_to_amount1": rzmre.loc[SIGNAL] / amount.loc[SIGNAL].replace(0, np.nan),
        "margin_buy_to_amount5": buy5.loc[SIGNAL] / amount5.loc[SIGNAL].replace(0, np.nan),
        "margin_buy_to_amount20": buy20.loc[SIGNAL] / amount20.loc[SIGNAL].replace(0, np.nan),
        "margin_crowding_float": crowding.loc[SIGNAL],
        "margin_crowding_chg20_pp": (crowding - crowding_base20).loc[SIGNAL] * 100,
        "margin_balance_to_amount20": balance_signal / amount20.loc[SIGNAL].replace(0, np.nan),
    }
    signal_rows = {}
    for name, series in factors.items():
        if series.index.has_duplicates or len(series) != len(eligible_codes):
            raise ValueError(f"Unexpected signal vector for {name}: {series.shape}")
        signal_rows[name] = series.reindex(eligible_codes)
    values = pd.DataFrame(signal_rows, index=eligible_codes)
    values.index.name = "code"
    return values


# ---------------------------------------------------------------------------
# LHB event and seat data
# ---------------------------------------------------------------------------

def fetch_szse_lhb_events(session: requests.Session) -> pd.DataFrame:
    referer = "https://www.szse.cn/disclosure/deal/public/index.html"
    base = {"SHOWTYPE": "JSON", "CATALOGID": "1842_xxpl_after",
            "TABKEY": "tab1", "txtStart": "2026-06-01",
            "txtEnd": "2026-09-10"}
    first = request_with_retry(session, "szse_lhb_events_page1", SZSE_DATA,
                               params=base, referer=referer, timeout=30)
    payload = first.json()[0]
    first_rows = payload.get("data") or []
    page_count = int((payload.get("metadata") or {}).get("pagecount") or 1)

    def one_page(page_no):
        if page_no == 1:
            return first_rows
        params = dict(base)
        params["PAGENO"] = str(page_no)
        response = request_with_retry(
            session, f"szse_lhb_events_page{page_no}", SZSE_DATA,
            params=params, referer=referer, timeout=30)
        return response.json()[0].get("data") or []

    rows = list(first_rows)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(one_page, n) for n in range(2, page_count + 1)]
        for future in as_completed(futures):
            rows.extend(future.result())
    raw = pd.DataFrame(rows)
    if raw.empty:
        return pd.DataFrame(columns=["date", "code", "event_amount", "reason",
                                     "ref_type", "exchange"])
    ref_types = raw.get("bz", pd.Series("", index=raw.index)).astype(str).map(
        lambda text: (re.search(r"ZBDM=([0-9A-Za-z]+)", text).group(1)
                      if re.search(r"ZBDM=([0-9A-Za-z]+)", text) else ""))
    out = pd.DataFrame({
        "date": raw["dqrq"].map(parse_date),
        "code": raw["zqdm"].map(normalize_code),
        "name": raw.get("zqjc", "").astype(str),
        "event_amount": raw.get("cjje", pd.Series(dtype=str)).map(
            lambda x: clean_number(x) * 1e8),
        "reason": raw.get("plyy", "").astype(str),
        "ref_type": ref_types,
        "exchange": "SZSE",
        "event_order": np.arange(len(raw)),
    })
    return out


def fetch_sse_lhb_events(session: requests.Session,
                         calendar: pd.DatetimeIndex) -> pd.DataFrame:
    referer = "https://www.sse.com.cn/disclosure/diclosure/public/inquirydata/"
    base = {
        "isPagination": "true", "pageHelp.pageSize": "2000",
        "pageHelp.pageNo": "1", "pageHelp.beginPage": "1",
        "pageHelp.cacheSize": "1", "pageHelp.endPage": "1",
        "sqlId": "JYGKXX_ZL", "token": "QUERY",
        "tradeDateStart": "2026-06-01", "tradeDateEnd": "2026-09-10",
        "branchName": "", "secCode": "", "refType": "", "bsType": "",
    }
    response = request_with_retry(session, "sse_lhb_events_page1",
                                  SSE_LHB_INQUIRY, params=base,
                                  referer=referer, timeout=45)
    payload = response.json()
    page = payload.get("pageHelp") or {}
    rows = list(page.get("data") or [])
    for page_no in range(2, int(page.get("pageCount") or 1) + 1):
        params = dict(base)
        params.update({"pageHelp.pageNo": str(page_no),
                       "pageHelp.beginPage": str(page_no),
                       "pageHelp.endPage": str(page_no)})
        response = request_with_retry(session, f"sse_lhb_events_page{page_no}",
                                      SSE_LHB_INQUIRY, params=params,
                                      referer=referer, timeout=45)
        rows.extend(((response.json().get("pageHelp") or {}).get("data") or []))
    frame = pd.DataFrame(rows)
    reason_map = load_sse_reason_map()
    if frame.empty:
        frame = pd.DataFrame(columns=["tradeDate", "secCode", "secAbbr",
                                      "secTxAmount", "refType"])
    main = pd.DataFrame({
        "date": frame["tradeDate"].map(parse_date),
        "code": frame["secCode"].map(normalize_code),
        "name": frame.get("secAbbr", "").astype(str),
        "event_amount": frame["secTxAmount"].map(clean_number),
        "reason": frame["refType"].map(lambda x: reason_map.get(str(x), f"refType={x}")),
        "ref_type": frame["refType"].astype(str),
        "exchange": "SSE_MAIN",
        "event_order": np.arange(len(frame)),
        "abnormal_start": frame["abnormalStart"].map(parse_date),
        "abnormal_end": frame["abnormalEnd"].map(parse_date),
    })

    # JYGKXX_ZL covers main board only.  KCB daily disclosure has a different
    # schema and amounts in 万元.  Query actual sessions, not calendar days.
    star_rows = []
    star_dates = calendar[(calendar >= WINDOW_START) & (calendar <= SIGNAL)]
    for date in star_dates:
        params = {"tradeDate": date.strftime("%Y%m%d"), "flag": "1"}
        try:
            response = request_with_retry(
                session, f"sse_star_lhb_events_{date:%Y%m%d}",
                SSE_LHB_STAR_DAILY, params=params,
                referer="https://www.sse.com.cn/disclosure/diclosure/public/",
                timeout=25)
            data = ((response.json().get("pageHelp") or {}).get("data") or [])
        except Exception as exc:
            # Preserve the failure instead of silently claiming complete STAR
            # coverage; the caller records it through the raised exception.
            raise RuntimeError(f"STAR events {date:%Y-%m-%d}: {exc}") from exc
        for item in data:
            star_rows.append({
                "date": parse_date(item.get("tradeDate") or date),
                "code": normalize_code(item.get("secCode")),
                "name": str(item.get("secAbbr", "")),
                "event_amount": clean_number(item.get("regionTxAmt")) * 1e4,
                "reason": f"科创板公开信息 refType={item.get('refType', '')}",
                "ref_type": str(item.get("refType", "")),
                "exchange": "SSE_STAR",
                "event_order": len(star_rows),
                "abnormal_start": parse_date(item.get("unnormalStartDate")),
                "abnormal_end": parse_date(item.get("unnormalEndDate")),
            })
        time.sleep(0.03)
    star = pd.DataFrame(star_rows)
    return pd.concat([main, star], ignore_index=True)


def load_sse_reason_map() -> dict[str, str]:
    # Names are only descriptive; numeric refType remains available.  This small
    # map covers common main-board categories and is not used in calculations.
    return {"1": "连续三个交易日收盘价格涨幅偏离值累计达20%",
            "2": "连续三个交易日收盘价格跌幅偏离值累计达20%",
            "7": "严重异常波动", "8": "严重异常波动",
            "11": "日涨幅偏离值达7%", "12": "日跌幅偏离值达7%",
            "13": "日价格振幅达15%", "14": "日换手率达20%"}


def load_or_fetch_lhb_events(session, calendar, refresh=False):
    path = OUT / "exchange_lhb_events.csv"
    if path.exists() and not refresh:
        cached = pd.read_csv(path, dtype={"code": str, "ref_type": str},
                             parse_dates=["date"])
        cached["code"] = cached.code.map(normalize_code)
        cached["ref_type"] = cached.get("ref_type", pd.Series(dtype=str)).fillna("")
        exchanges = set(cached.get("exchange", pd.Series(dtype=str)))
        required = {"ref_type", "abnormal_start", "abnormal_end", "event_order"}
        complete = (not cached.empty and cached.date.max() <= SIGNAL
                    and {"SZSE", "SSE_MAIN"}.issubset(exchanges)
                    and required.issubset(cached.columns))
        if complete:
            print(f"LHB event cache {len(cached)} rows exchanges={sorted(exchanges)}",
                  flush=True)
            return cached, {"source": "cache", "errors": {}}
        print(f"LHB cache incomplete exchanges={sorted(exchanges)}; refetch", flush=True)
    errors, frames = {}, []
    for name, fetcher in [("SZSE", fetch_szse_lhb_events),
                          ("SSE", lambda s: fetch_sse_lhb_events(s, calendar))]:
        try:
            frame = fetcher(session)
            frames.append(frame)
            print(f"{name} LHB events {len(frame)}", flush=True)
        except Exception as exc:
            errors[name] = str(exc)
            print(f"{name} LHB ERROR", exc, flush=True)
    if not frames:
        return pd.DataFrame(), {"source": "failed", "errors": errors}
    events = pd.concat(frames, ignore_index=True)
    events = events.dropna(subset=["date", "code"])
    events = events[(events.date >= WINDOW_START) & (events.date <= SIGNAL)]
    events = events[events.code.map(is_eligible_code)]
    events.to_csv(path, index=False, encoding="utf-8-sig")
    return events, {"source": "exchange", "rows": len(events), "errors": errors}


def select_primary_events(events: pd.DataFrame) -> pd.DataFrame:
    """Choose one disclosure reason per code/date for non-duplicated seats.

    Daily single-day lists are preferred over cumulative abnormal-period lists.
    The original event table retains every reason for audit.
    """
    if events.empty:
        return events.copy()
    frame = events.copy()
    for period_col in ("abnormal_start", "abnormal_end"):
        if period_col in frame:
            frame[period_col] = pd.to_datetime(frame[period_col], errors="coerce")
    if "abnormal_start" in frame and "abnormal_end" in frame:
        same_period = (frame["abnormal_start"].eq(frame["date"]) &
                       frame["abnormal_end"].eq(frame["date"]))
        known_period = frame["abnormal_start"].notna() | frame["abnormal_end"].notna()
        cumulative = known_period & ~same_period
    else:
        cumulative = pd.Series(False, index=frame.index)
    szse_cumulative = (frame.get("reason", pd.Series("", index=frame.index))
                       .str.contains("异常期间", na=False) |
                       frame.get("ref_type", pd.Series("", index=frame.index))
                       .astype(str).str.startswith("10"))
    cumulative = cumulative | szse_cumulative.fillna(False)
    frame["is_cumulative_reason"] = cumulative
    frame["_reason_priority"] = cumulative.astype(int)
    if "event_order" not in frame:
        frame["event_order"] = np.arange(len(frame))
    frame = frame.sort_values(["date", "code", "_reason_priority", "event_order"])
    primary = frame.drop_duplicates(["date", "code"], keep="first").copy()
    return primary.drop(columns=["_reason_priority"])


def parse_comma_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def fetch_sse_seats_for_date(session, date: pd.Timestamp) -> list[dict]:
    referer = "https://www.sse.com.cn/disclosure/diclosure/public/"
    date_text = date.strftime("%Y%m%d")
    rows = []
    endpoints = [
        ("main", SSE_LHB_MAIN_DAILY, {"token": "QUERY", "tradeDate": date_text,
                                      "flag": "1"}, 1.0),
        ("star", SSE_LHB_STAR_DAILY, {"tradeDate": date_text, "flag": "1"}, 1e4),
    ]
    for board, url, params, multiplier in endpoints:
        try:
            response = request_with_retry(
                session, f"sse_lhb_{board}_seats_{date_text}", url,
                params=params, referer=referer, timeout=30)
            data = ((response.json().get("pageHelp") or {}).get("data") or [])
        except Exception as exc:
            if board == "star":
                # Some dates have no STAR list; an empty response is also valid,
                # but request failures must be visible in completeness stats.
                raise
            raise
        for item in data:
            code = normalize_code(item.get("secCode"))
            ref_type = str(item.get("refType", ""))
            names_b = parse_comma_list(item.get(
                "branchNameB" if board == "main" else "deptNameB"))
            amounts_b = parse_comma_list(item.get(
                "branchTxAmtB" if board == "main" else "deptTxAmtB"))
            names_s = parse_comma_list(item.get(
                "branchNameS" if board == "main" else "deptNameS"))
            amounts_s = parse_comma_list(item.get(
                "branchTxAmtS" if board == "main" else "deptTxAmtS"))
            for side, names, amounts in (("B", names_b, amounts_b),
                                         ("S", names_s, amounts_s)):
                for rank, (name, amount_text) in enumerate(zip(names, amounts), 1):
                    rows.append({"date": date, "code": code, "ref_type": ref_type,
                                 "side": side, "rank": str(rank), "seat_name": name,
                                 "buy_amount": (clean_number(amount_text) * multiplier
                                                if side == "B" else np.nan),
                                 "sell_amount": (clean_number(amount_text) * multiplier
                                                 if side == "S" else np.nan)})
    return rows


def fetch_szse_seats_for_key(session, date: pd.Timestamp, code: str,
                             ref_type: str) -> list[dict]:
    referer = "https://www.szse.cn/disclosure/deal/public/index.html"
    params = {"SHOWTYPE": "JSON", "CATALOGID": "1842_detal",
              "TABKEY": "tab2", "DQRQ": date.strftime("%Y-%m-%d"),
              "ZQDM": code, "ZBDM": ref_type}
    response = request_with_retry(
        session, f"szse_lhb_seats_{date:%Y%m%d}_{code}_{ref_type}", SZSE_DATA,
        params=params, referer=referer, timeout=25)
    payload = response.json()
    if not payload:
        return []
    data = payload[0].get("data") or []
    rows = []
    for rank_text in data:
        label = str(rank_text.get("mmlb", ""))
        if not label.startswith(("买", "卖")):
            continue
        rows.append({"date": date, "code": code, "ref_type": ref_type,
                     "side": label[0], "rank": label[1:],
                     "seat_name": str(rank_text.get("zsmc", "")),
                     "buy_amount": clean_number(rank_text.get("mrje")),
                     "sell_amount": clean_number(rank_text.get("mcje"))})
    return rows


def fetch_all_lhb_seats(session, events: pd.DataFrame, calendar,
                        refresh=False, max_workers=8):
    """Fetch seats only when event coverage is broad enough for a factor."""
    path = OUT / "exchange_lhb_seats.csv"
    quality_path = OUT / "exchange_lhb_seat_quality.json"
    if path.exists() and not refresh:
        seats = pd.read_csv(path, dtype={"code": str, "ref_type": str},
                            parse_dates=["date"])
        seats["code"] = seats.code.map(normalize_code)
        seats["ref_type"] = seats.ref_type.fillna("")
        if {"buy_amount", "sell_amount", "ref_type"}.issubset(seats.columns):
            quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
            return seats, quality
        print("LHB seat cache has old schema; refetch", flush=True)

    primary = select_primary_events(events)
    primary.to_csv(OUT / "exchange_lhb_primary_events.csv",
                   index=False, encoding="utf-8-sig")
    sse_primary = primary[primary.exchange.str.startswith("SSE", na=False)]
    sse_dates = pd.DatetimeIndex(sse_primary.date.unique()).sort_values()
    rows, errors, missing_keys = [], [], []

    def sse_job(date):
        return date, fetch_sse_seats_for_date(session, date)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(sse_job, date) for date in sse_dates]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                date, block = future.result()
                rows.extend(block)
            except Exception as exc:
                errors.append(str(exc))
            if i % 15 == 0:
                print(f"SSE seats dates {i}/{len(sse_dates)}", flush=True)

    keys = list(primary.loc[primary.exchange.eq("SZSE"),
                            ["date", "code", "ref_type"]]
                .drop_duplicates().itertuples(index=False, name=None))

    def szse_job(date, code, ref_type):
        return date, code, ref_type, fetch_szse_seats_for_key(
            session, date, code, ref_type)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(szse_job, date, code, ref_type)
                   for date, code, ref_type in keys]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                date, code, ref_type, block = future.result()
                rows.extend(block)
                if not block:
                    missing_keys.append(f"{date:%Y-%m-%d}:{code}:{ref_type}")
            except Exception as exc:
                errors.append(str(exc))
            if i % 100 == 0:
                print(f"SZSE seats code-days {i}/{len(keys)}", flush=True)

    seats = pd.DataFrame(rows)
    if not seats.empty:
        seats = seats.dropna(subset=["date", "code", "seat_name"])
        seats = seats[(seats.date >= WINDOW_START) & (seats.date <= SIGNAL)]
        seats.to_csv(path, index=False, encoding="utf-8-sig")
    quality = {"sse_event_dates": len(sse_dates), "szse_code_days": len(keys),
               "primary_code_days": len(primary),
               "empty_szse_primary_keys": missing_keys[:100],
               "empty_szse_key_count": len(missing_keys),
               "errors": errors[:100], "error_count": len(errors),
               "seat_rows": len(seats),
               "famous_hot_money_labels_applied": False}
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return seats, quality


def build_lhb_factors(events, seats, eligible_codes, panels, calendar):
    dates = calendar[(calendar >= WINDOW_START) & (calendar <= SIGNAL)]
    unique_events = select_primary_events(events)
    event_ind = (unique_events.assign(value=1)
                 .pivot(index="date", columns="code", values="value")
                 .reindex(index=dates, columns=eligible_codes).fillna(0))
    event_amount = (unique_events.groupby(["date", "code"])["event_amount"].max()
                    .unstack().reindex(index=dates, columns=eligible_codes).fillna(0))
    amount = panels["amount"].reindex(index=dates, columns=eligible_codes)

    if seats.empty:
        return pd.DataFrame(index=eligible_codes), {}
    primary_keys = unique_events[["date", "code", "ref_type"]].drop_duplicates()
    work = seats.copy()
    work["ref_type"] = work["ref_type"].fillna("").astype(str)
    primary_keys["ref_type"] = primary_keys["ref_type"].fillna("").astype(str)
    work = work.merge(primary_keys, on=["date", "code", "ref_type"], how="inner")
    for col in ("buy_amount", "sell_amount"):
        work[col] = pd.to_numeric(work.get(col), errors="coerce").fillna(0)
    # SZSE provides both buy and sell amounts on every ranked row.  The same
    # named seat can appear in both top-five lists with the SAME amount pair;
    # those mirrored rows must not double count.  Conversely, repeated rows
    # named exactly "机构专用" are distinct anonymous institutions and must
    # NOT be grouped by seat_name.  SSE has one side per row, so its B/S rows
    # have different (buy, sell) pairs and survive this exact-record dedup.
    amount_keys = ["date", "code", "ref_type", "seat_name",
                   "buy_amount", "sell_amount"]
    work = work.drop_duplicates(amount_keys, keep="first")
    work["net"] = work.buy_amount - work.sell_amount
    work["inst_net"] = np.where(
        work.seat_name.str.startswith("机构专用", na=False), work.net, 0.0)
    net = (work.groupby(["date", "code"])["net"].sum().unstack()
           .reindex(index=dates, columns=eligible_codes))
    inst = (work.groupby(["date", "code"])["inst_net"].sum().unstack()
            .reindex(index=dates, columns=eligible_codes))
    # A code/date with no usable seat record is missing, not zero net buying.
    seat_presence = (seats.drop_duplicates(["date", "code"])
                     .assign(present=1)
                     .pivot(index="date", columns="code", values="present")
                     .reindex(index=dates, columns=eligible_codes).fillna(0))
    net = net.where(seat_presence.eq(1))
    inst = inst.where(seat_presence.eq(1))
    missing_event = (event_ind.gt(0) & net.isna()).astype(int)

    factors = {}
    diagnostics = {}
    for window in (5, 20, 60):
        count = event_ind.rolling(window, min_periods=1).sum().loc[SIGNAL]
        active = count > 0
        net_sum = net.rolling(window, min_periods=1).sum().loc[SIGNAL]
        inst_sum = inst.rolling(window, min_periods=1).sum().loc[SIGNAL]
        incomplete_flow = missing_event.rolling(window, min_periods=1).sum().loc[SIGNAL].gt(0)
        net_sum = net_sum.mask(incomplete_flow)
        inst_sum = inst_sum.mask(incomplete_flow)
        event_turnover = event_amount.rolling(window, min_periods=1).sum().loc[SIGNAL]
        market_amount = amount.rolling(window, min_periods=max(3, int(window * 0.8))).sum().loc[SIGNAL]
        # All LHB factors, including count, are defined only for stocks with an
        # actual event in the window.  Thus coverage<20% triggers the same screen
        # gate instead of treating thousands of tied zero counts as a cross-section.
        factors[f"lhb_count{window}"] = count.where(active)
        factors[f"lhb_topseat_net_to_market_amount{window}"] = (
            net_sum / market_amount.replace(0, np.nan)).where(active)
        factors[f"lhb_topseat_net_to_lhb_amount{window}"] = (
            net_sum / event_turnover.replace(0, np.nan)).where(active)
        factors[f"lhb_inst_net_to_market_amount{window}"] = (
            inst_sum / market_amount.replace(0, np.nan)).where(active)
        diagnostics[f"event_stocks_{window}"] = int(active.sum())
        diagnostics[f"event_coverage_{window}"] = float(active.mean())
        diagnostics[f"missing_seat_stocks_{window}"] = int(
            (active & net_sum.isna()).sum())
    values = pd.DataFrame(factors, index=eligible_codes)
    values.index.name = "code"
    return values, diagnostics


def build_lhb_event_study(events, eligible_codes, returns):
    unique_events = events.drop_duplicates(["date", "code"], keep="first")
    rows = []
    for window in (5, 20, 60):
        start = SIGNAL - pd.Timedelta(days=window * 2)  # only used as broad filter
        recent = unique_events[unique_events.date >= start]
        # Exact trading-window membership is supplied by caller through dates;
        # this calendar-day approximation is replaced below by event_dates sets.
        codes = set(recent.code) & set(eligible_codes)
        for label in (MAIN_RET, AUX_RET):
            event_codes = [c for c in eligible_codes if c in codes]
            none_codes = [c for c in eligible_codes if c not in codes]
            er = returns[label].reindex(event_codes).dropna() if label in returns else pd.Series(dtype=float)
            nr = returns[label].reindex(none_codes).dropna() if label in returns else pd.Series(dtype=float)
            rows.append({"window_calendar_days": window, "label": label,
                         "event_n": len(er), "non_event_n": len(nr),
                         "event_mean": er.mean(), "event_median": er.median(),
                         "non_event_mean": nr.mean(), "non_event_median": nr.median(),
                         "event_minus_non_event_mean": er.mean() - nr.mean()})
    return pd.DataFrame(rows)


def build_exact_event_study(events, eligible_codes, returns, calendar):
    unique_events = events.drop_duplicates(["date", "code"], keep="first")
    rows = []
    champion_rows = []
    for window in (5, 20, 60):
        sessions = set(calendar[-window:])
        recent = unique_events[unique_events.date.isin(sessions)]
        event_map = recent.groupby("code").date.max()
        event_codes = [c for c in eligible_codes if c in event_map.index]
        none_codes = [c for c in eligible_codes if c not in event_map.index]
        for label in (MAIN_RET, AUX_RET):
            er = returns[label].reindex(event_codes).dropna()
            nr = returns[label].reindex(none_codes).dropna()
            rows.append({"window_trading_days": window, "label": label,
                         "event_eligible_n": len(event_codes),
                         "event_return_n": len(er), "non_event_return_n": len(nr),
                         "event_mean": er.mean(), "event_median": er.median(),
                         "non_event_mean": nr.mean(), "non_event_median": nr.median(),
                         "event_minus_non_event_mean": er.mean() - nr.mean()})
        for code in DOUBLES:
            if code in event_map.index:
                champion_rows.append({"code": code, "window": window,
                                      "last_lhb_date": str(event_map[code].date()),
                                      "event_count": int((recent.code == code).sum())})
    return pd.DataFrame(rows), pd.DataFrame(champion_rows)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_factors(values: pd.DataFrame, signal, returns, eligible_codes,
                     dataset_name: str):
    screen_rows, selection_rows, ic_rows = [], [], []
    labels = [MAIN_RET, AUX_RET]
    for factor in values.columns:
        series = pd.to_numeric(values[factor], errors="coerce").reindex(eligible_codes)
        coverage_n = int(series.notna().sum())
        coverage = coverage_n / len(eligible_codes)
        if coverage < 0.20:
            continue
        for label in labels:
            if label not in returns.columns:
                continue
            aligned = pd.concat([series.rename("factor"),
                                  returns[label].reindex(series.index).rename("ret")],
                                 axis=1).dropna()
            ic = (aligned["factor"].corr(aligned["ret"], method="spearman")
                  if len(aligned) >= 30 else np.nan)
            ic_rows.append({"dataset": dataset_name, "factor": factor,
                            "label": label, "coverage": coverage,
                            "coverage_n": coverage_n, "ic_n": len(aligned),
                            "spearman_ic": ic})
        for direction in (1, -1):
            score = series * direction
            for top_n in (1, 3, 5, 10, 20, 50):
                available = score.dropna()
                if len(available) < top_n:
                    continue
                top = available.nlargest(top_n).index.tolist()
                champion_hits = [c for c in top if c in DOUBLES]
                for label in labels:
                    if label not in returns.columns:
                        continue
                    result = returns[label].reindex(top)
                    valid = result.dropna()
                    row = {
                        "dataset": dataset_name, "factor": factor,
                        "direction": direction, "top_n": top_n, "label": label,
                        "coverage": coverage, "coverage_n": coverage_n,
                        "selected_n": len(top), "return_n": len(valid),
                        "mean_return": valid.mean() if len(valid) else np.nan,
                        "median_return": valid.median() if len(valid) else np.nan,
                        "hit_champion_n": len(champion_hits),
                        "hit_champion_codes": ",".join(champion_hits),
                        "top_codes": ",".join(top),
                    }
                    screen_rows.append(row)
                    for rank, code in enumerate(top, 1):
                        selection_rows.append({
                            "dataset": dataset_name, "factor": factor,
                            "direction": direction, "top_n": top_n, "label": label,
                            "rank": rank, "code": code,
                            "name_current_not_pit": signal.get("name_current_not_pit", pd.Series(dtype=str)).get(code, ""),
                            "score": score.loc[code],
                            "raw_factor_value": series.loc[code],
                            "future_return": returns[label].get(code, np.nan),
                            "future_double": code in DOUBLES,
                        })
    screen = pd.DataFrame(screen_rows)
    selections = pd.DataFrame(selection_rows)
    ic_frame = pd.DataFrame(ic_rows)
    return screen, selections, ic_frame


def summarize_screen(screen: pd.DataFrame, ic: pd.DataFrame, eligible_n: int):
    if screen.empty:
        return {"rows": 0, "best": [], "champion_hits": []}
    main = screen[screen.label.eq(MAIN_RET)]
    best = (main.sort_values(["mean_return", "top_n"], ascending=[False, True])
            .head(20))
    hits = screen[screen.hit_champion_n > 0].sort_values(
        ["hit_champion_n", "mean_return"], ascending=False).head(30)
    top_ic = ic.reindex(ic.spearman_ic.abs().sort_values(ascending=False).index).head(20)
    return {
        "rows": int(len(screen)), "factors": int(screen.factor.nunique()),
        "eligible_n": eligible_n,
        "best_main_topn": best[["factor", "direction", "top_n", "coverage_n",
                                "return_n", "mean_return", "median_return",
                                "hit_champion_n", "hit_champion_codes",
                                "top_codes"]].to_dict("records"),
        "champion_hit_rows": hits[["factor", "direction", "top_n", "label",
                                   "mean_return", "hit_champion_n",
                                   "hit_champion_codes"]].to_dict("records"),
        "largest_abs_ic": top_ic.to_dict("records"),
        "warning": ("One cross-section, many factor/direction/topN comparisons; "
                    "top returns and champion hits are exploratory and affected "
                    "by selection and multiple-testing bias. Zeros in LHB count "
                    "and flow factors are meaningful no-event values, but low-"
                    "direction portfolios can be arbitrary zero ties."),
    }


def probe_holder_count(session) -> dict:
    try:
        response = request_with_retry(session, "sina_holder_schema_002242",
                                      SINA_HOLDER_SAMPLE, timeout=20)
        response.encoding = "gbk"
        text = response.text
        has_cutoff = "截止日期" in text and "股东户数" in text
        has_announcement = "公告日期" in text
        return {
            "feasible_full_market_pit": False,
            "sample_url": SINA_HOLDER_SAMPLE,
            "http_status": response.status_code,
            "columns_observed": ["截止日期", "股东户数", "比上期变化情况"] if has_cutoff else [],
            "announcement_date_present": bool(has_announcement),
            "used_in_cross_section": False,
            "reason": ("Only report cutoff dates were observed, without an "
                       "announcement/publication date. A cutoff date alone cannot "
                       "prove availability by 2026-09-10; no current snapshot or "
                       "later report was backfilled."),
        }
    except Exception as exc:
        return {"feasible_full_market_pit": False, "sample_url": SINA_HOLDER_SAMPLE,
                "used_in_cross_section": False,
                "error": str(exc),
                "reason": "No verified announcement-date field; holder factors not used."}


def json_default(value):
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin-start", default=DEFAULT_MARGIN_START)
    parser.add_argument("--refresh", action="store_true",
                        help="Refetch raw data instead of reusing allowed caches")
    parser.add_argument("--skip-seats", action="store_true",
                        help="Never download LHB seats; useful for event-only diagnostics")
    args = parser.parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    signal, eligible_codes, returns, panels, calendar = load_local_inputs()
    print("eligible", len(eligible_codes), "calendar", len(calendar), flush=True)

    margin, margin_meta = load_or_fetch_margin(
        session, calendar, args.margin_start, args.refresh)
    margin_values = pd.DataFrame(index=eligible_codes)
    margin_summary = {}
    if not margin.empty:
        margin_values = build_margin_factors(margin, eligible_codes, panels, calendar)
        margin_values.to_csv(OUT / "leverage_factor_values.csv",
                             encoding="utf-8-sig")
        covered = int(margin_values["margin_balance_chg20"].notna().sum())
        margin_summary = {
            **margin_meta,
            "date_min": str(margin.date.min().date()),
            "date_max": str(margin.date.max().date()),
            "raw_rows": int(len(margin)),
            "covered_eligible_chg20": covered,
            "coverage_chg20": covered / len(eligible_codes),
            "factor_columns": margin_values.columns.tolist(),
        }
        print("margin factors coverage", covered, flush=True)

    lhb_events, lhb_meta = load_or_fetch_lhb_events(session, calendar, args.refresh)
    event_study = pd.DataFrame()
    champion_events = pd.DataFrame()
    lhb_values = pd.DataFrame(index=eligible_codes)
    lhb_summary = {**lhb_meta, "full_cross_section_allowed": False}
    if not lhb_events.empty:
        event_study, champion_events = build_exact_event_study(
            lhb_events, eligible_codes, returns, calendar)
        event_study.to_csv(OUT / "exchange_lhb_event_group_returns.csv",
                           index=False, encoding="utf-8-sig")
        champion_events.to_csv(OUT / "exchange_lhb_champion_events.csv",
                               index=False, encoding="utf-8-sig")
        unique_events = lhb_events.drop_duplicates(["date", "code"], keep="first")
        last60_sessions = set(calendar[-60:])
        codes60 = set(unique_events.loc[unique_events.date.isin(last60_sessions), "code"])
        n60 = len(codes60 & set(eligible_codes))
        ratio60 = n60 / len(eligible_codes)
        exchanges_ok = not lhb_meta.get("errors")
        broad = ratio60 >= 0.20 and exchanges_ok
        lhb_summary.update({
            "raw_rows": int(len(lhb_events)),
            "unique_code_date_rows": int(len(unique_events)),
            "event_stocks_60": n60,
            "event_stock_coverage_60": ratio60,
            "both_exchanges_complete": exchanges_ok,
            "full_cross_section_allowed": bool(broad and not args.skip_seats),
            "event_only_reason": (None if broad else
                                  "60-day event-stock coverage <20% or exchange incomplete; "
                                  "only event-group description is reported"),
        })
        print("LHB event stocks60", n60, f"{ratio60:.3%}", "broad", broad, flush=True)

        if broad and not args.skip_seats:
            seats, seat_quality = fetch_all_lhb_seats(
                session, lhb_events, calendar, args.refresh)
            lhb_values, diagnostics = build_lhb_factors(
                lhb_events, seats, eligible_codes, panels, calendar)
            lhb_summary.update(diagnostics)
            lhb_summary["seats"] = seat_quality
            if seat_quality.get("error_count", 0) > 20:
                # Counts remain valid, but incomplete seat aggregates must not
                # be presented as complete institutional/net-flow factors.
                flow_cols = [c for c in lhb_values.columns if "net_" in c]
                lhb_values = lhb_values.drop(columns=flow_cols)
                lhb_summary["flow_factors_suppressed_due_to_errors"] = True
            lhb_values.to_csv(OUT / "exchange_lhb_factor_values.csv",
                              encoding="utf-8-sig")

    # Evaluate each dataset separately, then write combined allowed outputs.
    screens, selections, ics, summaries = [], [], [], {}
    for dataset, values in [("margin", margin_values), ("lhb", lhb_values)]:
        if values.empty or len(values.columns) == 0:
            continue
        screen, selection, ic = evaluate_factors(
            values, signal, returns, eligible_codes, dataset)
        screens.append(screen)
        selections.append(selection)
        ics.append(ic)
        summaries[dataset] = summarize_screen(screen, ic, len(eligible_codes))
    screen_all = pd.concat(screens, ignore_index=True) if screens else pd.DataFrame()
    selections_all = pd.concat(selections, ignore_index=True) if selections else pd.DataFrame()
    ic_all = pd.concat(ics, ignore_index=True) if ics else pd.DataFrame()
    screen_all.to_csv(OUT / "leverage_screen.csv", index=False, encoding="utf-8-sig")
    selections_all.to_csv(OUT / "leverage_selections.csv", index=False, encoding="utf-8-sig")
    ic_all.to_csv(OUT / "leverage_ic.csv", index=False, encoding="utf-8-sig")

    holder = probe_holder_count(session)
    feasibility = {
        "signal_cutoff": str(SIGNAL.date()),
        "label_main": MAIN_RET,
        "label_auxiliary": AUX_RET,
        "eligible_universe": int(len(eligible_codes)),
        "margin": margin_summary,
        "lhb": lhb_summary,
        "holder_count": holder,
        "elapsed_seconds": round(time.time() - started, 2),
        "pit_rules": [
            "Only exchange rows with trade/announcement date <=2026-09-10 are used.",
            "No post-signal LHB, margin, holder, or price data enters factor values.",
            "LHB disclosure after the 2026-09-10 close is usable for the 2026-09-11 open label, not for a 09/10 close execution.",
            "Missing margin observations remain NaN; non-target stocks are not assigned zero leverage.",
            "LHB counts are distinct code-date events; multiple reasons do not increase count.",
            "Top-seat net buying is not whole-market capital flow. Buy and sell amounts are netted per disclosed seat row; mirrored SZSE top-list amount pairs are deduplicated, while repeated anonymous 机构专用 rows remain distinct.",
            "STAR seat amounts are converted from 万元 to yuan; SSE main board and SZSE amounts are yuan.",
            "Famous hot-money labels are not inferred; only explicit 机构专用 seats are used.",
        ],
        "request_samples_path": "exchange_request_samples.json",
        "verified_endpoint_examples": [
            {"exchange": "SSE", "dataset": "margin_detail", "method": "GET",
             "url": SSE_MARGIN,
             "params": {"tabType": "mxtype", "beginDate": "20260910",
                        "endDate": "20260910", "isPagination": "true",
                        "pageHelp.pageSize": "2000", "pageHelp.pageNo": "1"},
             "verified": "HTTP 200; 1999 rows for 2026-09-10; fields opDate/stockCode/rzye/rzmre, yuan"},
            {"exchange": "SZSE", "dataset": "margin_detail", "method": "GET",
             "url": SZSE_REPORT,
             "params": {"SHOWTYPE": "xlsx", "CATALOGID": "1837_xxpl",
                        "TABKEY": "tab2", "txtDate": "2026-09-10"},
             "verified": "HTTP 200 XLSX; 2105 rows; yuan after parsing formatted cells"},
            {"exchange": "SSE_MAIN", "dataset": "lhb_reasons", "method": "GET",
             "url": SSE_LHB_INQUIRY,
             "params": {"sqlId": "JYGKXX_ZL", "token": "QUERY",
                        "tradeDateStart": "2026-09-10", "tradeDateEnd": "2026-09-10",
                        "isPagination": "true", "pageHelp.pageSize": "2000"},
             "verified": "HTTP 200; total=27 reason rows for 2026-09-10; excludes STAR"},
            {"exchange": "SSE_STAR", "dataset": "lhb_seats", "method": "GET",
             "url": SSE_LHB_STAR_DAILY,
             "params": {"tradeDate": "20260910", "flag": "1"},
             "verified": "HTTP 200; 2 rows for 688496; region/dept amounts are 万元"},
            {"exchange": "SZSE", "dataset": "lhb_reasons", "method": "GET",
             "url": SZSE_DATA,
             "params": {"SHOWTYPE": "JSON", "CATALOGID": "1842_xxpl_after",
                        "TABKEY": "tab1", "txtStart": "2026-09-10",
                        "txtEnd": "2026-09-10", "PAGENO": "1"},
             "verified": "HTTP 200; recordcount=29; bz contains detail ZBDM; txtDate is ignored"},
            {"exchange": "SZSE", "dataset": "lhb_seats", "method": "GET",
             "url": SZSE_DATA,
             "params": {"SHOWTYPE": "JSON", "CATALOGID": "1842_detal",
                        "TABKEY": "tab2", "DQRQ": "2026-09-10",
                        "ZQDM": "000017", "ZBDM": "0901"},
             "verified": "HTTP 200; 10 ranked rows with mrje/mcje in yuan; ZBDM prevents mixing reasons"},
        ],
        "resolved_endpoint_traps": [
            "SZSE CATALOGID=1815_stock is market quotes, not LHB; use 1842_xxpl_after.",
            "SZSE 1842_xxpl_after requires txtStart/txtEnd; txtDate returned the latest unfiltered page.",
            "SSE JYGKXX_ZL covers main board only; query KCB separately.",
            "Omitting SZSE ZBDM mixes multiple disclosure reasons and duplicate seat blocks.",
            "Sina holder page has cutoff date but no announcement date; it is not PIT-usable here.",
        ],
    }
    (OUT / "exchange_data_feasibility.json").write_text(
        json.dumps(feasibility, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8")
    summary = {
        "signal": str(SIGNAL.date()),
        "eligible": int(len(eligible_codes)),
        "datasets": summaries,
        "lhb_event_study": event_study.to_dict("records") if not event_study.empty else [],
        "champion_lhb_events": champion_events.to_dict("records") if not champion_events.empty else [],
        "files": {
            "screen": "leverage_screen.csv",
            "selections": "leverage_selections.csv",
            "ic": "leverage_ic.csv",
            "feasibility": "exchange_data_feasibility.json",
        },
        "label_limitations": {
            "forward_return_source": "forward_returns_local.csv raw returns; no reprocessing of prices in this script",
            "last_date_local_counts": returns["last_date_local"].value_counts().head(5).to_dict() if "last_date_local" in returns else {},
            "post_company_action_gap_flag_n": int(returns["post_company_action_gap_flag"].fillna(False).sum()) if "post_company_action_gap_flag" in returns else None,
            "execution_timing": "Main label starts at 2026-09-11 open, after T-day exchange disclosure. Auxiliary 2026-09-10 close label is not executable using post-close 09/10 LHB data.",
        },
        "warning": "Exploratory one-date, multiple-comparison screen; raw returns extend to early December and include a small number of company-action gaps; no stable alpha claim.",
    }
    (OUT / "leverage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8")
    (OUT / "exchange_request_samples.json").write_text(
        json.dumps(REQUEST_SAMPLES, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("DONE", json.dumps({k: feasibility[k] for k in ("margin", "lhb")},
                             ensure_ascii=False, default=json_default)[:3000], flush=True)
    print("screen rows", len(screen_all), "selections", len(selections_all),
          "elapsed", feasibility["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
