"""Public CNInfo title-event factors for the 2026-09-10 cross-section.

Only the 12 requested search keywords are queried.  Consequently all volume
features are *keyword-hit* counts, never all-announcement counts.  Classification
uses the cleaned announcement title only; no event is inferred from PDF content.

Two PIT mappings are retained:

* cutoff: every disclosure date <= 2026-09-10 is eligible, mapped to the first
  exchange session on/after its disclosure date.  This is the primary basis for
  signals prepared after the 09/10 close and entered at the 09/11 open.
* conservative: midnight/date-only and >=15:00 timestamps move to the first
  session strictly after the disclosure date; earlier timestamps use the first
  session on/after that date.  It is a strict-close sensitivity, especially for
  the close-to-last label.  The API's midnight values may be normalized dates,
  not verified publication instants.

Event lookback windows are CALENDAR days (30/60/90), because the permitted fetch
window starts on 2026-06-01.  Recency is measured in exchange trading sessions.
Forward returns are raw/local, not qfq; company-action flags are reported.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "deep_factor_discovery"
RAW_JSON = OUT / "announcement_raw_json"
FACTOR_PATH = OUT / "signal_factor_values_all.csv"
FORWARD_PATH = OUT / "forward_returns_local.csv"
SCAN_PATH = ROOT / "artifacts" / "three_month_double" / "stock_local_scan.csv"
CALENDAR_PATH = ROOT / "artifacts" / "theme_factor_backtest" / "external" / "market_index.csv"

API_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "X-Requested-With": "XMLHttpRequest",
}
KEYWORDS = (
    "增持", "回购", "重组", "控制权", "股权转让", "业绩预增", "业绩预减",
    "中标", "提价", "异常波动", "立案", "减持",
)
CHAMPIONS = ("002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829")
SIGNAL_DATE = pd.Timestamp("2026-09-10")
CN_TZ = timezone(timedelta(hours=8))

# Multi-label rules.  Ambiguous control/transfer/restructuring events stay neutral.
RULES: dict[str, str] = {
    "increase_plan": r"^(?!.*(?:进展|实施|完成|结果|届满|延期)).*(?:增持计划|拟.{0,12}增持|计划.{0,12}增持)",
    "increase_first": r"首次.{0,16}增持|增持.{0,10}首次",
    "increase_progress": (
        r"增持进展|进展.{0,12}增持|增持.{0,12}进展|继续增持|增持实施|实施.{0,12}增持"
        r"|增持完成|完成.{0,12}增持|增持.{0,16}(?:数量|比例|结果|期限|届满|触及|过半)"
    ),
    "reduction_plan": r"^(?!.*(?:进展|实施|完成|结果|届满|延期)).*(?:减持计划|拟.{0,12}减持|计划.{0,12}减持|预披露.{0,12}减持|减持.{0,8}预披露)",
    "reduction_progress": (
        r"减持进展|进展.{0,12}减持|减持.{0,12}进展|继续减持|减持实施|实施.{0,12}减持"
        r"|减持完成|完成.{0,12}减持|减持.{0,16}(?:数量|比例|结果|期限|届满|触及|过半)"
    ),
    "restructuring": r"重大资产重组|资产重组|重组|吸收合并|公司分立",
    "ma": r"并购|收购|吸收合并",
    "control_change": r"控制权|实际控制人.{0,12}(?:变更|变动)|控股股东.{0,12}(?:变更|变动)",
    "equity_transfer": r"股权转让|股份转让|协议转让|股权划转|股份划转",
    "earnings_preincrease": r"预增|业绩大幅增长",
    "earnings_predecrease": r"预减|预亏|首亏|续亏|业绩大幅下降",
    "buyback": r"回购",
    "buyback_cancellation": r"回购注销.{0,16}限制性股票|限制性股票.{0,16}回购注销|回购注销完成",
    "buyback_termination": r"终止.{0,12}回购|取消.{0,12}回购|不回购|停止.{0,12}回购",
    "contract_win": r"中标",
    "price_hike": r"提价",
    "abnormal_volatility": r"异常波动",
    "investigation": r"立案",
    "regulatory": r"警示函|监管函|监管工作函|监管措施|监管谈话|行政处罚|责令改正|纪律处分",
    "inquiry_letter": r"问询函|关注函",
}
POSITIVE_TYPES = {
    "increase_plan", "increase_first", "increase_progress", "increase_other",
    "buyback", "earnings_preincrease", "contract_win", "price_hike",
}
NEGATIVE_TYPES = {
    "reduction_plan", "reduction_progress", "reduction_other",
    "earnings_predecrease", "investigation", "regulatory", "buyback_termination",
    # Buyback cancellation of restricted shares is mechanical/neutral by default.
}
AGGREGATE_TYPES = (
    "increase", "reduction", "regulator_investigation", "keyword_hit", "unclassified_hit",
    "positive_event", "negative_event",
)
BASE_TYPES = tuple(RULES) + (
    "increase_other", "reduction_other",
) + AGGREGATE_TYPES
WINDOWS = (30, 60, 90)
TOP_NS = (1, 3, 5, 10, 20, 50)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (float,)):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def clean_title(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    text = html.unescape(str(raw))
    return re.sub(r"<[^>]+>", "", text).strip()


def event_id(row: dict[str, Any]) -> str:
    aid = row.get("announcementId")
    if aid is not None and str(aid).strip():
        return str(aid).strip()
    basis = "|".join(str(row.get(k, "")) for k in ("secCode", "announcementTime", "announcementTitle", "adjunctUrl"))
    return "hash_" + hashlib.sha1(basis.encode("utf-8")).hexdigest()


def classify_title(title: str) -> list[str]:
    types = [name for name, pattern in RULES.items() if re.search(pattern, title, flags=re.I)]
    # A title mentioning a failed/cancelled award is not a positive contract win.
    if re.search(r"未中标|未.{0,8}中标|终止.{0,12}中标|取消.{0,12}中标|中标.{0,8}(?:终止|取消|无效|落选)", title):
        types = [x for x in types if x != "contract_win"]
    if re.search(r"不提价|不予提价|取消提价|终止.{0,8}提价", title):
        types = [x for x in types if x != "price_hike"]
    if "增持" in title:
        if not any(t in types for t in ("increase_plan", "increase_first", "increase_progress")):
            types.append("increase_other")
        types.append("increase")
    if "减持" in title:
        if not any(t in types for t in ("reduction_plan", "reduction_progress")):
            types.append("reduction_other")
        types.append("reduction")
    if any(t in types for t in ("investigation", "regulatory", "inquiry_letter")):
        types.append("regulator_investigation")
    return sorted(set(types))


def load_calendar() -> pd.DatetimeIndex:
    frame = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    dates = pd.DatetimeIndex(frame.loc[frame.date.dt.weekday < 5, "date"]).normalize().unique().sort_values()
    # Defensive union for the September signal window if an older index cache is used.
    extra = pd.DatetimeIndex(["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11"])
    return dates.union(extra).sort_values()


def map_session(date: pd.Timestamp, calendar: pd.DatetimeIndex, strict_after: bool) -> pd.Timestamp:
    if pd.isna(date):
        return pd.NaT
    date = pd.Timestamp(date).normalize()
    pos = int(calendar.searchsorted(date, side="right" if strict_after else "left"))
    return calendar[pos] if pos < len(calendar) else pd.NaT


def parse_announcement_times(frame: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    ms = pd.to_numeric(frame["announcementTime"], errors="coerce")
    utc = pd.to_datetime(ms, unit="ms", utc=True, errors="coerce")
    local = utc.dt.tz_convert("Asia/Shanghai")
    frame["announcement_datetime"] = local.dt.tz_localize(None)
    frame["announcement_date"] = frame.announcement_datetime.dt.normalize()
    seconds = (
        frame.announcement_datetime.dt.hour.fillna(0) * 3600
        + frame.announcement_datetime.dt.minute.fillna(0) * 60
        + frame.announcement_datetime.dt.second.fillna(0)
    )
    valid_time = frame.announcement_datetime.notna()
    frame["time_status"] = np.where(
        ~valid_time, "invalid",
        np.where(seconds.eq(0), "midnight_or_date_only", "timestamp_with_clock"),
    )
    # Midnight is treated as a normalized date, not a verified 00:00 publication.
    strict = ~valid_time | seconds.eq(0) | seconds.ge(15 * 3600)
    cutoff_dates, conservative_dates = [], []
    for date, is_strict in zip(frame.announcement_date, strict):
        cutoff_dates.append(map_session(date, calendar, False))
        conservative_dates.append(map_session(date, calendar, bool(is_strict)))
    frame["cutoff_effective_date"] = cutoff_dates
    frame["conservative_effective_date"] = conservative_dates
    return frame


class CNInfoFetcher:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.stats: dict[str, Any] = {
            "network_pages_success": 0, "network_pages_failed": 0,
            "cache_pages_used": 0, "retries": 0, "elapsed_fetch_seconds": 0.0,
            "failures": [], "by_keyword": {},
        }
        self.started = time.monotonic()
        self.deadline = self.started + args.deadline_seconds
        self.stop_reason = "completed"
        self.consecutive_failures = 0

    def cache_path(self, keyword: str, start: str, end: str, page: int, column: str = "szse") -> Path:
        return RAW_JSON / f"announcement_{column}_{keyword}_{start}_{end}_p{page:04d}.json"

    def request_page(
        self, keyword: str, start: str, end: str, page: int,
        column: str = "szse", use_cache: bool = True,
    ) -> tuple[dict[str, Any] | None, str]:
        path = self.cache_path(keyword, start, end, page, column)
        if use_cache and path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.stats["cache_pages_used"] += 1
                return payload["response"], "cached"
            except Exception:
                # Corrupt cache is safely refetched and atomically replaced.
                pass
        if time.monotonic() >= self.deadline:
            self.stop_reason = "time_budget"
            return None, "deadline"
        data = {
            "pageNum": page, "pageSize": self.args.page_size, "column": column,
            "tabName": "fulltext", "plate": "", "stock": "", "searchkey": keyword,
            "secid": "", "category": "", "trade": "", "seDate": f"{start}~{end}",
            "sortName": "", "sortType": "", "isHLtitle": "true",
        }
        last_error = ""
        for attempt in range(self.args.max_retries + 1):
            if attempt > 0:
                self.stats["retries"] += 1
                time.sleep(min(2 ** (attempt - 1), 4))
            try:
                response = self.session.post(API_URL, data=data, timeout=20)
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:160]}")
                result = response.json()
                if not isinstance(result, dict) or "announcements" not in result:
                    raise RuntimeError(f"unexpected JSON: {str(result)[:200]}")
                self.stats["network_pages_success"] += 1
                payload = {
                    "cache_version": 1,
                    "fetched_at": datetime.now(CN_TZ).isoformat(),
                    "request": {**data, "url": API_URL},
                    "response": result,
                }
                write_json(path, payload)
                time.sleep(self.args.request_interval)
                self.consecutive_failures = 0
                return result, "network"
            except Exception as exc:  # network/API failure is recorded, never fabricated
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(self.args.request_interval)
        self.stats["network_pages_failed"] += 1
        self.stats["failures"].append({
            "keyword": keyword, "start": start, "end": end, "page": page,
            "column": column, "error": last_error,
        })
        self.consecutive_failures += 1
        return None, "failed"

    def probe(self) -> dict[str, Any]:
        started = time.monotonic()
        start, end = "2026-09-01", "2026-09-10"
        first, _ = self.request_page("增持", start, end, 1, use_cache=False)
        if first is None:
            raise RuntimeError("probe failed; see announcement_probe.json")
        total = int(first.get("totalAnnouncement") or 0)
        second, _ = self.request_page("增持", start, end, 2, use_cache=False)
        sse, _ = self.request_page("增持", start, end, 1, column="sse", use_cache=False)
        ids = lambda x: {event_id(a) for a in (x or {}).get("announcements") or []}
        result = {
            "dates": [start, end], "keyword": "增持", "page_size": self.args.page_size,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "total_announcement": total,
            "page1_count": len(first.get("announcements") or []),
            "page2_count": len((second or {}).get("announcements") or []),
            "page1_page2_overlap": len(ids(first) & ids(second)),
            "szse_sse_page1_same_ids": ids(first) == ids(sse),
            "note": "szse/sse returned identical full-market results in this probe; full fetch uses szse only.",
            "stats": self.stats,
        }
        write_json(OUT / "announcement_probe.json", result)
        return result

    def date_chunks(self, start: str, end: str) -> list[tuple[str, str]]:
        left, right = pd.Timestamp(start), pd.Timestamp(end)
        chunks = []
        cur = left
        while cur <= right:
            chunk_end = min(cur + timedelta(days=9), right)
            chunks.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
            cur = chunk_end + timedelta(days=1)
        return chunks

    def fetch_all(self, start: str, end: str) -> dict[str, Any]:
        chunks = self.date_chunks(start, end)
        jobs = [(kw, cs, ce) for kw in self.args.keywords for cs, ce in chunks]
        chunk_status: dict[tuple[str, str, str], str] = {}
        planned = len(jobs)
        for job_no, (kw, cs, ce) in enumerate(jobs, 1):
            if time.monotonic() >= self.deadline:
                self.stop_reason = "time_budget"
                break
            if self.consecutive_failures >= 3:
                self.stop_reason = "three_consecutive_chunk_failures"
                break
            first, source = self.request_page(kw, cs, ce, 1)
            if first is None:
                chunk_status[(kw, cs, ce)] = "not_started" if source == "deadline" else "failed"
                if source == "deadline":
                    break
                continue
            total = int(first.get("totalAnnouncement") or 0)
            pages = max(1, int(math.ceil(total / self.args.page_size))) if total else 1
            # The public endpoint can cap deep pagination; empty pages are audited.
            pages = min(pages, 200)
            status = "success"
            for page in range(2, pages + 1):
                if time.monotonic() >= self.deadline:
                    self.stop_reason = "time_budget"
                    status = "partial"
                    break
                result, source = self.request_page(kw, cs, ce, page)
                if result is None:
                    status = "partial" if source == "deadline" else "failed"
                    if source == "deadline":
                        break
                    break
                rows = result.get("announcements") or []
                if not rows and result.get("hasMore"):
                    self.stats["failures"].append({
                        "keyword": kw, "start": cs, "end": ce, "page": page,
                        "error": "empty page while hasMore=true; possible pagination cap",
                    })
                    status = "partial"
                    break
                if not rows:
                    break
            chunk_status[(kw, cs, ce)] = status
            if job_no % 12 == 0 or job_no == planned:
                print(f"chunk {job_no}/{planned} status={status} kw={kw} {cs}~{ce} "
                      f"elapsed={time.monotonic()-self.started:.0f}s", flush=True)
        self.stats["elapsed_fetch_seconds"] = round(time.monotonic() - self.started, 2)
        counts = Counter(chunk_status.values())
        counts["not_started"] = planned - len(chunk_status)
        attempted = counts["success"] + counts["failed"] + counts["partial"]
        self.stats.update({
            "window_start": start, "window_end": end, "date_chunks": len(chunks),
            "planned_keyword_chunks": planned,
            "chunk_success": counts["success"], "chunk_failed": counts["failed"],
            "chunk_partial": counts["partial"], "chunk_not_started": counts["not_started"],
            "chunk_success_rate_among_attempted": counts["success"] / attempted if attempted else None,
            "network_page_success_rate": (
                self.stats["network_pages_success"] /
                max(1, self.stats["network_pages_success"] + self.stats["network_pages_failed"])
            ),
            "stop_reason": self.stop_reason,
            "complete": counts["success"] == planned,
            "deadline_seconds": self.args.deadline_seconds,
            "request_interval_seconds": self.args.request_interval,
            "max_retries_per_page": self.args.max_retries,
            "column": "szse",
            "market_note": "Probe showed szse/sse both return cross-market A-share records; no separate SSE sweep.",
        })
        return {"chunks": chunks, "chunk_status": chunk_status}


def load_raw_hits(keywords: Iterable[str], chunks: list[tuple[str, str]]) -> pd.DataFrame:
    allowed = {(kw, cs, ce) for kw in keywords for cs, ce in chunks}
    rows: list[dict[str, Any]] = []
    if not RAW_JSON.exists():
        return pd.DataFrame()
    for path in sorted(RAW_JSON.glob("announcement_szse_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            req, response = payload["request"], payload["response"]
            key = (req.get("searchkey"), req.get("seDate", "").split("~")[0],
                   req.get("seDate", "").split("~")[-1])
            if key not in allowed:
                continue
            for rank, announcement in enumerate(response.get("announcements") or [], 1):
                if not isinstance(announcement, dict):
                    continue
                rows.append({
                    **announcement,
                    "_search_keyword": req.get("searchkey"),
                    "_query_start": key[1], "_query_end": key[2],
                    "_query_page": req.get("pageNum"), "_query_rank": rank,
                    "_cache_file": path.name,
                })
        except Exception as exc:
            print(f"skip corrupt cache {path.name}: {exc}", file=sys.stderr)
    return pd.DataFrame(rows)


def audit_chunk_cache(keywords: Iterable[str], chunks: list[tuple[str, str]]) -> dict[str, Any]:
    allowed = {(kw, cs, ce) for kw in keywords for cs, ce in chunks}
    grouped: dict[tuple[str, str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for path in RAW_JSON.glob("announcement_szse_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            req, response = payload["request"], payload["response"]
            dates = str(req.get("seDate", "")).split("~")
            key = (req.get("searchkey"), dates[0], dates[-1])
            if key in allowed:
                grouped[key].append((int(req.get("pageNum") or 1), response))
        except Exception:
            continue
    rows = []
    missing = []
    for key in sorted(allowed):
        pages = sorted(grouped.get(key, []))
        if not pages:
            missing.append({"keyword": key[0], "start": key[1], "end": key[2], "status": "missing"})
            rows.append({"key": key, "status": "missing", "declared_total": 0,
                         "expected_pages": 0, "cached_pages": 0, "cached_rows": 0})
            continue
        first_response = pages[0][1]
        total = int(first_response.get("totalAnnouncement") or 0)
        expected_pages = max(1, int(math.ceil(total / 30))) if total else 1
        page_numbers = [p for p, _ in pages]
        cached_rows = sum(len(response.get("announcements") or []) for _, response in pages)
        contiguous = page_numbers == list(range(1, len(pages) + 1))
        reached_last = bool(pages) and max(page_numbers) >= expected_pages
        complete = contiguous and reached_last and (total == 0 or cached_rows >= total)
        status = "complete" if complete else "partial_or_page_mismatch"
        if not complete:
            missing.append({"keyword": key[0], "start": key[1], "end": key[2],
                            "status": status, "declared_total": total,
                            "expected_pages": expected_pages, "cached_pages": len(pages),
                            "cached_rows": cached_rows})
        rows.append({"key": key, "status": status, "declared_total": total,
                     "expected_pages": expected_pages, "cached_pages": len(pages),
                     "cached_rows": cached_rows})
    counts = Counter(r["status"] for r in rows)
    by_keyword = []
    for keyword in sorted({key[0] for key in allowed}):
        subset = [r for r in rows if r["key"][0] == keyword]
        by_keyword.append({
            "keyword": keyword,
            "chunks": len(subset),
            "complete_chunks": sum(r["status"] == "complete" for r in subset),
            "declared_total_hits_across_chunks": sum(r["declared_total"] for r in subset),
            "cached_rows_across_pages": sum(r["cached_rows"] for r in subset),
        })
    return {
        "expected_chunks": len(allowed),
        "complete_chunks": counts["complete"],
        "by_keyword": by_keyword,
        "missing_chunks": counts["missing"],
        "partial_or_page_mismatch_chunks": counts["partial_or_page_mismatch"],
        "declared_total_sum_across_keyword_date_chunks": sum(r["declared_total"] for r in rows),
        "cached_row_sum_across_pages_before_dedup": sum(r["cached_rows"] for r in rows),
        "all_chunks_complete": counts["complete"] == len(allowed),
        "problems": missing[:100],
        "problem_count": len(missing),
        "page_size_note": "Expected pages inferred at 30 rows; non-default page-size runs may be flagged.",
    }


def clean_events(raw_hits: pd.DataFrame, calendar: pd.DatetimeIndex, eligible: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if raw_hits.empty:
        return pd.DataFrame(), {"raw_hit_rows": 0, "raw_unique_announcements": 0}
    raw_count = len(raw_hits)
    raw_hits = raw_hits.copy()
    raw_hits["_event_id"] = raw_hits.apply(lambda r: event_id(r.to_dict()), axis=1)
    unique_count = raw_hits._event_id.nunique()
    by_keyword = raw_hits.groupby("_search_keyword").agg(
        raw_hit_rows=("_event_id", "size"), unique_announcements=("_event_id", "nunique")
    ).reset_index().rename(columns={"_search_keyword": "keyword"})

    # Aggregate repeated keyword hits without discarding the original hit audit.
    grouped = []
    for aid, group in raw_hits.groupby("_event_id", sort=False):
        first = group.iloc[0]
        titles = sorted({clean_title(x) for x in group.announcementTitle if clean_title(x)})
        keywords = sorted(set(group._search_keyword))
        raw_code = str(first.get("secCode", "")).strip()
        rec = {
            "announcement_id": aid,
            "sec_code_raw": raw_code,
            # Never left-pad HK/fund codes into an unrelated six-digit A-share.
            "code": raw_code.zfill(6) if re.fullmatch(r"\d{6}", raw_code) else raw_code,
            "title_raw": first.get("announcementTitle", ""),
            "title": titles[0] if titles else clean_title(first.get("announcementTitle")),
            "all_titles": " | ".join(titles),
            "adjunct_url": "https://static.cninfo.com.cn/" + str(first.get("adjunctUrl", "")),
            "matched_keywords": "|".join(keywords),
            "raw_hit_count": int(len(group)),
            "source_query_pages": int(group._cache_file.nunique()),
        }
        for field in ("announcementTime", "secName", "announcementType"):
            rec[field] = first.get(field)
        grouped.append(rec)
    events = pd.DataFrame(grouped)
    events = parse_announcement_times(events, calendar)
    invalid_time = int(events.announcement_date.isna().sum())
    future = events.announcement_date.gt(SIGNAL_DATE)
    excluded_future = int(future.sum())
    events = events[~future & events.announcement_date.notna()].copy()
    events["is_six_digit_security"] = events.sec_code_raw.str.fullmatch(r"\d{6}")
    non_a_share_pattern = ~events.is_six_digit_security
    excluded_non_six_digit = int(non_a_share_pattern.sum())
    events = events[events.is_six_digit_security].copy()
    event_types = events.title.map(classify_title)
    events["event_types"] = event_types.map(lambda xs: "|".join(xs))
    primary_priority = [
        "investigation", "regulatory", "earnings_predecrease", "earnings_preincrease",
        "increase_first", "increase_plan", "increase_progress", "increase_other",
        "reduction_plan", "reduction_progress", "reduction_other", "buyback_termination",
        "buyback_cancellation", "buyback", "control_change", "equity_transfer", "restructuring", "ma",
        "contract_win", "price_hike", "abnormal_volatility", "inquiry_letter",
    ]
    primary_rank = {name: i for i, name in enumerate(primary_priority)}
    events["primary_event_type"] = event_types.map(
        lambda xs: min((x for x in xs if x in primary_rank), key=lambda x: primary_rank[x], default="unclassified_hit")
    )
    for name in BASE_TYPES:
        if name == "keyword_hit":
            events[f"is_{name}"] = True
        elif name == "unclassified_hit":
            events[f"is_{name}"] = event_types.map(
                lambda xs: not any(x in RULES or x in {"increase", "reduction"} for x in xs)
            )
        elif name == "positive_event":
            def is_positive(xs: list[str]) -> bool:
                positive = set(xs) & POSITIVE_TYPES
                if {"buyback_termination", "buyback_cancellation"} & set(xs):
                    positive.discard("buyback")
                return bool(positive)
            events[f"is_{name}"] = event_types.map(is_positive)
        elif name == "negative_event":
            events[f"is_{name}"] = event_types.map(lambda xs: bool(NEGATIVE_TYPES & set(xs)))
        elif name == "increase":
            events[f"is_{name}"] = events.title.str.contains("增持", regex=False)
        elif name == "reduction":
            events[f"is_{name}"] = events.title.str.contains("减持", regex=False)
        elif name == "regulator_investigation":
            events[f"is_{name}"] = event_types.map(lambda xs: "investigation" in xs or "regulatory" in xs)
        else:
            events[f"is_{name}"] = event_types.map(lambda xs, n=name: n in xs)
    events["in_eligible_4989"] = events.code.isin(eligible)
    events["polarity"] = np.select(
        [events.is_positive_event & events.is_negative_event, events.is_positive_event,
         events.is_negative_event],
        ["mixed", "positive", "negative"], default="neutral",
    )
    events = events.sort_values(["announcement_datetime", "code", "announcement_id"], ascending=[False, True, True])
    audit = {
        "raw_hit_rows_including_cross_keyword_duplicates": int(raw_count),
        "raw_unique_announcements": int(unique_count),
        "duplicate_hit_rows": int(raw_count - unique_count),
        "cleaned_unique_six_digit_events_through_cutoff": int(len(events)),
        "eligible_events": int(events.in_eligible_4989.sum()),
        "excluded_non_six_digit_records": excluded_non_six_digit,
        "excluded_after_2026_09_10": excluded_future,
        "excluded_invalid_announcement_time": invalid_time,
        "by_keyword": by_keyword.to_dict("records"),
        "time_status_counts": events.time_status.value_counts().to_dict(),
        "announcements_dated_0910": int(events.announcement_date.eq(SIGNAL_DATE).sum()),
        "dated_0910_midnight_or_after_1500": int((
            events.announcement_date.eq(SIGNAL_DATE) &
            (events.time_status.eq("midnight_or_date_only") |
             events.announcement_datetime.dt.hour.ge(15))
        ).sum()),
        "deferred_beyond_signal_by_conservative_rule": int((
            events.cutoff_effective_date.le(SIGNAL_DATE) &
            events.conservative_effective_date.gt(SIGNAL_DATE)
        ).sum()),
        "polarity_counts": events.polarity.value_counts().to_dict(),
        "classification_note": (
            "Title-regex multi-label; unclassified keyword hits remain keyword_hit only. "
            "The endpoint searchkey need not equal a title substring; no PDF/content inference."
        ),
    }
    return events, audit


def load_market_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    factors = pd.read_csv(FACTOR_PATH, dtype={"code": str})
    factors["code"] = factors.code.str.zfill(6)
    eligible_mask = factors.eligible.astype(str).str.lower().eq("true") if factors.eligible.dtype == object else factors.eligible.fillna(False).astype(bool)
    eligible = factors.loc[eligible_mask].copy().set_index("code")
    forward = pd.read_csv(FORWARD_PATH, dtype={"code": str})
    forward["code"] = forward.code.str.zfill(6)
    cols = [
        "code", "entry_date", "last_date_local", "raw_ret_0910close_to_last",
        "raw_ret_0911open_to_last", "entry_open_at_limit_approx",
        "entry_one_word_limit_approx", "post_company_action_gap_flag", "post_bars",
    ]
    forward = forward[[c for c in cols if c in forward.columns]].drop_duplicates("code").set_index("code")
    scan = pd.read_csv(SCAN_PATH, dtype={"code": str})
    scan["code"] = scan.code.str.zfill(6)
    scan = scan[["code", "local_ret_0910_to_last"]].drop_duplicates("code").set_index("code")
    signal = eligible.join(forward, how="left").join(scan, how="left")
    signal["ret_close"] = signal.raw_ret_0910close_to_last
    signal["ret_open"] = signal.raw_ret_0911open_to_last
    signal["ret_close_scan"] = signal["local_ret_0910_to_last"]
    both_close = signal[["ret_close", "ret_close_scan"]].dropna()
    close_diff = (both_close.ret_close - both_close.ret_close_scan).abs()
    input_audit = {
        "eligible_count": len(eligible), "forward_rows": len(forward),
        "open_return_nonnull_eligible": int(signal.ret_open.notna().sum()),
        "close_return_nonnull_eligible": int(signal.ret_close.notna().sum()),
        "scan_close_return_nonnull_eligible": int(signal.ret_close_scan.notna().sum()),
        "close_vs_scan_compared_n": len(both_close),
        "close_vs_scan_max_abs_difference": float(close_diff.max()) if len(close_diff) else None,
        "close_vs_scan_mismatch_gt_1e_6": int((close_diff > 1e-6).sum()) if len(close_diff) else 0,
        "open_at_limit_true": int(signal.entry_open_at_limit_approx.astype(str).str.lower().eq("true").sum()),
    }
    for col in ("entry_open_at_limit_approx", "entry_one_word_limit_approx",
                "post_company_action_gap_flag"):
        raw_bool = signal[col]
        signal[col] = raw_bool.map(
            lambda x: True if str(x).lower() == "true" else False if str(x).lower() == "false" else np.nan
        )
    return signal, eligible, forward, input_audit


def build_features(signal: pd.DataFrame, events: pd.DataFrame, calendar: pd.DatetimeIndex):
    codes = list(signal.index)
    code_pos = {c: i for i, c in enumerate(codes)}
    signal_pos = int(calendar.get_loc(SIGNAL_DATE))
    catalog = []
    new_columns: dict[str, np.ndarray] = {}
    eligible_events = events[events.in_eligible_4989].copy() if not events.empty else events
    for mode, date_col in (("cutoff", "cutoff_effective_date"), ("conservative", "conservative_effective_date")):
        if eligible_events.empty:
            available = pd.DataFrame(columns=["code", "announcement_date", date_col, "distance_session"])
        else:
            available = eligible_events[eligible_events[date_col].notna() & (eligible_events[date_col] <= SIGNAL_DATE)].copy()
            available["distance_session"] = available[date_col].map(
                lambda d: signal_pos - int(calendar.get_loc(pd.Timestamp(d)))
            )
        # One contribution per announcement per type; polarity/keyword flags are unique-announcement based.
        type_columns = {name: f"is_{name}" for name in BASE_TYPES}
        for window in WINDOWS:
            disclosure_cutoff = SIGNAL_DATE - pd.Timedelta(days=window - 1)
            recent = (available[available.announcement_date >= disclosure_cutoff]
                      if not available.empty else available)
            for name, flag_col in type_columns.items():
                count = np.zeros(len(codes), dtype=np.int32)
                latest = np.full(len(codes), window + 1, dtype=np.int32)
                if not recent.empty:
                    subset = recent[recent[flag_col]]
                    for row in subset.itertuples():
                        idx = code_pos.get(row.code)
                        if idx is None:
                            continue
                        count[idx] += 1
                        if row.distance_session < latest[idx]:
                            latest[idx] = row.distance_session
                stem = f"{mode}_{name}_cal{window}"
                new_columns[f"{stem}_count"] = count
                new_columns[f"{stem}_flag"] = (count > 0).astype(np.int8)
                new_columns[f"{stem}_days_since"] = latest
                for metric in ("count", "flag", "days_since"):
                    catalog.append({
                        "factor": f"{stem}_{metric}", "pit_mode": mode, "event_type": name,
                        "window_calendar_days": window, "metric": metric,
                        "no_event_days_since_value": window + 1 if metric == "days_since" else np.nan,
                    })
    if new_columns:
        signal = pd.concat([signal, pd.DataFrame(new_columns, index=signal.index)], axis=1)
    return signal, pd.DataFrame(catalog)


def top_metrics(
    signal: pd.DataFrame, order: list[str], score: pd.Series, candidate: pd.Series,
    ret_col: str, n: int, label: str, sample_set: str, factor: str,
    direction: int, pit_mode: str, event_type: str, window: int, metric: str,
) -> dict[str, Any]:
    chosen = []
    for code in order:
        if code not in candidate.index or not bool(candidate.get(code, False)):
            continue
        if pd.isna(signal.at[code, ret_col]):
            continue
        chosen.append(code)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        return {}
    rets = signal.loc[chosen, ret_col].astype(float)
    at_limit = signal.loc[chosen, "entry_open_at_limit_approx"]
    one_word = signal.loc[chosen, "entry_one_word_limit_approx"]
    action = signal.loc[chosen, "post_company_action_gap_flag"]
    clean = action.eq(False)
    baseline_mask = candidate & signal[ret_col].notna()
    baseline = signal.loc[baseline_mask, ret_col].astype(float)
    names = signal["name_current_not_pit"] if "name_current_not_pit" in signal else pd.Series("", index=signal.index)
    champs = [c for c in chosen if c in CHAMPIONS]
    rankable = candidate & signal[ret_col].notna() & score.notna()
    valid_scores = score[rankable].sort_values(ascending=False, kind="stable")
    cutoff_score = float(valid_scores.iloc[n - 1]) if len(valid_scores) >= n else np.nan
    tied_at_cutoff = int((valid_scores == cutoff_score).sum()) if np.isfinite(cutoff_score) else 0
    selected_at_cutoff = int(sum(score.loc[c] == cutoff_score for c in chosen)) if np.isfinite(cutoff_score) else 0
    tied_codes = list(valid_scores[valid_scores == cutoff_score].index) if np.isfinite(cutoff_score) else []
    above = [c for c in chosen if np.isfinite(score.get(c, np.nan)) and score[c] > cutoff_score]
    k_tied = n - len(above)
    tied_rets = signal.loc[tied_codes, ret_col].astype(float) if tied_codes else pd.Series(dtype=float)
    tie_mean = float(tied_rets.mean()) if len(tied_rets) else np.nan
    tie_win = float((tied_rets > 0).mean()) if len(tied_rets) else np.nan
    tie_double = float(sum(c in CHAMPIONS for c in tied_codes) / len(tied_codes)) if tied_codes else np.nan
    above_rets = signal.loc[above, ret_col].astype(float) if above else pd.Series(dtype=float)
    tie_random_mean = (
        (float(above_rets.sum()) + k_tied * tie_mean) / n
        if len(tied_rets) and np.isfinite(tie_mean) else np.nan
    )
    tie_random_win = (
        (float((above_rets > 0).sum()) + k_tied * tie_win) / n
        if len(tied_rets) and np.isfinite(tie_win) else np.nan
    )
    tie_random_double = (
        sum(c in CHAMPIONS for c in above) + k_tied * tie_double
        if len(tied_codes) and np.isfinite(tie_double) else np.nan
    )
    return {
        "factor": factor, "pit_mode": pit_mode, "event_type": event_type,
        "window_calendar_days": window, "metric": metric, "direction": direction,
        "top_n": n, "label": label, "sample_set": sample_set,
        "n_codes": len(chosen), "return_n": int(rets.notna().sum()),
        "cutoff_score": cutoff_score,
        "tied_eligible_at_cutoff": tied_at_cutoff,
        "selected_at_cutoff": selected_at_cutoff,
        "boundary_tie_omitted": max(0, tied_at_cutoff - selected_at_cutoff),
        "tie_dominated_selection": bool(tied_at_cutoff > n),
        "tie_random_mean_return": tie_random_mean,
        "tie_random_win_rate": tie_random_win,
        "tie_random_expected_double_hits": tie_random_double,
        "mean_return": float(rets.mean()), "median_return": float(rets.median()),
        "win_rate": float((rets > 0).mean()),
        "baseline_mean_return": float(baseline.mean()),
        "excess_mean_return": float(rets.mean() - baseline.mean()),
        "action_clean_n": int(clean.sum()),
        "post_company_action_unknown_n": int(action.isna().sum()),
        "entry_open_limit_unknown_n": int(at_limit.isna().sum()),
        "entry_one_word_limit_unknown_n": int(one_word.isna().sum()),
        "action_clean_mean_return": float(rets[clean].mean()) if clean.any() else np.nan,
        "action_clean_median_return": float(rets[clean].median()) if clean.any() else np.nan,
        "action_clean_win_rate": float((rets[clean] > 0).mean()) if clean.any() else np.nan,
        "entry_open_at_limit_count": int(at_limit.sum()),
        "entry_one_word_limit_count": int(one_word.sum()),
        "post_company_action_flag_count": int(action.sum()),
        "hit_double_count": len(champs), "double_recall": len(champs) / len(CHAMPIONS),
        "champion_codes": "|".join(champs),
        "top_codes": ",".join(chosen),
        "top_names": ",".join(str(names.get(c, "")) for c in chosen),
        "last_date_local": ",".join(sorted(set(signal.loc[chosen, "last_date_local"].dropna().astype(str)))),
        "return_definition": {
            "open": "raw_ret_0911open_to_last",
            "close": "raw_ret_0910close_to_last",
            "close_scan": "stock_local_scan.local_ret_0910_to_last",
        }[label],
        "tradability_note": (
            "buyable excludes entry_open_at_limit_approx=True before selecting TopN; no costs/slippage"
            if sample_set == "buyable_open" else
            "raw signal group; entry-open limit flags are diagnostics, not realizability claim"
        ),
    }


def evaluate(signal: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for item in catalog.itertuples(index=False):
        factor = item.factor
        values = pd.to_numeric(signal[factor], errors="coerce")
        for direction in (1, -1):
            score = values * direction
            order = list(score.dropna().sort_values(ascending=False, kind="stable").index)
            # sort_values on Series sorts by values; stable order is eligible CSV order.
            for n in TOP_NS:
                for label, ret_col in (("open", "ret_open"), ("close", "ret_close"),
                                       ("close_scan", "ret_close_scan")):
                    if label == "open":
                        variants = (
                            ("all_open", pd.Series(True, index=signal.index)),
                            ("buyable_open", signal.entry_open_at_limit_approx.fillna(True).eq(False)),
                        )
                    else:
                        variants = ((f"{label}_all", pd.Series(True, index=signal.index)),)
                    for sample_set, candidate in variants:
                        row = top_metrics(
                            signal, order, score, candidate, ret_col, n, label, sample_set,
                            factor, direction, item.pit_mode, item.event_type,
                            item.window_calendar_days, item.metric,
                        )
                        if row:
                            rows.append(row)
    screen = pd.DataFrame(rows)
    screen["primary_open_buyable_rank_within_n"] = np.nan
    screen["primary_tie_random_rank_within_n"] = np.nan
    primary = (screen.label.eq("open") & screen.sample_set.eq("buyable_open") &
               screen.pit_mode.eq("cutoff"))
    screen["is_primary_open_buyable_cutoff"] = primary
    for n in TOP_NS:
        idx = screen.index[primary & screen.top_n.eq(n)]
        ranks = screen.loc[idx, "mean_return"].rank(ascending=False, method="min")
        screen.loc[idx, "primary_open_buyable_rank_within_n"] = ranks
        tie_ranks = screen.loc[idx, "tie_random_mean_return"].rank(ascending=False, method="min")
        screen.loc[idx, "primary_tie_random_rank_within_n"] = tie_ranks
    screen = screen.sort_values(
        ["is_primary_open_buyable_cutoff", "top_n", "primary_open_buyable_rank_within_n",
         "label", "sample_set", "pit_mode", "mean_return", "factor", "direction"],
        ascending=[False, True, True, True, True, True, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    # Compact champion audit: every champion's raw event/return data and best selected groups.
    champion_rows = []
    for code in CHAMPIONS:
        if code not in signal.index:
            champion_rows.append({"code": code, "in_eligible": False})
            continue
        rec: dict[str, Any] = {"code": code, "in_eligible": True}
        for col in ("name_current_not_pit", "ret_open", "ret_close", "ret_close_scan",
                    "entry_open_at_limit_approx", "entry_one_word_limit_approx",
                    "post_company_action_gap_flag"):
            rec[col] = signal.at[code, col] if col in signal else np.nan
        for mode in ("cutoff", "conservative"):
            for typ in ("increase", "buyback", "buyback_cancellation", "restructuring", "ma", "control_change",
                        "equity_transfer", "earnings_preincrease", "earnings_predecrease",
                        "contract_win", "abnormal_volatility", "regulator_investigation",
                        "reduction", "keyword_hit", "positive_event", "negative_event"):
                col = f"{mode}_{typ}_cal90_count"
                if col in signal:
                    rec[col] = signal.at[code, col]
        hits = screen[screen.champion_codes.fillna("").str.split("|").apply(lambda xs: code in xs)]
        primary_hits = hits[hits.label.eq("open") & hits.sample_set.eq("buyable_open") & hits.pit_mode.eq("cutoff")]
        rec["selected_group_rows_all"] = int(len(hits))
        rec["selected_group_rows_primary_open_buyable"] = int(len(primary_hits))
        best = primary_hits.nlargest(1, "mean_return")
        rec["best_primary_group"] = best.factor.iloc[0] if len(best) else ""
        rec["best_primary_top_n"] = int(best.top_n.iloc[0]) if len(best) else np.nan
        champion_rows.append(rec)
    return screen, pd.DataFrame(champion_rows)


def summarize(
    signal: pd.DataFrame, events: pd.DataFrame, audit: dict[str, Any], fetch_stats: dict[str, Any],
    screen: pd.DataFrame, catalog: pd.DataFrame, probe: dict[str, Any] | None,
) -> dict[str, Any]:
    title_type_counts = {}
    for name in BASE_TYPES:
        col = f"is_{name}"
        if col in events:
            title_type_counts[name] = int(events[col].sum())
    coverage = []
    for mode in ("cutoff", "conservative"):
        for typ in BASE_TYPES:
            col = f"{mode}_{typ}_cal90_flag"
            if col not in signal:
                continue
            coverage.append({
                "pit_mode": mode, "event_type": typ,
                "eligible_stocks_with_event_cal90": int(signal[col].sum()),
                "eligible_stock_coverage": float(signal[col].mean()),
            })
    baseline = {}
    for label, ret in (("open", "ret_open"), ("close", "ret_close"), ("close_scan", "ret_close_scan")):
        s = signal[ret].dropna()
        baseline[label] = {"n": len(s), "mean": s.mean(), "median": s.median(), "win_rate": (s > 0).mean()}
    s = signal[signal.ret_open.notna() & signal.entry_open_at_limit_approx.fillna(True).eq(False)].ret_open
    baseline["open_buyable"] = {"n": len(s), "mean": s.mean(), "median": s.median(), "win_rate": (s > 0).mean()}

    best_by_n, best_nontie_by_n, best_tie_random_by_n = [], [], []
    for (mode, label, sample, n), group in screen.groupby(["pit_mode", "label", "sample_set", "top_n"]):
        best = group.nlargest(1, "mean_return").iloc[0]
        best_by_n.append({
            "pit_mode": mode, "label": label, "sample_set": sample, "top_n": int(n),
            "factor": best.factor, "direction": int(best.direction),
            "mean_return": best.mean_return, "median_return": best.median_return,
            "win_rate": best.win_rate, "hit_double_count": int(best.hit_double_count),
            "tie_dominated": bool(best.tie_dominated_selection),
            "tied_at_cutoff": int(best.tied_eligible_at_cutoff),
            "tie_random_mean_return": best.tie_random_mean_return,
            "at_limit_count": int(best.entry_open_at_limit_count),
            "action_flag_count": int(best.post_company_action_flag_count),
            "top_codes": best.top_codes,
        })
        nontie = group[~group.tie_dominated_selection]
        if not nontie.empty:
            row = nontie.nlargest(1, "mean_return").iloc[0]
            best_nontie_by_n.append({
                "pit_mode": mode, "label": label, "sample_set": sample, "top_n": int(n),
                "factor": row.factor, "direction": int(row.direction),
                "mean_return": row.mean_return, "median_return": row.median_return,
                "win_rate": row.win_rate, "hit_double_count": int(row.hit_double_count),
                "tied_at_cutoff": int(row.tied_eligible_at_cutoff), "top_codes": row.top_codes,
            })
        tie_valid = group[group.tie_random_mean_return.notna()]
        if not tie_valid.empty:
            row = tie_valid.nlargest(1, "tie_random_mean_return").iloc[0]
            best_tie_random_by_n.append({
                "pit_mode": mode, "label": label, "sample_set": sample, "top_n": int(n),
                "factor": row.factor, "direction": int(row.direction),
                "tie_random_mean_return": row.tie_random_mean_return,
                "tie_random_win_rate": row.tie_random_win_rate,
                "tie_random_expected_double_hits": row.tie_random_expected_double_hits,
                "raw_selected_mean_return": row.mean_return,
                "tied_at_cutoff": int(row.tied_eligible_at_cutoff), "top_codes": row.top_codes,
            })
    champion_best = []
    primary = screen[screen.label.eq("open") & screen.sample_set.eq("buyable_open") & screen.pit_mode.eq("cutoff")]
    for n in TOP_NS:
        group = primary[primary.top_n.eq(n)]
        if group.empty:
            continue
        max_hits = int(group.hit_double_count.max())
        candidates = group[group.hit_double_count.eq(max_hits)]
        best = candidates.nlargest(1, "mean_return").iloc[0]
        champion_best.append({
            "top_n": n, "max_hit_double_count": max_hits,
            "factor": best.factor, "direction": int(best.direction),
            "mean_return": best.mean_return, "champion_codes": best.champion_codes,
            "top_codes": best.top_codes,
        })
    return {
        "research": "public CNInfo title event factors; cross-sectional screen, not a causal event study",
        "generated_at": datetime.now(CN_TZ).isoformat(),
        "signal_date": str(SIGNAL_DATE.date()),
        "forward_return_end": "last local raw bar (see signal table; generally 2026-12-08)",
        "requested_fetch_window": [fetch_stats.get("window_start"), fetch_stats.get("window_end")],
        "actual_data_note": "Only successfully cached keyword/date chunks are included; see completeness and failures.",
        "keywords": list(KEYWORDS),
        "search_scope": "keyword hits only; keyword_hit_count is NOT all-announcement count",
        "feature_windows": "30/60/90 CALENDAR days before signal date; recency in trading sessions; no event distance=window+1",
        "pit_definitions": {
            "cutoff": "announcement date <=2026-09-10; first session on/after disclosure date; primary for post-close signal ->0911 open",
            "conservative": "midnight/date-only and timestamp >=15:00 move to first session strictly after disclosure; other timestamps first session on/after date",
            "important_limitation": "CNInfo ms timestamps often normalize to 00:00 and do not prove publication time. cutoff includes 09/10 after-close/date-only announcements; this can look ahead relative to the 09/10 close label but is known before 09/11 open. Use conservative/close results as timing sensitivity. No PDF timestamps or full text were used.",
        },
        "return_definitions": {
            "open_primary": "raw_ret_0911open_to_last from forward_returns_local.csv; primary ranking",
            "close_secondary": "raw_ret_0910close_to_last; secondary and exposed to same-day after-close timing ambiguity",
            "buyable_open": "TopN selected after excluding entry_open_at_limit_approx=True and missing/unknown entry-limit flags (conservative); one-word limit is a subset diagnostic; no transaction costs/slippage",
            "all_open": "raw TopN group; at-limit names are flagged and its mean is not claimed fully realizable",
            "corporate_action": "post_company_action_gap_flag identifies possible raw-price distortion; action_clean_mean_return excludes flagged AND unknown-flag selected names without replacement",
            "inference_limit": "Descriptive multiple-factor/multiple-topN screen; no confidence intervals, significance tests, transaction costs, neutralization, or causal interpretation.",
            "raw_not_qfq": True,
        },
        "fetch": fetch_stats,
        "probe": probe,
        "event_audit": audit,
        "all_market_title_type_counts_multi_label": title_type_counts,
        "event_type_coverage_cal90": coverage,
        "eligible_stock_count": len(signal),
        "return_baselines": baseline,
        "screen_row_count": len(screen),
        "feature_count": len(catalog),
        "best_groups_by_universe_and_n": best_by_n,
        "best_non_boundary_tie_dominated_by_n": best_nontie_by_n,
        "best_by_tie_random_expected_return": best_tie_random_by_n,
        "champion_best_primary_open_buyable_by_n": champion_best,
        "champions": list(CHAMPIONS),
        "blocked_or_incomplete": not fetch_stats.get("complete", False),
        "outputs": [
            "announcement_raw_hits.csv", "announcement_raw_unique.csv", "announcement_events.csv",
            "announcement_signal.csv", "announcement_factor_screen.csv",
            "announcement_champion_hits.csv", "announcement_summary.json",
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-06-01")
    parser.add_argument("--end", default="2026-09-10")
    parser.add_argument("--page-size", type=int, default=30)
    parser.add_argument("--request-interval", type=float, default=0.25)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--deadline-seconds", type=float, default=1100)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--keywords", default=",".join(KEYWORDS))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.keywords = tuple(x.strip() for x in args.keywords.split(",") if x.strip())
    OUT.mkdir(parents=True, exist_ok=True)
    RAW_JSON.mkdir(parents=True, exist_ok=True)
    fetcher = CNInfoFetcher(args)
    if args.probe_only:
        result = fetcher.probe()
        print(json.dumps({k: v for k, v in result.items() if k != "stats"}, ensure_ascii=False, indent=2))
        return 0

    probe = None
    probe_path = OUT / "announcement_probe.json"
    if probe_path.exists():
        try:
            probe = json.loads(probe_path.read_text(encoding="utf-8"))
        except Exception:
            probe = None
    fetch_info = {"chunks": fetcher.date_chunks(args.start, args.end), "chunk_status": {}}
    if not args.analyze_only:
        fetch_info = fetcher.fetch_all(args.start, args.end)
    else:
        previous_summary_path = OUT / "announcement_summary.json"
        if previous_summary_path.exists():
            try:
                previous_summary = json.loads(previous_summary_path.read_text(encoding="utf-8"))
                fetcher.stats.update(previous_summary.get("fetch") or {})
            except Exception:
                pass
        fetcher.stats.update({
            "window_start": args.start, "window_end": args.end, "analyze_only": True,
            "note": "Offline rebuild from cached JSON; prior network/fetch audit preserved when available.",
        })

    cache_audit = audit_chunk_cache(args.keywords, fetch_info["chunks"])
    fetcher.stats["cache_completeness"] = cache_audit
    if "complete" in fetcher.stats:
        fetcher.stats["complete"] = bool(fetcher.stats["complete"] and cache_audit["all_chunks_complete"])
    calendar = load_calendar()
    signal, eligible, forward, input_audit = load_market_inputs()
    raw_hits = load_raw_hits(args.keywords, fetch_info["chunks"])
    if not raw_hits.empty:
        raw_export = raw_hits[[
            "_search_keyword", "_query_start", "_query_end", "_query_page", "_query_rank",
            "announcementId", "secCode", "secName", "announcementTitle", "announcementTime",
            "adjunctUrl", "_cache_file",
        ]].copy()
        write_csv(OUT / "announcement_raw_hits.csv", raw_export)
        unique_cols = ["announcementId", "secCode", "secName", "announcementTitle", "announcementTime", "adjunctUrl"]
        write_csv(OUT / "announcement_raw_unique.csv",
                  raw_hits[unique_cols].drop_duplicates("announcementId", keep="first"))
    events, audit = clean_events(raw_hits, calendar, set(eligible.index))
    audit.update(input_audit)
    if not events.empty:
        write_csv(OUT / "announcement_events.csv", events)
    else:
        write_csv(OUT / "announcement_events.csv", pd.DataFrame(columns=[
            "announcement_id", "code", "title", "announcement_date", "event_types",
            "cutoff_effective_date", "conservative_effective_date",
        ]))
    signal, catalog = build_features(signal, events, calendar)
    screen, champions = evaluate(signal, catalog)
    write_csv(OUT / "announcement_signal.csv", signal.reset_index())
    write_csv(OUT / "announcement_factor_screen.csv", screen)
    write_csv(OUT / "announcement_champion_hits.csv", champions)
    summary = summarize(signal, events, audit, fetcher.stats, screen, catalog, probe)
    summary["input_audit"] = input_audit
    write_json(OUT / "announcement_summary.json", summary)
    print(f"raw_hits={audit.get('raw_hit_rows_including_cross_keyword_duplicates', 0)} "
          f"unique={audit.get('raw_unique_announcements', 0)} eligible_events={audit.get('eligible_events', 0)}")
    print(f"signal={len(signal)} features={len(catalog)} screen_rows={len(screen)} "
          f"complete={fetcher.stats.get('complete')} stop={fetcher.stats.get('stop_reason')}")
    primary = screen[screen.label.eq("open") & screen.sample_set.eq("buyable_open") &
                     screen.pit_mode.eq("cutoff")]
    for n in TOP_NS:
        group = primary[primary.top_n.eq(n)]
        if not group.empty:
            best = group.nlargest(1, "mean_return").iloc[0]
            print(f"open_buyable Top{n}: {best.factor} dir={best.direction} "
                  f"mean={best.mean_return:.4f} med={best.median_return:.4f} "
                  f"win={best.win_rate:.3f} doubles={best.hit_double_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
