"""Fetch a date-bounded CNInfo title-event subset for the recent market scan.

This is NOT a complete announcement library and NOT PDF semantic analysis.
Only the configured keywords are queried.  Raw responses are cached by query
window/page; failures are reported and never interpreted as zero events.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/manipulation_recent_scan"
CACHE = OUT / "cache/announcement_keywords"
API = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "X-Requested-With": "XMLHttpRequest",
}
CN_TZ = timezone(timedelta(hours=8))
KEYWORDS = (
    "质押", "减持", "限售", "向特定对象发行", "非公开发行", "重组", "控制权",
    "业绩预增", "业绩预减", "增持", "回购", "中标", "异常波动", "立案",
)

RULES = {
    "pledge_new": r"质押|补充质押",
    "pledge_release": r"解除质押|质押解除",
    "reduction": r"减持",
    "unlock": r"限售股上市|解除限售|限售股份上市|解禁",
    "private_placement": r"向特定对象发行|非公开发行",
    "restructure": r"重大资产重组|资产重组|吸收合并|收购",
    "control_change": r"控制权|实际控制人.{0,16}(?:变更|变动)|控股股东.{0,16}(?:变更|变动)",
    "earnings_positive": r"预增|扭亏",
    "earnings_negative": r"预减|预亏|首亏|续亏|业绩大幅下降",
    "increase": r"增持",
    "buyback": r"回购",
    "contract": r"中标|重大合同",
    "abnormal": r"异常波动|严重异常波动|交易风险提示",
    "investigation": r"立案|行政处罚|监管函|警示函|问询函|关注函",
}


def clean_title(value: Any) -> str:
    return re.sub(r"<[^>]+>", "", html.unescape(str(value or ""))).strip()


def classify(title: str) -> list[str]:
    tags = [tag for tag, pattern in RULES.items() if re.search(pattern, title, re.I)]
    # Mechanical restricted-share repurchase cancellation is not a buyback plan.
    if "buyback" in tags and re.search(r"回购注销.{0,20}限制性股票|限制性股票.{0,20}回购注销", title):
        tags.remove("buyback")
    if "pledge_new" in tags and "pledge_release" not in tags and re.search(r"解除质押", title):
        tags.remove("pledge_new")
    return tags or ["other_keyword_hit"]


def path_for(keyword: str, start: str, end: str, page: int) -> Path:
    key = hashlib.sha1(f"{keyword}_{start}_{end}".encode()).hexdigest()[:10]
    safe = re.sub(r"[^\w\u4e00-\u9fff-]", "_", keyword)
    return CACHE / f"{safe}_{start}_{end}_{key}_p{page:03d}.json"


def fetch_page(session: requests.Session, keyword: str, start: str, end: str,
               page: int, refresh: bool) -> tuple[dict[str, Any] | None, str]:
    path = path_for(keyword, start, end, page)
    if path.exists() and not refresh:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload["response"], "cache"
        except Exception:
            pass
    data = {
        "pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext",
        "plate": "", "stock": "", "searchkey": keyword, "secid": "", "category": "",
        "trade": "", "seDate": f"{start}~{end}", "sortName": "", "sortType": "",
        "isHLtitle": "true",
    }
    last = ""
    for attempt in range(3):
        try:
            r = session.post(API, data=data, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            result = r.json()
            if "announcements" not in result:
                raise RuntimeError(str(result)[:180])
            payload = {"fetched_at": datetime.now(CN_TZ).isoformat(),
                       "request": data, "response": result}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            time.sleep(.08)
            return result, "network"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"[:250]
            time.sleep(.5 * (attempt + 1))
    return None, last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default="2026-12-11")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--chunk-days", type=int, default=15)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    end_date = pd.Timestamp(args.as_of)
    start_date = end_date - pd.Timedelta(days=args.days - 1)
    chunks = []
    cur = start_date
    while cur <= end_date:
        chunk_end = min(cur + pd.Timedelta(days=args.chunk_days - 1), end_date)
        chunks.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cur = chunk_end + pd.Timedelta(days=1)

    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.cninfo.com.cn/new/index", headers=HEADERS, timeout=20)
    except Exception:
        pass

    records = []
    failures = []
    stats = {"cache_pages": 0, "network_pages": 0, "failed_pages": 0,
             "truncated_queries": []}
    for keyword in KEYWORDS:
        for start, end in chunks:
            page = 1
            total = None
            got = 0
            while page <= 60:
                result, status = fetch_page(session, keyword, start, end, page, args.refresh)
                if result is None:
                    failures.append({"keyword": keyword, "start": start, "end": end,
                                     "page": page, "error": status})
                    stats["failed_pages"] += 1
                    break
                if status == "cache":
                    stats["cache_pages"] += 1
                else:
                    stats["network_pages"] += 1
                total = int(result.get("totalAnnouncement") or 0)
                rows = result.get("announcements") or []
                for row in rows:
                    code = str(row.get("secCode") or "")
                    if not re.fullmatch(r"\d{6}", code):
                        continue
                    ms = pd.to_numeric(row.get("announcementTime"), errors="coerce")
                    dt = pd.to_datetime(ms, unit="ms", utc=True, errors="coerce")
                    dt = dt.tz_convert("Asia/Shanghai").tz_localize(None) if pd.notna(dt) else pd.NaT
                    title = clean_title(row.get("announcementTitle"))
                    adjunct = str(row.get("adjunctUrl") or "")
                    records.append({
                        "code": code, "sec_name": row.get("secName") or "",
                        "announcement_id": str(row.get("announcementId") or ""),
                        "datetime": dt, "date": dt.normalize() if pd.notna(dt) else pd.NaT,
                        "title": title, "query_keyword": keyword,
                        "tags": "|".join(classify(title)),
                        "url": "https://static.cninfo.com.cn/" + adjunct if adjunct else "",
                    })
                got += len(rows)
                if not rows or got >= total:
                    break
                page += 1
            else:
                stats["truncated_queries"].append({"keyword": keyword, "start": start,
                                                    "end": end, "total": total, "fetched": got})
        print("events keyword done", keyword, "raw_rows", len(records), flush=True)

    events = pd.DataFrame(records)
    if not events.empty:
        events = events.drop_duplicates(["code", "announcement_id", "title"])
        events = events[(events.date >= start_date) & (events.date <= end_date)]
        events = events.sort_values(["date", "code"], ascending=[False, True])
    events.to_csv(OUT / "recent_announcement_events.csv", index=False, encoding="utf-8-sig")
    status = {
        "asof": args.as_of, "start": start_date.date().isoformat(), "end": end_date.date().isoformat(),
        "scope": "仅配置关键词的公告标题检索子集，不是全量公告，也未读取PDF正文",
        "keywords": list(KEYWORDS), "events": len(events),
        "unique_codes": int(events.code.nunique()) if not events.empty else 0,
        "failures": failures, "stats": stats,
        "complete": len(failures) == 0 and not stats["truncated_queries"],
    }
    (OUT / "recent_announcement_fetch_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in status.items() if k not in ("failures", "stats")},
                     ensure_ascii=False, indent=2))
    if failures:
        print("FAILURES", len(failures))


if __name__ == "__main__":
    main()
