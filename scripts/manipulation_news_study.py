"""Fetch and analyze all CNInfo announcement titles for official case stocks.

Titles only, no PDF inference.  Raw responses are cached.  A failed stock lookup
is marked failed and is never interpreted as zero announcements.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from manipulation_case_quant import STUDY, DAILY, load_cases

CACHE = STUDY / "cache/announcements"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/new/index",
           "X-Requested-With": "XMLHttpRequest"}
API = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
SEARCH = "https://www.cninfo.com.cn/new/information/topSearch/query"

RULES = {
    "results_regular": r"年度报告|半年度报告|季度报告|业绩说明会|业绩快报|财务报表|审计报告",
    "earnings_forecast": r"业绩预告|业绩预增|业绩预减|预亏|扭亏|业绩大幅",
    "equity_incentive": r"股权激励|限制性股票|员工持股",
    "increase": r"增持",
    "reduction": r"减持",
    "buyback": r"回购",
    "restructure_control": r"重大资产重组|资产重组|并购|收购|控制权|实际控制人|股权转让|股份转让",
    "financing": r"定增|向特定对象发行|非公开发行|可转债|公司债券|配股|募集资金",
    "dividend": r"利润分配|权益分派|高送转|转增股本|送红股",
    "contract_price": r"中标|签订合同|重大合同|提价|涨价",
    "abnormal_trading": r"股票交易异常波动|交易风险提示|严重异常波动|停牌核查",
    "regulatory": r"立案|行政处罚|监管函|警示函|问询函|关注函|纪律处分",
    "holder_meeting": r"股东大会|董事会|监事会|独立董事|会议决议",
    "equity_change": r"解禁|限售股上市|股本变动|股份质押|质押|冻结|拍卖",
    "hot_theme": r"人工智能|AI|机器人|算力|芯片|半导体|大数据|云计算|元宇宙|石墨烯|锂电池|光伏|储能|氢能源|量子|数字货币|区块链|低空|飞行汽车|并购重组|跨界|转型|战略合作|框架协议",
}


def clean_title(x) -> str:
    return re.sub(r"<[^>]+>", "", html.unescape(str(x or ""))).strip()


def classify(title: str) -> list[str]:
    tags = [name for name, pattern in RULES.items() if re.search(pattern, title, re.I)]
    return tags or ["other"]


class CNInfo:
    def __init__(self):
        self.session = requests.Session()
        self.session.get("https://www.cninfo.com.cn/new/index", headers=HEADERS, timeout=20)

    def org(self, code: str) -> str:
        path = CACHE / f"org_{code}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")).get("orgId", "")
        for attempt in range(3):
            try:
                r = self.session.post(SEARCH, data={"keyWord": code, "maxNum": 10}, headers=HEADERS, timeout=20)
                rows = r.json()
                hit = next((x for x in rows if str(x.get("code")) == code and x.get("category") == "A股"), None)
                if not hit:
                    hit = next((x for x in rows if str(x.get("code")) == code), None)
                org = hit.get("orgId", "") if hit else ""
                path.write_text(json.dumps({"code": code, "orgId": org, "rows": rows}, ensure_ascii=False), encoding="utf-8")
                return org
            except Exception:
                time.sleep(.5 * (attempt + 1))
        return ""

    def fetch_month(self, code: str, org: str, start: str, end: str) -> list[dict]:
        safe = hashlib.sha1(f"{code}_{start}_{end}".encode()).hexdigest()[:12]
        path = CACHE / f"{code}_{start}_{end}_{safe}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload.get("announcements") or []
        column = "sse" if code.startswith(("60", "68")) else "szse"
        all_rows, page = [], 1
        total = None
        while page <= 30:
            data = {"pageNum": page, "pageSize": 30, "column": column, "tabName": "fulltext",
                    "plate": "", "stock": f"{code},{org}", "searchkey": "", "secid": "",
                    "category": "", "trade": "", "seDate": f"{start}~{end}",
                    "sortName": "", "sortType": "", "isHLtitle": "true"}
            for attempt in range(3):
                try:
                    r = self.session.post(API, data=data, headers=HEADERS, timeout=25)
                    result = r.json()
                    if "announcements" not in result:
                        raise RuntimeError(str(result)[:200])
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(.6 * (attempt + 1))
            total = int(result.get("totalAnnouncement") or 0)
            rows = result.get("announcements") or []
            all_rows.extend(rows)
            if not rows or len(all_rows) >= total:
                break
            page += 1
            time.sleep(.12)
        path.write_text(json.dumps({"request": data, "total": total, "announcements": all_rows}, ensure_ascii=False), encoding="utf-8")
        time.sleep(.12)
        return all_rows


def month_ranges(start: pd.Timestamp, end: pd.Timestamp):
    current = pd.Timestamp(start.year, start.month, 1)
    while current <= end:
        month_end = current + pd.offsets.MonthEnd(0)
        yield max(start, current).strftime("%Y-%m-%d"), min(end, month_end).strftime("%Y-%m-%d")
        current = month_end + pd.Timedelta(days=1)


def fetch_news(cases: pd.DataFrame) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    client = CNInfo()
    status = []
    for case in cases.itertuples(index=False):
        code = case.stock_code
        if not isinstance(code, str) or pd.isna(case.manipulation_start) or pd.isna(case.manipulation_end):
            continue
        org = client.org(code)
        if not org:
            status.append({"code": code, "status": "org_not_found"})
            continue
        start = case.manipulation_start - pd.Timedelta(days=120)
        end = case.manipulation_end + pd.Timedelta(days=30)
        count = 0
        try:
            for s, e in month_ranges(start, end):
                rows = client.fetch_month(code, org, s, e)
                count += len(rows)
            status.append({"code": code, "orgId": org, "status": "ok", "rows": count})
        except Exception as exc:
            status.append({"code": code, "orgId": org, "status": "error", "rows": count,
                           "error": f"{type(exc).__name__}: {exc}"[:300]})
        print("news", code, status[-1], flush=True)
    pd.DataFrame(status).to_csv(STUDY / "news_fetch_status.csv", index=False, encoding="utf-8-sig")


def collect_events(cases: pd.DataFrame) -> pd.DataFrame:
    records = []
    for path in CACHE.glob("*_????-??-??_????-??-??_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        request = payload.get("request", {})
        stock = request.get("stock", "")
        code = stock.split(",")[0]
        for row in payload.get("announcements") or []:
            ms = pd.to_numeric(row.get("announcementTime"), errors="coerce")
            dt = pd.to_datetime(ms, unit="ms", utc=True, errors="coerce").tz_convert("Asia/Shanghai").tz_localize(None)
            title = clean_title(row.get("announcementTitle"))
            records.append({"stock_code": code, "announcement_id": row.get("announcementId"),
                            "datetime": dt, "date": dt.normalize() if pd.notna(dt) else pd.NaT,
                            "title": title, "url": "https://static.cninfo.com.cn/" + str(row.get("adjunctUrl", "")),
                            "tags": "|".join(classify(title))})
    events = pd.DataFrame(records).drop_duplicates(["stock_code", "announcement_id", "title"])
    events.to_csv(STUDY / "news_titles.csv", index=False, encoding="utf-8-sig")
    return events


def event_study(cases: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    benchmark = pd.read_csv(DAILY / "index_000300.csv", parse_dates=["date"]).sort_values("date")
    benchmark = benchmark.dropna(subset=["close"]).reset_index(drop=True)
    bm_dates = benchmark.date
    event_rows, density_rows = [], []
    for case in cases.itertuples(index=False):
        code = case.stock_code
        if not isinstance(code, str) or pd.isna(case.manipulation_start) or pd.isna(case.manipulation_end):
            continue
        daily_path = DAILY / f"{code}.csv"
        if not daily_path.exists():
            continue
        px = pd.read_csv(daily_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        px = px[px.tradestatus.fillna(1) == 1]
        ev = events[events.stock_code == code].copy()
        start, end = case.manipulation_start, case.manipulation_end
        pre_start = start - pd.Timedelta(days=120)
        for phase, s, e in [("pre120", pre_start, start - pd.Timedelta(days=1)),
                            ("manipulation", start, end),
                            ("post30", end + pd.Timedelta(days=1), end + pd.Timedelta(days=30))]:
            chunk = ev[(ev.date >= s) & (ev.date <= e)]
            days = max(1, (e - s).days)
            tags = [t for joined in chunk.tags for t in str(joined).split("|") if t]
            counts = pd.Series(tags).value_counts().to_dict() if tags else {}
            density_rows.append({"case_id": case.case_id, "stock_code": code, "phase": phase,
                                 "calendar_days": days, "announcements": len(chunk),
                                 "announcements_per_30d": len(chunk) / days * 30,
                                 **{f"tag_{k}_per_30d": v / days * 30 for k, v in counts.items()}})
        for event in ev.itertuples(index=False):
            if pd.isna(event.date):
                continue
            pos = int(px.date.searchsorted(event.date))
            if pos >= len(px) or pos < 21:
                continue
            # Only events with complete pre/post windows are retained.
            if pos + 20 >= len(px):
                continue
            base = px.iloc[pos - 1]
            bpos = int(bm_dates.searchsorted(px.iloc[pos].date))
            if not np.isfinite(base.close) or base.close <= 0 or bpos <= 0 or bpos + 20 >= len(benchmark):
                continue
            bbase = benchmark.iloc[bpos - 1].close
            row = {"case_id": case.case_id, "stock_code": code, "date": event.date,
                   "title": event.title, "tags": event.tags, "url": event.url,
                   "phase": "manipulation" if start <= event.date <= end else ("pre" if event.date < start else "post"),
                   "event_ret0": px.iloc[pos].close / base.close - 1,
                   "pre5_ret": base.close / px.iloc[pos - 6].close - 1,
                   "pre20_ret": base.close / px.iloc[pos - 21].close - 1,
                   "amount_ratio5": px.amount.iloc[pos - 5:pos].mean() / px.amount.iloc[pos - 60:pos - 20].median()
                   if px.amount.iloc[pos - 60:pos - 20].median() > 0 else np.nan}
            for n in (1, 5, 20):
                row[f"post{n}_ret"] = px.iloc[pos + n].close / px.iloc[pos].close - 1
                bn = min(bpos + n, len(benchmark) - 1)
                stock_ret = row[f"post{n}_ret"]
                bench_ret = benchmark.iloc[bn].close / benchmark.iloc[bpos].close - 1
                row[f"post{n}_excess"] = stock_ret - bench_ret
            event_rows.append(row)
    studied = pd.DataFrame(event_rows)
    density = pd.DataFrame(density_rows)
    studied.to_csv(STUDY / "news_event_study.csv", index=False, encoding="utf-8-sig")
    density.to_csv(STUDY / "news_density_by_phase.csv", index=False, encoding="utf-8-sig")
    return studied, density


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cases = load_cases()
    if args.fetch:
        fetch_news(cases)
    events = collect_events(cases)
    studied, density = event_study(cases, events)
    print("titles", len(events), "event study", len(studied), "density", len(density))
    if len(studied):
        print(studied.groupby("phase").agg(n=("title", "size"), pre20=("pre20_ret", "mean"),
              event0=("event_ret0", "mean"), post5=("post5_ret", "mean"), post20=("post20_ret", "mean")).to_string())


if __name__ == "__main__":
    main()
