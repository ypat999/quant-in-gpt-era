"""Re-fetch official decision pages and verify case name/date mentions."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import html as html_lib
import requests

from manipulation_case_quant import STUDY, load_cases

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
           "Referer": "https://www.csrc.gov.cn/"}


def normalize_dates(text: str) -> set[str]:
    found = set()
    for y, m, d in re.findall(r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", text):
        try:
            found.add(pd.Timestamp(int(y), int(m), int(d)).strftime("%Y-%m-%d"))
        except ValueError:
            pass
    for y, m, d in re.findall(r"(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", text):
        try:
            found.add(pd.Timestamp(int(y), int(m), int(d)).strftime("%Y-%m-%d"))
        except ValueError:
            pass
    # Chinese decisions often write "2017年9月14日至11月10日": end year omitted.
    for y, m1, d1, m2, d2 in re.findall(
            r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?\s*至\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", text):
        try:
            found.add(pd.Timestamp(int(y), int(m2), int(d2)).strftime("%Y-%m-%d"))
        except ValueError:
            pass
    return found


def main():
    cases = load_cases()
    session = requests.Session()
    pages = {}
    rows = []
    for case in cases.itertuples(index=False):
        url = case.official_url
        if url not in pages:
            try:
                r = session.get(url, headers=HEADERS, timeout=25)
                if r.status_code == 200:
                    r.encoding = r.apparent_encoding or r.encoding
                    text = re.sub(r"<[^>]+>", " ", r.text)
                    text = html_lib.unescape(re.sub(r"\s+", " ", text))
                    pages[url] = (200, text)
                else:
                    pages[url] = (r.status_code, "")
            except Exception as exc:
                pages[url] = (f"{type(exc).__name__}", "")
            time.sleep(.15)
        status, text = pages[url]
        dates = normalize_dates(text)
        start = case.manipulation_start.strftime("%Y-%m-%d") if pd.notna(case.manipulation_start) else ""
        end = case.manipulation_end.strftime("%Y-%m-%d") if pd.notna(case.manipulation_end) else ""
        name = str(case.stock_name)
        rows.append({"case_id": case.case_id, "url": url, "http_status": status,
                     "text_chars": len(text), "name_found": name in text if name else False,
                     "start_found": start in dates if start else None,
                     "end_found": end in dates if end else None,
                     "decision_no_found": str(case.decision_no) in text if isinstance(case.decision_no, str) and case.decision_no else None})
    out = pd.DataFrame(rows)
    out.to_csv(STUDY / "source_text_audit.csv", index=False, encoding="utf-8-sig")
    print("cases", len(out), "http200", int((out.http_status == 200).sum()),
          "name missing", int((out.name_found == False).sum()),
          "start missing", int((out.start_found == False).sum()),
          "end missing", int((out.end_found == False).sum()))
    print(out[(out.name_found == False) | (out.start_found == False) | (out.end_found == False)].to_string(index=False))


if __name__ == "__main__":
    main()
