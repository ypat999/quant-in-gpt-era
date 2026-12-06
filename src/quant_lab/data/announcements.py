"""Public earnings preannouncement/express-report event connector.

BaoStock supplies publication dates for these two event types only.  This is
not a complete exchange announcement archive and has no intraday timestamps;
date-only events use the conservative after-calendar-day convention downstream.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd


def fetch_earnings_events(code: str, start: str, end: str,
                          sleep_seconds: float = 0.03, max_retries: int = 2) -> pd.DataFrame:
    import baostock as bs
    from .panels import normalize_code
    bs_code = code if "." in code else (
        "bj." + code if code.startswith(("4", "8", "920")) else
        "sh." + code if code.startswith(("6", "9")) else "sz." + code)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    frames = []
    try:
        for event_type, function, date_field in (
            ("forecast", "query_forecast_report", "profitForcastExpPubDate"),
            ("express", "query_performance_express_report", "performanceExpPubDate"),
        ):
            last_error = None
            for attempt in range(max_retries):
                result = getattr(bs, function)(code=bs_code, start_date=start, end_date=end)
                if result is not None and result.error_code == "0":
                    break
                last_error = RuntimeError(getattr(result, "error_msg", "empty response"))
                time.sleep(attempt + 1)
            else:
                raise last_error or RuntimeError(f"{function} failed for {code}")
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            if not rows:
                continue
            frame = pd.DataFrame(rows, columns=result.fields)
            frame = frame.rename(columns={date_field: "available_date"})
            frame["event_type"] = event_type
            frame["code"] = normalize_code(code)
            period = frame.get("profitForcastExpStatDate",
                               frame.get("performanceExpStatDate", pd.Series("", index=frame.index)))
            frame["event_id"] = event_type + ":" + period.fillna("") + ":" + frame.available_date
            frames.append(frame)
            time.sleep(sleep_seconds)
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    if not frames:
        return pd.DataFrame(columns=["code", "available_date", "event_id", "event_type"])
    events = pd.concat(frames, ignore_index=True)
    events["available_date"] = pd.to_datetime(events.available_date, errors="coerce")
    return events.dropna(subset=["available_date"]).drop_duplicates(
        ["code", "event_id"], keep="last").sort_values("available_date")


def build_announcement_events(codes: list[str], start: str, end: str,
                              output_dir: str | Path) -> dict:
    root = Path(output_dir)
    raw_dir = root / "raw_events"
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_events = []
    audit = {"codes": {}, "coverage": "earnings forecast and performance express only; no full announcement text"}
    for code in codes:
        try:
            events = fetch_earnings_events(code, start, end)
            events.to_csv(raw_dir / f"earnings_events_{code}.csv", index=False, encoding="utf-8-sig")
            all_events.append(events)
            audit["codes"][code] = {"events": len(events)}
        except Exception as exc:
            audit["codes"][code] = {"error": f"{type(exc).__name__}: {exc}"}
    frames = list(all_events)
    existing_path = root / "announcements.csv"
    if existing_path.exists():
        try:
            previous = pd.read_csv(existing_path, dtype={"code": str, "event_id": str})
            if not previous.empty:
                frames.append(previous)
        except (OSError, pd.errors.EmptyDataError):
            pass
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["code", "available_date", "event_id", "event_type"])
    if not combined.empty:
        combined["available_date"] = pd.to_datetime(combined["available_date"], errors="coerce")
        combined = (combined.dropna(subset=["available_date"])
                    .drop_duplicates(["code", "event_id"], keep="last")
                    .sort_values(["available_date", "code"]))
    temporary = existing_path.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(existing_path)
    import json
    (root / "announcement_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    return {"events": combined, "audit": audit}
