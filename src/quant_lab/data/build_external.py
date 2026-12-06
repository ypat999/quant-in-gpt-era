"""Build real-data external panels for a bounded stock sample.

This command deliberately does not pretend to download minute bars, seats,
holder counts, announcements, margin balances or macro vintages.  It currently
covers reference/limit/ST/listing fields and, optionally, financial publication
calendars.  Other panels require their own licensed/public connectors.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings
from .external import write_panel_cache
from .financials import (
    build_pit_financial_events,
    fetch_financial_calendar,
    financial_panels,
    load_local_financial_abstract,
    save_financial_audit,
)
from .panels import normalize_code
from .reference import fetch_stock_basic, fetch_unadjusted_daily, infer_limit_prices


def build_reference_panels(codes: list[str], start: str, end: str, output_dir: str | Path,
                          sleep_seconds: float = 0.05) -> dict:
    root = Path(output_dir)
    frames: dict[str, dict[str, pd.Series]] = {
        "upper_limit": {}, "lower_limit": {}, "is_st": {}, "listing_age_days": {},
        "unadjusted_close": {}, "turnover": {},
    }
    audit = {"created_at": datetime.now(timezone.utc).isoformat(), "codes": {},
             "rule": "BaoStock unadjusted bars; inferred exchange price limits; isST as supplied; not exchange-published limit-price audit"}
    for raw_code in codes:
        code = normalize_code(raw_code)
        try:
            basic = fetch_stock_basic(code)
            listing_date = basic.iloc[0]["ipoDate"] if len(basic) else None
            daily = fetch_unadjusted_daily(code, start, end)
            if daily.empty:
                raise RuntimeError("no unadjusted rows")
            inferred = infer_limit_prices(daily, code, listing_date)
            dates = pd.DatetimeIndex(inferred.date)
            for key, column in (("upper_limit", "upper_limit"), ("lower_limit", "lower_limit"),
                                ("is_st", "isST"), ("unadjusted_close", "close"),
                                ("turnover", "turn")):
                values = pd.to_numeric(inferred[column], errors="coerce") if column in inferred else pd.Series(np.nan, index=inferred.index)
                if key == "turnover":
                    values = values / 100.0
                frames[key][code] = pd.Series(values.to_numpy(), index=dates)
            if listing_date:
                age = (dates - pd.Timestamp(listing_date)).days
                frames["listing_age_days"][code] = pd.Series(age, index=dates, dtype=float)
            audit["codes"][code] = {"rows": len(inferred), "first": str(dates.min().date()),
                                    "last": str(dates.max().date()), "ipoDate": listing_date,
                                    "limit_non_null": int(inferred.upper_limit.notna().sum())}
        except Exception as exc:
            audit["codes"][code] = {"error": f"{type(exc).__name__}: {exc}"}
        time.sleep(sleep_seconds)
    written = []
    for name, columns in frames.items():
        if not columns:
            continue
        frame = pd.DataFrame(columns).sort_index()
        path = write_panel_cache(root, name, frame,
                                 source="baostock_unadjusted_reference",
                                 pit_basis="same_day_completed_bar_and_isST; signal after close; T+1 execution")
        written.append(str(path))
    (root / "reference_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"audit": audit, "written": written}


def _add_ttm_and_margins(events: pd.DataFrame) -> pd.DataFrame:
    """Compute simple cumulative-statement TTM fields within each stock.

    Local abstract values are year-to-date cumulative flows.  TTM at quarter q
    is latest YTD + prior annual - prior-year same-quarter YTD.  Firms/rows with
    incomplete history remain NaN.  These are current-snapshot values, not
    original point-in-time vintages.
    """
    frame = events.sort_values(["code", "stat_date"]).copy()
    for value in ("net_income", "sales", "operating_cash_flow"):
        if value not in frame:
            continue
        ttm = pd.Series(np.nan, index=frame.index, dtype=float)
        for code, indices in frame.groupby("code").groups.items():
            rows = frame.loc[indices].sort_values("stat_date")
            by_period = {d: idx for d, idx in zip(rows.stat_date, rows.index)}
            for idx, row in rows.iterrows():
                date = row.stat_date
                if date.month == 12:
                    ttm.loc[idx] = row[value]
                    continue
                annual = by_period.get(pd.Timestamp(date.year - 1, 12, 31))
                prior = by_period.get(pd.Timestamp(date.year - 1, date.month, date.day))
                if annual not in rows.index or prior not in rows.index:
                    continue
                # TTM is published with the current event.  Both components
                # must already have been publicly available by then; using a
                # later annual/interim publication would leak future data.
                current_available = row.available_date
                if (pd.notna(current_available)
                        and (rows.loc[annual, "available_date"] > current_available
                             or rows.loc[prior, "available_date"] > current_available)):
                    continue
                if pd.notna(rows.loc[annual, value]) and pd.notna(rows.loc[prior, value]):
                    ttm.loc[idx] = (row[value] + rows.loc[annual, value]
                                    - rows.loc[prior, value])
        frame[f"{value}_ttm"] = ttm
    if {"net_income_ttm", "book_equity"}.issubset(frame.columns):
        frame["roe_ttm"] = frame.net_income_ttm / frame.book_equity.replace(0, np.nan)
    if {"net_income_ttm", "sales_ttm"}.issubset(frame.columns):
        frame["net_margin_ttm"] = frame.net_income_ttm / frame.sales_ttm.replace(0, np.nan)
    if {"operating_cash_flow_ttm", "net_income_ttm"}.issubset(frame.columns):
        frame["cash_conversion_ttm"] = frame.operating_cash_flow_ttm / frame.net_income_ttm.replace(0, np.nan)
    return frame


def build_financial_panels(codes: list[str], start: str, end: str, output_dir: str | Path,
                           data_dir: str | Path | None = None,
                           availability: str = "pub_date",
                           sleep_seconds: float = 0.02) -> dict:
    """Build current-abstract financial panels with actual/legal publication dates.

    Only local ``finance_<code>.csv`` abstracts are read.  No new Eastmoney
    request is made.  BaoStock profit calendars supply publication dates.
    """
    root = Path(output_dir)
    data_root = Path(data_dir) if data_dir is not None else Settings().data.dir
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    years = list(range(start_ts.year - 1, end_ts.year + 1))
    all_events = []
    share_events = []
    audit = {"created_at": datetime.now(timezone.utc).isoformat(), "availability": availability,
             "codes": {}, "warning": "Current abstract values may be restated; this is not original-vintage PIT data."}
    for raw_code in codes:
        code = normalize_code(raw_code)
        try:
            path = data_root / f"finance_{code}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            abstract = load_local_financial_abstract(path, code)
            abstract = abstract[(abstract.stat_date >= start_ts - pd.DateOffset(years=2)) &
                                (abstract.stat_date <= end_ts)]
            calendar = None
            if availability == "pub_date":
                cache_dir = root / "raw" / "profit_calendar"
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = cache_dir / f"{code}.csv"
                meta_path = cache_dir / f"{code}.json"
                cached_years = []
                if meta_path.exists():
                    try:
                        cached_years = json.loads(meta_path.read_text(encoding="utf-8")).get("years", [])
                    except (json.JSONDecodeError, OSError):
                        cached_years = []
                if cache_path.exists() and set(years).issubset(set(cached_years)):
                    calendar = pd.read_csv(cache_path, dtype={"code": str})
                    if "pub_date" in calendar:
                        calendar["pub_date"] = pd.to_datetime(calendar.pub_date, errors="coerce")
                    if "stat_date" in calendar:
                        calendar["stat_date"] = pd.to_datetime(calendar.stat_date, errors="coerce")
                else:
                    calendar = fetch_financial_calendar(code, years)
                    temporary = cache_path.with_suffix(".csv.tmp")
                    calendar.to_csv(temporary, index=False, encoding="utf-8-sig")
                    temporary.replace(cache_path)
                    meta_path.write_text(json.dumps({"years": list(years), "source": "baostock_query_profit_data"}),
                                         encoding="utf-8")
                time.sleep(sleep_seconds)
            events = build_pit_financial_events(abstract, calendar, availability=availability)
            events = _add_ttm_and_margins(events)
            if "total_assets" in events and "assets" not in events:
                events["assets"] = events["total_assets"]
            # Share capital comes from the same publication-dated profit
            # calendar, not from report-period backfilling.
            if calendar is not None and not calendar.empty:
                shares = calendar[["stat_date", "pub_date", "total_share", "liqa_share"]].copy()
                shares = shares.rename(columns={"pub_date": "available_date"})
                shares["code"] = code
                shares["availability_basis"] = "baostock_pub_date_share_capital"
                share_events.append(shares)
            all_events.append(events)
            audit["codes"][code] = {"rows": len(events), "calendar_rows": len(calendar) if calendar is not None else None,
                                    "first_available": str(events.available_date.min().date()) if len(events) else None,
                                    "last_available": str(events.available_date.max().date()) if len(events) else None}
        except Exception as exc:
            audit["codes"][code] = {"error": f"{type(exc).__name__}: {exc}"}
    if not all_events:
        (root / "financial_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"events": pd.DataFrame(), "audit": audit, "written": []}
    events = pd.concat(all_events, ignore_index=True)
    save_financial_audit(events, root / "financial_audit.json", availability, codes,
                         code_audit=audit["codes"])
    from .panels import load_panel
    columns = pd.Index(sorted({normalize_code(c) for c in codes}))
    try:
        local_prices = load_panel(data_root, columns, fields=("close",), start=start, end=end)
        trading_dates = local_prices["close"].index
    except Exception:
        trading_dates = pd.bdate_range(start, end)
    if trading_dates.empty:
        trading_dates = pd.bdate_range(start, end)
    panels = financial_panels(events, trading_dates, columns)
    written = []
    for name, frame in panels.items():
        path = write_panel_cache(root, name, frame,
                                 source="local_financial_abstract+baostock_pubDate",
                                 pit_basis=availability + "_current_snapshot_values")
        written.append(str(path))
    if share_events:
        from .events import align_events
        shares = pd.concat(share_events, ignore_index=True)
        share_panels = align_events(shares, trading_dates, columns=columns,
                                    value_columns=["total_share", "liqa_share"],
                                    version_column="available_date", method="ffill")
        # Unadjusted close is downloaded separately.  If absent, market-cap
        # panels are not fabricated from forward-adjusted local prices.
        close_path = root / "panels" / "unadjusted_close.csv"
        unadjusted = None
        if close_path.exists():
            unadjusted = pd.read_csv(close_path, index_col=0, parse_dates=True)
            unadjusted.columns = [normalize_code(c) for c in unadjusted.columns]
            unadjusted = unadjusted.reindex(index=trading_dates, columns=columns)
        for name, frame in share_panels.items():
            path = write_panel_cache(root, name, frame, source="baostock_profit_calendar",
                                     pit_basis="pubDate_next_trading_day; quarterly share capital")
            written.append(str(path))
            if unadjusted is not None:
                cap_name = "market_cap" if name == "total_share" else "float_mcap"
                cap = unadjusted * frame
                path = write_panel_cache(root, cap_name, cap,
                                         source="baostock_unadjusted_close_x_pubdate_shares",
                                         pit_basis="same_day_close_and_latest_public_shares")
                written.append(str(path))
    return {"events": events, "audit": audit, "written": written}


def build_market_panel(output_dir: str | Path, start: str, end: str,
                       index_code: str = "sh.000300") -> dict:
    """Download a transparent local index-return proxy, not JKP mktrf."""
    import baostock as bs
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        result = bs.query_history_k_data_plus(
            index_code, "date,code,open,high,low,close,preclose,volume,amount,pctChg",
            start_date=start, end_date=end, frequency="d", adjustflag="3")
        if result.error_code != "0":
            raise RuntimeError(result.error_msg)
        rows = []
        while result.next():
            rows.append(result.get_row_data())
        frame = pd.DataFrame(rows, columns=result.fields)
    finally:
        bs.logout()
    if frame.empty:
        raise RuntimeError(f"no index rows for {index_code}")
    frame["date"] = pd.to_datetime(frame.date)
    for column in ("open", "high", "low", "close", "preclose", "volume", "amount"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["pctChg"] = pd.to_numeric(frame.pctChg, errors="coerce") / 100.0
    frame = frame.dropna(subset=["date", "pctChg"]).set_index("date").sort_index()
    if "close" in frame and frame.close.notna().any():
        index_path = Path(output_dir) / "market_index.csv"
        frame.to_csv(index_path, encoding="utf-8-sig")
    panel = frame[["pctChg"]].rename(columns={"pctChg": "MARKET"})
    path = write_panel_cache(output_dir, "market_return", panel,
                             source=f"baostock_index:{index_code}",
                             pit_basis="same_day_index_completed_return; local CAPM proxy, not JKP country VW excess return or RF-adjusted mktrf")
    audit = {"index_code": index_code, "rows": len(frame),
             "first": str(frame.index.min().date()), "last": str(frame.index.max().date()),
             "warning": "Price index pctChg excludes dividends and is not the official JKP market factor."}
    (Path(output_dir) / "market_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(path), "audit": audit}


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Build bounded real external PIT/reference panels")
    parser.add_argument("--codes", nargs="+", default=[])
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference", action="store_true", help="Build limit/ST/listing panels")
    parser.add_argument("--financials", action="store_true", help="Build local abstracts with publication dates")
    parser.add_argument("--announcements", action="store_true", help="Build earnings forecast/express event table")
    parser.add_argument("--market", action="store_true", help="Build local index-return proxy")
    parser.add_argument("--index-code", default="sh.000300")
    parser.add_argument("--data-dir", help="Directory containing finance_<code>.csv")
    parser.add_argument("--availability", choices=["pub_date", "statutory_lag_approx"], default="pub_date")
    args = parser.parse_args(argv)
    if not (args.reference or args.financials or args.market or args.announcements):
        parser.error("choose --reference, --financials, --announcements and/or --market")
    failed = []
    if (args.reference or args.financials or args.announcements) and not args.codes:
        parser.error("--codes is required for --reference/--financials/--announcements")
    if args.market:
        result = build_market_panel(args.output_dir, args.start, args.end, args.index_code)
        print(json.dumps(result["audit"], ensure_ascii=False, indent=2))
    if args.announcements:
        from .announcements import build_announcement_events
        result = build_announcement_events(args.codes, args.start, args.end, args.output_dir)
        failed += [code for code, row in result["audit"]["codes"].items() if "error" in row]
        print(json.dumps({"announcement_codes": len(result["audit"]["codes"]),
                          "events": len(result["events"])}, ensure_ascii=False))
    if args.reference:
        result = build_reference_panels(args.codes, args.start, args.end, args.output_dir)
        failed += [code for code, row in result["audit"]["codes"].items() if "error" in row]
        print(json.dumps({"reference_codes": len(result["audit"]["codes"]),
                          "reference_written": result["written"]}, ensure_ascii=False, indent=2))
    if args.financials:
        result = build_financial_panels(args.codes, args.start, args.end, args.output_dir,
                                        data_dir=args.data_dir, availability=args.availability)
        failed += [code for code, row in result["audit"]["codes"].items() if "error" in row]
        print(json.dumps({"financial_codes": len(result["audit"]["codes"]),
                          "financial_written": result["written"]}, ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
