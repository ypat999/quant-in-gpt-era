"""PIT financial event adapter combining local abstracts with BaoStock dates.

The local ``finance_*.csv`` files contain useful statement/abstract fields but
no announcement date and may be current restated snapshots.  BaoStock supplies
``pubDate``/``statDate`` plus a smaller set of ratios and shares.  This module
keeps those provenance levels separate and never claims that a current abstract
is an original, point-in-time vintage.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .events import align_events
from .panels import normalize_code
from .reference import _bs_code

LOCAL_FIELD_MAP = {
    "net_income": ("归母净利润", "净利润"),
    "sales": ("营业总收入", "营业收入"),
    "operating_cost": ("营业成本",),
    "book_equity": ("股东权益合计(净资产)",),
    "operating_cash_flow": ("经营现金流量净额",),
    "gross_profit": ("毛利",),
    "total_assets": ("总资产",),
    "total_liabilities": ("负债合计",),
    "cash_and_equivalents": ("货币资金",),
    "inventory": ("存货",),
    "receivables": ("应收账款",),
    "accounts_payable": ("应付账款",),
    "short_term_debt": ("短期借款",),
    "long_term_debt": ("长期借款",),
    # Do not map 负债合计 (total liabilities) to interest-bearing debt.
    "ebit": ("息税前利润",),
    "shares_book": ("总股本",),
}


def load_local_financial_abstract(path: str | Path, code: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if frame.empty or "日期" not in frame:
        raise ValueError(f"invalid financial abstract: {path}")
    # Duplicate Chinese column names occur in vendor exports.  pandas renames
    # later duplicates; take the first occurrence for each source label.
    frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    out = pd.DataFrame({
        "code": normalize_code(code),
        "stat_date": pd.to_datetime(frame["日期"].astype(str).str.split(".").str[0],
                                    format="%Y%m%d", errors="coerce"),
    })
    for target, candidates in LOCAL_FIELD_MAP.items():
        source = next((column for column in candidates if column in frame.columns), None)
        if source is not None:
            out[target] = pd.to_numeric(frame[source], errors="coerce")
    out = out.dropna(subset=["stat_date"]).sort_values("stat_date")
    out["source"] = "local_financial_abstract_current_snapshot"
    return out


def fetch_financial_calendar(code: str, years: range | list[int],
                             max_retries: int = 2) -> pd.DataFrame:
    """Fetch BaoStock pubDate/statDate and available profit/growth fields."""
    import baostock as bs
    rows = []
    last_error = None
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        for year in years:
            for quarter in (1, 2, 3, 4):
                for attempt in range(max_retries):
                    try:
                        result = bs.query_profit_data(code=_bs_code(code), year=int(year), quarter=quarter)
                        if result.error_code != "0":
                            raise RuntimeError(result.error_msg)
                        batch = []
                        while result.next():
                            batch.append(result.get_row_data())
                        if batch:
                            rows.extend(batch)
                        break
                    except Exception as exc:
                        last_error = exc
                        time.sleep(attempt + 1)
                else:
                    raise RuntimeError(f"financial calendar failed {code} {year}Q{quarter}: {last_error}")
    finally:
        bs.logout()
    if not rows:
        return pd.DataFrame(columns=["code", "pub_date", "stat_date", "net_profit",
                                     "eps_ttm", "total_share", "liqa_share"])
    frame = pd.DataFrame(rows, columns=result.fields)
    frame = frame.rename(columns={"pubDate": "pub_date", "statDate": "stat_date",
                                 "netProfit": "net_profit", "epsTTM": "eps_ttm",
                                 "totalShare": "total_share", "liqaShare": "liqa_share",
                                 "MBRevenue": "main_business_revenue"})
    for column in ("net_profit", "eps_ttm", "total_share", "liqa_share", "main_business_revenue"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["pub_date"] = pd.to_datetime(frame.pub_date, errors="coerce")
    frame["stat_date"] = pd.to_datetime(frame.stat_date, errors="coerce")
    return frame.dropna(subset=["pub_date", "stat_date"]).drop_duplicates(
        ["code", "stat_date"], keep="last")


def build_pit_financial_events(local_abstract: pd.DataFrame,
                               calendar: pd.DataFrame | None,
                               availability: str = "pub_date") -> pd.DataFrame:
    """Merge statement values with public dates.

    ``availability='pub_date'`` requires an actual BaoStock publication date.
    ``availability='statutory_lag_approx'`` uses legal deadlines but still does
    not solve restatement vintage bias.  ``report_period_approx`` is intentionally
    not accepted by strict research and must be labelled separately by callers.
    """
    if availability not in {"pub_date", "statutory_lag_approx"}:
        raise ValueError("availability must be pub_date or statutory_lag_approx")
    from .events import statutory_financial_availability
    left = local_abstract.copy()
    if calendar is None or calendar.empty:
        if availability != "statutory_lag_approx":
            raise ValueError("actual pubDate calendar required for strict PIT financials")
        left["available_date"] = statutory_financial_availability(left.stat_date)
        left["availability_basis"] = "statutory_lag_approx_current_snapshot"
    else:
        dates = calendar[["stat_date", "pub_date"]].drop_duplicates("stat_date", keep="last")
        left = left.merge(dates, on="stat_date", how="left", validate="one_to_one")
        if availability == "pub_date":
            missing = left.pub_date.isna()
            if missing.any():
                # Missing publication dates are not backfilled from period end.
                left = left[~missing].copy()
            left["available_date"] = left.pub_date
            left["availability_basis"] = "baostock_pub_date_current_abstract_values"
        else:
            left["available_date"] = left.pub_date.fillna(
                pd.Series(statutory_financial_availability(left.stat_date), index=left.index))
            left["availability_basis"] = np.where(
                left.pub_date.notna(), "baostock_pub_date_current_abstract_values",
                "statutory_lag_approx_current_snapshot")
    left["code"] = left.code.map(normalize_code)
    left["stat_date"] = pd.to_datetime(left.stat_date)
    left["available_date"] = pd.to_datetime(left.available_date)
    return left.dropna(subset=["available_date"]).sort_values(["code", "available_date", "stat_date"])


def financial_panels(events: pd.DataFrame, trading_dates: pd.DatetimeIndex,
                     columns: pd.Index) -> dict[str, pd.DataFrame]:
    excluded = {"code", "code6", "stat_date", "pub_date", "available_date",
                "source", "availability_basis"}
    values = [c for c in events.columns if c not in excluded]
    return align_events(events, trading_dates, columns=columns,
                        available_column="available_date", value_columns=values,
                        version_column="available_date", method="ffill")


def save_financial_audit(events: pd.DataFrame, path: str | Path,
                         availability: str, requested_codes: list[str],
                         code_audit: dict | None = None) -> None:
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "availability": availability,
        "requested_codes": len(requested_codes),
        "rows": int(len(events)),
        "codes_with_events": int(events.code.nunique()) if not events.empty else 0,
        "first_available_date": str(events.available_date.min().date()) if not events.empty else None,
        "last_available_date": str(events.available_date.max().date()) if not events.empty else None,
        "warning": "Current vendor abstract values may include restatements; pubDate alignment is not a full original-vintage database.",
    }
    if code_audit is not None:
        payload["codes"] = code_audit
        payload["failed_codes"] = [code for code, row in code_audit.items() if "error" in row]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
