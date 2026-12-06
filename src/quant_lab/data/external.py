"""Load optional external panels for unusual-factor research.

Cache format: one CSV per input key under ``<external_data_dir>/panels``.
Each CSV has a ``date`` column and one column per six-digit stock code (or a
single ``MARKET`` column for market state).  A ``manifest.json`` records the
PIT basis and source.  Missing files are not errors for legacy research; the
caller records the missing input and skips only affected factors.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .panels import normalize_code


def load_external_panels(directory: str | Path | None,
                         index: pd.DatetimeIndex,
                         columns: pd.Index) -> tuple[dict[str, pd.DataFrame], dict]:
    if directory is None:
        return {}, {"enabled": False, "panels": {}}
    root = Path(directory)
    panel_dir = root / "panels"
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    panels: dict[str, pd.DataFrame] = {}
    audit = {"enabled": True, "directory": str(root), "panels": {},
             "pit_basis": manifest.get("pit_basis", "unspecified")}
    if not panel_dir.exists():
        audit["error"] = f"panel directory not found: {panel_dir}"
        return panels, audit
    announcement_path = root / "announcements.csv"
    if announcement_path.exists():
        events = pd.read_csv(announcement_path, encoding="utf-8-sig")
        if {"code", "available_date"}.issubset(events.columns):
            events["code"] = events.code.map(normalize_code)
            events["available_date"] = pd.to_datetime(events.available_date, errors="coerce")
            panels["announcements"] = events.dropna(subset=["code", "available_date"])
            audit["announcements"] = {
                "source": "baostock_earnings_forecast_and_express_only",
                "pit_basis": "date-only publication; conservative next-session assignment; not full announcements",
                "events": int(len(events)),
            }
    industry_path = root / "industry_history_normalized.csv"
    if industry_path.exists():
        from .industry import align_industry_to_trading_dates
        snapshots = pd.read_csv(industry_path, encoding="utf-8-sig", low_memory=False)
        industry = align_industry_to_trading_dates(snapshots, index)
        industry = industry.reindex(index=index, columns=columns)
        panels["industry"] = industry
        audit["industry"] = {
            "source": "baostock_csrc_updateDate",
            "pit_basis": "first_trading_day_strictly_after_updateDate; generic industry proxy for Alpha101 levels",
            "observations": int(industry.notna().sum().sum()),
        }
    for path in sorted(panel_dir.glob("*.csv")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if "date" not in frame:
            audit["panels"][path.stem] = {"error": "missing date column"}
            continue
        frame["date"] = pd.to_datetime(frame.date, errors="coerce")
        frame = frame.dropna(subset=["date"]).set_index("date").sort_index()
        frame.columns = [normalize_code(c) if str(c).upper() != "MARKET" else "MARKET"
                         for c in frame.columns]
        frame = frame.apply(pd.to_numeric, errors="coerce")
        if "MARKET" in frame.columns:
            aligned = frame.reindex(index)
        else:
            aligned = frame.reindex(index=index, columns=columns)
        panels[path.stem] = aligned
        basis = manifest.get("panels", {}).get(path.stem, {}).get(
            "pit_basis", audit["pit_basis"])
        if path.stem in {"book_equity", "assets", "sales", "net_income", "net_income_ttm",
                         "operating_cash_flow", "operating_cash_flow_ttm", "cash_and_equivalents",
                         "gross_profit", "ebit", "operating_cost", "total_assets", "total_liabilities"}:
            if "pub_date" in str(basis) or "statutory_lag_approx" in str(basis):
                visible = aligned.notna()
                panels["point_in_time_flag"] = (panels["point_in_time_flag"] | visible
                                                if "point_in_time_flag" in panels else visible)
        audit["panels"][path.stem] = {
            "rows": int(len(frame)),
            "observations": int(frame.notna().sum().sum()),
            "first_date": str(frame.index.min().date()) if len(frame) else None,
            "last_date": str(frame.index.max().date()) if len(frame) else None,
            "source": manifest.get("panels", {}).get(path.stem, {}).get("source", "unspecified"),
            "pit_basis": manifest.get("panels", {}).get(path.stem, {}).get(
                "pit_basis", audit["pit_basis"]),
        }
    return panels, audit


def write_panel_cache(directory: str | Path, name: str, frame: pd.DataFrame,
                      source: str, pit_basis: str) -> Path:
    root = Path(directory)
    target_dir = root / "panels"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{name}.csv"
    temporary = target.with_suffix(".csv.tmp")
    output = frame.copy()
    if target.exists():
        try:
            previous = pd.read_csv(target, index_col=0, parse_dates=True)
            previous.columns = [normalize_code(c) if str(c).upper() != "MARKET" else "MARKET"
                                for c in previous.columns]
            # Preserve codes/dates from earlier successful batches.  New values
            # take precedence only where they are non-missing.
            output = output.combine_first(previous)
            output = output.sort_index()
        except (OSError, ValueError, pd.errors.ParserError):
            # A corrupt old cache must not be silently treated as good data;
            # write the new complete batch and let audit expose the issue.
            pass
    output.index.name = "date"
    output.to_csv(temporary, encoding="utf-8-sig", lineterminator="\n")
    temporary.replace(target)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("panels", {})[name] = {"source": source, "pit_basis": pit_basis}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
