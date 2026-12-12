"""Parse Eastmoney-style MCP fund daily tables into long OHLCV records."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def number(value):
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "--", "None", "nan"}:
        return None
    multiplier = 1.0
    if text.endswith("亿"):
        multiplier, text = 1e8, text[:-1]
    elif text.endswith("万"):
        multiplier, text = 1e4, text[:-1]
    for suffix in ("元", "%", "份", "股"):
        if text.endswith(suffix):
            text = text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return None


def parse_file(path: Path) -> pd.DataFrame:
    raw = path.read_text(encoding="utf-8")
    match = re.search(r'The MCP server responded with: (\[.*\])\s*$', raw, re.S)
    if not match:
        raise ValueError(f"no MCP payload: {path}")
    payload = json.loads(match.group(1))
    body = json.loads(payload[0]["text"])
    rows = []
    for table in body.get("data", []):
        columns = table.get("columns", [])
        if not columns:
            continue
        code_match = re.search(r"\((\d{6})\.(?:SH|SZ|BJ)\)", str(columns[0]))
        if not code_match:
            continue
        code = code_match.group(1)
        dates = []
        for column in columns[1:]:
            date_match = re.search(r"(20\d{2}-\d{2}-\d{2})", str(column))
            dates.append(pd.Timestamp(date_match.group(1)) if date_match else pd.NaT)
        field_rows = {}
        for item in table.get("items", []):
            if not item:
                continue
            field_rows[str(item[0])] = item[1:]
        for field, aliases in (("open", ["开盘价"]), ("high", ["最高价"]),
                               ("low", ["最低价"]), ("close", ["收盘价"]),
                               ("amount", ["成交额"]), ("volume", ["成交量"]),
                               ("turnover", ["换手率"])):
            values = None
            for alias in aliases:
                if alias in field_rows:
                    values = field_rows[alias]
                    break
            if values is None:
                continue
            for date, value in zip(dates, values):
                if pd.isna(date):
                    continue
                rows.append({"code": code, "date": date, "field": field,
                             "value": number(value)})
    long = pd.DataFrame(rows)
    if long.empty:
        return pd.DataFrame()
    wide = long.pivot_table(index=["code", "date"], columns="field", values="value",
                            aggfunc="last").reset_index()
    required = ["open", "high", "low", "close"]
    wide = wide.dropna(subset=required)
    return wide[wide.open > 0].drop_duplicates(["code", "date"], keep="last")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frames = [parse_file(Path(f)) for f in args.files]
    frame = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    frame = frame.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"rows={len(frame)} codes={frame.code.nunique()} {frame.date.min()}..{frame.date.max()}")
    print(frame.groupby("code").date.agg(["count", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
