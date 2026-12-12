"""Parse saved iFinD Markdown daily tables into a local research panel.

This is an input adapter for MCP tool outputs.  It never fills weekend rows;
only rows with valid OHLC and amount are kept as trading observations.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse_file(path: Path) -> pd.DataFrame:
    raw = path.read_text(encoding="utf-8")
    match = re.search(r'The MCP server responded with: (\[.*\])\s*$', raw, re.S)
    if match:
        payload = json.loads(match.group(1))
        text = payload[0]["text"]
        try:
            body = json.loads(text)["data"]["answer"]
        except (json.JSONDecodeError, KeyError, TypeError):
            body = text
    else:
        body = raw
    records = []
    for line in body.splitlines():
        if not line.startswith("|") or "---" in line:
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) < 8 or cells[0] in {"证券代码"}:
            continue
        code = cells[0]
        if not re.match(r"\d{6}\.(SH|SZ)", code):
            continue
        date_text = next((x for x in cells if re.fullmatch(r"2026\d{4}", x)), None)
        if not date_text:
            continue
        header_cells = []
        # Column order varies by request; infer from the preceding header by
        # parsing the whole answer separately below.
        records.append((code, date_text, cells))
    if not records:
        return pd.DataFrame()

    headers = []
    for line in body.splitlines():
        if line.startswith("|证券代码"):
            headers = [x.strip() for x in line.strip().strip("|").split("|")]
            break
    rows = []
    for code, date_text, cells in records:
        if len(cells) != len(headers):
            continue
        row = dict(zip(headers, cells))
        clean = {"code": code[:6], "date": pd.Timestamp(date_text)}
        for key, label in (("open", "开盘价"), ("high", "最高价"), ("low", "最低价"),
                           ("close", "收盘价"), ("amount", "成交额"),
                           ("volume", "成交量"), ("turnover", "换手率")):
            matched = next((h for h in headers if h.startswith(label)), None)
            value = row.get(matched, "") if matched else ""
            try:
                clean[key] = float(value.replace(",", "")) if value and value != "\\t" else None
            except ValueError:
                clean[key] = None
        # Amount is requested in 亿元 for these iFinD calls.
        if clean.get("amount") is not None:
            clean["amount"] *= 1e8
        rows.append(clean)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame[frame.open > 0]
    return frame.drop_duplicates(["code", "date"], keep="last")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frames = [parse_file(Path(f)) for f in args.files]
    frame = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    frame = frame.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"rows={len(frame)} codes={frame.code.nunique()} range={frame.date.min()}..{frame.date.max()}")
    print(frame.groupby("code").date.agg(["count", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
