"""Public LHB seat recurrence/co-occurrence proxies.

No seat is treated as a single manipulator: a seat can serve many clients.
Institutional and Stock Connect seats are excluded from the speculative-seat
network.  Stocks without observed LHB seat rows remain missing, never zero.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
AS_OF = pd.Timestamp("2026-09-10")
START = AS_OF - pd.Timedelta(days=60)
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def speculative(name: str) -> bool:
    n = str(name).strip()
    if not n or n == "nan":
        return False
    excluded = ("机构专用", "股通专用", "沪股通", "深股通", "港股通")
    return not any(x in n for x in excluded)


def main():
    seats = pd.read_csv(OUT / "exchange_lhb_seats.csv", dtype={"code": str})
    seats["date"] = pd.to_datetime(seats.date, errors="coerce")
    seats = seats[(seats.date >= START) & (seats.date <= AS_OF)]
    seats["seat_name"] = seats.seat_name.astype(str).str.strip()
    seats = seats[seats.seat_name.map(speculative)].copy()
    for col in ("buy_amount", "sell_amount"):
        seats[col] = pd.to_numeric(seats[col], errors="coerce").fillna(0)
    seats = seats.drop_duplicates(["date", "code", "ref_type", "side", "rank", "seat_name"])
    events = seats[["date", "code"]].drop_duplicates()
    event_seats = seats.groupby(["date", "code"]).seat_name.apply(lambda x: sorted(set(x))).reset_index()

    seat_stocks = seats.groupby("seat_name").code.nunique()
    seat_events = seats.groupby("seat_name").apply(lambda x: x[["date", "code"]].drop_duplicates().shape[0], include_groups=False)
    hub5 = set(seat_stocks[seat_stocks >= 5].index)
    hub10 = set(seat_stocks[seat_stocks >= 10].index)

    pair_stocks: dict[tuple[str, str], set[str]] = defaultdict(set)
    pair_events: dict[tuple[str, str], int] = defaultdict(int)
    for row in event_seats.itertuples(index=False):
        names = row.seat_name
        for a, b in itertools.combinations(names, 2):
            pair = (a, b) if a < b else (b, a)
            pair_stocks[pair].add(row.code)
            pair_events[pair] += 1

    rows = []
    pair_rows = []
    for code, group in seats.groupby("code"):
        stock_events = group[["date"]].drop_duplicates()
        by_seat = group.groupby("seat_name").agg(
            appearances=("date", "nunique"), buy=("buy_amount", "sum"), sell=("sell_amount", "sum"))
        total_buy = by_seat.buy.sum()
        total_sell = by_seat.sell.sum()
        repeat = by_seat[by_seat.appearances >= 2]
        hub = by_seat[by_seat.index.isin(hub5)]
        hub10_df = by_seat[by_seat.index.isin(hub10)]
        code_event_seats = event_seats[event_seats.code == code]
        code_pairs = set()
        repeated_cross_stock = set()
        for names in code_event_seats.seat_name:
            for a, b in itertools.combinations(names, 2):
                pair = (a, b) if a < b else (b, a)
                code_pairs.add(pair)
                if len(pair_stocks[pair] - {code}) >= 1:
                    repeated_cross_stock.add(pair)
                pair_rows.append({"code": code, "date": None, "seat_a": pair[0], "seat_b": pair[1],
                                  "pair_stock_count": len(pair_stocks[pair]),
                                  "pair_event_count": pair_events[pair]})
        rows.append({
            "code": code,
            "seat_lhb_event_days60": len(stock_events),
            "seat_unique_count60": len(by_seat),
            "seat_repeat_name_count": len(repeat),
            "seat_repeat_appearance_share": repeat.appearances.sum() / by_seat.appearances.sum() if by_seat.appearances.sum() else np.nan,
            "seat_repeat_buy_share": repeat.buy.sum() / total_buy if total_buy > 0 else np.nan,
            "seat_hub5_buy_share": hub.buy.sum() / total_buy if total_buy > 0 else np.nan,
            "seat_hub10_buy_share": hub10_df.buy.sum() / total_buy if total_buy > 0 else np.nan,
            "seat_buy_sell_ratio": total_buy / total_sell if total_sell > 0 else np.nan,
            "seat_cross_stock_pair_count": len(repeated_cross_stock),
            "seat_cross_stock_pair_share": len(repeated_cross_stock) / len(code_pairs) if code_pairs else np.nan,
        })
    signal = pd.DataFrame(rows).set_index("code")
    signal.to_csv(OUT / "seat_network_signal.csv", encoding="utf-8-sig")
    pd.DataFrame(pair_rows).drop_duplicates(["code", "seat_a", "seat_b"]).to_csv(
        OUT / "seat_network_pairs.csv", index=False, encoding="utf-8-sig")

    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    eligible = base.index[base.eligible.fillna(False)]
    signal = signal.reindex(eligible)
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(eligible)
    screen = []
    for factor in signal:
        x = signal[factor]
        observed = x.notna() & y.notna()
        if observed.sum() < 30 or x.nunique() < 5:
            continue
        if factor in ("seat_lhb_event_days60", "seat_unique_count60", "seat_repeat_name_count", "seat_cross_stock_pair_count"):
            # Counts are dominated by how often a stock appeared on the board.
            continue
        for direction in (1, -1):
            for n in (10, 20, 50):
                if observed.sum() < n:
                    continue
                top = (x * direction).where(observed).nlargest(n).index
                rr = y.loc[top]
                hits = [c for c in top if c in CHAMPIONS]
                screen.append({"factor": factor, "direction": direction, "top_n": n,
                               "coverage": int(observed.sum()), "mean_return": rr.mean(),
                               "median_return": rr.median(), "champion_hits": len(hits),
                               "champion_codes": ",".join(hits), "codes": ",".join(top)})
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / "seat_network_screen.csv", index=False, encoding="utf-8-sig")
    summary = {"seat_rows": len(seats), "stock_with_seats": len(signal.dropna(how="all")),
               "unique_seats": len(seat_stocks), "hub5_seats": len(hub5), "hub10_seats": len(hub10),
               "cross_stock_pairs": sum(len(v) >= 2 for v in pair_stocks.values()),
               "warning": "Seat recurrence/co-occurrence is not proof of common control, wash trading or collusion; seats aggregate clients. Missing means no observed eligible seat record, not zero."}
    (OUT / "seat_network_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(screen):
        print(screen.sort_values(["champion_hits", "mean_return"], ascending=False).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
