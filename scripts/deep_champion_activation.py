"""Diagnose when post-signal champions first triggered observable activation.

Ex-post champion selection is used only to inspect missed paths, never to build
an ex-ante stock list.  Activation entry is next session open after the signal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
DATA = Path(r"D:\work\quant\stock_data\csv")
CHAMPIONS = {"002242": "九阳股份", "002086": "东方海洋", "002164": "宁波东力",
             "301313": "凡拓数创", "300949": "奥雅股份", "000530": "冰山冷热",
             "301395": "仁信新材", "300829": "金丹科技"}


def main():
    rows = []
    events = []
    for code, name in CHAMPIONS.items():
        path = DATA / f"daily_{code}.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df.date.astype(str).str.slice(0, 10), errors="coerce")
        df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last").sort_values("date")
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[(df.date >= "2026-06-01") & (df.date <= "2026-12-10")].reset_index(drop=True)
        t0 = df.index[df.date <= "2026-09-10"][-1]
        c0 = df.at[t0, "close"]
        first_activation = None
        first_limit = None
        for i in range(t0 + 1, len(df)):
            pc = df.at[i - 1, "close"]
            ret = df.at[i, "close"] / pc - 1 if pc > 0 else np.nan
            vbase = df.volume.iloc[max(0, i - 79):max(1, i - 19)]
            vbase = vbase[vbase > 0]
            vmed = vbase.median()
            vr = df.at[i, "volume"] / vmed if len(vbase) >= 20 and vmed > 0 else np.nan
            pct = .2 if code.startswith(("30", "68")) else .1
            lp = np.floor(pc * (1 + pct) * 100 + .5) / 100
            limit = df.at[i, "close"] >= lp - .001
            activation = bool((ret >= .05 and vr >= 1.5) or limit)
            if limit and first_limit is None:
                first_limit = df.at[i, "date"]
            if activation:
                if first_activation is None:
                    first_activation = i
                events.append({"code": code, "name": name, "date": df.at[i, "date"],
                               "close_ret": ret, "volume_ratio": vr, "limit": limit,
                               "ret_from_0910close": df.at[i, "close"] / c0 - 1})
        if first_activation is not None and first_activation + 1 < len(df):
            i = first_activation
            entry = df.at[i + 1, "open"]
            future = df.iloc[i + 1:]
            end = df.iloc[-1].close
            row = {"code": code, "name": name, "first_activation": df.at[i, "date"],
                   "first_limit": first_limit, "activation_close_ret": df.at[i, "close"] / c0 - 1,
                   "next_open_entry": entry, "next_open_gap": entry / df.at[i, "close"] - 1,
                   "end_ret_from_next_open": end / entry - 1,
                   "max_close_ret_from_next_open": future.close.max() / entry - 1,
                   "max_high_ret_from_next_open": future.high.max() / entry - 1,
                   "sessions_to_activation": i - t0}
        else:
            row = {"code": code, "name": name, "first_activation": None, "first_limit": first_limit}
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "champion_post_signal_activation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(events).to_csv(OUT / "champion_activation_events.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
