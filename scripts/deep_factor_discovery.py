"""Deep factor discovery for the 2026-09-10 -> 2026-12-10 doubled stocks.

Phase 1 builds a full eligible cross-section at the signal date and computes
A-share50/JKP/local characteristics.  Returns are independently verified for
top-ranked names in a later phase.  No post-09/10 fundamental data is used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.factors.a_share import iter_a_share_factors  # noqa: E402
from quant_lab.factors.jkp import LOCAL_PRICE_VOLUME, compute_jkp_local  # noqa: E402
from three_month_stock_scan import DATA, code_of  # noqa: E402

OUT = ROOT / "artifacts/deep_factor_discovery"
SIGNAL = pd.Timestamp("2026-09-10")
DOUBLES = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]


def read_one(path: Path, start="2025-09-01"):
    code = code_of(path)
    try:
        use = ["date", "open", "high", "low", "close", "volume", "amount",
               "outstanding_share", "turnover"]
        header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
        cols = [c for c in use if c in header.columns]
        df = pd.read_csv(path, usecols=cols, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df.date, errors="coerce")
        df = df.dropna(subset=["date", "open", "close"])
        df = df[(df.date >= start) & (df.date <= SIGNAL)]
        if df.empty:
            return code, None
        # Remove duplicated weekend vendor rows before panel alignment.
        df = df[df.date.dt.weekday < 5].drop_duplicates("date", keep="last")
        for col in cols:
            if col != "date":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return code, df.set_index("date").sort_index()
    except Exception:
        return code, None


def load_panels(workers=8):
    cache = OUT / "signal_panels.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    files = [p for p in DATA.glob("daily_*.csv")
             if (c := code_of(p)) and c.startswith(("00", "30", "60", "68"))]
    histories = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(read_one, p) for p in files]
        for i, future in enumerate(as_completed(futures), 1):
            code, frame = future.result()
            if frame is not None and len(frame) >= 120:
                histories[code] = frame
            if i % 500 == 0:
                print("read", i, flush=True)
    index = pd.read_csv(ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
                        parse_dates=["date"])
    calendar = pd.DatetimeIndex(index.loc[(index.date >= "2025-09-01") &
                                          (index.date <= SIGNAL), "date"]).unique().sort_values()
    # Add actual September sessions if the index cache is stale.
    calendar = calendar.union(pd.DatetimeIndex(["2026-09-07", "2026-09-08", "2026-09-09",
                                                "2026-09-10"])).sort_values()
    data = {}
    for field in ("open", "high", "low", "close", "volume", "amount",
                  "outstanding_share", "turnover"):
        data[field] = pd.DataFrame({c: f[field] for c, f in histories.items()
                                    if field in f}).sort_index().reindex(calendar)
    # If turnover is absent but shares/volume exist, use volume/shares consistently.
    inferred = data["volume"] / data["outstanding_share"].replace(0, np.nan)
    data["turnover"] = data["turnover"].where(data["turnover"].notna(), inferred)
    data["market_cap_proxy"] = data["close"] * data["outstanding_share"]
    data["float_value"] = data["market_cap_proxy"]
    data["listing_age_days"] = pd.DataFrame(
        {c: (SIGNAL - f.index[0]).days for c, f in histories.items()}, index=calendar)
    pd.to_pickle(data, cache)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    data = load_panels(args.workers)
    close = data["close"]
    print("panels", close.shape, close.index.min(), close.index.max(), flush=True)
    signal = close.index[close.index <= SIGNAL][-1]
    codes = close.columns
    amount20 = data["amount"].rolling(20, min_periods=15).mean().loc[signal]
    hist_count = close.notna().rolling(252, min_periods=120).sum().loc[signal]
    eligible = ((close.loc[signal] >= 1) & (data["open"].loc[signal] > 0) &
                (amount20 >= 20_000_000) & (hist_count >= 120))
    print("signal", signal, "eligible", int(eligible.sum()), flush=True)

    rows = {"code": codes, "eligible": eligible.reindex(codes).fillna(False).to_numpy()}
    # Simple size/liquidity/ownership features not in the previous nine.
    cap = data["market_cap_proxy"]
    shares = data["outstanding_share"]
    turnover = data["turnover"]
    amount = data["amount"]
    volume = data["volume"]
    returns = close.pct_change(fill_method=None).where(close.notna())
    extra = {
        "size_log_cap": -np.log(cap.replace(0, np.nan)),  # high = smaller
        "shares_log": -np.log(shares.replace(0, np.nan)),
        "price_level": close,
        "turnover20_low": -turnover.rolling(20, min_periods=15).mean(),
        "turnover5": turnover.rolling(5, min_periods=4).mean(),
        "turnover60": turnover.rolling(60, min_periods=40).mean(),
        "turnover_ratio_5_60": turnover.rolling(5, min_periods=4).mean() /
                                turnover.rolling(60, min_periods=40).mean().replace(0, np.nan),
        "amount_log20": -np.log(amount20.replace(0, np.nan)),
        "amount_ratio_5_60": amount.rolling(5, min_periods=4).mean() /
                              amount.rolling(60, min_periods=40).mean().replace(0, np.nan),
        "volume_ratio_5_60": volume.rolling(5, min_periods=4).mean() /
                              volume.rolling(60, min_periods=40).mean().replace(0, np.nan),
        "close_to_ma20": close / close.rolling(20, min_periods=15).mean() - 1,
        "close_to_ma60": close / close.rolling(60, min_periods=40).mean() - 1,
        "close_to_high120": close / data["high"].rolling(120, min_periods=80).max() - 1,
        "close_to_low120": close / data["low"].rolling(120, min_periods=80).min() - 1,
        "return_skew60": returns.rolling(60, min_periods=40).skew(),
        "return_kurt20": returns.rolling(20, min_periods=15).kurt(),
        "up_day_ratio20": (returns > 0).rolling(20, min_periods=15).mean(),
        "limit_up_proxy20": (returns >= 0.095).rolling(20, min_periods=15).sum(),
        "limit_down_proxy20": (returns <= -0.095).rolling(20, min_periods=15).sum(),
        "amount_hhi20": (amount ** 2).rolling(20, min_periods=15).sum() /
                         amount.rolling(20, min_periods=15).sum().replace(0, np.nan) ** 2,
        "vwap_gap20": close / ((amount / volume.replace(0, np.nan)).rolling(20, min_periods=15).mean()) - 1,
        "listing_age_days": data["listing_age_days"],
    }
    factor_values = {}
    for name, panel in extra.items():
        factor_values[name] = panel.loc[signal] if isinstance(panel, pd.DataFrame) else panel

    errors = {}
    for i, (name, panel) in enumerate(iter_a_share_factors(data, strict=False, errors=errors), 1):
        factor_values[name] = panel.loc[signal]
        if i % 10 == 0:
            print("ashare", i, flush=True)
    try:
        jkp_names = sorted(LOCAL_PRICE_VOLUME)
        jkp = compute_jkp_local(data, names=jkp_names)
        for name, panel in jkp.items():
            factor_values["jkp_" + name] = panel.loc[signal]
        print("jkp", len(jkp), flush=True)
    except Exception as exc:
        print("JKP batch error", exc, flush=True)

    frame = pd.DataFrame(factor_values, index=codes)
    frame.index.name = "code"
    frame["eligible"] = eligible
    frame["name_current_not_pit"] = ""
    scan_path = OUT.parent / "three_month_double/stock_local_scan.csv"
    if scan_path.exists():
        names = pd.read_csv(scan_path, dtype={"code": str}).set_index("code")["name_current_not_pit"]
        frame["name_current_not_pit"] = names.reindex(codes)
    frame.to_csv(OUT / "signal_factor_values.csv", encoding="utf-8-sig")
    meta = {"signal": str(signal.date()), "codes": len(codes), "eligible": int(eligible.sum()),
            "factors": len(factor_values), "errors": errors,
            "elapsed_seconds": time.time() - started,
            "warnings": ["market_cap_proxy=close*outstanding_share; likely float shares, not total market cap",
                         "local unadjusted prices; corporate actions not fully audited",
                         "current names only for display; no PIT ST/fundamentals/concepts"]}
    (OUT / "signal_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False)[:2000], flush=True)

    # Champion percentile report: percentile among eligible stocks, high=largest raw value.
    ranks = frame.loc[frame.eligible].rank(pct=True, method="average")
    pct_rows = []
    for code in DOUBLES:
        if code not in frame.index:
            continue
        for name in factor_values:
            pct_rows.append({"code": code, "factor": name, "value": frame.loc[code, name],
                             "percentile": ranks.loc[code, name] if code in ranks.index else np.nan})
    pd.DataFrame(pct_rows).to_csv(OUT / "doubles_factor_percentiles.csv", index=False,
                                  encoding="utf-8-sig")
    print("[done]", OUT, flush=True)


if __name__ == "__main__":
    main()
