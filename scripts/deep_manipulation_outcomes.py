"""Future path outcomes and earlier-date checks for manipulation traces.

Daily files are read independently of the truncated signal panel so that the
post-09/10 future is available.  Max future close/high is a path statistic, not
an executable exit assumption.
"""
from __future__ import annotations

import importlib.util
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
DATA = Path(r"D:\work\quant\stock_data\csv")
SPEC = importlib.util.spec_from_file_location("mt", ROOT / "scripts/deep_manipulation_traces.py")
mt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mt)
CHAMPIONS = set(mt.CHAMPIONS)


def read_daily(code):
    path = DATA / f"daily_{code}.csv"
    if not path.exists():
        return code, pd.DataFrame()
    try:
        frame = pd.read_csv(path, usecols=["date", "open", "high", "low", "close"], encoding="utf-8-sig")
        frame["date"] = pd.to_datetime(frame.date.astype(str).str.slice(0, 10), errors="coerce")
        frame = frame.dropna(subset=["date"])
        frame = frame[(frame.date >= "2025-12-01") & (frame.date <= "2026-12-10")]
        frame = frame[frame.date.dt.weekday < 5]
        for col in ("open", "high", "low", "close"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.drop_duplicates("date", keep="last").sort_values("date")
        return code, frame
    except Exception:
        return code, pd.DataFrame()


def load_daily(codes):
    result = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(read_daily, c) for c in codes]
        for future in as_completed(futures):
            code, frame = future.result()
            if not frame.empty:
                result[code] = frame
    counts = pd.concat([f[["date"]] for f in result.values()]).value_counts()
    market_dates = sorted(pd.Timestamp(d) for (d,), n in counts.items() if n >= 1000)
    return result, pd.DatetimeIndex(market_dates)


def path_labels(daily, calendar, codes, signal_date):
    signal_date = pd.Timestamp(signal_date)
    pos = calendar.get_indexer([signal_date])[0]
    if pos < 0 or pos + 1 >= len(calendar):
        return pd.DataFrame()
    entry_date = calendar[pos + 1]
    rows = []
    for code in codes:
        frame = daily.get(code)
        if frame is None:
            continue
        entry_rows = frame[frame.date == entry_date]
        if entry_rows.empty:
            continue
        entry = float(entry_rows.iloc[0].open)
        if not np.isfinite(entry) or entry <= 0:
            continue
        after = frame[frame.date >= entry_date]
        if after.empty:
            continue
        row = {"code": code, "entry_date": str(entry_date.date()), "entry_open": entry}
        for horizon in (5, 20, 40, 60):
            target_pos = pos + 1 + horizon
            if target_pos >= len(calendar):
                continue
            target_date = calendar[target_pos]
            window = after[after.date <= target_date]
            if window.empty:
                continue
            # Require a bar within five sessions of target; otherwise label is
            # stale and remains missing rather than pretending an exit.
            if (target_date - window.date.iloc[-1]).days > 10:
                continue
            hh = window.high.max()
            cc = window.close.max()
            last = window.iloc[-1]
            row[f"max_high_ret{horizon}"] = hh / entry - 1 if np.isfinite(hh) else np.nan
            row[f"max_close_ret{horizon}"] = cc / entry - 1 if np.isfinite(cc) else np.nan
            row[f"end_ret{horizon}"] = last.close / entry - 1 if np.isfinite(last.close) else np.nan
            row[f"stale_bar_days{horizon}"] = (target_date - last.date).days
        hh = after.high.max()
        cc = after.close.max()
        last = after.iloc[-1]
        row["max_high_ret_all"] = hh / entry - 1 if np.isfinite(hh) else np.nan
        row["max_close_ret_all"] = cc / entry - 1 if np.isfinite(cc) else np.nan
        row["end_ret_all"] = last.close / entry - 1 if np.isfinite(last.close) else np.nan
        row["last_date"] = str(last.date.date())
        rows.append(row)
    return pd.DataFrame(rows).set_index("code")


def evaluate_cross_section(signal, labels, date_label, horizon="all"):
    rows = []
    suffix = "_all" if horizon == "all" else str(horizon)
    ycols = [f"end_ret{suffix}", f"max_close_ret{suffix}", f"max_high_ret{suffix}"]
    for factor in signal:
        x = pd.to_numeric(signal[factor], errors="coerce")
        if x.notna().sum() < 300 or x.nunique() < 10:
            continue
        for direction in (1, -1):
            score = x * direction
            for n in (20, 50):
                valid = x.notna() & labels[f"end_ret{suffix}"].notna().reindex(x.index).fillna(False)
                top = score.where(valid).nlargest(n).index
                if len(top) < n:
                    continue
                row = {"signal": date_label, "factor": factor, "direction": direction, "top_n": n}
                for ycol in ycols:
                    y = labels[ycol].reindex(top)
                    row[ycol + "_mean"] = y.mean()
                    row[ycol + "_median"] = y.median()
                y = labels[f"max_close_ret{suffix}"].reindex(top)
                for threshold in (0.5, 1.0):
                    row[f"close_hit_{int(threshold * 100)}"] = int((y >= threshold).sum())
                row["champion_hits"] = sum(c in CHAMPIONS for c in top)
                row["champion_codes"] = ",".join(c for c in top if c in CHAMPIONS)
                row["codes"] = ",".join(top)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)].tolist()
    panels = pd.read_pickle(OUT / "signal_panels.pkl")
    signal_calendar = panels["close"].index
    daily, market_calendar = load_daily(codes)
    # Combine the trusted signal calendar and post-signal market dates.
    calendar = signal_calendar.union(market_calendar).sort_values()
    signal_date = signal_calendar[-1]
    signal = pd.read_csv(OUT / "manipulation_signal.csv", dtype={"code": str}).set_index("code")
    labels = path_labels(daily, calendar, codes, signal_date)
    labels.to_csv(OUT / "manipulation_future_paths.csv", encoding="utf-8-sig")
    result = evaluate_cross_section(signal, labels, str(signal_date.date()), "all")
    result40 = evaluate_cross_section(signal, labels, str(signal_date.date()), 40)
    result20 = evaluate_cross_section(signal, labels, str(signal_date.date()), 20)
    pd.concat([result, result40, result20]).to_csv(
        OUT / "manipulation_path_screen.csv", index=False, encoding="utf-8-sig")

    y = labels.max_close_ret_all
    base_stats = {"n": int(y.notna().sum()), "close_hit50": int((y >= .5).sum()),
                  "close_hit100": int((y >= 1).sum()),
                  "max_close_ret20_mean": labels.max_close_ret20.mean(),
                  "max_close_ret40_mean": labels.max_close_ret40.mean()}
    print("BASE", base_stats, flush=True)
    cols40 = ["factor", "direction", "top_n", "end_ret40_mean", "max_close_ret40_mean",
              "close_hit_50", "close_hit_100", "champion_hits", "champion_codes"]
    cols_all = ["factor", "direction", "top_n", "end_ret_all_mean", "max_close_ret_all_mean",
                "close_hit_50", "close_hit_100", "champion_hits", "champion_codes"]
    print("\nTOP FUTURE 40D MAX CLOSE")
    print(result40[result40.top_n == 50].nlargest(25, "max_close_ret40_mean")[cols40].to_string(index=False))
    print("\nTOP 50Pct+ CLOSE HIT RECALL (ALL PATH)")
    print(result.sort_values(["close_hit_50", "max_close_ret_all_mean"], ascending=False).head(25)[cols_all].to_string(index=False))

    hist = pd.read_csv(OUT / "external_reference_20260910.csv", dtype={"code": str})
    st_map = {}
    if len(hist):
        name_col = "name_historical_20260910" if "name_historical_20260910" in hist else hist.columns[-1]
        st_map = dict(zip(hist.code.str.zfill(6), hist[name_col].astype(str).str.upper().str.contains("ST")))
    all_regime = []
    for requested in ("2026-03-31", "2026-06-30", "2026-07-31"):
        sig_date = signal_calendar[signal_calendar <= requested][-1]
        ti = signal_calendar.get_loc(sig_date)
        rows = []
        for code in codes:
            arrays = {}
            for field in ("open", "high", "low", "close", "volume", "amount", "turnover"):
                if field in panels:
                    arrays[field] = panels[field][code].to_numpy(float)[:ti + 1]
            try:
                f = mt.compute_features(code, arrays, ti, bool(st_map.get(code, False)))
            except Exception:
                continue
            rows.append({"code": code, **f})
        sig = pd.DataFrame(rows).set_index("code")
        lab = path_labels(daily, calendar, sig.index, sig_date)
        res = evaluate_cross_section(sig, lab, str(sig_date.date()), 40)
        all_regime.append(res)
        print("earlier computed", sig_date.date(), len(sig), "labels", len(lab), flush=True)
    regime = pd.concat(all_regime, ignore_index=True)
    regime.to_csv(OUT / "manipulation_earlier_path_check.csv", index=False, encoding="utf-8-sig")
    summary = {"baseline": base_stats,
               "best_path40_top50": result40[result40.top_n == 50].nlargest(30, "max_close_ret40_mean").to_dict("records"),
               "best_close_hit50": result.nlargest(30, "close_hit_50").to_dict("records"),
               "note": "Max future close/high is ex-post path statistics, not executable peak exits. Threshold hits are not endpoint doubles. Earlier checks use fixed 40-session labels and no entry-limit filter yet."}
    (OUT / "manipulation_outcome_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
