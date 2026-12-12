"""Fast transparent classic factors at the signal date (Alpha158 equivalents)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
SIGNAL = pd.Timestamp("2026-09-10")


def main():
    data = pd.read_pickle(OUT / "signal_panels.pkl")
    close, open_, high, low, volume, amount = (data[k] for k in
        ("close", "open", "high", "low", "volume", "amount"))
    signal = close.index[close.index <= SIGNAL][-1]
    prev = close.shift(1)
    ret = close.pct_change(fill_method=None).where(close.notna())
    vwap = amount / volume.replace(0, np.nan)
    features = {}
    for w in (5, 10, 20, 30, 60):
        features[f"roc{w}"] = close / close.shift(w) - 1
        features[f"ma_gap{w}"] = close / close.rolling(w, min_periods=max(5, w // 2)).mean() - 1
        features[f"std{w}"] = ret.rolling(w, min_periods=max(5, w // 2)).std()
        features[f"max{w}"] = close / close.rolling(w, min_periods=max(5, w // 2)).max() - 1
        features[f"min{w}"] = close / close.rolling(w, min_periods=max(5, w // 2)).min() - 1
        hh = high.rolling(w, min_periods=max(5, w // 2)).max()
        ll = low.rolling(w, min_periods=max(5, w // 2)).min()
        features[f"rsv{w}"] = (close - ll) / (hh - ll).replace(0, np.nan)
        features[f"corr_price_volume{w}"] = close.rolling(w, min_periods=max(5, w // 2)).corr(volume)
        features[f"corr_close_amount{w}"] = close.rolling(w, min_periods=max(5, w // 2)).corr(amount)
        up = ret.clip(lower=0).rolling(w, min_periods=max(5, w // 2)).sum()
        down = (-ret.clip(upper=0)).rolling(w, min_periods=max(5, w // 2)).sum()
        features[f"rsi_proxy{w}"] = up / (up + down).replace(0, np.nan)
        features[f"volume_std{w}"] = volume.rolling(w, min_periods=max(5, w // 2)).std() / \
                                      volume.rolling(w, min_periods=max(5, w // 2)).mean().replace(0, np.nan)
    features.update({
        "kmid": (close - open_) / open_.replace(0, np.nan),
        "klen": (high - low) / open_.replace(0, np.nan),
        "kup": (high - np.maximum(open_, close)) / open_.replace(0, np.nan),
        "klow": (np.minimum(open_, close) - low) / open_.replace(0, np.nan),
        "vwap_gap": close / vwap - 1,
        "amount_per_volume": vwap,
        "overnight_gap": open_ / prev - 1,
        "intraday_return": close / open_ - 1,
    })
    rows = {name: panel.loc[signal] for name, panel in features.items()}
    frame = pd.DataFrame(rows)
    frame.index.name = "code"
    frame.to_csv(OUT / "classic_signal.csv", encoding="utf-8-sig")
    base_path = OUT / "signal_factor_values.csv"
    base = pd.read_csv(base_path, dtype={"code": str}).set_index("code")
    combined = base.join(frame, how="left")
    combined.to_csv(OUT / "signal_factor_values_all.csv", encoding="utf-8-sig")
    print("classic", frame.shape, "combined", combined.shape)


if __name__ == "__main__":
    main()
