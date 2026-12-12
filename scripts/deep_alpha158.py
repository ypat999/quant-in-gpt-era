"""Compute selected Alpha158/Alpha101 factors at the 2026-09-10 cross-section."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.factors.alpha158 import compute_alpha158  # noqa: E402
from quant_lab.factors.alpha101 import compute_alpha101  # noqa: E402

OUT = ROOT / "artifacts/deep_factor_discovery"
SIGNAL = pd.Timestamp("2026-09-10")


def main():
    data = pd.read_pickle(OUT / "signal_panels.pkl")
    signal = data["close"].index[data["close"].index <= SIGNAL][-1]
    base = pd.read_csv(OUT / "signal_factor_values.csv", dtype={"code": str}).set_index("code")
    eligible = base.eligible
    values = {}
    started = time.time()
    # A broad but interpretable set spanning price trends, volatility, volume
    # and correlation.  Alpha158's batch evaluator shares expression nodes.
    alpha158_names = [
        "KMID", "KLEN", "KMID2", "KUP", "KLOW", "KSFT", "KSFT2", "VWAP0",
        "ROC5", "ROC20", "ROC60", "MA20", "MA60", "STD20", "STD60",
        "RSQR20", "RESI20", "MAX20", "MIN20", "QTLU20", "QTLD20",
        "RSV20", "IMAX20", "IMIN20", "CORR20", "CORD20",
        "CNTP20", "CNTN20", "CNTD20", "SUMP20", "SUMN20", "SUMD20",
        "VMA20", "VSTD20", "WVMA20", "VSUMP20", "VSUMN20", "VSUMD20",
    ]
    try:
        factors = compute_alpha158(data, names=alpha158_names)
        for name, panel in factors.items():
            values["a158_" + name] = panel.loc[signal]
        print("alpha158", len(factors), "elapsed", time.time() - started, flush=True)
    except Exception as exc:
        print("alpha158 error", type(exc).__name__, exc, flush=True)

    # A small representative Alpha101 set; the 50 A-share factors already
    # cover many related reversal/volume mechanisms.
    alpha101_names = ["alpha001", "alpha003", "alpha006", "alpha008", "alpha012",
                      "alpha026", "alpha038", "alpha041", "alpha053", "alpha060"]
    try:
        factors = compute_alpha101(data, names=alpha101_names, only_implemented=True)
        for name, panel in factors.items():
            values[name] = panel.loc[signal]
        print("alpha101", len(factors), "elapsed", time.time() - started, flush=True)
    except Exception as exc:
        print("alpha101 error", type(exc).__name__, exc, flush=True)

    extra = pd.DataFrame(values)
    extra.index.name = "code"
    extra.to_csv(OUT / "alpha101_158_signal.csv", encoding="utf-8-sig")
    combined = base.join(extra, how="left")
    combined.to_csv(OUT / "signal_factor_values_all.csv", encoding="utf-8-sig")
    print("saved", extra.shape, "combined", combined.shape, flush=True)


if __name__ == "__main__":
    main()
