"""Run a real local-data example for 151 section 3.1 Price-Momentum."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.backtest import LongOnlyBacktest, compute_metrics
from quant_lab.config import Settings
from quant_lab.data.panels import load_panel
from quant_lab.pipeline import read_code_list
from quant_lab.strategies.library_151 import momentum_signal


def main() -> int:
    settings = Settings.load()
    codes = read_code_list(ROOT / "hs300_stocks.txt", 30)
    data = load_panel(settings.data.dir, codes, start="2024-01-01", end="2025-12-31")
    close = data["close"]
    signal = momentum_signal(close, 20)
    result = LongOnlyBacktest(settings.backtest, n_stocks=5, rebalance_period=10, min_names=2).run(
        signal, data["open"], close,
    )
    out = ROOT / "artifacts" / "strategy_3_1_momentum"
    out.mkdir(parents=True, exist_ok=True)
    result["equity"].to_csv(out / "equity.csv", encoding="utf-8-sig")
    result["trades"].to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    metrics = compute_metrics(result["equity"])
    metadata = {
        "source": "151 Trading Strategies section 3.1 Price-Momentum",
        "status": "verified_real_data",
        "data_range": [str(close.index.min().date()), str(close.index.max().date())],
        "codes": int(close.shape[1]), "signal": "20-trading-day price momentum",
        "execution": "next trading day open; long-only top 5; 10-day signal sampling",
        "metrics": metrics,
        "limitations": ["current HS300 constituents: survivorship bias", "no limit-up/down queue model"],
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
