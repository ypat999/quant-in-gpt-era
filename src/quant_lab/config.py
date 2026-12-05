from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataSettings:
    dir: Path = Path(os.getenv("QUANT_LAB_DATA_DIR", "D:/work/quant/stock_data/csv"))
    encoding: str = "utf-8-sig"
    max_attempts: int = 3
    request_interval_seconds: float = 0.2
    finance_cache_days: int = 150
    failure_marker_days: int = 7
    allow_eastmoney: bool = False
    yahoo_fallback: bool = True


@dataclass
class BacktestSettings:
    initial_cash: float = 1_000_000.0
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slippage_bps: float = 5.0
    lot_size: int = 100
    execution_price: str = "open"
    t_plus_one: bool = True


@dataclass
class Settings:
    data: DataSettings = field(default_factory=DataSettings)
    backtest: BacktestSettings = field(default_factory=BacktestSettings)
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    project_root: Path = PROJECT_ROOT

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "Settings":
        path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "default.yaml"
        raw: dict[str, Any] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle) or {}
        data_raw = dict(raw.get("data", {}))
        backtest_raw = dict(raw.get("backtest", {}))
        if os.getenv("QUANT_LAB_DATA_DIR"):
            data_raw["dir"] = os.environ["QUANT_LAB_DATA_DIR"]
        data = DataSettings(**{**_fields(DataSettings), **data_raw})
        data.dir = Path(data.dir).expanduser()
        backtest = BacktestSettings(**{**_fields(BacktestSettings), **backtest_raw})
        artifact_raw = raw.get("artifacts", {}).get("dir", "artifacts")
        artifacts = Path(artifact_raw)
        if not artifacts.is_absolute():
            artifacts = PROJECT_ROOT / artifacts
        return cls(data=data, backtest=backtest, artifacts_dir=artifacts)


def _fields(cls: type) -> dict[str, Any]:
    import dataclasses

    return {item.name: getattr(cls(), item.name) for item in dataclasses.fields(cls)}
