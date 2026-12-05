from __future__ import annotations

import inspect
import re
from pathlib import Path

import pandas as pd

from .base import FactorSpec, MissingInputsError
from .expression import Input, evaluate, function_names, load_definitions

SOURCE_URL = "https://github.com/Menooker/KunQuant/blob/main/KunQuant/predefined/Alpha101.py"
PAPER_URL = "https://arxiv.org/abs/1601.00991"
REQUIRED = ("open", "high", "low", "close", "volume", "amount")
CAP_INPUTS = {"alpha029": "cap/adv fields require review", "alpha058": "cap", "alpha059": "cap"}

_NS = load_definitions("Alpha101.py")
_NAMES = set(function_names(_NS))


def prepare_inputs(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    prepared = dict(data)
    close = data["close"]
    volume = data["volume"]
    amount = data.get("amount", volume * close)
    prepared["amount"] = amount
    prepared["vwap"] = data.get("vwap", amount / volume.replace(0, pd.NA))
    return prepared


def _all_data():
    class AllData:
        pass

    obj = AllData()
    obj.open = Input("open")
    obj.high = Input("high")
    obj.low = Input("low")
    obj.close = Input("close")
    obj.volume = Input("volume")
    obj.amount = Input("amount")
    obj.vwap = Input("vwap")
    obj.returns = Input("returns")
    return obj


def alpha101_catalog() -> pd.DataFrame:
    rows = []
    for number in range(1, 102):
        name = f"alpha{number:03d}"
        implemented = name in _NAMES
        status = "implemented_pandas" if implemented else "blocked_definition"
        notes = "KunQuant Apache-2.0 expression interpreted locally" if implemented else ""
        if not implemented:
            missing = {
                "alpha048": "industry/subindustry classification and exact formula",
                "alpha056": "market cap and exact formula",
                "alpha058": "market cap / industry and exact formula",
                "alpha059": "industry and exact formula",
                "alpha063": "industry classification and exact formula",
                "alpha067": "sector classification and exact formula",
                "alpha069": "industry classification and exact formula",
                "alpha070": "industry classification and exact formula",
                "alpha076": "industry classification and exact formula",
                "alpha079": "industry classification and exact formula",
                "alpha080": "industry classification and exact formula",
                "alpha082": "industry classification and exact formula",
                "alpha087": "market cap / industry and exact formula",
                "alpha089": "industry classification and exact formula",
                "alpha090": "industry classification and exact formula",
                "alpha091": "industry classification and exact formula",
                "alpha093": "industry classification and exact formula",
                "alpha097": "industry classification and exact formula",
                "alpha100": "industry classification and exact formula",
            }.get(name, "original formula and additional inputs")
            notes = f"No upstream function in fixed KunQuant file; missing/verification: {missing}"
        rows.append({
            "name": name, "source": "WorldQuant 101 Formulaic Alphas / KunQuant",
            "formula": f"KunQuant:{name}" if implemented else "",
            "required_inputs": ",".join(REQUIRED), "frequency": "daily",
            "direction": 1, "status": status, "theme": "WorldQuant Alpha101",
            "definition_url": SOURCE_URL if implemented else PAPER_URL,
            "notes": notes,
        })
    return pd.DataFrame(rows)


def compute_alpha101(data: dict[str, pd.DataFrame], only_implemented: bool = True,
                     names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    data = prepare_inputs(data)
    data["returns"] = data["close"] / data["close"].shift(1) - 1
    obj = _all_data()
    selected = names or sorted(_NAMES)
    result = {}
    for name in selected:
        if name not in _NAMES:
            if only_implemented:
                continue
            raise MissingInputsError(name, ["verified original formula", "industry/cap fields where applicable"])
        try:
            expression = _NS[name](obj)
            result[name] = evaluate(expression, data, data["close"].index, data["close"].columns)
        except NotImplementedError as exc:
            if only_implemented:
                continue
            raise NotImplementedError(f"{name}: {exc}") from exc
    return result


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "catalog" / "alpha101.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = alpha101_catalog()
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target
