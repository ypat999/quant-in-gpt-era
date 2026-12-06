from __future__ import annotations

import inspect
import re
from pathlib import Path

import pandas as pd

from .base import MissingInputsError
from .expression import Input, evaluate, function_names, load_definitions
from .alpha101_extra import (
    EXTRA_NAMES,
    PAPER_FORMULAS,
    PAPER_PDF_URL,
    compute_extra,
    required_inputs as extra_required_inputs,
)

SOURCE_URL = "https://github.com/Menooker/KunQuant/blob/main/KunQuant/predefined/Alpha101.py"
PAPER_URL = "https://arxiv.org/abs/1601.00991"
REQUIRED = ("open", "high", "low", "close", "volume", "amount")
CAP_INPUTS = {"alpha056": "market_cap or cap; any consistent currency/unit"}

_NS = load_definitions("Alpha101.py")
_NAMES = set(function_names(_NS))
_EXTRA_NAMES = set(EXTRA_NAMES)
_ALL_NAMES = _NAMES | _EXTRA_NAMES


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
        if name in _EXTRA_NAMES:
            status = "implemented_pandas"
            formula = PAPER_FORMULAS[name]
            required = extra_required_inputs(name)
            notes = (
                "Original arXiv:1601.00991v2 Appendix A formula; independent pandas implementation; "
                "non-integer windows floor(d); advN=rolling mean(amount,N); "
                "indneutralize=same-day within-group demean; missing labels=UNKNOWN"
            )
            if name == "alpha056":
                notes += "; cap unit/currency arbitrary but consistent; only cross-sectional rank is used"
            else:
                notes += "; explicit level preferred; generic industry is a disclosed coarse proxy for missing sector/subindustry"
            definition_url = PAPER_PDF_URL
            source = "WorldQuant 101 Formulaic Alphas / arXiv:1601.00991v2"
        elif name in _NAMES:
            status = "implemented_pandas"
            formula = f"KunQuant:{name}"
            required = REQUIRED
            notes = "KunQuant Apache-2.0 expression interpreted locally"
            definition_url = SOURCE_URL
            source = "WorldQuant 101 Formulaic Alphas / KunQuant"
        else:
            status = "blocked_definition"
            formula = ""
            required = REQUIRED
            notes = "No verified local expression"
            definition_url = PAPER_URL
            source = "WorldQuant 101 Formulaic Alphas"
        rows.append({
            "name": name, "source": source,
            "formula": formula,
            "required_inputs": ",".join(required), "frequency": "daily",
            "direction": 1, "status": status, "theme": "WorldQuant Alpha101",
            "definition_url": definition_url,
            "notes": notes,
        })
    return pd.DataFrame(rows)


def compute_alpha101(data: dict[str, pd.DataFrame], only_implemented: bool = True,
                     names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    # Preserve the original expression path for all 82 KunQuant factors.  Extra
    # inputs such as industry/cap pass through unchanged for the pandas block.
    data = prepare_inputs(data)
    data["returns"] = data["close"] / data["close"].shift(1) - 1
    obj = _all_data()
    explicit_selection = bool(names)
    selected = names or sorted(_ALL_NAMES)
    result = {}
    for name in selected:
        if name in _EXTRA_NAMES:
            # Explicitly requested extra factors report missing cap/industry.
            # The default full-library call skips only those unavailable because
            # of absent optional data, matching only_implemented=True semantics.
            try:
                result[name] = compute_extra(name, data)
            except MissingInputsError:
                if explicit_selection or not only_implemented:
                    raise
                continue
            continue
        if name not in _NAMES:
            if only_implemented:
                continue
            raise MissingInputsError(name, ["verified original formula"])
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
