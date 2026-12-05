from __future__ import annotations

from pathlib import Path

import pandas as pd

from .expression import Input, evaluate, load_definitions

SOURCE_URL = "https://github.com/Menooker/KunQuant/blob/main/KunQuant/predefined/Alpha158.py"
DEFAULT_WINDOWS = [5, 10, 20, 30, 60]
_NS = load_definitions("Alpha158.py")


def default_config() -> dict:
    return {
        "kbar": {},
        "price": {"windows": list(range(5))},
        "volume": {"windows": list(range(5))},
        "rolling": {"windows": DEFAULT_WINDOWS},
    }


def prepare_inputs(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    prepared = dict(data)
    prepared["amount"] = data.get("amount", data["close"] * data["volume"])
    prepared["vwap"] = data.get("vwap", prepared["amount"] / data["volume"].replace(0, pd.NA))
    return prepared


def _build_nodes(config: dict | None = None):
    config = config or default_config()
    obj = _NS["AllData"](
        open=Input("open"), close=Input("close"), high=Input("high"), low=Input("low"),
        volume=Input("volume"), amount=Input("amount"), vwap=Input("vwap"),
    )
    fields, names = obj.build(config)
    # Upstream returns (expressions, names).
    return list(zip(fields, names))


def alpha158_catalog(config: dict | None = None) -> pd.DataFrame:
    pairs = _build_nodes(config)
    rows = []
    for node, name in pairs:
        category = "kbar"
        window = ""
        if name.startswith(("OPEN", "HIGH", "LOW")):
            category, window = "price_lag", name[-1]
        elif name.startswith("VOLUME"):
            category, window = "volume_lag", name.replace("VOLUME", "")
        else:
            parts = name.rsplit("0", 1)
            matched = False
            for w in DEFAULT_WINDOWS:
                if name.endswith(str(w)):
                    category = name[:-len(str(w))]
                    window = str(w)
                    matched = True
                    break
            if not matched:
                category = name
        rows.append({
            "name": name, "source": "Qlib Alpha158 / KunQuant",
            "formula": f"AllData.build:{name}", "required_inputs": "open,high,low,close,volume,amount",
            "frequency": "daily", "direction": 1, "status": "implemented_pandas",
            "theme": f"Alpha158:{category}", "definition_url": SOURCE_URL,
            "notes": "Default complete Qlib-style config; historical name Alpha158 does not equal output count",
            "category": category, "window": window,
        })
    return pd.DataFrame(rows)


def compute_alpha158(data: dict[str, pd.DataFrame], config: dict | None = None,
                     names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    data = prepare_inputs(data)
    pairs = _build_nodes(config)
    if names is not None:
        wanted = set(names)
        pairs = [(node, name) for node, name in pairs if name in wanted]
    index, columns = data["close"].index, data["close"].columns
    result = {}
    for node, name in pairs:
        result[name] = evaluate(node, data, index, columns)
    return result


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "catalog" / "alpha158.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = alpha158_catalog()
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target
