from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import MissingInputsError

SOURCE_URL = "https://github.com/bkelly-lab/jkp-data"
DIRECTIONS_URL = f"{SOURCE_URL}/blob/main/src/jkp/data/resources/themes/superseded_themes/v0/factor_directions.csv"
CLUSTERS_URL = f"{SOURCE_URL}/blob/main/src/jkp/data/resources/themes/superseded_themes/v0/cluster_labels.csv"
TEMP_SOURCE = Path(__file__).resolve().parents[3] / "catalog" / "source_jkp_v0_directions.csv"
TEMP_CLUSTERS = Path(__file__).resolve().parents[3] / "catalog" / "source_jkp_v0_clusters.csv"

LOCAL_PRICE_VOLUME = {
    "ret_1_0", "ret_12_1", "ret_12_7", "ret_3_1", "ret_6_1", "ret_60_12", "ret_9_1",
    "prc", "prc_highprc_252d", "rvol_21d", "rmax1_21d", "rmax5_21d", "rmax5_rvol_21d",
    "ami_126d", "dolvol_126d", "dolvol_var_126d", "turnover_126d", "turnover_var_126d",
    "zero_trades_21d", "zero_trades_126d", "zero_trades_252d",
}
FUNDAMENTAL_FORMULAS = {
    "be_me": ("book_equity", "market_equity", "book_equity / market_equity"),
    "at_me": ("assets", "market_equity", "assets / market_equity"),
    "sale_me": ("sales", "market_equity", "sales / market_equity"),
    "ni_be": ("net_income", "book_equity", "net_income / book_equity"),
    "ocf_at": ("operating_cash_flow", "assets", "operating_cash_flow / assets"),
    "gp_at": ("gross_profit", "assets", "gross_profit / assets"),
    "debt_me": ("total_debt", "market_equity", "total_debt / market_equity"),
    "cash_at": ("cash_and_equivalents", "assets", "cash / assets"),
    "cop_at": ("cash_operating_profit", "assets", "cash operating profit / assets"),
    "ebit_sale": ("ebit", "sales", "EBIT / sales"),
}


def _load_source(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    raise FileNotFoundError(f"missing fixed JKP source table: {path}")


def _required_input(name: str) -> tuple[str, ...]:
    if name in LOCAL_PRICE_VOLUME:
        if name.startswith("turnover"):
            return ("close", "volume", "amount", "turnover_or_outstanding_shares")
        if name.startswith(("ami", "dolvol")):
            return ("close", "volume", "amount")
        return ("close", "high", "volume")
    if name in FUNDAMENTAL_FORMULAS:
        numerator, denominator, _ = FUNDAMENTAL_FORMULAS[name]
        return (numerator, denominator, "point_in_time_flag")
    if any(token in name for token in ("analyst", "niq_su", "saleq_su", "earnings_variability", "ni_ar1", "ni_inc8q")):
        return ("compustat_quarterly_or_ibes", "point_in_time_flag")
    if any(token in name for token in ("beta", "ivol", "iskew", "rskew", "coskew", "corr_", "resff3")):
        return ("close", "market_factor_and_risk_factors")
    if any(token in name for token in ("seas_",)):
        return ("month_end_close_history_5y",)
    if name == "market_equity":
        return ("close", "shares_outstanding")
    if name == "age":
        return ("first_trading_date",)
    if name == "prc_highprc_252d":
        return ("close", "high")
    return ("jkp_wrds_characteristics_table", "point_in_time_flag")


def jkp_catalog() -> pd.DataFrame:
    directions = _load_source(TEMP_SOURCE)
    clusters = _load_source(TEMP_CLUSTERS)
    frame = directions.merge(clusters, on="characteristic", how="left", validate="one_to_one")
    if len(frame) != 153 or frame["characteristic"].nunique() != 153:
        raise ValueError(f"expected 153 JKP v0 characteristics, got {len(frame)}")
    rows = []
    for _, row in frame.iterrows():
        name = row["characteristic"]
        required = _required_input(name)
        if name in LOCAL_PRICE_VOLUME:
            status = "implemented_daily_approximation"
            notes = "Daily pandas research approximation; official JKP uses monthly equity universe and exact lag conventions"
            missing = ""
        elif name in FUNDAMENTAL_FORMULAS:
            status = "adapter_ready"
            notes = "Input adapter implemented; announcement-date/PIT flag and licensed fundamentals required"
            missing = ",".join(required)
        else:
            status = "blocked_data"
            notes = "Requires licensed WRDS/Compustat/IBES or additional risk/industry inputs; no proxy value fabricated"
            missing = ",".join(required)
        rows.append({
            "name": name, "theme": row.get("cluster", ""), "subtheme": "",
            "factor_sign": int(row["direction"]), "source": "JKP v0 / Jensen-Kelly-Pedersen",
            "formula": FUNDAMENTAL_FORMULAS.get(name, ("", "", ""))[2],
            "required_inputs": ",".join(required), "frequency": "daily_or_monthly",
            "direction": int(row["direction"]), "status": status,
            "definition_url": DIRECTIONS_URL, "missing_inputs": missing, "notes": notes,
        })
    return pd.DataFrame(rows)


def _returns(data):
    return data["close"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def compute_jkp_local(data: dict[str, pd.DataFrame], names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    selected = names or sorted(LOCAL_PRICE_VOLUME)
    missing_fields = [field for field in ("close", "high", "volume", "amount") if field in {"close", "high", "volume", "amount"} and field not in data]
    if missing_fields:
        raise MissingInputsError("jkp", missing_fields)
    close, high, volume = data["close"], data["high"], data["volume"]
    amount = data.get("amount", close * volume)
    ret = _returns(data)
    result = {}
    for name in selected:
        if name not in LOCAL_PRICE_VOLUME:
            raise NotImplementedError(f"{name} is not a local OHLCV feature")
        if name == "ret_1_0": value = close.pct_change(21, fill_method=None)
        elif name == "ret_12_1": value = close.shift(21) / close.shift(252) - 1
        elif name == "ret_12_7": value = close.shift(147) / close.shift(252) - 1
        elif name == "ret_6_1": value = close.shift(21) / close.shift(126) - 1
        elif name == "ret_3_1": value = close.shift(21) / close.shift(63) - 1
        elif name == "ret_9_1": value = close.shift(21) / close.shift(189) - 1
        elif name == "ret_60_12": value = close.shift(252) / close.shift(1260) - 1
        elif name == "prc": value = close
        elif name == "prc_highprc_252d": value = close / high.rolling(252, min_periods=126).max()
        elif name == "rvol_21d": value = ret.rolling(21, min_periods=15).std()
        elif name == "rmax1_21d": value = ret.rolling(21, min_periods=15).max()
        elif name == "rmax5_21d":
            value = ret.rolling(21, min_periods=15).apply(lambda x: np.sort(x[np.isfinite(x)])[-5:].mean() if np.isfinite(x).sum() >= 5 else np.nan, raw=True)
        elif name == "rmax5_rvol_21d":
            rmax5 = ret.rolling(21, min_periods=15).apply(lambda x: np.sort(x[np.isfinite(x)])[-5:].mean() if np.isfinite(x).sum() >= 5 else np.nan, raw=True)
            value = rmax5 / ret.rolling(252, min_periods=126).std()
        elif name == "ami_126d": value = (ret.abs() / amount.replace(0, np.nan)).rolling(126, min_periods=80).mean()
        elif name == "dolvol_126d": value = np.log(amount.replace(0, np.nan)).rolling(126, min_periods=80).mean()
        elif name == "dolvol_var_126d": value = np.log(amount.replace(0, np.nan)).rolling(126, min_periods=80).std()
        elif name == "turnover_126d":
            turnover = data.get("turnover")
            if turnover is None:
                if "outstanding_share" not in data:
                    raise MissingInputsError(name, ["turnover_or_outstanding_share"])
                turnover = volume / data["outstanding_share"].replace(0, np.nan)
            value = turnover.rolling(126, min_periods=80).mean()
        elif name == "turnover_var_126d":
            turnover = data.get("turnover")
            if turnover is None:
                if "outstanding_share" not in data:
                    raise MissingInputsError(name, ["turnover_or_outstanding_share"])
                turnover = volume / data["outstanding_share"].replace(0, np.nan)
            value = turnover.rolling(126, min_periods=80).std()
        elif name.startswith("zero_trades_"):
            window = int(name.split("_")[-1][:-1])
            value = volume.eq(0).rolling(window, min_periods=max(20, window // 2)).mean()
        else:
            raise NotImplementedError(name)
        result[name] = value.replace([np.inf, -np.inf], np.nan)
    return result


def compute_fundamental_adapter(name: str, inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if name not in FUNDAMENTAL_FORMULAS:
        raise NotImplementedError(f"no fundamental adapter for {name}")
    numerator, denominator, _ = FUNDAMENTAL_FORMULAS[name]
    missing = [field for field in (numerator, denominator) if field not in inputs]
    if missing:
        raise MissingInputsError(name, missing)
    if "point_in_time_flag" not in inputs:
        raise MissingInputsError(name, ["point_in_time_flag (explicit announcement-date validation required)"])
    if not inputs["point_in_time_flag"].all().all():
        raise ValueError("fundamental inputs contain non-point-in-time rows")
    return inputs[numerator] / inputs[denominator].replace(0, np.nan)


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "catalog" / "jkp_153.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = jkp_catalog()
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target
