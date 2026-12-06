"""Pandas implementations of the 19 Alpha101 formulas absent from KunQuant.

Formula references are Appendix A of *101 Formulaic Alphas*, arXiv:1601.00991v2:
https://arxiv.org/pdf/1601.00991v2

Conventions fixed by that appendix:

* non-integer windows are converted with ``floor(d)``;
* ``rank`` is the same average-tie, percentage cross-sectional rank used by the
  local KunQuant expression evaluator;
* ``advN`` is the mean *dollar* amount over N days;
* ``indneutralize(x, g)`` subtracts the same-day mean of x within each group.
  Explicit sector/industry/subindustry panels take precedence.  If only a generic
  ``industry`` panel exists, it is used as a disclosed coarse proxy for a missing
  level; this does not reconstruct a GICS/BICS hierarchy.  Missing labels form an
  explicit ``UNKNOWN`` group and are never encoded as numeric zero;
* ``cap`` accepts either ``market_cap`` or ``cap``.  Its currency/unit may be any
  consistent unit because Alpha056 only uses cross-sectional rank of
  ``returns * cap``; mixing currencies across stocks is not meaningful.

Only data available at the current and prior dates enter the rolling operations.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from .base import MissingInputsError

PAPER_PDF_URL = "https://arxiv.org/pdf/1601.00991v2"
EXTRA_NAMES = (
    "alpha048", "alpha056", "alpha058", "alpha059", "alpha063",
    "alpha067", "alpha069", "alpha070", "alpha076", "alpha079",
    "alpha080", "alpha082", "alpha087", "alpha089", "alpha090",
    "alpha091", "alpha093", "alpha097", "alpha100",
)

# Keep the printed paper expressions (including fractional windows) traceable.
PAPER_FORMULAS: dict[str, str] = {
    "alpha048": "(indneutralize(((correlation(delta(close, 1), delta(delay(close, 1), 1), 250) * delta(close, 1)) / close), IndClass.subindustry) / sum(((delta(close, 1) / delay(close, 1))^2), 250))",
    "alpha056": "(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))",
    "alpha058": "(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, 3.92795), 7.89291), 5.50322))",
    "alpha059": "(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4.25197), 16.2289), 8.19648))",
    "alpha063": "((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2.25164), 8.22237)) - rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37.2467), 13.557), 12.2883))) * -1)",
    "alpha067": "((rank((high - ts_min(high, 2.14593)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), IndNeutralize(adv20, IndClass.subindustry), 6.02936))) * -1)",
    "alpha069": "((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344))^Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4.92416), 9.0615)) * -1)",
    "alpha070": "((rank(delta(vwap, 1.29456))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), adv50, 17.8256), 17.9171)) * -1)",
    "alpha076": "(max(rank(decay_linear(delta(vwap, 1.24383), 11.8259)), Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low, IndClass.sector), adv81, 8.14941), 19.569), 17.1543), 19.383)) * -1)",
    "alpha079": "(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), 1.23438)) < rank(correlation(Ts_Rank(vwap, 3.60973), Ts_Rank(adv150, 9.18637), 14.6644)))",
    "alpha080": "((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), IndClass.industry), 4.04545)))^Ts_Rank(correlation(high, adv10, 5.11456), 5.53756)) * -1)",
    "alpha082": "(min(rank(decay_linear(delta(open, 1.46063), 14.8717)), Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector), ((open * 0.634196) + (open * (1 - 0.634196))), 17.4842), 6.92131), 13.4283)) * -1)",
    "alpha087": "(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1.91233), 2.65461)), Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13.4132)), 4.89768), 14.4535)) * -1)",
    "alpha089": "(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, 6.94279), 5.51607), 3.79744) - Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), 3.48158), 10.1466), 15.3012))",
    "alpha090": "((rank((close - ts_max(close, 4.66719)))^Ts_Rank(correlation(IndNeutralize(adv40, IndClass.subindustry), low, 5.38375), 3.21856)) * -1)",
    "alpha091": "((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9.74928), 16.398), 3.83219), 4.8667) - rank(decay_linear(correlation(vwap, adv30, 4.01303), 2.6809))) * -1)",
    "alpha093": "(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193), 19.848), 7.54455) / rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2.77377), 16.2664)))",
    "alpha097": "((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), IndClass.industry), 3.3705), 20.4523)) - Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7.87871), Ts_Rank(adv60, 17.255), 4.97547), 18.5925), 15.7152), 6.71659)) * -1)",
    "alpha100": "(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) / (high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) - scale(indneutralize((correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))), IndClass.subindustry))) * (volume / adv20))))",
}

LEVEL_ALIASES: dict[str, tuple[str, ...]] = {
    "sector": ("sector", "industry_sector", "sector_classification", "sectors"),
    "industry": ("industry", "industry_classification", "industries", "industry_group"),
    "subindustry": (
        "subindustry", "sub_industry", "industry_subindustry",
        "subindustry_classification", "subindustries",
    ),
}
GENERIC_INDUSTRY_KEYS = ("industry", "industry_classification", "industries", "industry_group")
CAP_KEYS = ("market_cap", "market_capitalization", "cap")
CODE_COLUMNS = ("code", "code6", "symbol", "ticker")
DATE_COLUMNS = ("date", "datetime", "trade_date", "request_date")

LEVELS: dict[str, tuple[str, ...]] = {
    "alpha048": ("subindustry",),
    "alpha056": (),
    "alpha058": ("sector",),
    "alpha059": ("industry",),
    "alpha063": ("industry",),
    "alpha067": ("sector", "subindustry"),
    "alpha069": ("industry",),
    "alpha070": ("industry",),
    "alpha076": ("sector",),
    "alpha079": ("sector",),
    "alpha080": ("industry",),
    "alpha082": ("sector",),
    "alpha087": ("industry",),
    "alpha089": ("industry",),
    "alpha090": ("subindustry",),
    "alpha091": ("industry",),
    "alpha093": ("industry",),
    "alpha097": ("industry",),
    "alpha100": ("subindustry",),
}


def _window(value: float) -> int:
    """The paper converts non-integer windows by floor(d)."""
    return int(math.floor(float(value)))


def _normalise_code(value: object) -> str:
    text = str(value).strip()
    lower = text.lower()
    if "." in lower:
        lower = lower.split(".", 1)[0]
    if lower.startswith(("sh", "sz", "bj")):
        lower = lower[2:]
    if lower.isdigit() and len(lower) < 6:
        lower = lower.zfill(6)
    return lower


def _lookups(data: Mapping[str, object]) -> list[Mapping[str, object]]:
    containers: list[Mapping[str, object]] = [data]
    for key in ("IndClass", "indclass", "industry", "industries"):
        value = data.get(key)
        if isinstance(value, Mapping):
            containers.append(value)
    return containers


def _find_industry_value(data: Mapping[str, object], level: str):
    aliases = LEVEL_ALIASES[level]
    containers = _lookups(data)
    for key in aliases:
        for container in containers:
            value = container.get(key)
            if value is not None and not isinstance(value, Mapping):
                return value
    if level != "industry":
        for key in GENERIC_INDUSTRY_KEYS:
            for container in containers:
                value = container.get(key)
                if value is not None and not isinstance(value, Mapping):
                    return value
    return None


def _find_cap(data: Mapping[str, object]):
    for key in CAP_KEYS:
        value = data.get(key)
        if value is not None:
            return value
    return None


def _is_empty_input(value: object) -> bool:
    if value is None:
        return True
    empty = getattr(value, "empty", None)
    if isinstance(empty, bool):
        return empty
    try:
        return len(value) == 0  # type: ignore[arg-type]
    except TypeError:
        return False


def missing_inputs(name: str, data: Mapping[str, object]) -> tuple[str, ...]:
    """Return precise missing price/cap/industry inputs for one extra alpha."""
    missing: list[str] = [
        field for field in ("open", "high", "low", "close", "volume")
        if field not in data
    ]
    if name == "alpha056" and _is_empty_input(_find_cap(data)):
        missing.append("market_cap (or cap)")
    for level in LEVELS[name]:
        if _is_empty_input(_find_industry_value(data, level)):
            if level == "industry":
                missing.append("industry")
            else:
                missing.append(f"{level} (or generic industry)")
    return tuple(missing)


def required_inputs(name: str) -> tuple[str, ...]:
    base = ("open", "high", "low", "close", "volume", "amount")
    if name == "alpha056":
        return base + ("market_cap",)
    levels = LEVELS[name]
    if not levels:
        return base
    return base + tuple(
        level if level == "industry" else f"{level}|industry" for level in levels
    )


def _panel(value, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    if isinstance(value, pd.Series):
        frame = value.to_frame()
    else:
        frame = pd.DataFrame(value)
    return frame.reindex(index=index, columns=columns)


def _match_columns(frame: pd.DataFrame, columns: pd.Index) -> pd.DataFrame:
    """Align code columns while tolerating int versus zero-padded str codes."""
    renamed = {}
    by_normalised = {_normalise_code(c): c for c in columns}
    for column in frame.columns:
        target = by_normalised.get(_normalise_code(column))
        if target is not None and target != column:
            renamed[column] = target
    if renamed:
        frame = frame.rename(columns=renamed)
    return frame.reindex(columns=columns)


def _industry_panel(value, index: pd.Index, columns: pd.Index, level: str) -> pd.DataFrame:
    """Convert a date x code panel, static mapping, or long table to a panel."""
    code_set = {_normalise_code(c) for c in columns}
    if isinstance(value, pd.Series) and not isinstance(value.index, pd.DatetimeIndex):
        normalised_index = pd.Index([_normalise_code(c) for c in value.index])
        if len(set(normalised_index) & code_set) > 0:
            labels = pd.Series(value.to_numpy(), index=normalised_index)
            labels = labels[~labels.index.duplicated(keep="last")]
            return pd.DataFrame(
                {code: pd.Series(labels.get(_normalise_code(code), np.nan), index=index)
                 for code in columns},
                index=index,
            )
        value = value.rename(value.name or level).to_frame()
    frame = value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame(value)

    code_column = next((c for c in CODE_COLUMNS if c in frame.columns), None)
    date_column = next((c for c in DATE_COLUMNS if c in frame.columns), None)
    value_columns = LEVEL_ALIASES[level] + GENERIC_INDUSTRY_KEYS + (
        "industry_group", "industry_name", "classification",
    )
    value_column = next((c for c in value_columns if c in frame.columns), None)

    # Long format: date, code, and a label column.  Dates must already represent
    # the date on which the label is usable; no publication lag is guessed here.
    if date_column is not None and code_column is not None and value_column is not None:
        work = frame[[date_column, code_column, value_column]].copy()
        work.columns = ["date", "code", "label"]
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work["code"] = work["code"].map(_normalise_code)
        work = work.dropna(subset=["date"])
        work = work.drop_duplicates(["date", "code"], keep="last")
        wide = work.pivot(index="date", columns="code", values="label").sort_index()
        wide.columns = [str(c) for c in wide.columns]
        wide = _match_columns(wide, columns)
        if not isinstance(index, pd.DatetimeIndex):
            index = pd.DatetimeIndex(pd.to_datetime(index))
        return wide.reindex(index=index)

    # Static code -> label table.
    if date_column is None and code_column is not None and value_column is not None:
        work = frame[[code_column, value_column]].copy()
        work[code_column] = work[code_column].map(_normalise_code)
        labels = work.drop_duplicates(code_column, keep="last").set_index(code_column)[value_column]
        return pd.DataFrame(
            {code: pd.Series(labels.get(_normalise_code(code), np.nan), index=index)
             for code in columns},
            index=index,
        )

    # A one-column static table indexed by code is also accepted.
    if date_column is None and value_column is not None and code_column is None:
        normalised_index = pd.Index([_normalise_code(c) for c in frame.index])
        if len(set(normalised_index) & {_normalise_code(c) for c in columns}) > 0:
            labels = pd.Series(frame[value_column].to_numpy(), index=normalised_index)
            return pd.DataFrame(
                {code: pd.Series(labels.get(_normalise_code(code), np.nan), index=index)
                 for code in columns},
                index=index,
            )

    if not isinstance(frame.index, pd.DatetimeIndex):
        try:
            frame.index = pd.to_datetime(frame.index)
        except (TypeError, ValueError):
            pass
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = _match_columns(frame, columns)
    return frame.reindex(index=index)


def _rolling_rank_last(values: np.ndarray) -> float:
    if not np.isfinite(values).all():
        return np.nan
    return float(pd.Series(values).rank(method="average").iloc[-1])


def _arg_position(values: np.ndarray, maximize: bool) -> float:
    if not np.isfinite(values).all():
        return np.nan
    return float(np.argmax(values) if maximize else np.argmin(values))


class Context:
    def __init__(self, data: Mapping[str, object], factor_name: str = "alpha101_extra"):
        self.factor_name = factor_name
        self.data = data
        if "close" not in data or "volume" not in data:
            raise MissingInputsError(factor_name, ["close", "volume"])
        self.close = data["close"].astype(float)
        self.index = self.close.index
        self.columns = self.close.columns
        self.open = self._numeric(data.get("open"))
        self.high = self._numeric(data.get("high"))
        self.low = self._numeric(data.get("low"))
        self.volume = self._numeric(data["volume"])
        amount = data.get("amount")
        if amount is None:
            amount = self.close * self.volume
        self.amount = self._numeric(amount)
        vwap = data.get("vwap")
        if vwap is None:
            vwap = self.amount / self.volume.replace(0, np.nan)
        self.vwap = self._numeric(vwap)
        returns = data.get("returns")
        if returns is None:
            returns = self.close / self.close.shift(1) - 1
        self.returns = self._numeric(returns)
        self._adv_cache: dict[int, pd.DataFrame] = {}
        self._industry_cache: dict[str, pd.DataFrame] = {}
        self._cap: pd.DataFrame | None = None

    def _numeric(self, value) -> pd.DataFrame:
        if value is None:
            return pd.DataFrame(np.nan, index=self.index, columns=self.columns)
        if isinstance(value, pd.Series) and not isinstance(value.index, pd.DatetimeIndex):
            normalised_index = pd.Index([_normalise_code(c) for c in value.index])
            if len(set(normalised_index) & {_normalise_code(c) for c in self.columns}) > 0:
                values = pd.to_numeric(value, errors="coerce")
                values.index = normalised_index
                values = values[~values.index.duplicated(keep="last")]
                return pd.DataFrame(
                    {code: pd.Series(values.get(_normalise_code(code), np.nan), index=self.index)
                     for code in self.columns},
                    index=self.index,
                )
        if isinstance(value, pd.DataFrame):
            value = _match_columns(value, self.columns)
        return _panel(value, self.index, self.columns).apply(pd.to_numeric, errors="coerce")

    def adv(self, window: int) -> pd.DataFrame:
        if window not in self._adv_cache:
            self._adv_cache[window] = ts_mean(self.amount, window)
        return self._adv_cache[window]

    def industry(self, level: str) -> pd.DataFrame:
        if level not in self._industry_cache:
            value = _find_industry_value(self.data, level)
            if value is None:
                raise MissingInputsError(self.factor_name, [level])
            self._industry_cache[level] = _industry_panel(value, self.index, self.columns, level)
        return self._industry_cache[level]

    def cap(self) -> pd.DataFrame:
        if self._cap is None:
            value = _find_cap(self.data)
            if value is None:
                raise MissingInputsError("alpha056", ["market_cap (or cap)"])
            self._cap = self._numeric(value)
            if not np.isfinite(self._cap.to_numpy(dtype=float)).any():
                raise MissingInputsError("alpha056", ["market_cap (no numeric values)"])
        return self._cap

    @property
    def data(self) -> Mapping[str, object]:
        return self._data

    @data.setter
    def data(self, value: Mapping[str, object]) -> None:
        self._data = value


def rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, method="average", pct=True)


def delay(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.shift(int(window))


def delta(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x - delay(x, window)


def ts_sum(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).sum()


def ts_mean(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).mean()


def ts_min(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).min()


def ts_max(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).max()


def correlation(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    x, y = x.align(y, join="inner")
    return x.rolling(int(window), min_periods=int(window)).corr(y)


def ts_rank(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).apply(_rolling_rank_last, raw=True)


def ts_argmin(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(int(window), min_periods=int(window)).apply(
        lambda values: _arg_position(values, False), raw=True
    )


def decay_linear(x: pd.DataFrame, window: int) -> pd.DataFrame:
    weights = np.arange(1, int(window) + 1, dtype=float)
    weights /= weights.sum()
    return x.rolling(int(window), min_periods=int(window)).apply(
        lambda values: float(np.dot(values, weights)), raw=True
    )


def scale(x: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    denominator = x.abs().sum(axis=1).replace(0, np.nan)
    scaled = x.mul(float(a)).div(denominator, axis=0)
    # A zero vector has sum(abs(x))=0.  The mathematical ratio is undefined;
    # preserving NaN avoids silently turning an exact neutralization into fake
    # zeros while still allowing nonzero stocks in mixed cross-sections.
    return scaled.where(denominator.notna() & denominator.ne(0))


def indneutralize(x: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectionally demean x within each same-day group."""
    x = x.astype(float)
    groups = groups.reindex_like(x)
    result = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype=float)
    for date in x.index:
        row = x.loc[date]
        valid = row.notna()
        if not valid.any():
            continue
        labels = groups.loc[date]
        labels = labels.where(labels.notna(), "UNKNOWN").astype(str).str.strip()
        labels = labels.mask(labels.eq(""), "UNKNOWN")
        valid_row = row.loc[valid]
        valid_labels = labels.loc[valid]
        means = valid_row.groupby(valid_labels, sort=False).transform("mean")
        result.loc[date, valid_row.index] = (valid_row - means).to_numpy()
    return result


def _minimum(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.minimum(x, y), index=x.index, columns=x.columns)


def _maximum(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.maximum(x, y), index=x.index, columns=x.columns)


def _lt_true_false(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    valid = left.notna() & right.notna()
    return (left < right).astype(float).where(valid)


def alpha048(d: Context) -> pd.DataFrame:
    subindustry = d.industry("subindustry")
    dc1 = delta(d.close, 1)
    dc_prev1 = delta(delay(d.close, 1), 1)
    numerator = correlation(dc1, dc_prev1, 250) * dc1 / d.close
    numerator = indneutralize(numerator, subindustry)
    denominator = ts_sum((dc1 / delay(d.close, 1)) ** 2, 250)
    return numerator / denominator


def alpha056(d: Context) -> pd.DataFrame:
    ratio = ts_sum(d.returns, 10) / ts_sum(ts_sum(d.returns, 2), 3)
    return -(rank(ratio) * rank(d.returns * d.cap()))


def alpha058(d: Context) -> pd.DataFrame:
    w = _window
    neutral = indneutralize(d.vwap, d.industry("sector"))
    corr = correlation(neutral, d.volume, w(3.92795))
    return -ts_rank(decay_linear(corr, w(7.89291)), w(5.50322))


def alpha059(d: Context) -> pd.DataFrame:
    w = _window
    weighted_vwap = d.vwap * 0.728317 + d.vwap * (1 - 0.728317)
    neutral = indneutralize(weighted_vwap, d.industry("industry"))
    corr = correlation(neutral, d.volume, w(4.25197))
    return -ts_rank(decay_linear(corr, w(16.2289)), w(8.19648))


def alpha063(d: Context) -> pd.DataFrame:
    w = _window
    neutral_close = indneutralize(d.close, d.industry("industry"))
    first = rank(decay_linear(delta(neutral_close, w(2.25164)), w(8.22237)))
    weighted = d.vwap * 0.318108 + d.open * (1 - 0.318108)
    adv_sum = ts_sum(d.adv(180), w(37.2467))
    second = rank(decay_linear(
        correlation(weighted, adv_sum, w(13.557)), w(12.2883)
    ))
    return -(first - second)


def alpha067(d: Context) -> pd.DataFrame:
    w = _window
    first = rank(d.high - ts_min(d.high, w(2.14593)))
    vwap_sector = indneutralize(d.vwap, d.industry("sector"))
    adv_subindustry = indneutralize(d.adv(20), d.industry("subindustry"))
    second = rank(correlation(vwap_sector, adv_subindustry, w(6.02936)))
    return -(first ** second)


def alpha069(d: Context) -> pd.DataFrame:
    w = _window
    vwap_industry = indneutralize(d.vwap, d.industry("industry"))
    first = rank(ts_max(delta(vwap_industry, w(2.72412)), w(4.79344)))
    weighted = d.close * 0.490655 + d.vwap * (1 - 0.490655)
    second = ts_rank(correlation(weighted, d.adv(20), w(4.92416)), w(9.0615))
    return -(first ** second)


def alpha070(d: Context) -> pd.DataFrame:
    w = _window
    first = rank(delta(d.vwap, w(1.29456)))
    close_industry = indneutralize(d.close, d.industry("industry"))
    second = ts_rank(correlation(close_industry, d.adv(50), w(17.8256)), w(17.9171))
    return -(first ** second)


def alpha076(d: Context) -> pd.DataFrame:
    w = _window
    first = rank(decay_linear(delta(d.vwap, w(1.24383)), w(11.8259)))
    low_sector = indneutralize(d.low, d.industry("sector"))
    corr = correlation(low_sector, d.adv(81), w(8.14941))
    nested = ts_rank(corr, w(19.569))
    second = ts_rank(decay_linear(nested, w(17.1543)), w(19.383))
    return -_maximum(first, second)


def alpha079(d: Context) -> pd.DataFrame:
    w = _window
    weighted = d.close * 0.60733 + d.open * (1 - 0.60733)
    neutral = indneutralize(weighted, d.industry("sector"))
    first = rank(delta(neutral, w(1.23438)))
    second = rank(correlation(
        ts_rank(d.vwap, w(3.60973)),
        ts_rank(d.adv(150), w(9.18637)),
        w(14.6644),
    ))
    return _lt_true_false(first, second)


def alpha080(d: Context) -> pd.DataFrame:
    w = _window
    weighted = d.open * 0.868128 + d.high * (1 - 0.868128)
    neutral = indneutralize(weighted, d.industry("industry"))
    first = rank(np.sign(delta(neutral, w(4.04545))))
    second = ts_rank(correlation(d.high, d.adv(10), w(5.11456)), w(5.53756))
    return -(first ** second)


def alpha082(d: Context) -> pd.DataFrame:
    w = _window
    first = rank(decay_linear(delta(d.open, w(1.46063)), w(14.8717)))
    volume_sector = indneutralize(d.volume, d.industry("sector"))
    weighted_open = d.open * 0.634196 + d.open * (1 - 0.634196)
    corr = correlation(volume_sector, weighted_open, w(17.4842))
    second = ts_rank(decay_linear(corr, w(6.92131)), w(13.4283))
    return -_minimum(first, second)


def alpha087(d: Context) -> pd.DataFrame:
    w = _window
    weighted = d.close * 0.369701 + d.vwap * (1 - 0.369701)
    first = rank(decay_linear(delta(weighted, w(1.91233)), w(2.65461)))
    adv_industry = indneutralize(d.adv(81), d.industry("industry"))
    corr = correlation(adv_industry, d.close, w(13.4132)).abs()
    second = ts_rank(decay_linear(corr, w(4.89768)), w(14.4535))
    return -_maximum(first, second)


def alpha089(d: Context) -> pd.DataFrame:
    w = _window
    weighted_low = d.low * 0.967285 + d.low * (1 - 0.967285)
    first = ts_rank(decay_linear(
        correlation(weighted_low, d.adv(10), w(6.94279)), w(5.51607)
    ), w(3.79744))
    vwap_industry = indneutralize(d.vwap, d.industry("industry"))
    second = ts_rank(decay_linear(
        delta(vwap_industry, w(3.48158)), w(10.1466)
    ), w(15.3012))
    return first - second


def alpha090(d: Context) -> pd.DataFrame:
    w = _window
    first = rank(d.close - ts_max(d.close, w(4.66719)))
    adv_subindustry = indneutralize(d.adv(40), d.industry("subindustry"))
    second = ts_rank(correlation(adv_subindustry, d.low, w(5.38375)), w(3.21856))
    return -(first ** second)


def alpha091(d: Context) -> pd.DataFrame:
    w = _window
    close_industry = indneutralize(d.close, d.industry("industry"))
    corr = correlation(close_industry, d.volume, w(9.74928))
    doubled = decay_linear(decay_linear(corr, w(16.398)), w(3.83219))
    first = ts_rank(doubled, w(4.8667))
    second = rank(decay_linear(
        correlation(d.vwap, d.adv(30), w(4.01303)), w(2.6809)
    ))
    return -(first - second)


def alpha093(d: Context) -> pd.DataFrame:
    w = _window
    vwap_industry = indneutralize(d.vwap, d.industry("industry"))
    corr = correlation(vwap_industry, d.adv(81), w(17.4193))
    numerator = ts_rank(decay_linear(corr, w(19.848)), w(7.54455))
    weighted = d.close * 0.524434 + d.vwap * (1 - 0.524434)
    denominator = rank(decay_linear(
        delta(weighted, w(2.77377)), w(16.2664)
    ))
    return numerator / denominator


def alpha097(d: Context) -> pd.DataFrame:
    w = _window
    weighted = d.low * 0.721001 + d.vwap * (1 - 0.721001)
    neutral = indneutralize(weighted, d.industry("industry"))
    first = rank(decay_linear(delta(neutral, w(3.3705)), w(20.4523)))
    corr = correlation(
        ts_rank(d.low, w(7.87871)),
        ts_rank(d.adv(60), w(17.255)),
        w(4.97547),
    )
    nested_rank = ts_rank(corr, w(18.5925))
    decayed = decay_linear(nested_rank, w(15.7152))
    second = ts_rank(decayed, w(6.71659))
    return -(first - second)


def alpha100(d: Context) -> pd.DataFrame:
    subindustry = d.industry("subindustry")
    location = ((d.close - d.low) - (d.high - d.close)) / (d.high - d.low)
    first = rank(location * d.volume)
    # The paper applies subindustry neutralization twice; retain both operations.
    first = indneutralize(indneutralize(first, subindustry), subindustry)
    first = 1.5 * scale(first)
    adv20 = d.adv(20)
    second = correlation(d.close, rank(adv20), 5) - rank(ts_argmin(d.close, 30))
    second = scale(indneutralize(second, subindustry))
    return -(first - second) * (d.volume / adv20)


_IMPLEMENTATIONS = {
    "alpha048": alpha048,
    "alpha056": alpha056,
    "alpha058": alpha058,
    "alpha059": alpha059,
    "alpha063": alpha063,
    "alpha067": alpha067,
    "alpha069": alpha069,
    "alpha070": alpha070,
    "alpha076": alpha076,
    "alpha079": alpha079,
    "alpha080": alpha080,
    "alpha082": alpha082,
    "alpha087": alpha087,
    "alpha089": alpha089,
    "alpha090": alpha090,
    "alpha091": alpha091,
    "alpha093": alpha093,
    "alpha097": alpha097,
    "alpha100": alpha100,
}


def compute_extra(name: str, data: Mapping[str, object]) -> pd.DataFrame:
    if name not in _IMPLEMENTATIONS:
        raise KeyError(f"not an extra Alpha101 factor: {name}")
    missing = missing_inputs(name, data)
    if missing:
        raise MissingInputsError(name, missing)
    context = Context(data, name)
    context.data = data
    result = _IMPLEMENTATIONS[name](context)
    result = result.reindex(index=context.index, columns=context.columns)
    # Undefined divisions such as zero high-low ranges stay NaN, not fake zeros.
    return result.replace([np.inf, -np.inf], np.nan)


def compute_alpha101_extra(
    data: Mapping[str, object], names: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    selected = list(names) if names is not None else list(EXTRA_NAMES)
    return {name: compute_extra(name, data) for name in selected}
