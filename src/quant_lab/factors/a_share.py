"""Fifty traceable daily-price/volume candidates for A-share research.

The definitions below are research hypotheses, not claims of validated alpha.
Every operator is backward-looking; missing or zero denominators become NaN.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .base import FactorSpec, MissingInputsError

CATALOG_PATH = Path(__file__).resolve().parents[3] / "catalog" / "a_share_50.csv"
SOURCE_PATH = Path(__file__).resolve().parents[3] / "catalog" / "a_share_sources.json"
THEME_COUNTS = {
    "overnight_intraday": 7,
    "illiquidity": 7,
    "volume_dynamics": 7,
    "volatility_tail": 9,
    "market_linkage": 5,
    "path_trend": 8,
    "trading_frictions": 7,
}

# name, theme, formula, required inputs, source ids, basis
_DEFS: list[tuple[str, str, str, tuple[str, ...], str, str]] = [
    ("ash_overnight_reversal_5d", "overnight_intraday", "-sum(log(O_t/C_{t-1}),5)", ("open", "high", "low", "close", "volume"), "S01,S02,S17", "peer_reviewed"),
    ("ash_overnight_reversal_20d", "overnight_intraday", "-sum(log(O_t/C_{t-1}),20)", ("open", "high", "low", "close", "volume"), "S01,S02,S17", "independent_hypothesis"),
    ("ash_intraday_reversal_5d", "overnight_intraday", "-sum(log(C_t/O_t),5)", ("open", "high", "low", "close", "volume"), "S01,S02,S17", "independent_hypothesis"),
    ("ash_on_id_divergence_5d", "overnight_intraday", "mean(ID-ON,5); ON=log(O/C_prev), ID=log(C/O)", ("open", "high", "low", "close", "volume"), "S01,S02", "independent_hypothesis"),
    ("ash_on_id_corr20", "overnight_intraday", "corr(ON,ID,20)", ("open", "high", "low", "close", "volume"), "S01,S02", "independent_hypothesis"),
    ("ash_gap_continuation20", "overnight_intraday", "sum(C-O,20)/sum(O-C_prev,20)", ("open", "high", "low", "close", "volume"), "S01,S17", "independent_hypothesis"),
    ("ash_overnight_vol20", "overnight_intraday", "std(ON,20)", ("open", "high", "low", "close", "volume"), "S01,S02", "established_structure"),

    ("ash_downside_illiquidity20", "illiquidity", "mean(max(-R,0)/amount,20)", ("open", "high", "low", "close", "volume", "amount"), "S06,S12", "independent_hypothesis"),
    ("ash_upside_illiquidity20", "illiquidity", "mean(max(R,0)/amount,20)", ("open", "high", "low", "close", "volume", "amount"), "S06,S12", "independent_hypothesis"),
    ("ash_kyle_lambda20", "illiquidity", "mean(abs(R)/sqrt(volume),20)", ("open", "high", "low", "close", "volume"), "S06,S12", "established_structure"),
    ("ash_lambda_surge_5_60", "illiquidity", "mean(abs(R)/sqrt(volume),5)/mean(abs(R)/sqrt(volume),60)", ("open", "high", "low", "close", "volume"), "S06,S12", "independent_hypothesis"),
    ("ash_amount_concentration20", "illiquidity", "sum(amount^2,20)/sum(amount,20)^2", ("open", "high", "low", "close", "volume", "amount"), "S06,S09", "independent_hypothesis"),
    ("ash_down_up_illiquidity60", "illiquidity", "mean(max(-R,0)/amount,60)-mean(max(R,0)/amount,60)", ("open", "high", "low", "close", "volume", "amount"), "S06,S12", "independent_hypothesis"),
    ("ash_amihud_change20", "illiquidity", "mean(abs(R)/amount,5)/mean(abs(R)/amount,60)", ("open", "high", "low", "close", "volume", "amount"), "S06,S12", "peer_reviewed"),

    ("ash_volume_cv20", "volume_dynamics", "std(volume,20)/mean(volume,20)", ("open", "high", "low", "close", "volume"), "S04", "peer_reviewed"),
    ("ash_abnormal_volume_5_60", "volume_dynamics", "mean(volume,5)/mean(volume,60)", ("open", "high", "low", "close", "volume"), "S04,S09", "established_structure"),
    ("ash_log_volume_slope20", "volume_dynamics", "rolling_slope(log(volume),20)", ("open", "high", "low", "close", "volume"), "S04", "independent_hypothesis"),
    ("ash_volume_return_corr20", "volume_dynamics", "corr(R,log(volume/volume_prev),20)", ("open", "high", "low", "close", "volume"), "S04,S09", "established_structure"),
    ("ash_obv_efficiency20", "volume_dynamics", "slope(rolling_sum(sign(R)*volume,20),20)/mean(volume,20)", ("open", "high", "low", "close", "volume"), "S09", "independent_hypothesis"),
    ("ash_high_low_volume_return20", "volume_dynamics", "mean(R|volume>rolling_median(volume,20))-mean(R|volume<=median,20)", ("open", "high", "low", "close", "volume"), "S04,S09", "independent_hypothesis"),
    ("ash_logvol_volatility_5_60", "volume_dynamics", "std(log(volume+1),5)/std(log(volume+1),60)", ("open", "high", "low", "close", "volume"), "S04", "independent_hypothesis"),

    ("ash_downside_semivariance20", "volatility_tail", "mean(min(R,0)^2,20)", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),
    ("ash_upside_semivariance20", "volatility_tail", "mean(max(R,0)^2,20)", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),
    ("ash_max_intraday_return20", "volatility_tail", "max(log(C/O),20)", ("open", "high", "low", "close", "volume"), "S03", "peer_reviewed"),
    ("ash_signed_jump_asymmetry60", "volatility_tail", "sum(positive_jump-negative_jump_abs,60)/sum(abs(R),60); threshold=2*std(R,60)", ("open", "high", "low", "close", "volume"), "S03", "independent_hypothesis"),
    ("ash_realized_skew20", "volatility_tail", "rolling_skew(R,20)", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),
    ("ash_realized_kurt20", "volatility_tail", "rolling_excess_kurtosis(R,20)", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),
    ("ash_parkinson_vol20", "volatility_tail", "sqrt(mean(log(H/L)^2,20)/(4*ln2))", ("open", "high", "low", "close", "volume"), "S13", "peer_reviewed"),
    ("ash_garman_klass_vol20", "volatility_tail", "sqrt(max(mean(0.5*log(H/L)^2-(2*ln2-1)*log(C/O)^2,20),0))", ("open", "high", "low", "close", "volume"), "S14", "peer_reviewed"),
    ("ash_return_quantile05_60", "volatility_tail", "rolling_quantile(R,0.05,60)", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),

    ("ash_beta60", "market_linkage", "cov(R,M,60)/var(M,60); M=panel equal-weight mean R", ("open", "high", "low", "close", "volume"), "S16", "established_structure"),
    ("ash_downside_beta60", "market_linkage", "conditional_cov(R,M|M<0,60)/conditional_var(M|M<0,60), >=10 down days", ("open", "high", "low", "close", "volume"), "S16", "independent_hypothesis"),
    ("ash_upside_beta60", "market_linkage", "conditional_cov(R,M|M>0,60)/conditional_var(M|M>0,60), >=10 up days", ("open", "high", "low", "close", "volume"), "S16", "independent_hypothesis"),
    ("ash_residual_vol60", "market_linkage", "sqrt(max(var(R,60)-cov(R,M,60)^2/var(M,60),0))", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),
    ("ash_coskew60", "market_linkage", "E[(R-meanR)*(M-meanM)^2,60]/(std(R,60)*var(M,60))", ("open", "high", "low", "close", "volume"), "S03", "established_structure"),

    ("ash_path_efficiency20", "path_trend", "abs(C/C_shift20-1)/sum(abs(R),20)", ("open", "high", "low", "close", "volume"), "S15", "established_structure"),
    ("ash_path_efficiency60", "path_trend", "abs(C/C_shift60-1)/sum(abs(R),60)", ("open", "high", "low", "close", "volume"), "S15", "established_structure"),
    ("ash_trend_r2_60", "path_trend", "corr(log(C),time_index,60)^2", ("open", "high", "low", "close", "volume"), "S16", "established_structure"),
    ("ash_trend_slope20", "path_trend", "rolling_slope(log(C),20)/std(log(C),20)", ("open", "high", "low", "close", "volume"), "S16", "established_structure"),
    ("ash_drawdown_from_high60", "path_trend", "C/max(H,60)-1", ("open", "high", "low", "close", "volume"), "S16", "established_structure"),
    ("ash_distance_from_low60", "path_trend", "C/min(L,60)-1", ("open", "high", "low", "close", "volume"), "S16", "independent_hypothesis"),
    ("ash_return_autocorr20", "path_trend", "corr(R,R_shift1,20)", ("open", "high", "low", "close", "volume"), "S15", "peer_reviewed"),
    ("ash_variance_ratio_5_60", "path_trend", "var(C/C_shift5-1,60)/(5*var(R,60)); min_periods=40", ("open", "high", "low", "close", "volume"), "S15", "peer_reviewed"),

    ("ash_zero_return_ratio20", "trading_frictions", "mean(abs(R)<=1e-8,20)", ("open", "high", "low", "close", "volume"), "S17", "independent_hypothesis"),
    ("ash_limit_up_count20", "trading_frictions", "count(R>=board_threshold-0.002,20); 9.5/19.5/29.5% approximations", ("open", "high", "low", "close", "volume"), "S17", "independent_hypothesis"),
    ("ash_limit_down_count20", "trading_frictions", "count(R<=-board_threshold+0.002,20); 9.5/19.5/29.5% approximations", ("open", "high", "low", "close", "volume"), "S17", "independent_hypothesis"),
    ("ash_close_location20", "trading_frictions", "mean((2*C-H-L)/(H-L),20)", ("open", "high", "low", "close", "volume"), "S09", "established_structure"),
    ("ash_close_location_change5_20", "trading_frictions", "mean(CLV,5)-mean(CLV,20); CLV=(2C-H-L)/(H-L)", ("open", "high", "low", "close", "volume"), "S09", "independent_hypothesis"),
    ("ash_signed_amount_flow20", "trading_frictions", "sum(sign(R)*amount,20)/sum(amount,20)", ("open", "high", "low", "close", "volume", "amount"), "S09", "independent_hypothesis"),
    ("ash_true_range_expansion_5_60", "trading_frictions", "mean(TR/prevC,5)/mean(TR/prevC,60); TR=max(H-L,abs(H-prevC),abs(L-prevC))", ("open", "high", "low", "close", "volume"), "S03,S17", "established_structure"),
]

FACTOR_SPECS: dict[str, FactorSpec] = {}
for _name, _theme, _formula, _inputs, _sources, _basis in _DEFS:
    FACTOR_SPECS[_name] = FactorSpec(
        name=_name,
        source="A-share research expansion 50",
        formula=_formula,
        required_inputs=_inputs,
        frequency="daily",
        direction=0,  # Sign is frozen from the development sample, not claimed here.
        status="implemented_pandas",
        theme=_theme,
        definition_url="catalog/a_share_sources.json#" + _sources.split(",")[0],
        notes=f"basis={_basis}; source_ids={_sources}; direction=0 means data-derived sign",
        extra={"research_basis": _basis, "source_ids": _sources, "missing_inputs": ""},
    )

FACTOR_NAMES = list(FACTOR_SPECS)


def validate_definitions() -> None:
    if len(_DEFS) != 50 or len(FACTOR_SPECS) != 50 or len(set(FACTOR_NAMES)) != 50:
        raise ValueError(f"expected exactly 50 unique A-share factors, got {len(FACTOR_SPECS)}")
    counts = {theme: sum(1 for row in _DEFS if row[1] == theme) for theme in THEME_COUNTS}
    if counts != THEME_COUNTS:
        raise ValueError(f"theme count mismatch: {counts}")
    for name, spec in FACTOR_SPECS.items():
        if not spec.formula or not spec.required_inputs or not spec.extra["source_ids"]:
            raise ValueError(f"incomplete factor definition: {name}")


def a_share_catalog() -> pd.DataFrame:
    validate_definitions()
    rows = []
    for name in FACTOR_NAMES:
        spec = FACTOR_SPECS[name]
        row = {
            "name": spec.name,
            "source": spec.source,
            "formula": spec.formula,
            "required_inputs": ",".join(spec.required_inputs),
            "frequency": spec.frequency,
            "direction": spec.direction,
            "status": spec.status,
            "theme": spec.theme,
            "definition_url": spec.definition_url,
            "notes": spec.notes,
        }
        row.update(spec.extra)
        rows.append(row)
    return pd.DataFrame(rows)


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else CATALOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    a_share_catalog().to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(float).replace([np.inf, -np.inf], np.nan)


def _div(numerator, denominator):
    if isinstance(denominator, pd.DataFrame):
        denominator = denominator.mask(denominator.abs() <= 1e-14)
    elif np.ndim(denominator) == 0 and abs(float(denominator)) <= 1e-14:
        denominator = np.nan
    return _clean(numerator / denominator)


def _mp(window: int) -> int:
    # Full short windows; at least half of longer windows must be observable.
    return window if window <= 5 else max(10, (window + 1) // 2)


def _mean(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=_mp(window)).mean()


def _sum(x: pd.DataFrame, window: int) -> pd.DataFrame:
    # A partial sum is not comparable across stocks with different suspension days.
    return x.rolling(window, min_periods=window).sum()


def _std(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=_mp(window)).std()


def _var(x: pd.DataFrame, window: int, min_periods: int | None = None) -> pd.DataFrame:
    return x.rolling(window, min_periods=min_periods or _mp(window)).var()


def _cov(x: pd.DataFrame, y: pd.DataFrame | pd.Series, window: int,
         min_periods: int | None = None) -> pd.DataFrame:
    periods = min_periods or window
    if isinstance(y, pd.Series):
        y = pd.DataFrame(
            np.broadcast_to(y.reindex(x.index).to_numpy()[:, None], x.shape),
            index=x.index, columns=x.columns,
        )
    xy = x * y
    pair_valid = x.notna() & y.notna()
    n = pair_valid.rolling(window, min_periods=periods).sum()
    sx = x.where(pair_valid).rolling(window, min_periods=periods).sum()
    sy = y.where(pair_valid).rolling(window, min_periods=periods).sum()
    sxy = xy.where(pair_valid).rolling(window, min_periods=periods).sum()
    cov = sxy / n - (sx / n) * (sy / n)
    # Convert population covariance to the usual sample covariance.
    return cov * n / (n - 1).where(n > 1)


def _corr(x: pd.DataFrame, y: pd.DataFrame | pd.Series, window: int) -> pd.DataFrame:
    if isinstance(y, pd.Series):
        y = pd.DataFrame(
            np.broadcast_to(y.reindex(x.index).to_numpy()[:, None], x.shape),
            index=x.index, columns=x.columns,
        )
    cov = _cov(x, y, window)
    pair_valid = x.notna() & y.notna()
    vx = x.where(pair_valid).rolling(window, min_periods=window).var()
    vy = y.where(pair_valid).rolling(window, min_periods=window).var()
    return _div(cov, np.sqrt(vx * vy))


def _slope(y: pd.DataFrame, window: int) -> pd.DataFrame:
    # For a trailing window, sum((t-window+1+k)*y_t-k) can be expressed with
    # rolling sums of y and rolling sums of the linearly weighted sequence.
    weights = np.arange(window - 1, -1, -1, dtype=float)
    sx = weights.sum()
    sxx = (weights ** 2).sum()
    denominator = sxx - sx * sx / window
    sy = y.rolling(window, min_periods=window).sum()
    valid = y.notna().rolling(window, min_periods=window).count().eq(window)
    out = np.zeros(y.shape, dtype=float)
    # Vectorized over stocks/dates; only the small window dimension is looped.
    for lag in range(window):
        shifted = y.shift(lag).to_numpy(dtype=float)
        out += weights[lag] * np.where(np.isfinite(shifted), shifted, 0.0)
    sxy = pd.DataFrame(out, index=y.index, columns=y.columns).where(valid)
    return _div(sxy - sx * sy / window, denominator)


def _market_frame(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    market = returns.mean(axis=1)
    panel = (returns * 0.0).add(market, axis=0)
    return market, panel


def _conditional_beta(returns: pd.DataFrame, market: pd.Series, down: bool,
                      window: int = 60, min_count: int = 10) -> pd.DataFrame:
    condition = (market < 0) if down else (market > 0)
    x = returns.where(condition, axis=0)
    m = ((returns * 0.0).add(market, axis=0)).where(condition, axis=0)
    xy = x * m
    pair_valid = x.notna() & m.notna()
    n = pair_valid.rolling(window, min_periods=min_count).sum()
    sx = x.where(pair_valid).rolling(window, min_periods=min_count).sum()
    sm = m.where(pair_valid).rolling(window, min_periods=min_count).sum()
    sm2 = (m * m).where(pair_valid).rolling(window, min_periods=min_count).sum()
    sxy = xy.where(pair_valid).rolling(window, min_periods=min_count).sum()
    vm = sm2 / n - (sm / n) ** 2
    cov = sxy / n - (sx / n) * (sm / n)
    beta = _div(cov, vm)
    return beta.where(n >= min_count)


def _conditional_return_difference(returns: pd.DataFrame, volume: pd.DataFrame,
                                   window: int = 20) -> pd.DataFrame:
    median_v = volume.rolling(window, min_periods=window).median()
    volume_valid = volume.notna() & median_v.notna()
    high = (volume > median_v).where(volume_valid)
    high_condition = high.eq(True)
    low_condition = high.eq(False)
    n_high = (returns.where(high_condition)).notna().rolling(window, min_periods=5).count()
    n_low = (returns.where(low_condition)).notna().rolling(window, min_periods=5).count()
    high_mean = returns.where(high_condition).rolling(window, min_periods=1).sum() / n_high
    low_mean = returns.where(low_condition).rolling(window, min_periods=1).sum() / n_low
    result = high_mean - low_mean
    return result.where((n_high >= 5) & (n_low >= 5))


def _context(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = _clean(data["close"])
    index, columns = close.index, close.columns
    aligned = {}
    for field in ("open", "high", "low", "close", "volume", "amount"):
        if field in data:
            aligned[field] = _clean(data[field]).reindex(index=index, columns=columns)
    c = aligned["close"]
    o = aligned["open"]
    h = aligned["high"]
    low = aligned["low"]
    v = aligned["volume"]
    prev_c = c.shift(1)
    r = _div(c, prev_c) - 1.0
    on = np.log(_div(o, prev_c))
    intraday = np.log(_div(c, o))
    log_v = np.log(v.where(v > 0))
    log_v_change = log_v.diff()
    tr = np.maximum.reduce([
        (h - low).to_numpy(), (h - prev_c).abs().to_numpy(), (low - prev_c).abs().to_numpy()
    ])
    tr = pd.DataFrame(tr, index=index, columns=columns)
    market, market_panel = _market_frame(r)
    return {
        "c": c, "o": o, "h": h, "l": low, "v": v, "amount": aligned.get("amount"),
        "prev_c": prev_c, "r": r, "on": on, "id": intraday, "log_v": log_v,
        "log_v_change": log_v_change, "tr": tr, "market": market, "m": market_panel,
    }


def _compute_one(name: str, x: dict[str, pd.DataFrame]) -> pd.DataFrame:
    c, o, h, low, v = x["c"], x["o"], x["h"], x["l"], x["v"]
    r, on, intraday = x["r"], x["on"], x["id"]
    amount, prev_c = x["amount"], x["prev_c"]

    if name == "ash_overnight_reversal_5d":
        return -_sum(on, 5)
    if name == "ash_overnight_reversal_20d":
        return -_sum(on, 20)
    if name == "ash_intraday_reversal_5d":
        return -_sum(intraday, 5)
    if name == "ash_on_id_divergence_5d":
        return _mean(intraday - on, 5)
    if name == "ash_on_id_corr20":
        return _corr(on, intraday, 20)
    if name == "ash_gap_continuation20":
        return _sum(c - o, 20) / _sum(o - prev_c, 20)
    if name == "ash_overnight_vol20":
        return _std(on, 20)

    if name == "ash_downside_illiquidity20":
        return _mean((-r).clip(lower=0) / amount.where(amount > 0), 20)
    if name == "ash_upside_illiquidity20":
        return _mean(r.clip(lower=0) / amount.where(amount > 0), 20)
    if name == "ash_kyle_lambda20":
        return _mean(r.abs() / np.sqrt(v.where(v > 0)), 20)
    if name == "ash_lambda_surge_5_60":
        lam = r.abs() / np.sqrt(v.where(v > 0))
        return _mean(lam, 5) / _mean(lam, 60)
    if name == "ash_amount_concentration20":
        amount = amount.where(amount > 0)
        return _sum(amount * amount, 20) / _sum(amount, 20) ** 2
    if name == "ash_down_up_illiquidity60":
        down = _mean((-r).clip(lower=0) / amount.where(amount > 0), 60)
        up = _mean(r.clip(lower=0) / amount.where(amount > 0), 60)
        return down - up
    if name == "ash_amihud_change20":
        ami = r.abs() / amount.where(amount > 0)
        return _mean(ami, 5) / _mean(ami, 60)

    if name == "ash_volume_cv20":
        return _std(v, 20) / _mean(v, 20)
    if name == "ash_abnormal_volume_5_60":
        return _mean(v, 5) / _mean(v, 60)
    if name == "ash_log_volume_slope20":
        return _slope(x["log_v"], 20)
    if name == "ash_volume_return_corr20":
        return _corr(r, x["log_v_change"], 20)
    if name == "ash_obv_efficiency20":
        signed_volume = np.sign(r) * v
        obv_window = signed_volume.rolling(20, min_periods=20).sum()
        return _slope(obv_window, 20) / _mean(v, 20)
    if name == "ash_high_low_volume_return20":
        return _conditional_return_difference(r, v, 20)
    if name == "ash_logvol_volatility_5_60":
        log_vol = np.log1p(v.where(v >= 0))
        return _std(log_vol, 5) / _std(log_vol, 60)

    if name == "ash_downside_semivariance20":
        return _mean(r.clip(upper=0) ** 2, 20)
    if name == "ash_upside_semivariance20":
        return _mean(r.clip(lower=0) ** 2, 20)
    if name == "ash_max_intraday_return20":
        return intraday.rolling(20, min_periods=_mp(20)).max()
    if name == "ash_signed_jump_asymmetry60":
        sigma = _std(r, 60)
        threshold = 2 * sigma
        pos = r.where(r > threshold, 0.0).where(r.notna())
        neg = (-r).where(r < -threshold, 0.0).where(r.notna())
        return _sum(pos - neg, 60) / _sum(r.abs(), 60)
    if name == "ash_realized_skew20":
        return r.rolling(20, min_periods=_mp(20)).skew()
    if name == "ash_realized_kurt20":
        return r.rolling(20, min_periods=_mp(20)).kurt()
    if name == "ash_parkinson_vol20":
        log_hl = np.log(_div(h, low))
        return np.sqrt(_mean(log_hl ** 2, 20) / (4 * np.log(2)))
    if name == "ash_garman_klass_vol20":
        log_hl = np.log(_div(h, low))
        log_co = np.log(_div(c, o))
        estimator = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
        return np.sqrt(_mean(estimator, 20).clip(lower=0))
    if name == "ash_return_quantile05_60":
        return r.rolling(60, min_periods=_mp(60)).quantile(0.05)

    m = x["m"]
    if name == "ash_beta60":
        return _cov(r, m, 60) / _var(m, 60, min_periods=60)
    if name == "ash_downside_beta60":
        return _conditional_beta(r, x["market"], True)
    if name == "ash_upside_beta60":
        return _conditional_beta(r, x["market"], False)
    if name == "ash_residual_vol60":
        beta = _cov(r, m, 60) / _var(m, 60, min_periods=60)
        residual_var = _var(r, 60, min_periods=60) - beta ** 2 * _var(m, 60, min_periods=60)
        return np.sqrt(residual_var.clip(lower=0))
    if name == "ash_coskew60":
        w = 60
        periods = 60
        mean_r = r.rolling(w, min_periods=periods).mean()
        mean_m = m.rolling(w, min_periods=periods).mean()
        mean_rm = (r * m).rolling(w, min_periods=periods).mean()
        mean_rm2 = (r * m * m).rolling(w, min_periods=periods).mean()
        mean_m2 = (m * m).rolling(w, min_periods=periods).mean()
        numerator = mean_rm2 - 2 * mean_m * mean_rm - mean_r * mean_m2 + 2 * mean_r * mean_m ** 2
        denominator = _std(r, w) * _var(m, w, min_periods=periods)
        return _div(numerator, denominator)

    if name == "ash_path_efficiency20":
        return _div((c / c.shift(20) - 1).abs(), _sum(r.abs(), 20))
    if name == "ash_path_efficiency60":
        return _div((c / c.shift(60) - 1).abs(), _sum(r.abs(), 60))
    if name == "ash_trend_r2_60":
        log_c = np.log(c.where(c > 0))
        return _corr(log_c, pd.DataFrame(
            np.broadcast_to(np.arange(len(c), dtype=float)[:, None], c.shape),
            index=c.index, columns=c.columns,
        ), 60) ** 2
    if name == "ash_trend_slope20":
        log_c = np.log(c.where(c > 0))
        return _slope(log_c, 20) / _std(log_c, 20)
    if name == "ash_drawdown_from_high60":
        return c / h.rolling(60, min_periods=_mp(60)).max() - 1
    if name == "ash_distance_from_low60":
        return c / low.rolling(60, min_periods=_mp(60)).min() - 1
    if name == "ash_return_autocorr20":
        return _corr(r, r.shift(1), 20)
    if name == "ash_variance_ratio_5_60":
        r5 = c / c.shift(5) - 1
        return _var(r5, 60, min_periods=40) / (5 * _var(r, 60, min_periods=40))

    if name == "ash_zero_return_ratio20":
        zero = (r.abs() <= 1e-8).where(r.notna())
        return zero.rolling(20, min_periods=20).mean()
    thresholds = pd.Series(0.095, index=c.columns)
    for code in c.columns:
        text = str(code).split(".")[0].lower()
        if text.startswith(("300", "301", "302", "688", "689")):
            thresholds[code] = 0.195
        elif text.startswith(("4", "8", "920")):
            thresholds[code] = 0.295
    if name == "ash_limit_up_count20":
        flag = (r >= thresholds - 0.002).where(r.notna())
        return flag.rolling(20, min_periods=20).sum()
    if name == "ash_limit_down_count20":
        flag = (r <= -thresholds + 0.002).where(r.notna())
        return flag.rolling(20, min_periods=20).sum()
    if name == "ash_close_location20":
        location = _div(2 * c - h - low, h - low)
        return _mean(location, 20)
    if name == "ash_close_location_change5_20":
        location = _div(2 * c - h - low, h - low)
        return _mean(location, 5) - _mean(location, 20)
    if name == "ash_signed_amount_flow20":
        amount = amount.where(amount > 0)
        return _sum(np.sign(r) * amount, 20) / _sum(amount, 20)
    if name == "ash_true_range_expansion_5_60":
        true_range = x["tr"] / prev_c
        return _mean(true_range, 5) / _mean(true_range, 60)
    raise KeyError(f"unknown A-share factor: {name}")


def iter_a_share_factors(
    data: dict[str, pd.DataFrame],
    names: Iterable[str] | None = None,
    *,
    strict: bool = False,
    errors: dict[str, str] | None = None,
):
    """Yield ``(name, panel)`` one at a time to bound research memory."""
    validate_definitions()
    selected = list(names) if names is not None else FACTOR_NAMES
    unknown = sorted(set(selected) - set(FACTOR_SPECS))
    if unknown:
        raise KeyError(f"unknown A-share factors: {','.join(unknown)}")
    base_missing = [field for field in ("open", "high", "low", "close", "volume") if field not in data or data[field] is None]
    if base_missing:
        message = f"a_share50 missing required inputs: {','.join(base_missing)}"
        if errors is not None:
            for name in selected:
                errors[name] = message
        if strict:
            raise MissingInputsError("a_share50", base_missing)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return
    x = _context(data)
    for name in selected:
        spec = FACTOR_SPECS[name]
        missing = [field for field in spec.required_inputs if field not in data or data[field] is None]
        if missing:
            message = f"{name} missing required inputs: {','.join(missing)}"
            if errors is not None:
                errors[name] = message
            if strict:
                raise MissingInputsError(name, missing)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            continue
        try:
            yield name, _clean(_compute_one(name, x))
            if errors is not None:
                errors.pop(name, None)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if errors is not None:
                errors[name] = message
            if strict:
                raise
            warnings.warn(f"{name} failed: {message}", RuntimeWarning, stacklevel=2)


def compute_a_share_50(
    data: dict[str, pd.DataFrame],
    names: Iterable[str] | None = None,
    *,
    strict: bool = False,
    errors: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return factor panels keyed by name; prefer ``iter_a_share_factors`` for large panels."""
    return dict(iter_a_share_factors(data, names, strict=strict, errors=errors))
