"""Pandas calculations for the unusual A-share research reserve.

The input contract is deliberately explicit.  External panels must already be
point-in-time aligned by :mod:`quant_lab.data.events`; this module never joins a
current holder/announcement/report snapshot by period end.  Missing inputs raise
``MissingInputsError`` (strict mode) or are recorded as skipped, never zero.

Market-state factors may be returned as a one-column ``MARKET`` frame through
``compute_market_state``.  For stock cross-sectional research callers must
provide an exposure/beta panel, in which case state * exposure is returned.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .base import MissingInputsError
from .a_share_unusual import CANDIDATE_NAMES

EPS = 1e-8


def _require(data: dict[str, pd.DataFrame], name: str, fields: Iterable[str]):
    missing = [field for field in fields if field not in data or data[field] is None]
    if missing:
        raise MissingInputsError(name, missing)


def _mean(frame: pd.DataFrame, window: int, min_periods: int | None = None):
    return frame.rolling(window, min_periods=min_periods or max(2, window // 2)).mean()


def _sum(frame: pd.DataFrame, window: int):
    return frame.rolling(window, min_periods=1).sum()


def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True)


def _log_ratio(numerator: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
    return np.log(numerator.where(numerator > 0) / denominator.where(denominator > 0))


def _float_mcap(data: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    if "float_mcap" in data and data["float_mcap"] is not None:
        return data["float_mcap"]
    _require(data, name, ("close", "volume", "amount", "outstanding_share"))
    # Same approximation as neutralization: daily VWAP * outstanding shares.
    vwap = data["amount"] / data["volume"].where(data["volume"] > 0)
    return vwap * data["outstanding_share"]


def _limit_up(data: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    if "limit_up" in data:
        return data["limit_up"].fillna(False).astype(bool)
    _require(data, name, ("close", "upper_limit"))
    # Prices are rounded to cents; use a half-cent tolerance rather than an
    # absolute 1e-8 that can misclassify decimal representation at the boundary.
    return data["close"] >= data["upper_limit"] - 0.005


def _event_change(frame: pd.DataFrame) -> pd.DataFrame:
    """Difference at disclosure rows, then carry until the next disclosure."""
    changed = frame.ne(frame.shift(1)) & frame.notna() & frame.shift(1).notna()
    value = frame.pct_change(fill_method=None).where(changed)
    return value.ffill()


def _days_since_latest_event(event: pd.DataFrame) -> pd.DataFrame:
    """Negative trading-day age of the latest effective event; NaN before one."""
    dates = event.index
    positions = np.arange(len(dates))
    output = pd.DataFrame(np.nan, index=dates, columns=event.columns, dtype=float)
    values = event.to_numpy(dtype=float)
    for j in range(values.shape[1]):
        event_positions = np.flatnonzero(np.isfinite(values[:, j]))
        if not len(event_positions):
            continue
        latest = np.searchsorted(event_positions, positions, side="right") - 1
        valid = latest >= 0
        age = positions - event_positions[np.maximum(latest, 0)]
        output.iloc[:, j] = np.where(valid, -age, np.nan)
    return output


def _theme_group_stat(theme: pd.DataFrame, values: pd.DataFrame, statistic: str):
    """Per-date theme mean/sum without using future memberships."""
    if not theme.index.equals(values.index) or not theme.columns.equals(values.columns):
        theme = theme.reindex(index=values.index, columns=values.columns)
    result = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for date in values.index:
        groups = theme.loc[date]
        row = values.loc[date]
        valid = groups.notna() & row.notna()
        if not valid.any():
            continue
        grouped = row[valid].groupby(groups[valid]).agg(statistic)
        # Map by theme *value*, not by stock index; Series.map(grouped) would
        # otherwise align the stock codes to the group index and expand axes.
        mapped = groups.astype(object).map(grouped)
        result.iloc[result.index.get_loc(date), :] = mapped.reindex(values.columns).to_numpy(dtype=float)
    return result


def _announcement_runup(data: dict[str, pd.DataFrame], name: str, volume: bool):
    """Event-aligned pre-announcement feature for after-close announcements.

    ``announcements`` must contain code, available_date and event_id, and each
    available_date should be an exchange trading date after whose close the
    news became public.  The feature is assigned on the next trading date; it
    is never backfilled into the pre-announcement window.
    """
    _require(data, name, ("close", "amount", "announcements"))
    events = data["announcements"]
    required = {"code", "available_date"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise MissingInputsError(name, [f"announcements.{x}" for x in missing])
    close, amount = data["close"], data["amount"]
    output = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    date_positions = {date: i for i, date in enumerate(close.index)}
    from ..data.panels import normalize_code
    for event in events.itertuples(index=False):
        code = normalize_code(getattr(event, "code"))
        available = pd.Timestamp(getattr(event, "available_date")).normalize()
        if code not in close.columns or available > close.index[-1]:
            continue
        # Date-only availability is treated as public after that calendar
        # date.  The first trading session strictly after it receives the
        # completed pre-event feature; weekends/holidays therefore do not skip
        # the event or shift it to an extra later session.  Intraday timestamp
        # precision requires a separate event-time adapter.
        effective = int(close.index.searchsorted(available, side="right"))
        anchor = effective - 1
        if effective >= len(close) or anchor < 21 or (volume and anchor < 120):
            continue
        if volume:
            recent = amount.iloc[anchor - 20:anchor]
            base = amount.iloc[anchor - 120:anchor - 20]
            value = recent[code].sum() / base[code].mean() if base[code].mean() > 0 else np.nan
        else:
            value = np.log(close[code].iloc[anchor - 1] / close[code].iloc[anchor - 21])
        output.iloc[effective, output.columns.get_loc(code)] = value
    return output


# Exact input panels required after common preprocessing.  External event
# panels must already be effective-date aligned unless noted otherwise.
REQUIRED: dict[str, tuple[str, ...]] = {
    "anu_limit_run_height": (),  # limit_up OR close + upper_limit
    "anu_limit_touch_failure20": ("upper_limit",),
    "anu_one_word_limit_ratio20": ("upper_limit", "low"),
    "anu_board_promotion_rate120": (),  # limit_up OR close + upper_limit
    "anu_first_seal_time": ("first_seal_minute",),
    "anu_limit_reopen_count": ("reopen_count",),
    "anu_close_seal_amount_ratio": ("close_seal_amount", "amount"),
    "anu_tail_return_deviation20": ("price_1445",),
    "anu_tail_amount_share20": ("tail_amount", "amount"),
    "anu_pump_volume_upper_shadow5": ("amount", "high", "low", "open"),
    "anu_small_order_imbalance20": ("small_buy_amount", "small_sell_amount"),
    "anu_large_order_imbalance20": ("large_buy_amount", "large_sell_amount"),
    "anu_order_size_split_skew20": ("small_buy_amount", "small_sell_amount"),
    "anu_retail_attention_abnormal20": ("attention",),
    "anu_holder_count_change": ("holder_count",),
    "anu_holder_count_decline_streak": ("holder_count",),
    "anu_avg_float_per_holder_change": ("holder_count", "float_shares"),
    "anu_lhb_net_buy_ratio5": ("lhb_buy_amount", "lhb_sell_amount", "amount"),
    "anu_lhb_inst_net_buy_ratio5": ("lhb_inst_buy_amount", "lhb_inst_sell_amount", "amount"),
    "anu_lhb_inst_seat_count5": ("lhb_inst_buy_seats", "lhb_inst_sell_seats"),
    "anu_lhb_buy1_concentration": ("lhb_buy1_amount", "lhb_top5_buy_amount"),
    "anu_lhb_seat_historical_car5": ("lhb_buy_seat_prior_car5",),
    "anu_block_discount20": ("block_amount", "block_price"),
    "anu_block_value_ratio20": ("block_amount", "amount"),
    "anu_insider_net_buy_ratio60": ("insider_buy_amount", "insider_sell_amount", "float_mcap"),
    "anu_lockup_pressure60": ("lockup_shares_next60", "float_shares"),
    "anu_inst_ownership_change": ("inst_ownership_ratio",),
    "anu_lhb_seat_network_centrality": ("lhb_seat_network_centrality",),
    "anu_margin_balance_change20": ("margin_balance", "float_mcap"),
    "anu_margin_repayment_days20": ("margin_balance", "amount"),
    "anu_short_balance_ratio20": ("short_balance", "float_mcap"),
    "anu_northbound_quarter_holding_change": ("north_holding_shares", "float_shares"),
    "anu_small_float_size": (),
    "anu_low_price_lottery_interaction20": (),
    "anu_loss_small_high_pb": ("net_income_ttm", "book_equity"),  # plus float_mcap or close/volume/amount/outstanding_share
    "anu_st_risk_flag": ("is_st",),
    "anu_new_stock_speculation60": ("listing_age_days", "turnover"),
    "anu_theme_limit_up_breadth": ("theme_id",),  # plus limit_up OR close + upper_limit
    "anu_theme_crowding_percentile": ("theme_id", "amount"),
    "anu_pre_notice_runup20": ("announcements",),
    "anu_pre_notice_abnormal_volume20": ("announcements", "amount"),
    "anu_penalty_investigation_event": ("penalty_event",),
    "anu_inquiry_letter_event": ("inquiry_event",),
    "anu_risk_clarification_event": ("clarification_event",),
    "anu_futures_basis_adjusted": ("futures_basis",),
    "anu_futures_basis_term_slope": ("futures_basis_slope",),
    "anu_futures_restriction_regime": ("futures_restriction",),
    "anu_monetary_policy_surprise": ("monetary_surprise",),
    "anu_credit_impulse_vintage": ("credit_impulse",),
    "anu_policy_theme_exposure_event": ("policy_intensity", "policy_theme_exposure"),
}

MARKET_STATES = {
    "anu_futures_basis_adjusted", "anu_futures_basis_term_slope",
    "anu_futures_restriction_regime", "anu_monetary_policy_surprise",
    "anu_credit_impulse_vintage",
}


def compute_unusual_one(name: str, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if name not in REQUIRED:
        raise KeyError(f"unknown unusual factor: {name}")
    _require(data, name, REQUIRED[name])
    close, amount = data["close"], data.get("amount")
    if name == "anu_limit_run_height":
        limit = _limit_up(data, name)
        # Consecutive count ending at each day; reset to zero after non-limit.
        values = limit.to_numpy(dtype=float)
        out = np.zeros_like(values)
        for i in range(len(values)):
            if i == 0:
                out[i, :] = values[i, :]
            else:
                out[i, :] = np.where(values[i, :] > 0, out[i - 1, :] + 1, 0)
        return pd.DataFrame(out, index=close.index, columns=close.columns).where(close.notna())
    if name == "anu_limit_touch_failure20":
        upper = data["upper_limit"]
        touched = data["high"] >= upper - 0.005
        sealed = close >= upper - 0.005
        failure = (touched & ~sealed).astype(float)
        return _sum(failure, 20) / _sum(touched.astype(float), 20).replace(0, np.nan)
    if name == "anu_one_word_limit_ratio20":
        upper = data["upper_limit"]
        sealed = close >= upper - EPS
        one_word = sealed & (data["low"] >= upper - EPS)
        return _sum(one_word.astype(float), 20) / _sum(sealed.astype(float), 20).replace(0, np.nan)
    if name == "anu_board_promotion_rate120":
        limit = _limit_up(data, name).astype(float)
        prior_limit = limit.shift(1).fillna(0)
        # At t, the outcome of yesterday's limit-up is completed: today's
        # limit-up means promotion.  No future shift is involved.
        promoted = (prior_limit > 0) & (limit > 0)
        numerator = promoted.astype(float).rolling(120, min_periods=10).sum()
        denominator = (prior_limit > 0).astype(float).rolling(120, min_periods=10).sum()
        return numerator / denominator.replace(0, np.nan)
    if name == "anu_first_seal_time":
        return data["first_seal_minute"] / 240.0
    if name == "anu_limit_reopen_count":
        return data["reopen_count"]
    if name == "anu_close_seal_amount_ratio":
        return data["close_seal_amount"] / amount.where(amount > 0)
    if name == "anu_tail_return_deviation20":
        tail = np.log(close / data["price_1445"].where(data["price_1445"] > 0))
        return tail - _mean(tail, 20)
    if name == "anu_tail_amount_share20":
        share = data["tail_amount"] / amount.where(amount > 0)
        return share - _mean(share, 20)
    if name == "anu_pump_volume_upper_shadow5":
        ret5 = close / close.shift(5) - 1
        upper = (data["high"] - np.maximum(data["open"], close)) / (data["high"] - data["low"]).replace(0, np.nan)
        volume_ratio = _mean(amount, 5) / _mean(amount, 60)
        return ret5.clip(lower=0) * volume_ratio * _mean(upper, 5)
    if name in {"anu_small_order_imbalance20", "anu_large_order_imbalance20"}:
        prefix = "small" if name.startswith("anu_small") else "large"
        buy, sell = data[f"{prefix}_buy_amount"], data[f"{prefix}_sell_amount"]
        return _sum(buy - sell, 20) / _sum(buy + sell, 20).replace(0, np.nan)
    if name == "anu_order_size_split_skew20":
        small = data["small_buy_amount"] + data["small_sell_amount"]
        total = amount.where(amount > 0)
        share = small / total
        return share - _mean(share, 60)
    if name == "anu_retail_attention_abnormal20":
        attention = data["attention"]
        log_attention = np.log1p(attention.where(attention >= 0))
        median = log_attention.rolling(60, min_periods=30).median()
        mad = (log_attention - median).abs().rolling(60, min_periods=30).median()
        return (log_attention - median) / (1.4826 * mad).replace(0, np.nan)
    if name == "anu_holder_count_change":
        return _event_change(data["holder_count"])
    if name == "anu_holder_count_decline_streak":
        holder = data["holder_count"]
        delta = holder.diff()
        output = pd.DataFrame(np.nan, index=holder.index, columns=holder.columns)
        for j in range(holder.shape[1]):
            streak = 0
            current = np.nan
            for i in range(len(holder)):
                change = delta.iloc[i, j]
                if pd.notna(change) and change != 0:
                    streak = streak + 1 if change < 0 else 0
                    current = min(streak, 8)
                if pd.notna(holder.iloc[i, j]):
                    output.iloc[i, j] = current
        return output
    if name == "anu_avg_float_per_holder_change":
        per_holder = np.log(data["float_shares"] / data["holder_count"].where(data["holder_count"] > 0))
        return _event_change(per_holder)
    if name in {"anu_lhb_net_buy_ratio5", "anu_lhb_inst_net_buy_ratio5"}:
        prefix = "lhb_inst" if "inst" in name else "lhb"
        net = data[f"{prefix}_buy_amount"] - data[f"{prefix}_sell_amount"]
        return _sum(net, 5) / _sum(amount, 5).replace(0, np.nan)
    if name == "anu_lhb_inst_seat_count5":
        return _sum(data["lhb_inst_buy_seats"] + data["lhb_inst_sell_seats"], 5)
    if name == "anu_lhb_buy1_concentration":
        return data["lhb_buy1_amount"] / data["lhb_top5_buy_amount"].where(data["lhb_top5_buy_amount"] > 0)
    if name == "anu_lhb_seat_historical_car5":
        return data["lhb_buy_seat_prior_car5"]
    if name == "anu_block_discount20":
        discount = data["block_price"] / close - 1
        weighted = data["block_amount"] * discount
        return _sum(weighted, 20) / _sum(data["block_amount"], 20).replace(0, np.nan)
    if name == "anu_block_value_ratio20":
        return _sum(data["block_amount"], 20) / _sum(amount, 20).replace(0, np.nan)
    if name == "anu_insider_net_buy_ratio60":
        net = data["insider_buy_amount"] - data["insider_sell_amount"]
        return _sum(net, 60) / data["float_mcap"].where(data["float_mcap"] > 0)
    if name == "anu_lockup_pressure60":
        return data["lockup_shares_next60"] / data["float_shares"].where(data["float_shares"] > 0)
    if name == "anu_inst_ownership_change":
        return _event_change(data["inst_ownership_ratio"])
    if name == "anu_lhb_seat_network_centrality":
        return data["lhb_seat_network_centrality"]
    if name == "anu_margin_balance_change20":
        return (data["margin_balance"] - data["margin_balance"].shift(20)) / data["float_mcap"]
    if name == "anu_margin_repayment_days20":
        return data["margin_balance"] / _mean(amount, 20).replace(0, np.nan)
    if name == "anu_short_balance_ratio20":
        return _mean(data["short_balance"] / data["float_mcap"].where(data["float_mcap"] > 0), 20)
    if name == "anu_northbound_quarter_holding_change":
        ratio = data["north_holding_shares"] / data["float_shares"].where(data["float_shares"] > 0)
        return _event_change(ratio)
    if name == "anu_small_float_size":
        return -np.log(_float_mcap(data, name).where(_float_mcap(data, name) > 0))
    if name == "anu_low_price_lottery_interaction20":
        rmax = close.pct_change(fill_method=None).rolling(20, min_periods=10).max()
        return (_rank(-np.log(close.where(close > 0))) + _rank(rmax)) / 2
    if name == "anu_loss_small_high_pb":
        mcap = _float_mcap(data, name)
        pb = mcap / data["book_equity"].where(data["book_equity"] > 0)
        loss = (data["net_income_ttm"] < 0).astype(float)
        return (_rank(-np.log(mcap.where(mcap > 0))) + _rank(pb) + _rank(loss)) / 3
    if name == "anu_st_risk_flag":
        return data["is_st"].astype(float)
    if name == "anu_new_stock_speculation60":
        return (data["listing_age_days"] <= 60).astype(float) * _mean(data["turnover"], 20)
    if name == "anu_theme_limit_up_breadth":
        limit = _limit_up(data, name).astype(float)
        return _theme_group_stat(data["theme_id"], limit, "mean")
    if name == "anu_theme_crowding_percentile":
        theme_amount = _theme_group_stat(data["theme_id"], amount, "sum")
        share = theme_amount.div(amount.sum(axis=1).replace(0, np.nan), axis=0)
        return share.rolling(250, min_periods=120).rank(pct=True)
    if name == "anu_pre_notice_runup20":
        return _announcement_runup(data, name, False)
    if name == "anu_pre_notice_abnormal_volume20":
        return _announcement_runup(data, name, True)
    if name in {"anu_penalty_investigation_event", "anu_inquiry_letter_event", "anu_risk_clarification_event"}:
        key = {
            "anu_penalty_investigation_event": "penalty_event",
            "anu_inquiry_letter_event": "inquiry_event",
            "anu_risk_clarification_event": "clarification_event",
        }[name]
        return _days_since_latest_event(data[key])
    if name in MARKET_STATES:
        key = REQUIRED[name][0]
        state = data[key]
        exposure = data.get("stock_beta")
        if exposure is not None:
            state_values = state.iloc[:, 0].reindex(exposure.index).ffill()
            return exposure.mul(state_values, axis=0)
        if state.shape[1] != 1:
            raise ValueError(f"{name} market state must have one column or stock_beta exposure")
        return state
    if name == "anu_policy_theme_exposure_event":
        exposure = data["policy_theme_exposure"]
        intensity = data["policy_intensity"].iloc[:, 0].reindex(exposure.index).ffill()
        return exposure.mul(intensity, axis=0)
    raise KeyError(name)


def iter_unusual_factors(data: dict[str, pd.DataFrame], names: Iterable[str] | None = None,
                         *, strict: bool = False, errors: dict[str, str] | None = None):
    selected = list(names) if names is not None else CANDIDATE_NAMES
    unknown = sorted(set(selected) - set(CANDIDATE_NAMES))
    if unknown:
        raise KeyError(f"unknown unusual factors: {unknown}")
    for name in selected:
        try:
            yield name, compute_unusual_one(name, data)
            if errors is not None:
                errors.pop(name, None)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if errors is not None:
                errors[name] = message
            if strict:
                raise
            continue


def compute_unusual(data: dict[str, pd.DataFrame], names: Iterable[str] | None = None,
                    *, strict: bool = False, errors: dict[str, str] | None = None):
    return dict(iter_unusual_factors(data, names, strict=strict, errors=errors))
