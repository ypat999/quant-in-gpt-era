import numpy as np
import pandas as pd
import pytest

from quant_lab.factors.a_share_unusual import CANDIDATE_NAMES
from quant_lab.factors.a_share_unusual_engine import (
    MARKET_STATES,
    REQUIRED,
    compute_unusual,
    compute_unusual_one,
)
from quant_lab.factors.base import MissingInputsError


@pytest.fixture()
def panel():
    dates = pd.bdate_range("2024-01-02", periods=150)
    columns = ["000001", "600000"]
    rng = np.random.default_rng(42)
    close = pd.DataFrame(10 + np.cumsum(rng.normal(0, 0.1, (150, 2)), axis=0),
                         index=dates, columns=columns)
    close = close.clip(lower=2)
    # One completed intraday touch that fails to close at the upper limit.
    high = close * 1.03
    data = {
        "close": close,
        "open": close.shift(1).fillna(close),
        "high": close * 1.03,
        "low": close * 0.97,
        "volume": pd.DataFrame(1e6, index=dates, columns=columns),
        "amount": close * 1e6,
        "outstanding_share": pd.DataFrame(1e8, index=dates, columns=columns),
        "float_shares": pd.DataFrame(1e8, index=dates, columns=columns),
        "float_mcap": close * 1e8,
        "upper_limit": close * 1.1,
        "turnover": pd.DataFrame(1.0, index=dates, columns=columns),
        "listing_age_days": pd.DataFrame(1000, index=dates, columns=columns),
        "is_st": pd.DataFrame(0.0, index=dates, columns=columns),
        "theme_id": pd.DataFrame("T1", index=dates, columns=columns),
        "announcements": pd.DataFrame({"code": ["000001"], "available_date": [dates[125]],
                                       "event_id": ["e1"]}),
        "policy_theme_exposure": pd.DataFrame(1.0, index=dates, columns=columns),
    }
    data["high"].iloc[110, 0] = data["upper_limit"].iloc[110, 0]
    data["close"].iloc[111, 0] = data["upper_limit"].iloc[111, 0]
    data["low"].iloc[111, 0] = data["upper_limit"].iloc[111, 0]
    # Add every external event/input as a finite aligned panel.  Tests of data
    # absence below verify that these synthetic fixtures are not interpreted as
    # real market coverage.
    for name, fields in REQUIRED.items():
        for field in fields:
            if field in data or field == "limit_up":
                continue
            if field in {"penalty_event", "inquiry_event", "clarification_event"}:
                frame = pd.DataFrame(np.nan, index=dates, columns=columns)
                frame.iloc[130, 0] = 1
            elif field == "policy_intensity":
                frame = pd.DataFrame(0.0, index=dates, columns=["MARKET"])
                frame.iloc[130, 0] = 1
            elif field in {"futures_basis", "futures_basis_slope", "futures_restriction",
                           "monetary_surprise", "credit_impulse"}:
                frame = pd.DataFrame(0.01, index=dates, columns=["MARKET"])
            elif field == "attention":
                values = 100 + np.arange(len(dates))[:, None] + np.arange(len(columns))[None, :]
                frame = pd.DataFrame(values, index=dates, columns=columns)
            elif field == "holder_count":
                frame = pd.DataFrame(10000.0, index=dates, columns=columns)
                frame.iloc[100:, 0] = 9000
            elif field == "inst_ownership_ratio":
                frame = pd.DataFrame(0.1, index=dates, columns=columns)
                frame.iloc[100:, 0] = 0.2
            elif field == "north_holding_shares":
                frame = pd.DataFrame(1e6, index=dates, columns=columns)
                frame.iloc[100:, 0] = 2e6
            elif field in {"lhb_buy_seat_prior_car5", "lhb_seat_network_centrality"}:
                frame = pd.DataFrame(np.nan, index=dates, columns=columns)
                frame.iloc[130, 0] = 0.02
            elif field == "lockup_shares_next60":
                frame = pd.DataFrame(0.0, index=dates, columns=columns)
            else:
                frame = pd.DataFrame(1.0, index=dates, columns=columns)
            data[field] = frame
    return data


def test_all_candidates_have_contract_and_can_compute(panel):
    assert set(CANDIDATE_NAMES) == set(REQUIRED)
    outputs = compute_unusual(panel, strict=True)
    assert len(outputs) == 50
    for name, result in outputs.items():
        assert isinstance(result, pd.DataFrame), name
        assert not np.isinf(result.to_numpy()[np.isfinite(result.to_numpy())]).any(), name
        if name in MARKET_STATES:
            assert result.shape[1] == 1 or result.shape[1] == 2
        elif name not in {"anu_pre_notice_runup20", "anu_pre_notice_abnormal_volume20"}:
            assert result.notna().any().any(), name


def test_missing_external_input_is_explicit_not_zero(panel):
    panel.pop("lhb_inst_buy_amount")
    with pytest.raises(MissingInputsError, match="lhb_inst_buy_amount"):
        compute_unusual_one("anu_lhb_inst_net_buy_ratio5", panel)
    errors = {}
    outputs = compute_unusual(panel, ["anu_lhb_inst_net_buy_ratio5", "anu_small_float_size"],
                              errors=errors)
    assert list(outputs) == ["anu_small_float_size"]
    assert "lhb_inst_buy_amount" in errors["anu_lhb_inst_net_buy_ratio5"]


def test_limit_height_and_failure_reference(panel):
    close, upper = panel["close"], panel["upper_limit"]
    panel["high"].iloc[110, 0] = upper.iloc[110, 0]
    limit_close = upper - 0.01
    close.iloc[100:103, 0] = limit_close.iloc[100:103, 0]
    upper.iloc[100:103, 0] = limit_close.iloc[100:103, 0]
    height = compute_unusual_one("anu_limit_run_height", panel)
    assert height.iloc[102, 0] == 3
    assert height.iloc[103, 0] == 0


def test_holder_change_only_on_disclosure_rows_then_carried(panel):
    result = compute_unusual_one("anu_holder_count_change", panel)
    assert result.iloc[99, 0] == 0 or np.isnan(result.iloc[99, 0])
    assert result.iloc[100, 0] == pytest.approx(-0.1)
    assert result.iloc[101, 0] == pytest.approx(-0.1)


def test_announcement_runup_is_not_backfilled(panel):
    runup = compute_unusual_one("anu_pre_notice_runup20", panel)
    assert runup.iloc[:126, 0].isna().all()
    assert np.isfinite(runup.iloc[126, 0])
    volume = compute_unusual_one("anu_pre_notice_abnormal_volume20", panel)
    assert volume.iloc[:126, 0].isna().all()
    assert np.isfinite(volume.iloc[126, 0])


def test_weekend_announcement_uses_next_session_and_short_history():
    dates = pd.bdate_range("2024-01-02", periods=35)
    close = pd.DataFrame({"000001": np.linspace(10, 11, len(dates)), "600000": 20.0}, index=dates)
    amount = pd.DataFrame(1e8, index=dates, columns=close.columns)
    saturday = pd.Timestamp("2024-02-03")
    events = pd.DataFrame({"code": ["000001"], "available_date": [saturday], "event_id": ["weekend"]})
    data = {"close": close, "amount": amount, "announcements": events}
    result = compute_unusual_one("anu_pre_notice_runup20", data)
    first_after = close.index[close.index > saturday][0]
    assert np.isfinite(result.loc[first_after, "000001"])
    assert result.loc[:first_after].iloc[:-1, 0].isna().all()
    assert result["600000"].isna().all()


def test_future_data_does_not_change_past_values(panel):
    names = ["anu_pump_volume_upper_shadow5", "anu_holder_count_change",
             "anu_limit_touch_failure20", "anu_margin_balance_change20"]
    before = {name: compute_unusual_one(name, panel).copy() for name in names}
    for field in ("close", "high", "low", "open", "amount", "margin_balance", "upper_limit"):
        panel[field].iloc[120:] *= 1.5
    panel["holder_count"].iloc[120:, 0] = 12345
    after = {name: compute_unusual_one(name, panel) for name in names}
    for name in names:
        np.testing.assert_allclose(before[name].iloc[:119].to_numpy(),
                                   after[name].iloc[:119].to_numpy(),
                                   rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=name)
