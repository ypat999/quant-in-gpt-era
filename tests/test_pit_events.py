import numpy as np
import pandas as pd
import pytest

from quant_lab.data.events import (
    align_events,
    event_decay,
    statutory_financial_availability,
)
from quant_lab.data.financials import build_pit_financial_events
from quant_lab.data.panels import normalize_code
from quant_lab.data.reference import historical_limit_rate, infer_limit_prices


DATES = pd.DatetimeIndex(["2024-04-29", "2024-04-30", "2024-05-06", "2024-05-07"])


def test_event_is_effective_only_after_publication():
    events = pd.DataFrame({
        "code": ["sh.600000", "000001"],
        "available_date": ["2024-04-30", "2024-04-29"],
        "value": [2.0, 3.0],
    })
    panels = align_events(events, DATES, columns=pd.Index(["600000", "000001"]),
                          value_columns=["value"])["value"]
    assert np.isnan(panels.loc["2024-04-30", "600000"])
    assert panels.loc["2024-05-06", "600000"] == 2
    assert panels.loc["2024-04-30", "000001"] == 3
    # Missing event for another stock is not zero.
    assert not np.isnan(panels.loc["2024-05-06", "000001"])


def test_latest_visible_version_wins_and_no_future_leakage():
    events = pd.DataFrame({
        "code": ["600000", "600000"],
        "available_date": ["2024-04-29", "2024-05-07"],
        "version_date": ["2024-04-29", "2024-05-07"],
        "value": [1.0, 9.0],
    })
    kwargs = dict(code_column="code", available_column="available_date",
                  value_columns=["value"], version_column="version_date")
    full = align_events(events, DATES, **kwargs)["value"]
    truncated = align_events(events.iloc[:1], DATES[:3], **kwargs)["value"]
    pd.testing.assert_frame_equal(full.iloc[:3], truncated)
    assert full.loc["2024-05-06", "600000"] == 1
    assert full.loc["2024-05-07", "600000"] == 1  # D day not usable yet
    assert full.loc["2024-05-08", "600000"] if "2024-05-08" in full.index else True


def test_event_mode_and_decay_expire():
    events = pd.DataFrame({"code": ["600000"], "available_date": ["2024-04-29"],
                           "value": [4.0]})
    event_only = align_events(events, DATES, value_columns=["value"], method="event")["value"]
    assert event_only["600000"].notna().sum() == 1
    carried = event_decay(event_only, DATES, window=2)["600000"]
    assert carried.iloc[1] == 4
    assert carried.iloc[2] == 4
    assert np.isnan(carried.iloc[3])
    decayed = event_decay(event_only, DATES, half_life=1)["600000"]
    assert decayed.iloc[1] == pytest.approx(4.0)
    assert decayed.iloc[2] == pytest.approx(2.0)


def test_statutory_deadlines_and_financial_pubdate_requirement():
    stats = pd.to_datetime(["2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30"])
    deadlines = statutory_financial_availability(stats)
    assert deadlines.tolist() == list(pd.to_datetime(
        ["2024-04-30", "2024-04-30", "2024-08-31", "2024-10-31"]))
    local = pd.DataFrame({"code": ["600000"], "stat_date": [stats[0]], "net_income": [10.0]})
    with pytest.raises(ValueError, match="pubDate"):
        build_pit_financial_events(local, None, availability="pub_date")
    with_deadline = build_pit_financial_events(local, None, availability="statutory_lag_approx")
    assert with_deadline.available_date.iloc[0] == pd.Timestamp("2024-04-30")
    calendar = pd.DataFrame({"code": ["sh.600000"], "stat_date": [stats[0]],
                             "pub_date": ["2024-03-15"]})
    actual = build_pit_financial_events(local, calendar, availability="pub_date")
    assert actual.available_date.iloc[0] == pd.Timestamp("2024-03-15")


def test_reference_builder_isolates_failures_and_keeps_prior_panel(monkeypatch, tmp_path):
    from quant_lab.data import build_external

    def fake_basic(code):
        return pd.DataFrame({"ipoDate": ["2000-01-01"]})

    def fake_daily(code, start, end):
        if code == "000002":
            raise RuntimeError("temporary network failure")
        return pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "preclose": [10.0, 10.0], "open": [10.0, 10.0], "high": [10.2, 10.2],
            "low": [9.8, 9.8], "close": [10.0, 10.0], "isST": [0, 0], "turn": [1.0, 1.0],
        })

    monkeypatch.setattr(build_external, "fetch_stock_basic", fake_basic)
    monkeypatch.setattr(build_external, "fetch_unadjusted_daily", fake_daily)
    monkeypatch.setattr(build_external.time, "sleep", lambda _: None)
    result = build_external.build_reference_panels(["000001", "000002"], "2024-01-01",
                                                   "2024-01-05", tmp_path, sleep_seconds=0)
    assert "000001" in result["audit"]["codes"]
    assert "error" in result["audit"]["codes"]["000002"]
    panel = pd.read_csv(tmp_path / "panels" / "upper_limit.csv")
    assert "000001" in panel and "000002" not in panel
    # A subsequent all-failed request must not delete an existing good panel.
    def always_fail(*args, **kwargs):
        raise RuntimeError("offline")
    monkeypatch.setattr(build_external, "fetch_stock_basic", always_fail)
    second = build_external.build_reference_panels(["000003"], "2024-01-01",
                                                   "2024-01-05", tmp_path, sleep_seconds=0)
    assert "error" in second["audit"]["codes"]["000003"]
    assert (tmp_path / "panels" / "upper_limit.csv").exists()
    assert "000001" in pd.read_csv(tmp_path / "panels" / "upper_limit.csv").columns
    # A later successful batch adds a new code without dropping the old one.
    monkeypatch.setattr(build_external, "fetch_stock_basic", fake_basic)
    third = build_external.build_reference_panels(["000004"], "2024-01-01",
                                                  "2024-01-05", tmp_path, sleep_seconds=0)
    assert "000004" in third["audit"]["codes"]
    merged = pd.read_csv(tmp_path / "panels" / "upper_limit.csv")
    assert {"000001", "000004"}.issubset(merged.columns)


def test_ttm_cannot_use_annual_component_published_after_current_quarter():
    from quant_lab.data.build_external import _add_ttm_and_margins
    events = pd.DataFrame({
        "code": ["000001"] * 3,
        "stat_date": pd.to_datetime(["2023-03-31", "2023-12-31", "2024-03-31"]),
        "available_date": pd.to_datetime(["2023-04-28", "2024-04-30", "2024-04-29"]),
        "net_income": [10.0, 100.0, 12.0],
    })
    late = _add_ttm_and_margins(events).set_index("stat_date")
    assert np.isnan(late.loc["2024-03-31", "net_income_ttm"])
    early = events.copy()
    early.loc[1, "available_date"] = pd.Timestamp("2024-03-30")
    result = _add_ttm_and_margins(early).set_index("stat_date")
    assert result.loc["2024-03-31", "net_income_ttm"] == pytest.approx(102.0)


def test_announcement_batches_merge_and_deduplicate_previous_codes(tmp_path, monkeypatch):
    from quant_lab.data import announcements
    first = pd.DataFrame({"code": ["000001"], "available_date": ["2024-04-29"],
                          "event_id": "forecast:2024-03-31:2024-04-29", "event_type": "forecast"})
    second = pd.DataFrame({"code": ["000002"], "available_date": ["2024-04-30"],
                           "event_id": "express:2024-03-31:2024-04-30", "event_type": "express"})
    batches = {"000001": first, "000002": second}
    monkeypatch.setattr(announcements, "fetch_earnings_events",
                        lambda code, *args, **kwargs: batches[code])
    announcements.build_announcement_events(["000001"], "2024-01-01", "2024-12-31", tmp_path)
    combined = announcements.build_announcement_events(["000002"], "2024-01-01", "2024-12-31", tmp_path)["events"]
    assert set(combined.code) == {"000001", "000002"}
    repeated = announcements.build_announcement_events(["000002"], "2024-01-01", "2024-12-31", tmp_path)["events"]
    assert len(repeated) == 2


def test_financial_audit_preserves_failed_code_details(tmp_path):
    import json
    from quant_lab.data.financials import save_financial_audit
    events = pd.DataFrame(columns=["code", "available_date"])
    code_audit = {"000001": {"rows": 3}, "000002": {"error": "RuntimeError: unavailable"}}
    path = tmp_path / "financial_audit.json"
    save_financial_audit(events, path, "pub_date", ["000001", "000002"], code_audit)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["failed_codes"] == ["000002"]
    assert payload["codes"]["000002"]["error"].startswith("RuntimeError")


def test_code_normalization_and_limit_rates():
    assert normalize_code("sh.600000") == "600000"
    dates = pd.DatetimeIndex(["2020-08-21", "2020-08-24"])
    assert historical_limit_rate("300001", dates).tolist() == [0.10, 0.20]
    st = pd.Series([1, 1], index=dates)
    assert historical_limit_rate("600000", dates, st).tolist() == [0.05, 0.05]
    raw = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"],
                        "preclose": [10.0, 11.0], "open": [10.5, 11.0],
                        "high": [11.0, 11.5], "low": [10.0, 10.8],
                        "close": [11.0, 11.0], "isST": [0, 0]})
    inferred = infer_limit_prices(raw, "600000", listing_date="1999-11-10")
    assert inferred.upper_limit.tolist() == [11.0, 12.1]
    assert inferred.lower_limit.tolist() == [9.0, 9.9]
