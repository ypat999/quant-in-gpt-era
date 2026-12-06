import json
import re
from pathlib import Path

import pandas as pd

from quant_lab.factors.a_share_unusual import (
    CANDIDATE_NAMES,
    SOURCE_PATH,
    unusual_candidates_catalog,
    validate_definitions,
)

ROOT = Path(__file__).resolve().parents[1]


def test_fifty_unique_traceable_candidates_and_sources():
    validate_definitions()
    frame = unusual_candidates_catalog()
    assert len(frame) == 50
    assert frame["name"].nunique() == 50
    assert set(frame["name"]) == set(CANDIDATE_NAMES)
    assert frame["formula"].str.len().gt(0).all()
    assert frame["pit_guard"].str.len().gt(0).all()
    assert frame["research_caveat"].str.len().gt(0).all()
    assert set(frame["implementation_status"]) == {"formula_implemented_data_dependent"}
    assert (frame["direction"] == 0).all()

    payload = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    sources = payload["sources"]
    assert len(sources) >= 25
    source_ids = {source["id"] for source in sources}
    assert len(source_ids) == len(sources)
    for source in sources:
        assert source["url"].startswith(("https://", "http://"))
        assert source["source_tier"]
    used = {item for value in frame["source_ids"] for item in value.split(",")}
    assert used == source_ids


def test_no_name_collision_with_existing_factor_catalogs():
    names = set()
    for relative in (
        "catalog/a_share_50.csv",
        "catalog/alpha101.csv",
        "catalog/alpha158.csv",
        "catalog/jkp_153.csv",
    ):
        names.update(pd.read_csv(ROOT / relative)["name"].astype(str))
    assert not (set(CANDIDATE_NAMES) & names)


def test_requested_unusual_themes_are_all_represented():
    frame = unusual_candidates_catalog()
    themes = set(frame["theme"])
    assert {
        "limit_board", "microstructure", "retail_ownership",
        "institutional_behavior", "leverage_northbound", "speculation_theme",
        "regulation_event", "macro_policy",
    } <= themes
    text = (frame["name"] + " " + frame["proxy_for"] + " " + frame["formula"]).str.lower()
    for token in ("holder", "lhb", "margin", "short", "northbound", "st_risk",
                  "penalty", "inquiry", "futures", "monetary", "policy", "pump"):
        assert text.str.contains(re.escape(token), regex=True).any(), token


def test_every_candidate_has_an_explicit_data_path_and_pit_guard():
    frame = unusual_candidates_catalog()
    allowed = {
        "pilot_existing_panel", "needs_reference_data", "needs_minute_or_orderbook",
        "needs_external_pit_data", "needs_event_and_text_data",
        "needs_concept_membership_pit", "market_state_data_required",
        "official_policy_timeline_required",
    }
    assert set(frame["status"]) <= allowed
    # These are deliberately the only candidates marked as pilotable with the
    # current daily panel; all others require new reference/event/macro data.
    pilot = frame[frame["status"] == "pilot_existing_panel"]["name"].tolist()
    assert pilot == [
        "anu_pump_volume_upper_shadow5",
        "anu_small_float_size",
        "anu_low_price_lottery_interaction20",
    ]
    assert frame.loc[frame["name"] == "anu_pre_notice_runup20", "frequency"].iloc[0] == "event_post_publication"
    assert "never backfill" in frame.loc[
        frame["name"] == "anu_pre_notice_runup20", "pit_guard"
    ].iloc[0].lower()
    assert "2024-05-13" in json.dumps(
        json.loads(SOURCE_PATH.read_text(encoding="utf-8")), ensure_ascii=False
    )
