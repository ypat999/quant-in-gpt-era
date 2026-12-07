import pandas as pd
import pytest

from quant_lab.factors.registry import available_factor_names

try:
    from quant_lab.factor_catalog_docs import DOC_FIELDS, build_documentation
except ImportError:
    build_documentation = None
    DOC_FIELDS = []


@pytest.mark.skipif(build_documentation is None, reason="documentation module pending")
def test_every_registered_factor_receives_nonempty_hypothesis_fields():
    names = available_factor_names(include_blocked=True)
    frame = pd.DataFrame({"name": names, "family": "unknown"})
    documented = build_documentation(frame)
    assert len(documented) == len(names)
    assert set(DOC_FIELDS).issubset(documented.columns)
    for field in DOC_FIELDS:
        assert documented[field].fillna("").str.strip().ne("").all(), field
    assert documented.profit_logic.str.contains("承诺收益|保证|稳赚").sum() == 0


@pytest.mark.skipif(build_documentation is None, reason="documentation module pending")
def test_specific_factor_families_have_distinct_guidance():
    frame = pd.DataFrame([
        {"name": "ret_12_1", "family": "jkp153", "theme": "Momentum"},
        {"name": "anu_lhb_institution_net_buy", "family": "unusual50", "theme": "institutional_behavior"},
        {"name": "be_me", "family": "jkp153", "theme": "Value"},
        {"name": "alpha001", "family": "alpha101", "theme": "WorldQuant Alpha101"},
    ])
    out = build_documentation(frame).set_index("name")
    assert "趋势" in out.loc["ret_12_1", "profit_logic"] or "动量" in out.loc["ret_12_1", "scenario"]
    assert "PIT" in out.loc["be_me", "failure_modes"] or "财务" in out.loc["be_me", "scenario"]
    assert "龙虎榜" in out.loc["anu_lhb_institution_net_buy", "scenario"] or "席位" in out.loc["anu_lhb_institution_net_buy", "profit_logic"]
