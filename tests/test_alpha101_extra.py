import numpy as np
import pandas as pd
import pytest

from quant_lab.factors import alpha101_extra as extra
from quant_lab.factors.alpha101 import (
    _NAMES,
    EXTRA_NAMES,
    alpha101_catalog,
    compute_alpha101,
)
from quant_lab.factors.base import MissingInputsError

TARGET_NUMBERS = [48, 56, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100]
TARGET_NAMES = [f"alpha{number:03d}" for number in TARGET_NUMBERS]

# Key expressions copied from arXiv:1601.00991v2 Appendix A.  These fragments
# intentionally distinguish e.g. sum(adv180, ...) from mean(adv180, ...), and
# preserve the exact IndClass level used by each formula.
FORMULA_REFERENCES = {
    "alpha048": [
        "correlation(delta(close, 1), delta(delay(close, 1), 1), 250)",
        "IndClass.subindustry", "sum(((delta(close, 1) / delay(close, 1))^2), 250)",
    ],
    "alpha056": ["sum(returns, 10) / sum(sum(returns, 2), 3)", "rank((returns * cap))"],
    "alpha058": ["IndNeutralize(vwap, IndClass.sector)", "volume, 3.92795", "5.50322"],
    "alpha059": ["IndNeutralize(((vwap * 0.728317)", "IndClass.industry", "4.25197"],
    "alpha063": [
        "delta(IndNeutralize(close, IndClass.industry), 2.25164)",
        "sum(adv180, 37.2467)", "13.557", "12.2883",
    ],
    "alpha067": [
        "high - ts_min(high, 2.14593)", "IndNeutralize(vwap, IndClass.sector)",
        "IndNeutralize(adv20, IndClass.subindustry)", "6.02936",
    ],
    "alpha069": [
        "ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2.72412), 4.79344)",
        "close * 0.490655", "adv20, 4.92416", "9.0615",
    ],
    "alpha070": [
        "rank(delta(vwap, 1.29456))", "IndNeutralize(close, IndClass.industry)",
        "adv50, 17.8256", "17.9171",
    ],
    "alpha076": [
        "delta(vwap, 1.24383), 11.8259", "IndNeutralize(low, IndClass.sector)",
        "adv81, 8.14941", "Ts_Rank(correlation", "19.383",
    ],
    "alpha079": [
        "IndNeutralize(((close * 0.60733)", "IndClass.sector", "1.23438",
        "Ts_Rank(vwap, 3.60973)", "Ts_Rank(adv150, 9.18637)", "14.6644",
    ],
    "alpha080": [
        "rank(Sign(delta(IndNeutralize(((open * 0.868128)", "IndClass.industry",
        "4.04545", "high, adv10, 5.11456", "5.53756",
    ],
    "alpha082": [
        "delta(open, 1.46063), 14.8717", "IndNeutralize(volume, IndClass.sector)",
        "17.4842", "6.92131", "13.4283",
    ],
    "alpha087": [
        "close * 0.369701", "1.91233", "IndNeutralize(adv81, IndClass.industry)",
        "abs(correlation", "13.4132", "14.4535",
    ],
    "alpha089": [
        "low * 0.967285", "adv10, 6.94279",
        "delta(IndNeutralize(vwap, IndClass.industry), 3.48158)", "15.3012",
    ],
    "alpha090": [
        "close - ts_max(close, 4.66719)", "IndNeutralize(adv40, IndClass.subindustry)",
        "low, 5.38375", "3.21856",
    ],
    "alpha091": [
        "decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9.74928), 16.398), 3.83219)",
        "correlation(vwap, adv30, 4.01303)", "2.6809", "4.8667",
    ],
    "alpha093": [
        "correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17.4193)",
        "19.848", "7.54455", "close * 0.524434", "16.2664",
    ],
    "alpha097": [
        "low * 0.721001", "IndClass.industry", "3.3705", "20.4523",
        "Ts_Rank(low, 7.87871)", "Ts_Rank(adv60, 17.255)", "4.97547",
        "18.5925", "15.7152", "6.71659",
    ],
    "alpha100": [
        "1.5 * scale(indneutralize(indneutralize(rank", "IndClass.subindustry",
        "correlation(close, rank(adv20), 5)", "rank(ts_argmin(close, 30))",
        "(volume / adv20)",
    ],
}


def make_panel(rows=330, codes=6, seed=42):
    dates = pd.bdate_range("2023-01-02", periods=rows)
    columns = [f"{i:06d}" for i in range(codes)]
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 0.2, (rows, codes)), axis=0),
        index=dates, columns=columns,
    )
    open_ = close.shift(1).fillna(close) * (1 + rng.normal(0, 0.001, close.shape))
    high = pd.DataFrame(
        np.maximum(close.to_numpy(), open_.to_numpy()) * (1 + rng.uniform(0.002, 0.01, close.shape)),
        index=dates, columns=columns,
    )
    low = pd.DataFrame(
        np.minimum(close.to_numpy(), open_.to_numpy()) * (1 - rng.uniform(0.002, 0.01, close.shape)),
        index=dates, columns=columns,
    )
    volume = pd.DataFrame(
        rng.integers(1000, 10000, (rows, codes)), index=dates, columns=columns, dtype=float
    )
    sector_labels = np.where(np.arange(codes) % 2 == 0, "S0", "S1")
    industry_labels = [f"I{i // 2}" for i in range(codes)]
    subindustry_labels = [f"J{i // 2}" for i in range(codes)]

    def repeated(labels):
        return pd.DataFrame(np.tile(labels, (rows, 1)), index=dates, columns=columns)

    return {
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "amount": close * volume * 100,
        "market_cap": close * 1e8,
        "sector": repeated(sector_labels),
        "industry": repeated(industry_labels),
        "subindustry": repeated(subindustry_labels),
    }


def test_exact_19_names_and_catalog_formula_references():
    assert tuple(EXTRA_NAMES) == tuple(TARGET_NAMES)
    assert set(FORMULA_REFERENCES) == set(TARGET_NAMES)
    catalog = alpha101_catalog().set_index("name")
    assert len(catalog) == 101
    assert (catalog["status"] == "implemented_pandas").all()
    for name in TARGET_NAMES:
        row = catalog.loc[name]
        assert row["formula"] == extra.PAPER_FORMULAS[name]
        assert row["definition_url"] == extra.PAPER_PDF_URL
        assert "advN=rolling mean(amount,N)" in row["notes"]
        assert "UNKNOWN" in row["notes"]
        for fragment in FORMULA_REFERENCES[name]:
            assert fragment in row["formula"], (name, fragment)
    assert "cap unit/currency" in catalog.loc["alpha056", "notes"]


def test_all_19_execute_with_expected_shape_and_finite_values():
    data = make_panel()
    result = compute_alpha101(data, names=TARGET_NAMES)
    assert list(result) == TARGET_NAMES
    for name, frame in result.items():
        assert frame.shape == data["close"].shape, name
        assert frame.index.equals(data["close"].index), name
        assert frame.columns.equals(data["close"].columns), name
        values = frame.to_numpy(dtype=float)
        assert not np.isinf(values).any(), name
        assert np.isfinite(values).sum() > 0, name
        # Longest windows are 250 days (alpha048), so day 250 onward should be
        # populated for ordinary non-singleton industry groups.
        assert np.isfinite(frame.iloc[260:].to_numpy()).any(), name


def test_merge_preserves_original_82_and_full_inputs_yield_101():
    bare = make_panel()
    for key in ("market_cap", "sector", "industry", "subindustry"):
        bare.pop(key)
    old = compute_alpha101(bare)
    assert len(old) == 82
    assert set(old) == _NAMES
    assert "alpha048" not in old and "alpha100" not in old

    full = compute_alpha101(make_panel())
    assert len(full) == 101
    assert set(full) == set(alpha101_catalog()["name"])


def test_missing_cap_and_industry_raise_precise_inputs():
    data = make_panel()
    data.pop("market_cap")
    with pytest.raises(MissingInputsError) as cap_error:
        compute_alpha101(data, names=["alpha056"])
    assert cap_error.value.factor == "alpha056"
    assert any("market_cap" in item for item in cap_error.value.missing)

    expected = {
        "alpha048": "subindustry", "alpha058": "sector", "alpha059": "industry",
        "alpha063": "industry", "alpha067": "sector", "alpha069": "industry",
        "alpha070": "industry", "alpha076": "sector", "alpha079": "sector",
        "alpha080": "industry", "alpha082": "sector", "alpha087": "industry",
        "alpha089": "industry", "alpha090": "subindustry", "alpha091": "industry",
        "alpha093": "industry", "alpha097": "industry", "alpha100": "subindustry",
    }
    for name, level in expected.items():
        without_industry = make_panel()
        for key in ("sector", "industry", "subindustry"):
            without_industry.pop(key)
        with pytest.raises(MissingInputsError) as error:
            compute_alpha101(without_industry, names=[name])
        assert error.value.factor == name
        assert any(level in item for item in error.value.missing), (name, error.value.missing)
        if name == "alpha067":
            assert any("subindustry" in item for item in error.value.missing)


def test_generic_industry_proxy_and_unknown_group_semantics():
    data = make_panel(rows=40, codes=4)
    # Only the existing generic industry panel is supplied: it is a disclosed
    # coarse proxy for sector/subindustry, not a reconstructed hierarchy.
    for key in ("sector", "subindustry"):
        data.pop(key)
    result = compute_alpha101(data, names=["alpha048", "alpha058", "alpha059"])
    assert set(result) == {"alpha048", "alpha058", "alpha059"}

    date = data["close"].index[0]
    x = pd.DataFrame([[1.0, 3.0, 10.0, 20.0]], index=[date], columns=list("ABCD"))
    groups = pd.DataFrame([["A", "A", None, ""]], index=[date], columns=list("ABCD"))
    neutral = extra.indneutralize(x, groups)
    np.testing.assert_allclose(neutral.loc[date].to_numpy(), [-1.0, 1.0, -5.0, 5.0])

    # A static code->label Series is accepted as well.
    static = pd.Series({"000000": "A", "000001": "A", "000002": "B", "000003": "B"})
    context = extra.Context(data, "alpha059")
    context.data = {"industry": static}
    aligned = context.industry("industry")
    assert aligned.loc[date, "000000"] == "A"
    assert aligned.loc[date, "000003"] == "B"


def test_alpha056_exact_rank_expression_and_cap_unit_invariance():
    data = make_panel(rows=24, codes=4)
    actual = compute_alpha101(data, names=["alpha056"])["alpha056"]
    returns = data["close"].pct_change()
    ratio = returns.rolling(10, min_periods=10).sum() / (
        returns.rolling(2, min_periods=2).sum().rolling(3, min_periods=3).sum()
    )
    expected = -(
        ratio.rank(axis=1, method="average", pct=True)
        * (returns * data["market_cap"]).rank(axis=1, method="average", pct=True)
    )
    pd.testing.assert_frame_equal(actual, expected)

    scaled = dict(data)
    scaled["market_cap"] = data["market_cap"] * 1e6
    scaled_actual = compute_alpha101(scaled, names=["alpha056"])["alpha056"]
    pd.testing.assert_frame_equal(actual, scaled_actual)


def test_alpha048_exact_neutralized_reference_at_last_date():
    data = make_panel(rows=255, codes=4)
    name = "alpha048"
    actual = compute_alpha101(data, names=[name])[name].iloc[-1]
    close = data["close"]
    dc1 = close.diff()
    correlation = dc1.rolling(250, min_periods=250).corr(dc1.shift(1))
    raw = correlation * dc1 / close
    groups = data["subindustry"].iloc[-1]
    neutral = raw.iloc[-1].copy()
    for label in groups.unique():
        mask = groups.eq(label)
        neutral.loc[mask] = raw.iloc[-1].loc[mask] - raw.iloc[-1].loc[mask].mean()
    denominator = (dc1 / close.shift(1)) ** 2
    denominator = denominator.rolling(250, min_periods=250).sum().iloc[-1]
    expected = neutral / denominator
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-10)


def test_decay_linear_uses_current_day_largest_weight_and_floor_windows():
    dates = pd.bdate_range("2024-01-01", periods=3)
    x = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=dates)
    decayed = extra.decay_linear(x, 3)
    assert decayed["A"].iloc[:2].isna().all()
    assert decayed["A"].iloc[-1] == pytest.approx((1 * 1 + 2 * 2 + 3 * 3) / 6)
    assert extra._window(3.92795) == 3
    assert extra._window(19.848) == 19


def test_alpha100_applies_subindustry_neutralization_twice_to_first_term(monkeypatch):
    data = make_panel(rows=45, codes=4)
    calls = []
    original = extra.indneutralize

    def counting_neutralize(x, groups):
        calls.append(groups)
        return original(x, groups)

    monkeypatch.setattr(extra, "indneutralize", counting_neutralize)
    extra.compute_extra("alpha100", data)
    assert len(calls) == 3  # twice on rank(loc*volume), once on the second term


@pytest.mark.parametrize("name", TARGET_NAMES)
def test_no_future_data_affects_past_values(name):
    data = make_panel(rows=300, codes=6)
    cutoff = data["close"].index[259]
    before = extra.compute_extra(name, data)

    future = data["close"].index[260:]
    for field in ("open", "high", "low", "close", "volume", "amount", "market_cap"):
        data[field].loc[future] = data[field].loc[future] * 1.37 + 11.0
    for level in ("sector", "industry", "subindustry"):
        frame = data[level]
        data[level].loc[future] = "FUTURE_CHANGED"
    after = extra.compute_extra(name, data)

    pd.testing.assert_frame_equal(
        before.loc[:cutoff], after.loc[:cutoff],
        check_exact=False, rtol=1e-10, atol=1e-10,
    )
