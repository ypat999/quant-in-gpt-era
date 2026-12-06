import numpy as np
import pandas as pd

from quant_lab.data.industry import (
    align_industry_to_trading_dates,
    extract_industry_group,
    industry_coverage,
    normalize_industry_code,
    normalize_industry_snapshots,
)


def test_code_and_industry_normalization():
    assert normalize_industry_code("sh.600000") == "600000"
    assert normalize_industry_code("sz.000001") == "000001"
    assert normalize_industry_code("bj.920001") == "920001"
    assert normalize_industry_code("600000") == "600000"
    assert normalize_industry_code("not-a-code") == ""
    assert extract_industry_group("J66货币金融服务") == "J66"
    assert extract_industry_group("C39计算机、通信和其他电子设备制造业") == "C39"
    assert extract_industry_group("") == ""


def test_industry_effective_only_after_update_date():
    dates = pd.bdate_range("2024-06-24", periods=5)
    raw = pd.DataFrame({
        "request_date": ["2024-06-28", "2024-06-28"],
        "updateDate": ["2024-06-24", "2024-06-26"],
        "code": ["sh.600000", "sh.600000"],
        "industry": ["J66货币金融服务", "J67资本市场服务"],
        "industryClassification": ["证监会行业分类"] * 2,
    })
    snapshots = normalize_industry_snapshots(raw)
    aligned = align_industry_to_trading_dates(snapshots, dates)
    # Update 6/24 is usable only on 6/25; update 6/26 only on 6/27.
    assert pd.isna(aligned.loc[dates[0], "600000"])
    assert aligned.loc[dates[1], "600000"] == "J66"
    assert aligned.loc[dates[2], "600000"] == "J66"
    assert aligned.loc[dates[3], "600000"] == "J67"
    assert aligned.loc[dates[4], "600000"] == "J67"


def test_normalized_industry_file_can_be_loaded_again(tmp_path):
    raw = pd.DataFrame({
        "request_date": ["2024-06-28"], "updateDate": ["2024-06-24"],
        "code": ["sh.600000"], "industry": ["J66货币金融服务"],
        "industryClassification": ["证监会行业分类"],
    })
    normalized = normalize_industry_snapshots(raw)
    target = tmp_path / "industry_history_normalized.csv"
    normalized.to_csv(target, index=False)
    reread = normalize_industry_snapshots(pd.read_csv(target, dtype=str))
    assert reread.loc[0, "code6"] == "600000"
    assert reread.loc[0, "industry_group"] == "J66"
    assert reread.loc[0, "update_date"] == pd.Timestamp("2024-06-24")


def test_same_update_date_latest_request_wins():
    dates = pd.bdate_range("2024-06-24", periods=4)
    raw = pd.DataFrame({
        "request_date": ["2024-06-28", "2024-09-30"],
        "updateDate": ["2024-06-24", "2024-06-24"],
        "code": ["sh.600000", "sh.600000"],
        "industry": ["J66货币金融服务", "J67资本市场服务"],
        "industryClassification": ["证监会行业分类"] * 2,
    })
    aligned = align_industry_to_trading_dates(normalize_industry_snapshots(raw), dates)
    assert aligned.loc[dates[1], "600000"] == "J67"


def test_vectorized_alignment_matches_per_stock_reference():
    dates = pd.bdate_range("2024-01-01", periods=30)
    rows = []
    for code in ("000001", "600000"):
        for request, update, group in [
            ("2024-01-10", "2024-01-05", "J66"),
            ("2024-01-20", "2024-01-19", "C39"),
            ("2024-02-01", "2024-01-19", "J67"),
        ]:
            rows.append({"request_date": request, "updateDate": update, "code": code,
                         "industry": group + "名称", "industryClassification": "证监会行业分类"})
    snapshots = normalize_industry_snapshots(pd.DataFrame(rows))
    actual = align_industry_to_trading_dates(snapshots, dates)
    expected = pd.DataFrame(index=dates, columns=["000001", "600000"], dtype=object)
    expected.columns.name = "code6"
    for code in expected.columns:
        updates = snapshots[snapshots.code6 == code].sort_values(["update_date", "request_date"])
        updates = updates.drop_duplicates("update_date", keep="last")
        for date in dates:
            known = updates[updates.update_date < date]
            expected.loc[date, code] = known.iloc[-1].industry_group if len(known) else np.nan
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_coverage_counts_valid_codes_absent_from_industry_panel():
    dates = pd.DatetimeIndex(["2024-06-28"])
    industry = pd.DataFrame({"000001": ["J66"]}, index=dates)
    valid = pd.DataFrame({"000001": [True], "600000": [True]}, index=dates)
    coverage = industry_coverage(industry, valid)
    assert coverage["valid_stock_days"] == 2
    assert coverage["known_industry_stock_days"] == 1
    assert coverage["known_ratio"] == 0.5


def test_industry_forward_fills_between_quarter_snapshots():
    dates = pd.bdate_range("2024-01-02", periods=80)
    raw = pd.DataFrame({
        "request_date": ["2024-03-29"],
        "updateDate": ["2024-03-25"],
        "code": ["sz.000001"],
        "industry": ["J66货币金融服务"],
        "industryClassification": ["证监会行业分类"],
    })
    aligned = align_industry_to_trading_dates(normalize_industry_snapshots(raw), dates)
    assert aligned["000001"].iloc[:dates.get_loc("2024-03-25") + 1].isna().all()
    assert aligned["000001"].iloc[dates.get_loc("2024-03-26"):].eq("J66").all()
