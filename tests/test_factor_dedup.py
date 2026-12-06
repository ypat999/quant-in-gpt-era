import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_lab.factors.a_share import FACTOR_NAMES
from quant_lab.factors.dedup import (
    build_dedup_pool,
    normalize_edges,
    pool_factor_names,
)


def make_inputs(stats=None):
    pairs = pd.DataFrame([
        ("ash_parkinson_vol20", "ash_garman_klass_vol20", "new", 0.99),
        ("CORD20", "ash_volume_return_corr20", "old", 0.98),
        ("rmax5_21d", "ash_upside_semivariance20", "old", 0.97),
        ("ash_amount_concentration20", "ash_volume_cv20", "new", 0.96),
        ("ash_upside_illiquidity20", "ami_126d", "new", 0.91),
        ("rvol_21d", "ash_parkinson_vol20", "old", 0.90),
    ], columns=["factor", "other_factor", "other_kind", "mean_abs_spearman"])
    if stats is None:
        rows = []
        for i, name in enumerate(FACTOR_NAMES):
            rows.append({"factor": name, "horizon": 5, "period": "development",
                         "ic_mean": 0.01 + i / 10000, "t_stat": 1 + i / 10, "n_days": 1000})
        stats = pd.DataFrame(rows)
    coverage = pd.DataFrame({"factor": FACTOR_NAMES, "coverage_ratio_all_cells": 0.9})
    return pairs, stats, coverage


def test_normalize_edges_deduplicates_direction_and_threshold():
    pairs, stats, coverage = make_inputs()
    doubled = pd.concat([pairs, pairs.rename(columns={"factor": "other_factor", "other_factor": "factor"})])
    edges = normalize_edges(doubled, 0.95)
    assert len(edges) == 4
    assert set(edges.left) <= set(FACTOR_NAMES) | {"CORD20", "rmax5_21d"}
    assert not ((edges.left == edges.right).any())


def test_pool_has_50_original_rows_and_deterministic_representatives():
    pairs, stats, coverage = make_inputs()
    first = build_dedup_pool(pairs, stats, coverage, 0.95)
    second = build_dedup_pool(pairs, stats, coverage, 0.95)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    original = first.frame[first.frame.in_original_50]
    assert len(original) == 50
    assert original.factor_name.nunique() == 50
    assert original.selected.sum() + (~original.selected).sum() == 50
    removed = original[~original.selected]
    assert set(removed.representative) <= set(first.frame.factor_name)
    assert not removed.oos_used_for_selection.any()
    # Highest |t| in each pair is whichever test input is larger.
    assert first.selected.count("ash_garman_klass_vol20") + first.selected.count("ash_parkinson_vol20") == 1


def test_legacy_representative_is_computed_and_new_duplicate_removed():
    pairs, stats, coverage = make_inputs()
    legacy = pd.DataFrame([
        {"factor": "CORD20", "n_days": 1000, "ic_mean": 0.08, "t_stat": 20.0, "coverage_ratio": 0.8},
        {"factor": "rmax5_21d", "n_days": 1000, "ic_mean": 0.09, "t_stat": 25.0, "coverage_ratio": 0.8},
        {"factor": "ami_126d", "n_days": 1000, "ic_mean": 0.01, "t_stat": 1.0, "coverage_ratio": 0.8},
        {"factor": "rvol_21d", "n_days": 1000, "ic_mean": 0.01, "t_stat": 1.0, "coverage_ratio": 0.8},
    ])
    pool = build_dedup_pool(pairs, stats, coverage, 0.95, legacy_dev_stats=legacy)
    assert "CORD20" in pool.selected
    assert "rmax5_21d" in pool.selected
    assert "ash_volume_return_corr20" in pool.removed
    assert "ash_upside_semivariance20" in pool.removed
    cord_row = pool.frame[pool.frame.factor_name == "ash_volume_return_corr20"].iloc[0]
    assert cord_row.representative == "CORD20"


def test_090_forms_connected_cluster_not_only_isolated_pairs():
    pairs, stats, coverage = make_inputs()
    legacy = pd.DataFrame([
        {"factor": "ami_126d", "n_days": 1000, "ic_mean": 0.01, "t_stat": 1.0, "coverage_ratio": 0.8},
        {"factor": "rvol_21d", "n_days": 1000, "ic_mean": 0.01, "t_stat": 1.0, "coverage_ratio": 0.8},
    ])
    pool = build_dedup_pool(pairs, stats, coverage, 0.90, legacy_dev_stats=legacy)
    vol_members = {"ash_parkinson_vol20", "ash_garman_klass_vol20", "rvol_21d"}
    vol_rows = pool.frame[pool.frame.factor_name.isin(vol_members)]
    assert vol_rows.cluster_id.nunique() == 1
    assert vol_rows.representative.nunique() == 1


def test_missing_development_stats_do_not_win_as_fake_zero_ic():
    pairs, stats, coverage = make_inputs()
    stats = stats[stats.factor != "ash_parkinson_vol20"]
    pool = build_dedup_pool(pairs, stats, coverage, 0.95)
    members = pool.frame[pool.frame.cluster_id != ""]
    row = members[members.factor_name == "ash_parkinson_vol20"].iloc[0]
    assert pd.isna(row.development_hac_t)
    # Its paired candidate has valid stats and must be the representative.
    assert row.representative == "ash_garman_klass_vol20"


def test_invalid_threshold_rejected():
    pairs, stats, coverage = make_inputs()
    with pytest.raises(ValueError):
        build_dedup_pool(pairs, stats, coverage, 0.80)
    with pytest.raises(ValueError):
        pool_factor_names(0.80)


def test_real_artifact_pools_when_generated():
    summary_path = Path(__file__).resolve().parents[1] / "catalog" / "a_share_dedup_summary.json"
    if not summary_path.exists():
        pytest.skip("real pools not generated yet")
    for threshold in (0.95, 0.90):
        names = pool_factor_names(threshold)
        assert len(names["new"]) >= 1
        assert set(names["new"]) <= set(FACTOR_NAMES)
        frame = pd.read_csv(Path(__file__).resolve().parents[1] / "catalog" / f"a_share_dedup_{int(threshold * 100):03d}.csv")
        original = frame[frame.in_original_50]
        assert len(original) == 50
        assert original.factor_name.nunique() == 50
        assert original.selected.sum() == len(names["new"])
        removed = original[~original.selected]
        assert (removed.representative != removed.factor_name).all()
        assert set(removed.representative) <= set(frame.factor_name)
