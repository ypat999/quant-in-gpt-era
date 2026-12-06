import json
from pathlib import Path

import pandas as pd

import quant_lab.strict_dedup as strict_module
from quant_lab.factors.a_share import FACTOR_NAMES
from quant_lab.strict_dedup import STRICT_END, build_strict_pools, replay_development_correlations


def test_replay_slices_input_before_factor_computation(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2024-11-29", "2024-12-20", "2024-12-31", "2025-01-31"])
    close = pd.DataFrame({"000001": [1.0, 2.0, 2.5, 3.0], "000002": [2.0, 3.0, 3.5, 4.0]}, index=dates)
    data = {"close": close, "open": close, "volume": close}
    captured = {}

    def fake_legacy(data, month_dates, codes):
        captured["legacy_max"] = data["close"].index.max()
        return {}

    def fake_new(data, *, names, strict):
        captured["new_max"] = data["close"].index.max()
        return {}

    monkeypatch.setattr(strict_module, "_legacy_monthly_panels", fake_legacy)
    monkeypatch.setattr(strict_module, "compute_a_share_50", fake_new)
    replay_development_correlations(data, tmp_path)
    assert captured == {"legacy_max": pd.Timestamp("2024-12-31"),
                        "new_max": pd.Timestamp("2024-12-31")}
    metadata = json.loads((tmp_path / "correlation_metadata.json").read_text(encoding="utf-8"))
    assert metadata["max_month"] == "2024-12-20"
    assert metadata["strict_end"] == "2024-12-23"


def _write_pool_inputs(source: Path, artifact: Path):
    source.mkdir(parents=True, exist_ok=True)
    dev = pd.DataFrame({
        "factor": FACTOR_NAMES,
        "horizon": 5,
        "period": "development",
        "ic_mean": [0.01] * len(FACTOR_NAMES),
        "t_stat": [1.0] * len(FACTOR_NAMES),
        "n_days": 1000,
    })
    oos = dev.copy()
    oos["period"] = "oos"
    oos["t_stat"] = 999.0  # must never affect representative ranking
    pd.concat([dev, oos], ignore_index=True).to_csv(source / "ic_summary.csv", index=False)
    artifact.mkdir(parents=True, exist_ok=True)
    dev.to_csv(artifact / "development_new_stats.csv", index=False)
    (artifact / "correlation_metadata.json").write_text(json.dumps({
        "strict_end": "2024-12-23", "max_month": "2024-12-23",
        "month_end_count": 84, "codes": 200, "min_samples": 30,
    }), encoding="utf-8")
    coverage_names = FACTOR_NAMES + ["CORD20", "rmax5_21d"]
    pd.DataFrame({"factor": coverage_names, "coverage_ratio_all_cells": 0.8}).to_csv(
        artifact / "development_factor_coverage.csv", index=False)
    legacy = pd.DataFrame([
        {"factor": "CORD20", "n_days": 1000, "ic_mean": 0.02, "t_stat": 2.0, "coverage_ratio": 0.8},
        {"factor": "rmax5_21d", "n_days": 1000, "ic_mean": 0.09, "t_stat": 20.0, "coverage_ratio": 0.8},
    ])
    legacy.to_csv(artifact / "development_legacy_stats.csv", index=False)


def test_strict_pool_uses_only_development_statistics_and_isolated_names(tmp_path):
    source, artifact, catalog = tmp_path / "source", tmp_path / "artifact", tmp_path / "catalog"
    catalog.mkdir()
    _write_pool_inputs(source, artifact)
    pairs = pd.DataFrame([
        {"factor": "ash_volume_return_corr20", "other_factor": "CORD20",
         "other_kind": "old", "mean_abs_spearman": 0.99, "mean_spearman": -0.99,
         "max_abs_daily_spearman": 1.0, "n_months": 80},
        {"factor": "ash_upside_semivariance20", "other_factor": "rmax5_21d",
         "other_kind": "old", "mean_abs_spearman": 0.97, "mean_spearman": -0.97,
         "max_abs_daily_spearman": 1.0, "n_months": 80},
        {"factor": "CORD20", "other_factor": "rmax5_21d",
         "other_kind": "old", "mean_abs_spearman": 0.96, "mean_spearman": 0.96,
         "max_abs_daily_spearman": 1.0, "n_months": 80},
    ])
    pairs.to_csv(artifact / "correlation_pairs_dev.csv", index=False)
    pd.DataFrame({"date": ["2024-12-23"], "factor": ["CORD20"],
                  "other_factor": ["ash_volume_return_corr20"], "spearman": [0.99]}).to_csv(
        artifact / "correlation_monthly_edges.csv", index=False)
    summary = build_strict_pools(
        pairs, artifact, catalog,
        legacy_stats_path=artifact / "development_legacy_stats.csv")
    frame = pd.read_csv(catalog / "a_share_strict_dedup_095.csv")
    assert len(frame[frame.in_original_50]) == 50
    selected_legacy = set(frame[frame.selected & ~frame.in_original_50].factor_name)
    assert selected_legacy == {"rmax5_21d"}
    assert (frame.pool_name == "a_share_strict_dedup_095").all()
    assert "no 2025+ data" in summary["sample_scope"]
    assert (catalog / "a_share_dedup_095.csv").exists() is False
    assert summary["pools"]["0.95"]["file"] == "a_share_strict_dedup_095.csv"
    assert summary["pools"]["0.90"]["file"] == "a_share_strict_dedup_090.csv"
    # Replacing the unused full-sample source directory cannot change selection.
    (source / "ic_summary.csv").write_text("factor,period,t_stat\nignored,oos,999\n", encoding="utf-8")
    second = build_strict_pools(
        pairs, artifact, catalog,
        legacy_stats_path=artifact / "development_legacy_stats.csv")
    assert second["pools"]["0.95"]["legacy_representatives"] == ["rmax5_21d"]


def test_strict_pool_refuses_oos_correlation_metadata(tmp_path):
    source, artifact, catalog = tmp_path / "source", tmp_path / "artifact", tmp_path / "catalog"
    _write_pool_inputs(source, artifact)
    metadata_path = artifact / "correlation_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["max_month"] = "2025-01-31"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    try:
        build_strict_pools(pd.DataFrame(), artifact, catalog,
                           legacy_stats_path=artifact / "development_legacy_stats.csv")
    except ValueError as exc:
        assert "after 2024-12-23" in str(exc)
    else:
        raise AssertionError("OOS correlation metadata must be rejected")


def test_strict_pool_refuses_missing_development_coverage(tmp_path):
    source, artifact, catalog = tmp_path / "source", tmp_path / "artifact", tmp_path / "catalog"
    _write_pool_inputs(source, artifact)
    (artifact / "development_factor_coverage.csv").unlink()
    try:
        build_strict_pools(pd.DataFrame(), artifact, catalog,
                           legacy_stats_path=artifact / "development_legacy_stats.csv")
    except ValueError as exc:
        assert "development_factor_coverage.csv" in str(exc)
    else:
        raise AssertionError("full-sample coverage must not silently fill a strict pool")
