"""Deterministic correlation deduplication pools for the A-share expansion.

The original 50 definitions are never removed.  A pool selects one representative
per connected component at a pre-registered absolute Spearman threshold.  Only
development-sample statistics and coverage may influence representative choice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .a_share import FACTOR_NAMES, FACTOR_SPECS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = PROJECT_ROOT / "catalog"
POOL_THRESHOLDS = (0.95, 0.90)
POOL_FILES = {0.95: CATALOG_DIR / "a_share_dedup_095.csv",
              0.90: CATALOG_DIR / "a_share_dedup_090.csv"}
SUMMARY_FILE = CATALOG_DIR / "a_share_dedup_summary.json"
NEW_PREFIX = "ash_"

# Structural tie-breakers are independent of IC/OOS.  More direct OHLC/volume
# definitions rank ahead of highly tailored composite constructions.
_STRUCTURE_PRIORITY = {
    "CORD20": 100,
    "rmax5_21d": 95,
    "rmax1_21d": 90,
    "rvol_21d": 85,
    "ami_126d": 85,
    "ash_volume_cv20": 80,
    "ash_parkinson_vol20": 80,
    "ash_amihud_change20": 75,
    "ash_volume_return_corr20": 70,
    "ash_upside_semivariance20": 65,
    "ash_garman_klass_vol20": 60,
    "ash_amount_concentration20": 55,
    "ash_upside_illiquidity20": 55,
}


@dataclass(frozen=True)
class DedupPool:
    threshold: float
    frame: pd.DataFrame
    clusters: list[dict]

    @property
    def selected(self) -> list[str]:
        return self.frame.loc[self.frame.selected, "factor_name"].tolist()

    @property
    def removed(self) -> list[str]:
        return self.frame.loc[~self.frame.selected, "factor_name"].tolist()


class _UnionFind:
    def __init__(self, names: Iterable[str]):
        self.parent = {name: name for name in names}

    def find(self, name: str) -> str:
        parent = self.parent.setdefault(name, name)
        while parent != name:
            grandparent = self.parent[parent]
            self.parent[name] = grandparent
            name, parent = parent, grandparent
        return name

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            # Lexicographic root makes component ids deterministic.
            if left_root < right_root:
                self.parent[right_root] = left_root
            else:
                self.parent[left_root] = right_root


def normalize_edges(pairs: pd.DataFrame, threshold: float) -> pd.DataFrame:
    required = {"factor", "other_factor", "other_kind", "mean_abs_spearman"}
    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"correlation pairs missing columns: {sorted(missing)}")
    frame = pairs.copy()
    frame["mean_abs_spearman"] = pd.to_numeric(frame["mean_abs_spearman"], errors="coerce")
    frame = frame[np.isfinite(frame["mean_abs_spearman"]) &
                  (frame["mean_abs_spearman"] >= threshold)]
    rows = {}
    for row in frame.itertuples(index=False):
        left, right = sorted((str(row.factor), str(row.other_factor)))
        if left == right:
            continue
        key = (left, right)
        value = {
            "left": left, "right": right,
            "left_kind": "new" if left.startswith(NEW_PREFIX) else "old",
            "right_kind": "new" if right.startswith(NEW_PREFIX) else "old",
            "mean_abs_spearman": float(row.mean_abs_spearman),
        }
        # Duplicate directed rows should agree; keep max only if tiny numerical drift.
        if key not in rows or value["mean_abs_spearman"] > rows[key]["mean_abs_spearman"]:
            rows[key] = value
    return pd.DataFrame(sorted(rows.values(), key=lambda r: (r["left"], r["right"])))


def _load_development_stats(ic_summary: pd.DataFrame, coverage: pd.DataFrame,
                            legacy_stats: pd.DataFrame | None) -> pd.DataFrame:
    dev = ic_summary[(ic_summary["horizon"] == 5) & (ic_summary["period"] == "development")].copy()
    columns = {"factor": "factor", "ic_mean": "development_ic",
               "t_stat": "development_hac_t", "ic_days": "development_days"}
    if "n_days" in dev.columns and "ic_days" not in dev.columns:
        columns["n_days"] = "development_days"
    dev = dev.rename(columns=columns)
    keep = [c for c in ("factor", "development_ic", "development_hac_t", "development_days") if c in dev.columns]
    dev = dev[keep]
    if legacy_stats is not None and not legacy_stats.empty:
        old = legacy_stats.rename(columns={
            "ic_mean": "development_ic", "t_stat": "development_hac_t", "n_days": "development_days",
            "coverage_ratio": "coverage_ratio_all_cells",
        })
        old = old[[c for c in keep if c in old.columns]]
        dev = pd.concat([dev[~dev.factor.isin(old.factor)], old], ignore_index=True)
    cov = coverage[["factor", "coverage_ratio_all_cells"]].copy()
    if legacy_stats is not None and "coverage_ratio" in legacy_stats.columns:
        old_cov = legacy_stats[["factor", "coverage_ratio"]].rename(
            columns={"coverage_ratio": "coverage_ratio_all_cells"})
        cov = pd.concat([cov[~cov.factor.isin(old_cov.factor)], old_cov], ignore_index=True)
    result = dev.merge(cov, on="factor", how="outer", validate="one_to_one")
    result["abs_hac_t"] = pd.to_numeric(result.get("development_hac_t"), errors="coerce").abs()
    result["abs_ic"] = pd.to_numeric(result.get("development_ic"), errors="coerce").abs()
    result["coverage_ratio_all_cells"] = pd.to_numeric(result["coverage_ratio_all_cells"], errors="coerce")
    result["structure_priority"] = result.factor.map(_STRUCTURE_PRIORITY).fillna(0).astype(int)
    return result


def _representative_score(row: pd.Series) -> tuple:
    # Explicit lexicographic rule: |HAC t|, |IC|, coverage, structural priority,
    # then name.  Missing statistics sort last rather than becoming zero-confidence
    # winners; NaNs are sent to -1 only for ordering and recorded as missing.
    abs_t = float(row.abs_hac_t) if np.isfinite(row.abs_hac_t) else -1.0
    abs_ic = float(row.abs_ic) if np.isfinite(row.abs_ic) else -1.0
    coverage = float(row.coverage_ratio_all_cells) if np.isfinite(row.coverage_ratio_all_cells) else -1.0
    stats_missing = not (np.isfinite(row.abs_hac_t) and np.isfinite(row.abs_ic))
    return (0 if stats_missing else 1, abs_t, abs_ic, coverage,
            int(row.structure_priority), str(row.factor))


def build_dedup_pool(
    pairs: pd.DataFrame,
    ic_summary: pd.DataFrame,
    coverage: pd.DataFrame,
    threshold: float,
    *,
    legacy_dev_stats: pd.DataFrame | None = None,
) -> DedupPool:
    if threshold not in POOL_THRESHOLDS:
        raise ValueError("deduplication threshold must be 0.95 or 0.90")
    edges = normalize_edges(pairs, threshold)
    involved = set(edges.left) | set(edges.right)
    all_names = list(dict.fromkeys(FACTOR_NAMES + sorted(involved - set(FACTOR_NAMES))))
    uf = _UnionFind(all_names)
    for edge in edges.itertuples(index=False):
        uf.union(edge.left, edge.right)
    components: dict[str, list[str]] = {}
    for name in all_names:
        components.setdefault(uf.find(name), []).append(name)

    stats = _load_development_stats(ic_summary, coverage, legacy_dev_stats).set_index("factor", drop=False)
    rows = []
    cluster_records = []
    for cluster_number, members in enumerate(sorted(components.values(), key=lambda x: min(x)), start=1):
        members = sorted(members)
        cluster_id = f"C{cluster_number:03d}" if len(members) > 1 else ""
        # For a cross-generation cluster, retain one legacy canonical factor.
        # Development statistics choose among legacy candidates; they do not let
        # a renamed new variant displace the existing information source.
        has_legacy = any(not name.startswith(NEW_PREFIX) for name in members)
        candidate_names = ([name for name in members if not name.startswith(NEW_PREFIX)]
                           if has_legacy else members)
        ranked = []
        for name in candidate_names:
            if name in stats.index:
                ranked.append((_representative_score(stats.loc[name]), name))
            else:
                missing = pd.Series({"factor": name, "abs_hac_t": np.nan, "abs_ic": np.nan,
                                     "coverage_ratio_all_cells": np.nan, "structure_priority": _STRUCTURE_PRIORITY.get(name, 0)})
                ranked.append((_representative_score(missing), name))
        ranked.sort(key=lambda item: item[0], reverse=True)
        representative = ranked[0][1]
        rep_stats = stats.loc[representative] if representative in stats.index else pd.Series(dtype=float)
        member_records = []
        for name in members:
            kind = "new" if name.startswith(NEW_PREFIX) else "old"
            selected = name == representative or kind == "old" and name not in FACTOR_SPECS
            # Old members are auxiliary representatives, not part of the 50-name
            # new pool.  Mark non-selected old duplicates as excluded auxiliary.
            if kind == "old" and name != representative:
                selected = False
            row_stats = stats.loc[name] if name in stats.index else pd.Series(dtype=float)
            reason = ("legacy canonical representative; development statistics rank old candidates"
                      if name == representative and kind == "old" else
                      ("new-new cluster representative by development |HAC t|, |IC|, coverage, structure"
                       if name == representative else
                       ("auxiliary old factor excluded from selected pool" if kind == "old" else
                        f"duplicate of {representative} at rho>={threshold:.2f}")))
            rows.append({
                "pool_name": f"a_share_dedup_{int(round(threshold * 100)):03d}",
                "threshold": threshold,
                "factor_name": name,
                "factor_kind": kind,
                "selected": bool(selected),
                "in_original_50": name in FACTOR_SPECS,
                "cluster_id": cluster_id,
                "cluster_size": len(members),
                "representative": representative,
                "selection_reason": reason,
                "development_ic": row_stats.get("development_ic", np.nan),
                "development_hac_t": row_stats.get("development_hac_t", np.nan),
                "development_days": row_stats.get("development_days", np.nan),
                "coverage_ratio_all_cells": row_stats.get("coverage_ratio_all_cells", np.nan),
                "oos_used_for_selection": False,
            })
            member_records.append({"factor": name, "kind": kind,
                                   "selected": bool(selected),
                                   "development_ic": row_stats.get("development_ic", np.nan),
                                   "development_hac_t": row_stats.get("development_hac_t", np.nan)})
        if len(members) > 1:
            cluster_edges = edges[((edges.left.isin(members)) & (edges.right.isin(members)))]
            cluster_records.append({
                "cluster_id": cluster_id, "members": members, "representative": representative,
                "edges": cluster_edges[["left", "right", "mean_abs_spearman"]].to_dict("records"),
                "members_detail": member_records,
            })
    frame = pd.DataFrame(rows).sort_values(["in_original_50", "factor_name"], ascending=[False, True]).reset_index(drop=True)
    return DedupPool(threshold=threshold, frame=frame, clusters=cluster_records)


def write_pool(pool: DedupPool, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pool.frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target


def generate_pools(
    pairs: pd.DataFrame,
    ic_summary: pd.DataFrame,
    coverage: pd.DataFrame,
    legacy_dev_stats: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
) -> dict[float, DedupPool]:
    directory = Path(output_dir) if output_dir else CATALOG_DIR
    pools = {}
    for threshold in POOL_THRESHOLDS:
        pool = build_dedup_pool(pairs, ic_summary, coverage, threshold,
                                legacy_dev_stats=legacy_dev_stats)
        write_pool(pool, directory / POOL_FILES[threshold].name)
        pools[threshold] = pool
    summary = {
        "schema_version": 1,
        "correlation_method": "monthly cross-sectional Spearman on 200 evenly sampled stocks; mean absolute rho across 108 month-end dates",
        "thresholds": list(POOL_THRESHOLDS),
        "selection_rule": "Cross-generation clusters retain one legacy canonical factor; old candidates are ranked by development |HAC t|, |IC|, coverage, structure. New-only clusters use the same development rule. OOS fields never used.",
        "original_factor_count": len(FACTOR_NAMES),
        "old_factor_scope": "20 Alpha101 + 14 Alpha158 representatives + 21 JKP local price/volume; 53 produced panels; untested old factors cannot be called unrelated",
        "pools": {},
    }
    for threshold, pool in pools.items():
        original = pool.frame[pool.frame.in_original_50]
        selected_new = original[original.selected].factor_name.tolist()
        removed_new = original[~original.selected].factor_name.tolist()
        legacy_reps = pool.frame[(~pool.frame.in_original_50) & pool.frame.selected].factor_name.tolist()
        summary["pools"][f"{threshold:.2f}"] = {
            "file": POOL_FILES[threshold].name,
            "original_new_count": len(original),
            "selected_new_count": len(selected_new),
            "removed_new_count": len(removed_new),
            "selected_new": selected_new,
            "removed_new": removed_new,
            "legacy_representatives": legacy_reps,
            "cluster_count": len(pool.clusters),
            "clusters": pool.clusters,
        }
    target = directory / SUMMARY_FILE.name
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
                      encoding="utf-8", newline="\n")
    return pools


def rebuild_dedup_from_artifacts(artifact_dir: str | Path,
                                 legacy_dev_stats: pd.DataFrame | None = None,
                                 pool_mode: str = "full") -> dict:
    root = Path(artifact_dir)
    if pool_mode == "strict":
        from ..strict_dedup import build_strict_pools
        legacy_path = root / "development_legacy_stats.csv"
        summary = build_strict_pools(
            pd.read_csv(root / "correlation_pairs_dev.csv"), root, CATALOG_DIR,
            legacy_stats_path=legacy_path)
        return summary
    if pool_mode != "full":
        raise ValueError("pool_mode must be full or strict")
    pairs = pd.read_csv(root / "factor_correlation_pairs.csv")
    ic_summary = pd.read_csv(root / "ic_summary.csv")
    coverage = pd.read_csv(root / "factor_coverage.csv")
    if legacy_dev_stats is None:
        legacy_path = CATALOG_DIR / "a_share_legacy_dev_stats.csv"
        if legacy_path.exists():
            legacy_dev_stats = pd.read_csv(legacy_path)
    generate_pools(pairs, ic_summary, coverage, legacy_dev_stats=legacy_dev_stats)
    return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))


def load_pool(threshold: float = 0.95, catalog_dir: str | Path | None = None) -> pd.DataFrame:
    if threshold not in POOL_THRESHOLDS:
        raise ValueError("threshold must be 0.95 or 0.90")
    directory = Path(catalog_dir) if catalog_dir else CATALOG_DIR
    filename = POOL_FILES[threshold].name
    return pd.read_csv(directory / filename)


def pool_factor_names(threshold: float = 0.95, include_legacy: bool = True,
                       catalog_dir: str | Path | None = None) -> dict[str, list[str]]:
    frame = load_pool(threshold, catalog_dir)
    selected = frame[frame.selected]
    new = selected[selected.in_original_50].factor_name.tolist()
    legacy = selected[(~selected.in_original_50) & include_legacy].factor_name.tolist()
    return {"new": new, "legacy": legacy}
