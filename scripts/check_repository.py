"""Small static checks used by local verification (no network)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors = []
    for path in (ROOT / "src" / "quant_lab").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"ak\.(stock_zh_a_spot_em|stock_zh_a_hist|fund_etf_hist_em|fund_lof_hist_em|fund_lof_spot_em|fund_etf_spot_em)", text):
            errors.append(f"Eastmoney call remains: {path}")
        if "D:/work/quant/stock_data/csv" in text and path.name != "config.py":
            errors.append(f"hard-coded data directory: {path}")
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "tests").rglob("*.py")):
        try:
            compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"syntax error {path}: {exc}")
    summary_path = ROOT / "catalog" / "coverage_summary.json"
    expected = {"alpha101": 101, "alpha158": 174, "a_share50": 50,
                "unusual50": 50, "jkp153": 153, "strategies151": 151}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for name, count in expected.items():
            if summary[name]["total"] != count:
                errors.append(f"{name} count {summary[name]['total']} != {count}")
    try:
        import pandas as pd
        catalog_files = {
            "alpha101": "alpha101.csv", "alpha158": "alpha158.csv",
            "a_share50": "a_share_50.csv", "unusual50": "a_share_unusual_candidates.csv",
            "jkp153": "jkp_153.csv", "strategies151": "strategies_151.csv",
        }
        dependency_rows = []
        for family, filename in catalog_files.items():
            frame = pd.read_csv(ROOT / "catalog" / filename, encoding="utf-8-sig")
            unique_column = "item_id" if family == "strategies151" else "name"
            if len(frame) != expected[family] or frame[unique_column].nunique() != expected[family]:
                errors.append(f"{family} catalog rows/{unique_column} invalid: {len(frame)}/{frame[unique_column].nunique()}")
            for _, row in frame.iterrows():
                status = str(row.get("status", ""))
                if status == "blocked_data":
                    missing = str(row.get("missing_inputs", "")).strip()
                    if not missing or missing.lower() == "nan":
                        errors.append(f"{family}/{row['name']} blocked_data without missing_inputs")
                dependency_rows.append({
                    "family": family, "name": row["name"], "status": status,
                    "implementation_status": row.get("implementation_status", status),
                    "required_inputs": row.get("required_inputs", ""),
                    "missing_inputs": row.get("missing_inputs", ""),
                    "formula_source": row.get("definition_url", ""),
                })
        dependency_map = pd.read_csv(ROOT / "catalog" / "jkp_dependency_map.csv", encoding="utf-8-sig")
        if len(dependency_map) != 132 or dependency_map["name"].nunique() != 132:
            errors.append("JKP dependency map must contain 132 unique unresolved entries")
        for _, row in dependency_map.iterrows():
            if not str(row.get("exact_inputs", "")).strip():
                errors.append(f"JKP/{row['name']} dependency map lacks exact_inputs")
        gaps_path = ROOT / "catalog" / "external_data_gaps.csv"
        gaps = pd.read_csv(gaps_path, encoding="utf-8-sig")
        if len(gaps) < 20 or gaps["category"].nunique() != len(gaps):
            errors.append("external_data_gaps.csv must contain unique audited data categories")
        for _, row in gaps.iterrows():
            if not str(row.get("missing_or_blocking_inputs", "")).strip():
                errors.append(f"data gap {row['category']} lacks blocking inputs")
        pd.DataFrame(dependency_rows).to_csv(ROOT / "catalog" / "factor_dependency_matrix.csv",
                                              index=False, encoding="utf-8-sig", lineterminator="\n")
    except ImportError:
        errors.append("pandas is required for catalog dependency checks")
    if errors:
        print("\n".join(errors))
        return 1
    print("repository checks passed: no Eastmoney calls in quant_lab, syntax valid, catalog counts OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
