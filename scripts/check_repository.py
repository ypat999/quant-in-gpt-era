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
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {"alpha101": 101, "alpha158": 174, "a_share50": 50,
                    "jkp153": 153, "strategies151": 151}
        for name, count in expected.items():
            if summary[name]["total"] != count:
                errors.append(f"{name} count {summary[name]['total']} != {count}")
    if errors:
        print("\n".join(errors))
        return 1
    print("repository checks passed: no Eastmoney calls in quant_lab, syntax valid, catalog counts OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
