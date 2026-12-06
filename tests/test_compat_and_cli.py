import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from quant_lab.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_legacy_data_feed_imports():
    sys.path.insert(0, str(ROOT))
    data_feed = importlib.import_module("data_feed")
    assert data_feed.StockData is not None
    sys.path.insert(0, str(ROOT / "data_feed"))
    stock_module = importlib.import_module("data_feed_stock")
    assert stock_module.StockData is data_feed.StockData


def test_source_versions_pin_commits():
    metadata = json.loads((ROOT / "catalog" / "source_versions.json").read_text(encoding="utf-8"))
    assert len(metadata["kunquant"]["commit"]) == 40
    assert len(metadata["jkp"]["commit"]) == 40


def test_catalog_cli(tmp_path):
    exit_code = main(["catalog"])
    assert exit_code == 0
    summary = json.loads((ROOT / "catalog" / "coverage_summary.json").read_text(encoding="utf-8"))
    assert summary["alpha101"]["total"] == 101
    assert summary["alpha158"]["total"] == 174
    assert summary["a_share50"]["total"] == 50
    assert summary["jkp153"]["total"] == 153
    assert summary["strategies151"]["total"] == 151


def test_legacy_strategy_wrapper_compiles():
    wrapper = ROOT / "2.3.1rsrs_backtest.py"
    assert wrapper.exists()
    compile(wrapper.read_text(encoding="utf-8"), str(wrapper), "exec")
    moved = ROOT / "strategies" / "legacy" / "2.3.1rsrs_backtest.py"
    assert moved.exists()
    text = moved.read_text(encoding="utf-8")
    assert "quant-lab compatibility bootstrap" in text
    assert "str(_QUANT_LAB_ROOT)" in text
    compile(text, str(moved), "exec")


def test_root_rsrs_module_reexports_strategy():
    pytest.importorskip("backtrader")
    sys.path.insert(0, str(ROOT))
    import rsrs_strategy_2_3_1 as module
    assert module.RSRSStrategy.__name__ == "RSRSStrategy"


def test_legacy_rsrs_imports_with_optional_backtrader():
    import importlib.util
    import pytest
    pytest.importorskip("backtrader")
    path = ROOT / "strategies" / "legacy" / "2.3.1rsrs_backtest.py"
    spec = importlib.util.spec_from_file_location("legacy_rsrs_review", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == "statsmodels":
            pytest.skip("optional statsmodels dependency not installed")
        raise
    assert module.StockData is not None
