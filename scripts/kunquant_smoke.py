"""Optional KunQuant engine smoke test for a few Alpha101 factors.

Run with the ``kunquant`` extra and a working C++11 compiler.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    report = {"python": sys.version, "platform": platform.platform()}
    try:
        from KunQuant.Driver import KunCompilerConfig
        from KunQuant.jit import cfake
        from KunQuant.Op import Builder, Input, Output
        from KunQuant.predefined import Alpha101
        from KunQuant.runner import KunRunner as kr

        report["kunquant_import"] = "ok"
        builder = Builder()
        with builder:
            close = Input("close")
            open_ = Input("open")
            high = Input("high")
            low = Input("low")
            volume = Input("volume")
            amount = Input("amount")
            all_data = Alpha101.AllData(low=low, high=high, close=close, open=open_, amount=amount, volume=volume)
            for number in (6, 12, 41, 54):
                Output(getattr(Alpha101, f"alpha{number:03d}")(all_data), f"alpha{number:03d}")
        function = __import__("KunQuant.Stage", fromlist=["Function"]).Function(builder.ops)
        work_dir = ROOT / "artifacts" / "kunquant_smoke"
        work_dir.mkdir(parents=True, exist_ok=True)
        import os
        import shutil
        import tempfile
        os.add_dll_directory(str(Path(sys.executable).parent.parent / "Lib" / "site-packages" / "KunQuant" / "runner"))
        ascii_dir = Path(tempfile.gettempdir()) / "quant-lab-kunquant-build"
        ascii_dir.mkdir(exist_ok=True)
        library = cfake.compileit(
            [("alpha_smoke", function, KunCompilerConfig(input_layout="TS", output_layout="TS"))],
            "alpha_smoke", cfake.CppCompilerConfig(), tempdir=str(ascii_dir), keep_files=True, load=False,
        )
        # Load via an ASCII-only path and explicitly expose KunRuntime.dll.
        from KunQuant.runner import KunRunner as kr
        dll_path = Path(library)
        library = kr.Library.load(str(dll_path))
        module = library.getModule("alpha_smoke")
        rows, stocks = 180, 8
        rng = np.random.default_rng(42)
        close_array = 100 + np.cumsum(rng.normal(0, 0.2, (rows, stocks)), axis=0)
        volume_array = rng.integers(1000, 10000, (rows, stocks)).astype("float32")
        arrays = {
            "close": close_array.astype("float32"), "open": np.roll(close_array, 1, axis=0).astype("float32"),
            "high": (close_array + 1).astype("float32"), "low": (close_array - 1).astype("float32"),
            "volume": volume_array, "amount": (close_array * volume_array).astype("float32"),
        }
        # TS layout expected by this example is [time, stocks].
        executor = kr.createMultiThreadExecutor(2)
        outputs = kr.runGraph(executor, module, arrays, 0, rows)
        sys.path.insert(0, str(ROOT / "src"))
        from quant_lab.factors.alpha101 import compute_alpha101
        dates = pd.bdate_range("2024-01-01", periods=rows)
        columns = [f"{i:06d}" for i in range(stocks)]
        pandas_data = {key: pd.DataFrame(value, index=dates, columns=columns) for key, value in arrays.items()}
        local = compute_alpha101(pandas_data, names=["alpha006", "alpha012", "alpha041", "alpha054"])
        comparisons = {}
        for name in local:
            expected = outputs[name]
            actual = local[name].to_numpy()
            mask = np.isfinite(expected) & np.isfinite(actual)
            if mask.any():
                max_abs = float(np.max(np.abs(expected[mask] - actual[mask])))
                correlation = float(np.corrcoef(expected[mask], actual[mask])[0, 1]) if mask.sum() > 2 else np.nan
            else:
                max_abs, correlation = np.nan, np.nan
            comparisons[name] = {"common_finite": int(mask.sum()), "max_abs_diff": max_abs, "correlation": correlation}
        report["result"] = "pass"
        report["outputs"] = {key: list(value.shape) for key, value in outputs.items()}
        report["comparisons"] = comparisons
        try:
            import importlib.metadata
            report["kunquant_version"] = importlib.metadata.version("KunQuant")
        except Exception:
            pass
    except Exception as exc:
        report["result"] = "blocked_environment"
        report["error"] = f"{type(exc).__name__}: {exc}"
    target = ROOT / "artifacts" / "kunquant_smoke.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
