"""Weekday 17:00 data-update scheduler.

Configure the interpreter with ``QUANT_LAB_PYTHON``.  By default it uses the
interpreter running this scheduler, removing the old unrelated venv path.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT = WORK_DIR / "src" / "quant_lab" / "data" / "update.py"
PYTHON = os.getenv("QUANT_LAB_PYTHON", sys.executable)
LOG_FILE = Path(__file__).resolve().parent / "update_log.txt"


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run_update() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORK_DIR / "src")
    log("开始数据更新 ...")
    try:
        with LOG_FILE.open("a", encoding="utf-8") as out:
            proc = subprocess.run(
                [PYTHON, "-m", "quant_lab.data.update"], cwd=str(WORK_DIR),
                env=env, stdout=out, stderr=subprocess.STDOUT,
            )
        log(f"更新完成, exit code={proc.returncode}")
    except Exception as exc:
        log(f"更新失败: {exc}")


def main() -> None:
    log("调度器已启动：工作日 17:00；可用 Ctrl+C 停止")
    while True:
        now = datetime.now()
        if now.weekday() < 5 and now.hour == 17 and now.minute == 0:
            run_update()
            time.sleep(120)
        else:
            time.sleep(30)


if __name__ == "__main__":
    main()
