"""独立二分法命令行的数字解析。"""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("text, expected", [
    ("1e-400\n2\n", "下溢"),
    ("1\n-1e-400\n", "下溢"),
    ("abc\n2\n", "必须是数字"),
    ("1\n1e309\n", "有限实数"),
    ("1\n", "输入不完整"),
    ("0e-400\n2\n", "interval_tolerance"),
    ("1\n2\n", "interval_tolerance"),
])
def test_cli(text, expected):
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "backend.algorithms.bisection"],
        cwd=Path(__file__).resolve().parents[1], input=text,
        capture_output=True, encoding="utf-8", timeout=10,
    )
    assert "Traceback" not in proc.stderr
    if expected == "interval_tolerance":
        assert proc.returncode == 0 and expected in proc.stdout
    else:
        assert proc.returncode == 1 and expected in proc.stderr
        assert "迭代记录" not in proc.stdout
