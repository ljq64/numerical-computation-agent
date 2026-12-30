"""割线法回归测试。"""

import json
import math
import subprocess
import sys

import pytest

from backend.algorithms.secant import secant


def test_default_and_records():
    result = secant(1, 2)
    rows = result["迭代记录"]
    assert len(rows) == result["迭代次数"] == 7
    assert rows[0]["下一点"] == 4/3
    for old, new in zip(rows, rows[1:]):
        assert new["前一点"] == old["当前点"]
        assert new["当前点"] == old["下一点"]
        assert abs(new["函数值"]) == old["残差"]
    assert result["根"] == pytest.approx(1.5213797068045676, abs=1e-12)
    assert result["步长"] <= 1e-8 and result["残差"] <= 1e-8
    assert result["误差上界"] is None


@pytest.mark.parametrize("points", [(1, 2), (3, 2), (2, 3)])
def test_sqrt_and_evaluation_count(points):
    calls = []

    def square_minus_two(x):
        calls.append(x)
        return x*x - 2

    result = secant(*points, func=square_minus_two)
    assert result["根"] == pytest.approx(math.sqrt(2), abs=1e-10)
    assert len(calls) == 2 + result["迭代次数"]


@pytest.mark.parametrize("points", [(1, 2), (2, 1)])
def test_initial_root(points):
    result = secant(*points, func=lambda x: x-1)
    assert result["根"] == 1 and result["停止原因"] == "exact_root"
    assert result["迭代记录"] == [] and result["步长"] is None


def test_horizontal_line():
    result = secant(-1, 1, func=lambda x: x*x+1)
    assert result["停止原因"] == "zero_secant_slope"
    assert result["迭代次数"] == 0


def test_linear_last_update():
    result = secant(0, 2, max_iter=1, func=lambda x: 1e-300*(x-1))
    assert result["停止原因"] == "exact_root" and result["根"] == 1


def test_extreme_values():
    result = secant(-1e308, 1e308, func=lambda x: x)
    assert result["根"] == 0 and result["步长"] == 1e308
    json.dumps(result, allow_nan=False)


def test_residual_alone():
    result = secant(1, 2, max_iter=6)
    assert result["残差"] < 1e-8 < result["步长"]
    assert result["停止原因"] == "max_iter"


def test_step_alone():
    result = secant(1, 2, tol=1, residual_tol=1e-8, max_iter=1)
    assert result["停止原因"] == "max_iter"


def test_domain_error():
    result = secant(3, 4, func=math.log)
    assert result["停止原因"] == "function_evaluation_error"
    assert result["失败位置"] < 0 and result["根"] == 4
    json.dumps(result, allow_nan=False)


def test_stagnation():
    result = secant(1e16+2, 1e16, func=lambda x: (x-1e16)+0.5)
    assert result["停止原因"] == "precision_limit"
    assert result["停滞修正量"] == -0.5


def test_small_correction():
    result = secant(3, math.pi, func=math.sin)
    assert result["停止原因"] == "correction_and_residual_tolerance"


def test_return_to_previous_point():
    result = secant(math.pi, 3, func=math.sin)
    assert result["停止原因"] == "correction_and_residual_tolerance"
    assert result["根"] == math.pi and result["迭代次数"] == 1
    assert result["残差"] == abs(math.sin(math.pi))


def test_return_to_previous_point_with_strict_tol():
    result = secant(math.pi, 3, func=math.sin, tol=1e-20)
    assert result["停止原因"] == "precision_limit"
    assert result["根"] == math.pi


def test_overflow():
    result = secant(0, 1e308, func=lambda x: 1 + x/1e308/2)
    assert result["停止原因"] == "numerical_overflow"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("params", [
    {"x0": 1, "x1": 1}, {"x0": math.nan, "x1": 2}, {"x0": 0, "x1": True},
    {"x0": 1, "x1": 2, "tol": 0}, {"x0": 1, "x1": 2, "max_iter": 0},
    {"x0": 1, "x1": 2, "residual_tol": math.inf},
    {"x0": 1, "x1": 2, "func": None}, {"x0": -1, "x1": 2, "func": math.log},
])
def test_invalid_inputs(params):
    with pytest.raises(ValueError):
        secant(**params)


def test_module():
    output = subprocess.check_output([sys.executable, "-B", "-m", "backend.algorithms.secant"])
    assert json.loads(output.decode("utf-8")) == secant(1, 2)
