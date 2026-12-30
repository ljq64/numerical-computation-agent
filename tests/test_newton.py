"""牛顿法回归测试。"""

import json
import math
import subprocess
import sys

import pytest

from backend.algorithms.newton import newton


def test_default_equation():
    result = newton(1.5)
    assert result["根"] == pytest.approx(1.5213797068045676, abs=1e-14)
    assert result["误差上界"] is None
    assert result["迭代次数"] == len(result["迭代记录"]) == 4
    assert result["残差"] <= 1e-8
    assert result["步长"] <= 1e-8


def test_sqrt_two():
    result = newton(2, func=lambda x: x*x - 2, dfunc=lambda x: 2*x)
    rows = result["迭代记录"]
    assert rows[0]["下一点"] == 1.5
    assert rows[1]["下一点"] == pytest.approx(17 / 12)
    assert result["停止原因"] == "step_and_residual_tolerance"
    assert result["根"] == pytest.approx(math.sqrt(2), abs=1e-12)
    assert result["步长"] == rows[-1]["步长"]


def test_zero_before_derivative():
    result = newton(0, func=lambda x: x*x, dfunc=lambda x: pytest.fail("不应求导"))
    assert result["停止原因"] == "exact_root"
    assert result["迭代次数"] == 0 and result["步长"] is None


def test_zero_derivative():
    result = newton(0, func=lambda x: x*x - 2, dfunc=lambda x: 2*x)
    assert result["停止原因"] == "zero_derivative"
    assert result["残差"] == 2 and not result["迭代记录"]


def test_small_slope_and_last_step_hit():
    result = newton(2, max_iter=1, func=lambda x: 1e-20*x, dfunc=lambda x: 1e-20)
    assert result["停止原因"] == "exact_root"
    assert result["根"] == 0 and result["迭代次数"] == 1


def test_small_residual_alone():
    result = newton(1.5, max_iter=3)
    assert result["残差"] < 1e-8 < result["步长"]
    assert result["停止原因"] == "max_iter"


def test_small_step_alone():
    result = newton(1.5, tol=0.1, residual_tol=1e-8, max_iter=1)
    assert result["步长"] < 0.1 and result["残差"] > 1e-8
    assert result["停止原因"] == "max_iter"


def test_two_cycle():
    result = newton(0, func=lambda x: x**3 - 2*x + 2, dfunc=lambda x: 3*x*x - 2)
    assert result["停止原因"] == "cycle_detected"
    assert [r["下一点"] for r in result["迭代记录"]] == [1, 0]


def test_stagnation():
    result = newton(1e16, func=lambda x: (x - 1e16) + 0.5, dfunc=lambda x: 1)
    assert result["停止原因"] == "precision_limit"


def test_overflow():
    result = newton(0, func=lambda x: 1 + 1e-320*x, dfunc=lambda x: 1e-320)
    assert result["停止原因"] == "numerical_overflow"
    assert result["根"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("params", [
    {"tol": 0}, {"residual_tol": math.inf}, {"max_iter": True},
    {"func": None}, {"dfunc": 0}, {"func": math.sin},
    {"func": lambda x: math.nan, "dfunc": math.cos},
    {"dfunc": lambda x: math.inf},
])
def test_invalid_inputs(params):
    with pytest.raises(ValueError):
        newton(1, **params)


def test_invalid_initial_point():
    with pytest.raises(ValueError, match="x0"):
        newton(math.nan)


def test_module_output():
    output = subprocess.check_output([sys.executable, "-B", "-m", "backend.algorithms.newton"])
    assert json.loads(output.decode("utf-8")) == newton(1.5)

def test_stagnation_with_small_correction_and_residual():
    result = newton(math.pi, func=math.sin, dfunc=math.cos)
    assert result["停止原因"] == "correction_and_residual_tolerance"
    assert 0 < abs(result["停滞修正量"]) <= 1e-8
    assert result["步长"] is None and result["迭代次数"] == 0
    assert result["残差"] <= 1e-8


@pytest.mark.parametrize("tol,residual_tol", [(1e-20, 1e-8), (1e-8, 1e-20)])
def test_stagnation_requires_both_tolerances(tol, residual_tol):
    result = newton(math.pi, tol, residual_tol=residual_tol, func=math.sin, dfunc=math.cos)
    assert result["停止原因"] == "precision_limit"


def test_log_invalid_candidate():
    result = newton(3, func=math.log, dfunc=lambda x: 1/x)
    assert result["停止原因"] == "function_evaluation_error"
    assert result["失败位置"] < 0 and result["根"] == 3
    assert result["迭代次数"] == 0 and result["步长"] is None
    assert result["残差"] == math.log(3)
    json.dumps(result, allow_nan=False)


def test_derivative_error_keeps_history():
    result = newton(4, func=lambda x: math.sqrt(x)-1, dfunc=lambda x: 0.5/math.sqrt(x))
    assert result["停止原因"] == "derivative_evaluation_error"
    assert result["失败阶段"] == "导函数"
    assert result["失败位置"] == result["根"] == 0
    assert result["步长"] == 4 and result["残差"] == 1
    assert result["迭代次数"] == len(result["迭代记录"]) == 1


def test_function_overflow():
    result = newton(-10, func=lambda x: math.exp(x)-1, dfunc=math.exp)
    assert result["停止原因"] == "numerical_overflow"
    assert result["失败阶段"] == "目标函数" and result["失败位置"] > 20000
    assert result["根"] == -10 and result["迭代次数"] == 0
    json.dumps(result, allow_nan=False)


def test_derivative_overflow_after_update():
    # 第一步更新到 354.75，此时 exp(709.5) 有限，但两倍该值超出范围。
    result = newton(0, func=lambda x: math.exp(2*x)-710.5,
                    dfunc=lambda x: math.exp(2*x + math.log(2)))
    assert result["停止原因"] == "numerical_overflow"
    assert result["失败阶段"] == "导函数"


def test_double_root_halves_error():
    result = newton(1, func=lambda x: x*x, dfunc=lambda x: 2*x)
    assert result["停止原因"] == "step_and_residual_tolerance"
    assert result["迭代次数"] == 27
    assert all(row["下一点"] == row["当前点"]/2 for row in result["迭代记录"])


def test_initial_domain_error():
    with pytest.raises(ValueError, match="定义域"):
        newton(-1, func=math.log, dfunc=lambda x: 1/x)


def test_candidate_failure_keeps_completed_updates():
    # x² + 1 限定在非负半轴，从 2 更新到 0.75，再尝试负数。
    def func(x):
        if x < 0:
            raise ValueError("要求非负输入")
        return x*x + 1

    result = newton(2, func=func, dfunc=lambda x: 2*x)
    assert result["停止原因"] == "function_evaluation_error"
    assert result["迭代次数"] == len(result["迭代记录"]) == 1
    assert result["根"] == result["迭代记录"][-1]["下一点"] == 0.75
    assert result["失败位置"] < 0
