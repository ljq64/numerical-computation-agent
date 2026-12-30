"""固定方程的三种求根方法对比。计时和调用统计分开运行。"""

from fractions import Fraction
from statistics import median
from timeit import repeat

from backend.core.functions import default_derivative, default_function
from backend.core.models import SUCCESS_REASONS
from backend.core.registry import METHODS, solve
from backend.core.validators import validate_max_iter, validate_tolerance


def compare_methods(a=1.0, b=2.0, x0=1.5, tol=1e-8, residual_tol=1e-8, max_iter=100):
    """返回各方法的独立结果和每次目标函数求值的残差。"""
    tol = validate_tolerance(tol)
    residual_tol = validate_tolerance(residual_tol, label="残差容差 residual_tol")
    max_iter = validate_max_iter(max_iter)
    inputs = {
        "bisection": {"a": a, "b": b},
        "newton": {"x0": x0, "residual_tol": residual_tol},
        "secant": {"x0": a, "x1": b, "residual_tol": residual_tol},
    }
    reports = {}
    for method, params in inputs.items():
        try:
            reports[method] = _measure(method, dict(params, tol=tol, max_iter=max_iter), residual_tol)
        except ValueError as exc:
            reports[method] = {"达标": False, "错误": str(exc)}
    return reports


def _measure(method, params, residual_tol):
    residuals = []
    derivatives = 0

    def counted_function(x):
        value = default_function(x)
        residuals.append(abs(value))
        return value

    def counted_derivative(x):
        nonlocal derivatives
        derivatives += 1
        return default_derivative(x)

    def run():
        return solve(method, **params)

    result = run()  # 预热，同时保留未包装目标函数的原始结果
    counters = {"func": counted_function}
    if "dfunc" in METHODS[method].options:
        counters["dfunc"] = counted_derivative
    solve(method, **params, **counters)
    batch = 10
    samples = [elapsed * 1e6 / batch for elapsed in repeat(run, number=batch, repeat=5)]
    # 固定多项式只含整数系数。精确代入返回的二进制浮点值，在舍入展示前验收。
    checked = abs(default_function(Fraction(result["根"])))
    return {
        "结果": result,
        "验算残差": float(checked),
        "达标": result["停止原因"] in SUCCESS_REASONS and checked <= residual_tol,
        "函数调用": len(residuals),
        "导数调用": derivatives,
        "求值残差": residuals,
        "耗时中位数": median(samples),
        "耗时范围": [min(samples), max(samples)],
    }
