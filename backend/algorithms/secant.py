"""割线法求解一元方程。示例：python -m backend.algorithms.secant"""

import json
import math
from collections.abc import Callable
from fractions import Fraction

from backend.core.functions import default_function
from backend.core.models import SolverResult, make_result
from backend.core.validators import (
    safe_evaluate,
    validate_finite_number,
    validate_max_iter,
    validate_tolerance,
)


def _intersection(a: float, b: float, fa: float, fb: float) -> tuple[float, float]:
    """返回割线与横轴交点及修正量。调用方保证 fa != fb。"""
    # 用精确分数表示已取得的浮点值，避免差值或乘积先溢出，以及相减抵消。
    # 仅在这里使用分数，迭代点和函数求值仍使用浮点数。
    left, right, f_left, f_right = map(Fraction, (a, b, fa, fb))
    correction = -f_right * (right - left) / (f_right - f_left)
    return float(right + correction), float(correction)


def secant(
    x0: float,
    x1: float,
    tol: float = 1e-8,
    max_iter: int = 100,
    *,
    func: Callable[[float], float] = default_function,
    residual_tol: float | None = None,
) -> SolverResult:
    """从两个不同的初始点出发，无需导数或异号区间。

    tol 控制绝对步长，residual_tol 控制绝对残差，默认等于 tol。
    初始输入或求值非法时抛出 ValueError。更新失败时保留最后一个有效点。
    """
    if not callable(func):
        raise ValueError("目标函数 func 必须可调用")
    a = validate_finite_number(x0, "x0")
    b = validate_finite_number(x1, "x1")
    if a == b:
        raise ValueError("割线法的两个初始点 x0 和 x1 必须不同")
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)
    if residual_tol is None:
        residual_tol = tol
    else:
        residual_tol = validate_tolerance(residual_tol, label="残差容差 residual_tol")

    records = []
    fa = safe_evaluate(func, a)
    if fa == 0:
        b, fb = a, fa
    else:
        fb = safe_evaluate(func, b)

    def finish(reason: str, message: str) -> SolverResult:
        return make_result(b, fb, records, reason, message=message)

    if fb == 0:
        return finish("exact_root", "初始点的浮点函数值为零，无需迭代。")

    for i in range(1, max_iter + 1):
        if fb == fa:
            return finish("zero_secant_slope", "两点的函数值相等且非零，割线水平，请更换初始点。")
        try:
            candidate, correction = _intersection(a, b, fa, fb)
        except OverflowError:
            return finish("numerical_overflow", "割线交点或修正量超出浮点数范围。")
        step = abs(candidate - b)
        if not math.isfinite(step):
            return finish("numerical_overflow", "步长超出浮点数范围。")
        if candidate == b:
            if abs(correction) <= tol and abs(fb) <= residual_tol:
                result = finish("correction_and_residual_tolerance", "浮点停滞，修正量和残差均达标。")
            else:
                result = finish("precision_limit", "浮点停滞，修正量或残差未达标。")
            result["停滞修正量"] = correction
            return result
        try:
            # 交点舍入到前一点时，交换两点后的割线相同，下一轮再检查停滞。
            fc = fa if candidate == a else safe_evaluate(func, candidate)
        except ValueError as exc:
            reason = "numerical_overflow" if isinstance(exc.__cause__, OverflowError) else "function_evaluation_error"
            result = finish(reason, str(exc))
            result.update({"失败阶段": "目标函数", "失败位置": candidate})
            return result

        records.append({
            "迭代": i, "前一点": a, "前一点函数值": fa, "当前点": b, "函数值": fb,
            "下一点": candidate, "步长": step, "残差": abs(fc),
        })
        # 只保留最近两点，复用已经计算过的函数值。
        a, fa = b, fb
        b, fb = candidate, fc
        if fb == 0:
            return finish("exact_root", "新点的浮点函数值为零，不保证真实误差为零。")
        if step <= tol and abs(fb) <= residual_tol:
            return finish("step_and_residual_tolerance", "步长和残差均达标，未给出位置误差上界。")

    return finish("max_iter", "达到最大迭代次数，未达到收敛条件。")


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(secant(1, 2), indent=4, ensure_ascii=False, allow_nan=False))
