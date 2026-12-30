"""一元方程的牛顿迭代法。运行示例：python -m backend.algorithms.newton"""

import json
import math
from collections.abc import Callable

from backend.core.functions import default_derivative, default_function
from backend.core.models import SolverResult, make_result
from backend.core.validators import (
    safe_evaluate,
    validate_finite_number,
    validate_max_iter,
    validate_tolerance,
)


def newton(
    x0: float,
    tol: float = 1e-8,
    max_iter: int = 100,
    *,
    func: Callable[[float], float] = default_function,
    dfunc: Callable[[float], float] | None = None,
    residual_tol: float | None = None,
) -> SolverResult:
    """从 x0 开始求根。自定义函数必须提供对应导函数 dfunc。

    tol 控制绝对步长，residual_tol 控制绝对残差，默认与 tol 相同。
    每得到一个有效的新点才记一次迭代。失败时保留最后一个有效点。
    参数或初始点求值非法时抛出 ValueError。后续求值失败返回失败阶段和位置。
    """
    if not callable(func):
        raise ValueError("目标函数 func 必须可调用")
    if dfunc is None and func is default_function:
        dfunc = default_derivative
    if not callable(dfunc):
        raise ValueError("请提供与目标函数对应的可调用导函数 dfunc")

    x = validate_finite_number(x0, "x0")
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)
    if residual_tol is None:
        residual_tol = tol
    else:
        residual_tol = validate_tolerance(residual_tol, label="残差容差 residual_tol")

    records = []
    fx = safe_evaluate(func, x)

    def finish(reason: str, message: str) -> SolverResult:
        return make_result(x, fx, records, reason, message=message)

    def evaluation_failure(stage: str, point: float, error: ValueError) -> SolverResult:
        reason = "function_evaluation_error" if stage == "目标函数" else "derivative_evaluation_error"
        if isinstance(error.__cause__, OverflowError):
            reason = "numerical_overflow"
        result = finish(reason, f"{stage}求值失败，{error}")
        result["失败阶段"] = stage
        result["失败位置"] = point
        return result

    if fx == 0:
        return finish("exact_root", "初始点的浮点函数值为零，无需迭代。")

    for i in range(1, max_iter + 1):
        try:
            slope = safe_evaluate(dfunc, x)
        except ValueError as exc:
            # 初始点的函数与导函数都必须能求值，保持原有参数校验行为。
            if not records:
                raise
            return evaluation_failure("导函数", x, exc)
        if slope == 0:
            return finish("zero_derivative", "函数值非零但导数为零，无法继续，请更换初始值。")

        # 由函数值和导数的比值决定修正量，避免单凭导数小就停止。
        correction = -fx / slope
        x_next = x + correction
        step = abs(x_next - x)
        if not math.isfinite(x_next) or not math.isfinite(step):
            return finish("numerical_overflow", "更新超出浮点数范围，保留上一个有效点。")
        if x_next == x:
            # 实际位移已经舍入为零，改用加法舍入前的修正量检查容差。
            if abs(correction) <= tol and abs(fx) <= residual_tol:
                result = finish("correction_and_residual_tolerance", "浮点停滞，修正量和残差均达标，未给出位置误差上界。")
            else:
                result = finish("precision_limit", "浮点精度使近似值无法更新，修正量或残差未达标。")
            result["停滞修正量"] = correction
            return result

        try:
            fx_next = safe_evaluate(func, x_next)
        except ValueError as exc:
            return evaluation_failure("目标函数", x_next, exc)

        records.append({
            "迭代": i, "当前点": x, "函数值": fx, "导数": slope,
            "下一点": x_next, "步长": step, "残差": abs(fx_next),
        })
        x, fx = x_next, fx_next

        if fx == 0:
            return finish("exact_root", "新点的浮点函数值为零，不保证真实误差为零。")
        if step <= tol and abs(fx) <= residual_tol:
            return finish("step_and_residual_tolerance", "步长和残差均达标，未给出位置误差上界。")
        if len(records) >= 2 and x == records[-2]["当前点"]:
            return finish("cycle_detected", "迭代在两个点之间往返，未达到收敛条件。")

    return finish("max_iter", "达到最大迭代次数，未达到收敛条件。")


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(newton(1.5), indent=4, ensure_ascii=False, allow_nan=False))
