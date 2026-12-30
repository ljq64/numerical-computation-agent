"""按固定的算法标识选择求根函数。"""

from collections.abc import Callable
from dataclasses import dataclass

from backend.algorithms.bisection import bisection
from backend.algorithms.newton import newton
from backend.algorithms.secant import secant
from backend.core.models import SolverResult


@dataclass(frozen=True)
class Method:
    name: str
    solver: Callable[..., SolverResult]
    initial: tuple[tuple[str, float], ...]
    options: tuple[str, ...] = ("tol", "max_iter", "func")


METHODS = {
    "bisection": Method("二分法", bisection, (("a", 1.0), ("b", 2.0))),
    "newton": Method("牛顿法", newton, (("x0", 1.5),), ("tol", "max_iter", "func", "dfunc", "residual_tol")),
    "secant": Method("割线法", secant, (("x0", 1.0), ("x1", 2.0)), ("tol", "max_iter", "func", "residual_tol")),
}


def solve(method: str, **params) -> SolverResult:
    if not isinstance(method, str):
        raise ValueError("求根方法 method 必须是字符串")
    if method not in METHODS:
        raise ValueError(f"不支持的求根方法：{method}")
    spec = METHODS[method]
    required = {name for name, _ in spec.initial}
    supplied = set(params)
    missing = required - supplied
    extra = supplied - required - set(spec.options)
    if missing:
        raise ValueError(f"{spec.name}缺少必要参数：{'、'.join(sorted(missing))}")
    if extra:
        raise ValueError(f"{spec.name}不支持这些参数：{'、'.join(sorted(extra))}")
    return spec.solver(**params)
