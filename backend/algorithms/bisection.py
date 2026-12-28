"""二分法求根算法, 通过参数注入目标函数, 默认方程为 x^3 - x - 2。"""

import json
import math
from collections.abc import Callable
import sys
from pathlib import Path

# Windows 终端/IDE 输出面板默认可能用 GBK 解码, 统一按 UTF-8 输出避免中文乱码
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 把项目根目录加入模块搜索路径, 保证直接运行本文件时也能导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.functions import default_function
from backend.core.validators import (
    safe_evaluate,
    validate_interval,
    validate_max_iter,
    validate_tolerance,
)


# 兼容别名: 历史代码与测试直接引用 f, 解耦后仍指向默认方程
f = default_function


def _sign(value):
    """返回数值符号: -1 / 0 / 1, 用于替代直接相乘判断异号, 避免浮点上溢/下溢。"""
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _endpoint_root(x):
    """端点处浮点函数值为 0 时的结果。

    这只表示“浮点计算下函数值为 0”, 缺少含根区间, 无法给出严格的误差上界;
    因此误差上界记为 None（JSON 中为 null）, 并在“说明”中明确标注, 不提供虚假的精度保证。
    """
    return {
        "根": x,
        "迭代次数": 0,
        "误差上界": None,
        "残差": 0.0,
        "区间": [x, x],
        "停止原因": "exact_root",
        "迭代记录": [],
        "说明": "端点处浮点函数值为 0, 仅表示浮点计算结果为零; 缺少含根区间, 无法严格确定误差上界",
    }


def _midpoint_and_bound(a: float, b: float) -> tuple[float, float]:
    """计算浮点中点和它到两端的最大距离，避免中间结果溢出。"""
    total = a + b
    mid = total / 2 if math.isfinite(total) else a / 2 + b / 2
    # 舍入后的中点可能偏向一侧，甚至与某个端点重合。
    bound = max(mid - a, b - mid)
    # 若距离本身被向下舍入，用精确求和检查差额，向上补一个浮点间隔。
    if math.fsum((mid, -a, -bound)) > 0 or math.fsum((b, -mid, -bound)) > 0:
        bound = math.nextafter(bound, math.inf)
    return mid, bound


def bisection(
    a: float,
    b: float,
    tol: float = 1e-8,
    max_iter: int = 100,
    *,
    func: Callable[[float], float] = default_function,
) -> dict:
    """二分法求解 func(x)=0。

    参数:
        a, b: 初始区间端点, 需满足 a < b，端点为根或两端函数值异号
        tol: 位置误差上界容差，理想中点处为区间半宽
        max_iter: 最大迭代次数
        func: 目标函数, 可调用对象, 接收 float 返回 float, 默认为 default_function。
              调用方须确保函数在整个区间连续，有限次求值无法证明连续性。
    返回:
        dict: 包含 根 / 迭代次数 / 误差上界 / 残差 / 区间 / 停止原因 / 迭代记录
              停止原因取值:
                interval_tolerance(位置误差上界满足容差)
                exact_root(某点浮点函数值为 0, 不代表真实误差一定为 0)
                max_iter(次数耗尽)
                precision_limit(受浮点精度限制, 区间无法继续缩小, 未达到容差)
              迭代记录: 列表, 每次迭代一项 {"迭代", "a", "b", "中点", "f(中点)"}
              说明: 提示浮点命中、精度限制或自定义函数的连续性前提
    异常:
        ValueError: 目标函数不可调用、端点非有限实数、区间顺序错误、容差非正、
                    最大迭代次数非正整数、区间端点函数值同号
    """
    # 入口检查顺序: 目标函数可调用性 -> 区间顺序与端点有限性 -> 容差与最大迭代次数 -> 端点是否已经是根 -> 端点是否异号
    if not callable(func):
        raise ValueError(f"目标函数 func 必须是可调用对象, 当前类型为 {type(func).__name__}")
    # 通用参数校验复用 backend.core.validators, 供后续牛顿法、割线法等算法共享
    a, b = validate_interval(a, b)
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)

    # 端点、中点和最终根的函数值都通过 safe_evaluate 计算, 统一处理溢出/定义域等异常
    fa = safe_evaluate(func, a)
    fb = safe_evaluate(func, b)

    if fa == 0:
        return _endpoint_root(a)
    if fb == 0:
        return _endpoint_root(b)

    # 用符号比较判断是否异号, 避免 fa * fb 发生浮点上溢/下溢
    if _sign(fa) == _sign(fb):
        raise ValueError(
            f"区间端点函数值同号, 无法保证有根: f(a) = {fa:.6g}, f(b) = {fb:.6g}"
        )

    records = []  # 记录每次迭代的区间端点、中点与函数值
    k = 0
    while True:
        mid, bound = _midpoint_and_bound(a, b)
        fmid = safe_evaluate(func, mid)

        # 最终中点也要验算，但仅为返回结果而求值不额外计一次迭代。
        if bound <= tol:
            stop_reason = "interval_tolerance"
            break
        if mid == a or mid == b:
            stop_reason = "precision_limit"
            break
        if k >= max_iter:
            stop_reason = "max_iter"
            break

        k += 1
        records.append({"迭代": k, "a": a, "b": b, "中点": mid, "f(中点)": fmid})
        if fmid == 0:
            stop_reason = "exact_root"
            break

        if _sign(fmid) != _sign(fa):
            b = mid
        else:
            a, fa = mid, fmid

    # 包括达到迭代上限或初始区间已足够窄时，最终中点恰好命中零值的情况。
    if fmid == 0:
        stop_reason = "exact_root"
    result = {
        "根": mid,
        "迭代次数": k,
        "误差上界": bound,
        "残差": abs(fmid),
        "区间": [a, b],
        "停止原因": stop_reason,
        "迭代记录": records,
    }
    notes = []
    if stop_reason == "exact_root":
        notes.append("中点处浮点函数值为 0，不保证真实误差为 0。")
    elif stop_reason == "precision_limit":
        notes.append("受浮点精度限制，中点与端点重合，区间无法继续缩小，未达到容差。")
    if func is not default_function:
        notes.append("自定义函数须在初始区间连续。若存在间断点，区间缩小不能保证找到根，误差上界也可能无效。")
    if notes:
        result["说明"] = "".join(notes)
    return result


if __name__ == "__main__":
    try:
        left = float(input("请输入左端点 a: "))
        right = float(input("请输入右端点 b: "))
    except (ValueError, EOFError):
        print("输入无效: 端点必须是数字。", file=sys.stderr)
        sys.exit(1)

    try:
        result = bisection(left, right)
    except ValueError as exc:
        # 错误文案统一由 bisection() 提供, 这里只负责原样输出, 不再重复列举检查项
        print(exc, file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=4, ensure_ascii=False, allow_nan=False))
