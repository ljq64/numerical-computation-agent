"""二分法求方程 x^3 - x - 2 = 0 在区间 [1, 2] 内的根。"""

import json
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

from backend.core.validators import (
    safe_evaluate,
    validate_interval,
    validate_max_iter,
    validate_tolerance,
)


def f(x):
    return x**3 - x - 2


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
    因此误差上界记为 NaN, 并在“说明”中明确标注, 不提供虚假的精度保证。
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


def bisection(a, b, tol=1e-8, max_iter=100):
    """二分法求解 f(x)=0。

    参数:
        a, b: 初始区间端点, 需满足 a < b 且两端函数值异号
        tol: 区间长度收敛容差
        max_iter: 最大迭代次数
    返回:
        dict: 包含 根 / 迭代次数 / 误差上界 / 残差 / 区间 / 停止原因 / 迭代记录
              停止原因取值:
                interval_tolerance(区间半宽满足容差)
                exact_root(某点浮点函数值为 0, 不代表真实误差一定为 0)
                max_iter(次数耗尽)
                precision_limit(受浮点精度限制, 区间无法继续缩小, 未达到容差)
              迭代记录: 列表, 每次迭代一项 {"迭代", "a", "b", "中点", "f(中点)"}
              说明: 仅在不满足容差或浮点命中的停止情形下出现, 用于标注误差上界是否可靠
    异常:
        ValueError: 端点非有限实数、区间顺序错误、容差非正、最大迭代次数非正整数、区间端点函数值同号
    """
    # 入口检查顺序: 区间顺序与端点有限性 -> 容差与最大迭代次数 -> 端点是否已经是根 -> 端点是否异号
    # 通用参数校验复用 backend.core.validators, 供后续牛顿法、割线法等算法共享
    a, b = validate_interval(a, b)
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)

    # 端点、中点和最终根的函数值都通过 safe_evaluate 计算, 统一处理溢出/定义域等异常
    fa = safe_evaluate(f, a)
    fb = safe_evaluate(f, b)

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
        half_width = (b - a) / 2
        if half_width <= tol:
            stop_reason = "interval_tolerance"
            break
        if k >= max_iter:
            stop_reason = "max_iter"
            break

        mid = (a + b) / 2
        # 浮点精度限制: 中点与端点重合, 区间无法继续缩小
        if mid == a or mid == b:
            stop_reason = "precision_limit"
            break

        k += 1
        fmid = safe_evaluate(f, mid)
        records.append({"迭代": k, "a": a, "b": b, "中点": mid, "f(中点)": fmid})

        if fmid == 0:
            # 浮点计算下函数值为 0: 误差上界仍取当前区间半宽, 但这不代表真实误差为 0
            return {
                "根": mid,
                "迭代次数": k,
                "误差上界": (b - a) / 2,
                "残差": 0.0,
                "区间": [a, b],
                "停止原因": "exact_root",
                "迭代记录": records,
                "说明": "中点处浮点函数值为 0, 仅表示浮点计算结果为零; 不保证真实误差为零, 误差上界按当前区间半宽估计",
            }

        # 根据中点函数值与左端点函数值的符号关系更新区间
        if _sign(fmid) != _sign(fa):
            b = mid
        else:
            a = mid
            fa = fmid

    root = (a + b) / 2
    result = {
        "根": root,
        "迭代次数": k,
        "误差上界": (b - a) / 2,
        "残差": abs(safe_evaluate(f, root)),
        "区间": [a, b],
        "停止原因": stop_reason,
        "迭代记录": records,
    }
    if stop_reason == "precision_limit":
        # 未达到容差: 明确说明停止原因与误差上界, 不视为正常收敛
        result["说明"] = "受浮点精度限制, 中点与端点重合, 区间无法继续缩小; 未达到容差, 不视为正常收敛"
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
