"""通用参数校验与安全求值工具, 供各数值算法复用。

约定:
- 只依赖标准库, 不引用 streamlit, 也不依赖任何具体数值算法;
- 校验失败一律抛出 ValueError, 由调用方决定如何展示;
- 不在此模块中打印任何信息。
"""

import math
import numbers
from decimal import Decimal


def validate_finite_number(value, name):
    """检查 value 是否为有限实数, 返回对应的 float。

    拒绝 bool、字符串、None 等非实数类型, 以及 NaN、正负无穷。
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"参数 {name} 必须是实数, 当前类型为 {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"参数 {name} 超出浮点数可表示范围") from exc
    if number == 0 and value != 0:
        raise ValueError(f"参数 {name} 转换为浮点数时下溢为零")
    if not math.isfinite(number):
        raise ValueError(f"参数 {name} 必须是有限实数, 不能是 NaN 或无穷大")
    return number


def parse_number(text: str, name: str) -> float:
    """解析命令行数字，拒绝非法输入、溢出和非零数下溢为零。"""
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"参数 {name} 必须是数字") from exc
    # 只检查尾数，避免指数中的非零数字令 0e-400 被误判。
    if value == 0 and not Decimal(text.lower().partition("e")[0]).is_zero():
        raise ValueError(f"参数 {name} 的绝对值过小，转换为浮点数时会下溢为零")
    return validate_finite_number(value, name)


def validate_tolerance(tol, *, label="容差 tol"):
    """检查容差是否为有限正数, 返回 float。

    拒绝 0、负数、NaN、无穷大以及非实数类型。
    """
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
        raise ValueError(f"{label} 必须是实数")
    try:
        value = float(tol)
    except OverflowError as exc:
        raise ValueError(f"{label} 必须是有限正数") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} 必须是有限正数, 不能是 NaN 或无穷大")
    if value <= 0:
        raise ValueError(f"{label} 必须大于 0")
    return value


def validate_max_iter(max_iter):
    """检查最大迭代次数是否为正整数, 返回 int。

    只接受 int, 拒绝 bool、小数、负数与 0。
    """
    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise ValueError("最大迭代次数 max_iter 必须大于等于 1 且为整数")
    if max_iter < 1:
        raise ValueError("最大迭代次数 max_iter 必须大于等于 1")
    return max_iter


def validate_interval(a, b):
    """检查区间端点是否为有限实数且 a < b, 返回浮点形式的 (a, b)。

    这里只做通用端点校验, 不检查端点函数值是否异号, 因为那是二分法等算法自身的条件。
    """
    left = validate_finite_number(a, "a")
    right = validate_finite_number(b, "b")
    if left > right:
        raise ValueError("左端点 a 必须小于右端点 b")
    if left == right:
        raise ValueError("区间端点不能相同, 左端点 a 必须小于右端点 b")
    return left, right


def safe_evaluate(function, x):
    """安全执行已定义的数学函数, 返回 float。

    捕获数值溢出、数学定义域错误与除零, 转换为清晰的中文 ValueError;
    并检查返回值是否为有限实数。不捕获其他未知异常, 不使用 eval/exec。
    """
    try:
        result = function(x)
    except ZeroDivisionError as exc:
        raise ValueError(f"函数在 x = {x} 处出现除零错误") from exc
    except OverflowError as exc:
        raise ValueError(f"函数在 x = {x} 处数值溢出") from exc
    except ValueError as exc:
        raise ValueError(f"函数在 x = {x} 处超出定义域") from exc

    if isinstance(result, bool) or not isinstance(result, numbers.Real):
        raise ValueError(f"函数在 x = {x} 处的返回值不是实数")
    try:
        number = float(result)
    except OverflowError as exc:
        raise ValueError(f"函数在 x = {x} 处的返回值超出浮点数可表示范围") from exc
    if number == 0 and result != 0:
        raise ValueError(f"函数在 x = {x} 处的返回值转换为浮点数时下溢为零")
    if not math.isfinite(number):
        raise ValueError(f"函数在 x = {x} 处的返回值为 NaN 或无穷大")
    return number
