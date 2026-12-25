"""通用参数校验模块的单元测试: 直接运行 python tests/test_validators.py 即可。"""

import math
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
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.validators import (
    safe_evaluate,
    validate_finite_number,
    validate_interval,
    validate_max_iter,
    validate_tolerance,
)


def expect_value_error(func, *args, keyword=None):
    """断言 func(*args) 抛出 ValueError, 且错误文案包含关键片段。"""
    try:
        func(*args)
    except ValueError as exc:
        message = str(exc)
        if keyword is not None:
            assert keyword in message, f"错误文案缺少 {keyword!r}: {message}"
    else:
        raise AssertionError(f"期望抛出 ValueError: {func.__name__}{args}")


def test_validate_finite_number():
    assert validate_finite_number(1, "a") == 1.0
    assert validate_finite_number(2.5, "b") == 2.5
    for bad in (math.nan, math.inf, -math.inf, True, False, "1", None, [1], 1 + 2j, 10**400):
        expect_value_error(validate_finite_number, bad, "a")


def test_validate_tolerance():
    assert validate_tolerance(1e-8) == 1e-8
    for bad in (0, -1, math.nan, math.inf, -math.inf, True, "0.1", None):
        expect_value_error(validate_tolerance, bad, keyword="容差 tol")
    # 非有限与 <=0 都应给出明确提示
    expect_value_error(validate_tolerance, math.nan, keyword="有限正数")
    expect_value_error(validate_tolerance, 0, keyword="必须大于 0")


def test_validate_max_iter():
    assert validate_max_iter(100) == 100
    for bad in (0, -1, 1.5, 100.0, True, "10", None):
        expect_value_error(validate_max_iter, bad, keyword="最大迭代次数 max_iter")


def test_validate_interval():
    assert validate_interval(1, 2) == (1.0, 2.0)
    expect_value_error(validate_interval, 2, 1, keyword="左端点 a 必须小于右端点 b")
    expect_value_error(validate_interval, 1, 1, keyword="相同")
    expect_value_error(validate_interval, math.nan, 2, keyword="有限实数")
    expect_value_error(validate_interval, 1, math.inf, keyword="有限实数")


def test_safe_evaluate():
    def square(x):
        return x * x

    assert safe_evaluate(square, 3) == 9.0

    def divide_by_zero(x):
        return 1 / 0

    expect_value_error(safe_evaluate, divide_by_zero, 1, keyword="除零")

    def sqrt(x):
        return math.sqrt(x)

    expect_value_error(safe_evaluate, sqrt, -1, keyword="定义域")

    def overflow(x):
        return math.exp(x)

    expect_value_error(safe_evaluate, overflow, 1000, keyword="溢出")

    def return_nan(x):
        return math.nan

    expect_value_error(safe_evaluate, return_nan, 1, keyword="NaN")

    def return_text(x):
        return "不是数字"

    expect_value_error(safe_evaluate, return_text, 1, keyword="不是实数")


def test_safe_evaluate_type_error():
    """safe_evaluate 只转换数值类异常, 其他异常(如 TypeError)应原样传播。"""
    def bad(x):
        raise TypeError("boom")

    try:
        safe_evaluate(bad, 1.0)
    except TypeError:
        pass
    else:
        raise AssertionError("TypeError 应原样传播, 不应被静默吞掉")


TESTS = [
    ("validate_finite_number", test_validate_finite_number),
    ("validate_tolerance", test_validate_tolerance),
    ("validate_max_iter", test_validate_max_iter),
    ("validate_interval", test_validate_interval),
    ("safe_evaluate", test_safe_evaluate),
    ("safe_evaluate 透传 TypeError", test_safe_evaluate_type_error),
]


def main():
    failed = 0
    for name, test in TESTS:
        try:
            test()
        except AssertionError as exc:
            failed += 1
            print(f"[失败] {name}: {exc}")
        else:
            print(f"[通过] {name}")

    total = len(TESTS)
    print(f"\n共 {total} 项, 通过 {total - failed} 项, 失败 {failed} 项")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
