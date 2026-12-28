"""二分法最小回归测试: 直接运行 python tests/test_bisection.py 即可, 无需安装 pytest。"""

import json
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

import backend.algorithms.bisection as bis_module
from backend.algorithms.bisection import bisection, f
from backend.core.functions import default_derivative, default_function

# 在 double 精度下 f(ROOT) 恰好等于 0, 用于构造“端点就是根”的用例
ROOT = 1.5213797068045676


def expect_value_error(args, keyword):
    """断言 bisection(*args) 抛出 ValueError, 且错误文案包含关键片段。"""
    try:
        bisection(*args)
    except ValueError as exc:
        message = str(exc)
        assert keyword in message, f"错误文案缺少 {keyword!r}: {message}"
    else:
        raise AssertionError(f"期望抛出 ValueError, 实际未抛出: {args}")


def test_normal_root():
    """正常求根: 区间内含根, 应因区间容差收敛。"""
    result = bisection(1.0, 2.0)
    assert result["停止原因"] == "interval_tolerance"
    assert abs(result["根"] - ROOT) < 1e-6
    assert result["迭代次数"] == 26
    assert isinstance(result["误差上界"], float)
    assert result["误差上界"] is not None
    assert result["误差上界"] <= 1e-8
    assert len(result["迭代记录"]) == result["迭代次数"]


def test_endpoint_root():
    """端点处浮点函数值为 0: 不迭代; 误差上界无法严格确定, 记为 None 并给出说明。"""
    assert f(ROOT) == 0.0, "测试常量 ROOT 在当前环境下失效"
    for a, b in ((ROOT, 2.0), (1.0, ROOT)):
        result = bisection(a, b)
        assert result["停止原因"] == "exact_root"
        assert result["迭代次数"] == 0
        assert result["根"] == ROOT
        assert result["误差上界"] is None
        assert result["区间"] == [ROOT, ROOT]
        assert result["迭代记录"] == []
        assert "说明" in result


def test_reversed_interval():
    """反向区间: a >= b 时应抛出区间顺序错误。"""
    expect_value_error((2.0, 1.0), "左端点 a 必须小于右端点 b")


def test_same_sign():
    """端点同号: [2, 3] 内无根, 应抛出同号错误并附两端函数值。"""
    expect_value_error((2.0, 3.0), "同号")


def test_max_iter():
    """达到迭代上限: 次数取满且误差上界仍大于容差。"""
    result = bisection(1.0, 2.0, tol=1e-8, max_iter=3)
    assert result["停止原因"] == "max_iter"
    assert result["迭代次数"] == 3
    assert result["误差上界"] > 1e-8
    assert len(result["迭代记录"]) == 3


def test_precision_limit():
    """浮点精度导致区间无法继续缩小时, 应报告 precision_limit 而非正常收敛。"""
    # 目标函数换成根为无理数的 sin(x), 其在 double 下几乎不会恰好为 0
    result = bisection(3.0, 4.0, tol=1e-300, func=math.sin)
    assert result["停止原因"] == "precision_limit"
    assert result["误差上界"] > 1e-300
    assert "说明" in result


def test_equal_endpoints():
    """相同端点 [1, 1]: 应抛出区间端点相同的错误。"""
    expect_value_error((1.0, 1.0), "相同")


def test_initial_tolerance_satisfied():
    """初始区间半宽已满足容差: 零次迭代, 直接返回区间中点。"""
    result = bisection(1.0, 2.0, tol=1.0)
    assert result["停止原因"] == "interval_tolerance"
    assert result["迭代次数"] == 0
    assert result["根"] == 1.5
    assert result["迭代记录"] == []


def test_interval_halving():
    """每轮折半后区间长度应为上一轮的一半。"""
    records = bisection(1.0, 2.0)["迭代记录"]
    assert len(records) >= 2
    for previous, current in zip(records, records[1:]):
        previous_width = previous["b"] - previous["a"]
        current_width = current["b"] - current["a"]
        assert math.isclose(current_width, previous_width / 2)


def test_various_tolerances():
    """不同容差: 误差上界不超过容差, 近似根足够接近真实根。"""
    for tol in (1e-4, 1e-8, 1e-12):
        result = bisection(1.0, 2.0, tol=tol)
        assert result["误差上界"] <= tol
        assert abs(result["根"] - ROOT) <= tol


def test_overflow_endpoint():
    """极大输入导致函数计算溢出: 应由 safe_evaluate 转成中文 ValueError。"""
    expect_value_error((-1e200, 2.0), "溢出")


def test_iteration_records():
    """逐条校验迭代记录: 数量/编号/端点顺序/中点/函数值/区间减半。"""
    for tol, max_iter in ((1e-8, 100), (1e-8, 3)):
        result = bisection(1.0, 2.0, tol=tol, max_iter=max_iter)
        records = result["迭代记录"]
        assert len(records) == result["迭代次数"]
        for index, record in enumerate(records, start=1):
            assert record["迭代"] == index  # 编号从 1 开始且连续
            assert record["a"] < record["b"]  # 每轮左端点小于右端点
            assert math.isclose(record["中点"], (record["a"] + record["b"]) / 2)
            assert record["f(中点)"] == f(record["中点"])  # 函数值与中点一致
        for previous, current in zip(records, records[1:]):
            assert math.isclose(
                current["b"] - current["a"], (previous["b"] - previous["a"]) / 2
            )


def test_json_serialization():
    """正常结果为标准 JSON; 未知误差上界序列化为 null 并可反序列化。"""
    normal = bisection(1.0, 2.0)
    normal_text = json.dumps(normal, ensure_ascii=False, allow_nan=False)
    assert json.loads(normal_text)["误差上界"] is not None

    assert f(ROOT) == 0.0, "测试常量 ROOT 在当前环境下失效"
    endpoint = bisection(ROOT, 2.0)
    endpoint_text = json.dumps(endpoint, ensure_ascii=False, allow_nan=False)
    assert '"误差上界": null' in endpoint_text
    assert json.loads(endpoint_text)["误差上界"] is None


def test_max_iter_boundary():
    """最大迭代次数为 1 时: 应执行 1 次并报告 max_iter。"""
    result = bisection(1.0, 2.0, tol=1e-8, max_iter=1)
    assert result["迭代次数"] == 1
    assert result["停止原因"] == "max_iter"
    assert len(result["迭代记录"]) == 1


def test_sign_compare_underflow():
    """端点函数值同为极小值时, 不应因乘积下溢而被误判为异号。"""
    try:
        bisection(1.0, 2.0, func=lambda x: 1e-300)
    except ValueError as exc:
        assert "同号" in str(exc)
    else:
        raise AssertionError("同号微小值应报同号错误")


def test_complex_endpoint():
    """复数端点: 应被拒绝为非法实数。"""
    expect_value_error((1 + 2j, 2.0), "实数")


def test_cli_json_null():
    """普通命令行入口在端点命中时输出严格 JSON, 误差上界为 null。"""
    import io
    import runpy
    from contextlib import redirect_stdout

    original_stdin = sys.stdin
    sys.stdin = io.StringIO(f"{ROOT!r}\n2.0\n")
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            runpy.run_path(bis_module.__file__, run_name="__main__")
    finally:
        sys.stdin = original_stdin
    assert '"误差上界": null' in buffer.getvalue()


def test_invalid_params():
    """参数校验: 容差必须大于 0, 最大迭代次数必须至少为 1。"""
    expect_value_error((1.0, 2.0, 0.0), "容差 tol 必须大于 0")
    expect_value_error((1.0, 2.0, 1e-8, 0), "最大迭代次数 max_iter 必须大于等于 1")


# ---------- 第二阶段: 目标函数与二分法解耦(依赖注入) ----------

def test_default_baseline_unchanged():
    """默认方程基线: 解耦后结果必须与第一阶段验收值逐位一致。"""
    assert f is default_function, "兼容别名 f 应指向默认方程"
    result = bisection(1, 2)
    assert result["根"] == 1.5213797017931938
    assert result["迭代次数"] == 26
    assert math.isclose(result["误差上界"], 7.45058e-9, rel_tol=1e-4)
    assert result["停止原因"] == "interval_tolerance"
    # 旧式调用: 位置参数 tol / max_iter 也应正常工作
    positional = bisection(1, 2, 1e-8, 100)
    assert positional["根"] == result["根"]
    assert positional["迭代次数"] == 26


def test_custom_function_sqrt2():
    """自定义函数 x^2 - 2, 区间 [1, 2], 应收敛到 sqrt(2)。"""
    result = bisection(1, 2, func=lambda x: x ** 2 - 2)
    assert result["停止原因"] == "interval_tolerance"
    assert abs(result["根"] - math.sqrt(2)) < 1e-8
    assert result["误差上界"] <= 1e-8


def test_custom_function_x2_minus_4():
    """自定义函数 x^2 - 4, 区间 [0, 3], 应收敛到 2。"""
    result = bisection(0, 3, func=lambda x: x ** 2 - 4)
    assert abs(result["根"] - 2.0) < 1e-8


def test_custom_function_midpoint_hit():
    """自定义函数 x - 3, 区间 [0, 6], 首个中点即为根, 应报告 exact_root。"""
    result = bisection(0, 6, func=lambda x: x - 3)
    assert result["停止原因"] == "exact_root"
    assert result["根"] == 3.0
    assert result["迭代次数"] == 1
    assert result["残差"] == 0.0


def test_custom_function_endpoint_root():
    """自定义函数端点为根: x - 1 在 [1, 2] 的左端点为根, 零迭代返回。"""
    result = bisection(1, 2, func=lambda x: x - 1)
    assert result["停止原因"] == "exact_root"
    assert result["迭代次数"] == 0
    assert result["根"] == 1.0
    assert result["误差上界"] is None


def test_custom_function_same_sign():
    """自定义函数端点同号: x^2 + 1 恒正, 应抛出同号错误。"""
    try:
        bisection(1, 2, func=lambda x: x ** 2 + 1)
    except ValueError as exc:
        assert "同号" in str(exc)
    else:
        raise AssertionError("端点同号应抛出 ValueError")


def test_custom_function_nan_inf():
    """自定义函数返回 NaN 或 Inf: 应由 safe_evaluate 转成中文 ValueError。"""
    for bad in (float("nan"), float("inf"), float("-inf")):
        try:
            bisection(1, 2, func=lambda x: bad)
        except ValueError as exc:
            assert "NaN 或无穷大" in str(exc)
        else:
            raise AssertionError(f"返回 {bad} 应抛出 ValueError")


def test_func_not_callable():
    """func 参数不可调用: 应抛出 ValueError 并说明可调用要求。"""
    for bad in (3, "x**2-2", None, [1, 2]):
        try:
            bisection(1, 2, func=bad)
        except ValueError as exc:
            assert "可调用" in str(exc)
        else:
            raise AssertionError(f"func={bad!r} 应抛出 ValueError")


def test_default_derivative():
    """默认导函数 f'(x) = 3x^2 - 1 计算结果正确。"""
    assert default_derivative(0.0) == -1.0
    assert default_derivative(1.0) == 2.0
    assert default_derivative(2.0) == 11.0
    # 与数值微分对比验证一般点
    x = 1.5213797017931938
    h = 1e-6
    numeric = (default_function(x + h) - default_function(x - h)) / (2 * h)
    assert math.isclose(default_derivative(x), numeric, rel_tol=1e-6)


def test_rounded_midpoint():
    result = bisection(1e16, 1e16 + 2, tol=1, func=lambda x: (x - 1e16) - 1.5)
    assert result["停止原因"] == "precision_limit"
    assert result["误差上界"] == 2
    assert result["迭代次数"] == 0


def test_extreme_interval():
    result = bisection(-1e308, 1e308, func=lambda x: x)
    assert result["根"] == 0 and result["误差上界"] == 1e308
    json.dumps(result, allow_nan=False)
    for sign in (1, -1):
        a, b = sorted((sign * 1e308, sign * 1.6e308))
        result = bisection(a, b, func=lambda x: x - sign * 1.3e308)
        assert result["根"] == sign * 1.3e308
        json.dumps(result, allow_nan=False)


def test_bound_rounds_outward():
    # 极小的负端点使中点到左端的精确距离略大于 1。
    result = bisection(-1e-20, 2, tol=1, func=lambda x: x - 1)
    assert result["误差上界"] == math.nextafter(1.0, math.inf)


def test_final_midpoint_zero():
    result = bisection(0, 4, max_iter=1, func=lambda x: x - 1)
    assert result["停止原因"] == "exact_root"
    assert result["根"] == 1 and result["残差"] == 0
    assert result["迭代次数"] == len(result["迭代记录"]) == 1
    initial = bisection(0, 2, tol=1, func=lambda x: x - 1)
    assert initial["停止原因"] == "exact_root"
    assert initial["迭代次数"] == 0 and not initial["迭代记录"]


def test_continuity_notice():
    result = bisection(0, 1, func=lambda x: 1 / (x - 0.3))
    assert "连续" in result["说明"] and "间断点" in result["说明"]
    assert result["残差"] > 1


TESTS = [
    ("浮点中点偏移", test_rounded_midpoint),
    ("极端区间", test_extreme_interval),
    ("距离向上舍入", test_bound_rounds_outward),
    ("最终中点为零", test_final_midpoint_zero),
    ("连续性前提提示", test_continuity_notice),
    ("正常求根", test_normal_root),
    ("端点恰好为根", test_endpoint_root),
    ("反向区间", test_reversed_interval),
    ("相同端点", test_equal_endpoints),
    ("端点同号", test_same_sign),
    ("达到迭代上限", test_max_iter),
    ("初始区间满足容差", test_initial_tolerance_satisfied),
    ("迭代记录与迭代过程", test_iteration_records),
    ("JSON 序列化", test_json_serialization),
    ("最大迭代次数为1", test_max_iter_boundary),
    ("同号下溢保护", test_sign_compare_underflow),
    ("复数端点", test_complex_endpoint),
    ("每轮区间减半", test_interval_halving),
    ("不同容差", test_various_tolerances),
    ("极大输入溢出", test_overflow_endpoint),
    ("浮点精度限制", test_precision_limit),
    ("命令行 JSON null", test_cli_json_null),
    ("参数校验", test_invalid_params),
    ("默认方程基线不变", test_default_baseline_unchanged),
    ("自定义函数 x^2-2", test_custom_function_sqrt2),
    ("自定义函数 x^2-4", test_custom_function_x2_minus_4),
    ("自定义函数中点命中", test_custom_function_midpoint_hit),
    ("自定义函数端点为根", test_custom_function_endpoint_root),
    ("自定义函数端点同号", test_custom_function_same_sign),
    ("自定义函数返回 NaN/Inf", test_custom_function_nan_inf),
    ("func 不可调用", test_func_not_callable),
    ("默认导函数", test_default_derivative),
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
