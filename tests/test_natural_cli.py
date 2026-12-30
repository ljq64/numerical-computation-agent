"""自然语言命令行解析测试: 直接运行 python tests/test_natural_cli.py 即可。

重点验证: 对不支持的输入必须“不调用求解器”, 而不只是打印了提示文字。
通过临时替换 natural_cli.solve 为记录器, 统计求解器是否被调用。
"""

import io
import sys
from contextlib import redirect_stdout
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

import backend.agent.natural_cli as cli


class SolverRecorder:
    """替代 solve 的假求解器: 记录调用参数, 可返回指定结果或模拟抛错。"""

    def __init__(self, raises=None, result=None):
        self.calls = []
        self.raises = raises
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        if self.result is not None:
            return self.result
        left, right = kwargs["a"], kwargs["b"]
        return {
            "根": (left + right) / 2,
            "迭代次数": 0,
            "误差上界": (right - left) / 2,
            "残差": 0.0,
            "区间": [left, right],
            "停止原因": "interval_tolerance",
            "迭代记录": [],
        }


def run_handle(text, raises=None, result=None):
    """在替换求解器的前提下执行 handle_line, 返回 (记录器, 标准输出)。"""
    recorder = SolverRecorder(raises=raises, result=result)
    original = cli.solve
    cli.solve = recorder
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            cli.handle_line(text)
    finally:
        cli.solve = original
    return recorder, buffer.getvalue()


def test_normal_bracket():
    """正常求根指令: 应调用一次求解器, 且区间正确。"""
    for text in (
        "用二分法在1到2之间求根",
        "用二分法求根，区间[1,2]",
        "用二分法在1和2之间求根",
        "用二分法求 x^3-x-2=0 在[1,2]的根",
    ):
        recorder, output = run_handle(text)
        assert len(recorder.calls) == 1, f"应调用一次求解器: {text}"
        assert recorder.calls[0] == (("bisection",), {"a": 1.0, "b": 2.0}), f"区间解析错误: {text}"
        assert "识别结果" in output


def test_missing_interval():
    """未提供区间: 不应调用求解器, 提示重新给出区间。"""
    recorder, output = run_handle("用二分法求根")
    assert recorder.calls == []
    assert "没识别到区间" in output


def test_illegal_interval():
    """非法区间(反向): 交由求解器判错, 调用一次且打印求解器给出的错误。"""
    recorder, output = run_handle(
        "用二分法在2到1之间求根", raises=ValueError("左端点 a 必须小于右端点 b")
    )
    assert len(recorder.calls) == 1
    assert recorder.calls[0] == (("bisection",), {"a": 2.0, "b": 1.0})
    assert "左端点 a 必须小于右端点 b" in output


def test_other_method():
    """其他算法: 不应调用求解器。"""
    recorder, output = run_handle("用试位法求根")
    assert recorder.calls == []
    assert "没听懂" in output


def test_other_equation():
    """其他方程: 不应调用求解器, 提示不支持自定义方程。"""
    recorder, output = run_handle("用二分法求 x^2-2=0 在 [1,2] 的根")
    assert recorder.calls == []
    assert "不支持自定义方程" in output


def test_tolerance_not_supported():
    """指定容差: 不应调用求解器, 不得静默使用默认容差。"""
    recorder, output = run_handle("用二分法在 [1,2] 求根，容差为1e-4")
    assert recorder.calls == []
    assert "暂不支持指定容差" in output


def test_max_iter_not_supported():
    """指定最大迭代次数: 不应调用求解器。"""
    recorder, output = run_handle("用二分法在 [1,2] 求根，最大迭代次数100")
    assert recorder.calls == []
    assert "暂不支持指定最大迭代次数" in output


def test_negation():
    """否定指令: 不应调用求解器。"""
    recorder, output = run_handle("不要使用二分法")
    assert recorder.calls == []
    assert "只支持简单的求根指令" in output


def test_comparison():
    """多算法比较指令: 不应调用求解器。"""
    recorder, output = run_handle("比较二分法和牛顿法")
    assert recorder.calls == []
    assert "只支持简单的求根指令" in output


def test_explain_principle():
    """仅询问算法原理: 不应调用求解器。"""
    recorder, output = run_handle("解释一下二分法的原理")
    assert recorder.calls == []
    assert "只支持简单的求根指令" in output


def test_endpoint_result_json_null():
    """端点浮点命中时, 自然语言入口的 JSON 应将 None 误差上界输出为 null。"""
    endpoint = {
        "根": 1.5,
        "迭代次数": 0,
        "误差上界": None,
        "残差": 0.0,
        "区间": [1.5, 1.5],
        "停止原因": "exact_root",
        "迭代记录": [],
        "说明": "浮点计算下函数值为零, 无法严格确定误差上界",
    }
    recorder, output = run_handle("用二分法在1到2之间求根", result=endpoint)
    assert len(recorder.calls) == 1
    assert '"误差上界": null' in output


TESTS = [
    ("正常求根指令", test_normal_bracket),
    ("未提供区间", test_missing_interval),
    ("非法区间", test_illegal_interval),
    ("其他算法", test_other_method),
    ("其他方程", test_other_equation),
    ("指定容差", test_tolerance_not_supported),
    ("指定最大迭代次数", test_max_iter_not_supported),
    ("否定指令", test_negation),
    ("多算法比较", test_comparison),
    ("仅询问原理", test_explain_principle),
    ("端点未知上界输出 null", test_endpoint_result_json_null),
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
