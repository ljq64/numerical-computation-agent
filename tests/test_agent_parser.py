"""中文指令从解析到实际求解的回归测试。"""

import json

import pytest

from backend.agent import natural_cli
from backend.agent.parser import parse_request
from backend.core.registry import solve


@pytest.mark.parametrize("text, method, params", [
    ("用折半法求根，区间 1 到 2", "bisection", {"a": 1, "b": 2}),
    ("用二分法求 x^3 - x - 2 = 0 在 [ 1 , 2 ] 的根", "bisection", {"a": 1, "b": 2}),
    ("二分法（1，2）", "bisection", {"a": 1, "b": 2}),
    ("用牛顿迭代法求 x³−x−2=0 的根，初值为 1.5", "newton", {"x0": 1.5}),
    ("牛顿法 x₀=1.5e0", "newton", {"x0": 1.5}),
    ("割线法 x0=1，x1=2", "secant", {"x0": 1, "x1": 2}),
    ("弦截法，两个初值分别为 1 和 2", "secant", {"x0": 1, "x1": 2}),
    ("用割线法求根，初值为 1 和 2", "secant", {"x0": 1, "x1": 2}),
])
def test_command(text, method, params, capsys):
    request = parse_request(text)
    assert (request.method, request.params) == (method, params)
    natural_cli.handle_line(text)
    output = capsys.readouterr().out
    assert json.loads(output[output.index("{"):]) == solve(method, **params)


@pytest.mark.parametrize("text", [
    "牛顿法初值1. 5", "二分法 在1 .2到2", "割线法初值1和2e- 3", "牛顿法初值1 e2",
    "用牛顿法求根", "割线法初值1", "牛顿法初值1和2", "不要用割线法初值1和2",
    "比较折半法和牛顿法", "牛顿法割线法初值1和2", "割线法初值1和2，精度1e-6",
    "二分法[1,2]和[2,3]", "二分法求x^3-x-2=0.5在[1,2]的根",
    "牛顿法求2x³-x-2=0，初值1", "牛顿法初值1 2", "割线法x0=1,x0=2",
    "二分法求x^2-2=0在[1,2]的根", "割线法求x³-x-2=0的根",
])
def test_refuse_ambiguous_input(text, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("不应调用算法")

    monkeypatch.setattr(natural_cli, "solve", unexpected)
    natural_cli.handle_line(text)
    assert capsys.readouterr().out.strip()


def test_duplicate_initial_values(capsys):
    natural_cli.handle_line("割线法初值为1和1")
    assert "必须不同" in capsys.readouterr().out


@pytest.mark.parametrize("text, field, message", [
    ("牛顿法初值1e-400", "x0", "下溢"),
    ("二分法[-1e-400,2]", "a", "下溢"),
    ("割线法初值1和1e-500", "x1", "下溢"),
    ("牛顿法初值1e309", "x0", "有限实数"),
])
def test_unrepresentable_numbers(text, field, message, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("无法表示的数字不应进入求解器")

    monkeypatch.setattr(natural_cli, "solve", unexpected)
    natural_cli.handle_line(text)
    output = capsys.readouterr().out
    assert field in output and message in output


@pytest.mark.parametrize("token, expected", [
    ("0e-400", 0.0), ("-0.00", 0.0), ("5e-324", 5e-324),
])
def test_representable_numbers(token, expected):
    assert parse_request("牛顿法初值" + token).params["x0"] == expected
