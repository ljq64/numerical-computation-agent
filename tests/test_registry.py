"""注册表统一调用及算法参数契约测试。"""

import pytest

from backend.core.registry import METHODS, solve


@pytest.mark.parametrize("method, params, expected", [
    ("bisection", {"a": 1.0, "b": 2.0}, 26),
    ("newton", {"x0": 1.5}, 4),
    ("secant", {"x0": 1.0, "x1": 2.0}, 7),
])
def test_dispatch(method, params, expected):
    assert solve(method, **params)["迭代次数"] == expected


@pytest.mark.parametrize("method, params, field", [
    ("bisection", {"a": 1}, "b"),
    ("newton", {}, "x0"),
    ("secant", {"x0": 1}, "x1"),
])
def test_missing_required_param(method, params, field):
    with pytest.raises(ValueError, match=f"缺少必要参数：{field}"):
        solve(method, **params)


@pytest.mark.parametrize("method, params, field", [
    ("bisection", {"a": 1, "b": 2, "x0": 1}, "x0"),
    ("newton", {"x0": 1, "a": 1}, "a"),
    ("secant", {"x0": 1, "x1": 2, "a": 1}, "a"),
    ("bisection", {"a": 1, "b": 2, "residual_tol": 1e-6}, "residual_tol"),
])
def test_reject_unsupported_param(method, params, field):
    with pytest.raises(ValueError, match=f"不支持这些参数：{field}"):
        solve(method, **params)


def test_method_specific_optional_parameters():
    assert "residual_tol" not in METHODS["bisection"].options
    assert "residual_tol" in METHODS["newton"].options
    assert solve("newton", x0=1.5, tol=1e-6, max_iter=10, residual_tol=1e-6)


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="不支持的求根方法"):
        solve("gradient_descent")


def test_algorithm_value_validation_still_runs():
    with pytest.raises(ValueError, match="容差 tol 必须大于 0"):
        solve("secant", x0=1, x1=2, tol=0)


def test_custom_function_and_derivative():
    result = solve("newton", x0=2, func=lambda x: x-1, dfunc=lambda x: 1)
    assert result["根"] == 1
    with pytest.raises(ValueError, match="不支持这些参数：dfunc"):
        solve("secant", x0=1, x1=2, dfunc=lambda x: 1)


@pytest.mark.parametrize("method", [None, [], {}, 1, True])
def test_non_string_method(method):
    with pytest.raises(ValueError, match="method 必须是字符串"):
        solve(method)


@pytest.mark.parametrize("method, params", [
    ("newton", {"x0": 1.5}),
    ("secant", {"x0": 1, "x1": 2}),
])
def test_residual_error_label(method, params):
    with pytest.raises(ValueError, match="^残差容差 residual_tol 必须大于 0$"):
        solve(method, **params, residual_tol=0)
