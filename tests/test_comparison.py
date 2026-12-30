from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from backend.core.comparison import compare_methods


def test_counts_and_target():
    reports = compare_methods()
    for key, counts in {"bisection": (29, 0), "newton": (5, 4), "secant": (9, 0)}.items():
        r = reports[key]
        assert (r["函数调用"], r["导数调用"]) == counts
        assert r["求值残差"][-1] == r["结果"]["残差"]
        assert r["达标"] == (key != "bisection")
        low, high = r["耗时范围"]
        assert 0 <= low <= r["耗时中位数"] <= high
    assert compare_methods(tol=1e-10)["bisection"]["达标"]


def test_invalid_interval_is_isolated():
    reports = compare_methods(a=2, b=1)
    assert "错误" in reports["bisection"]
    assert reports["newton"]["达标"] and reports["secant"]["达标"]


def test_iteration_limit_prevents_success():
    reports = compare_methods(max_iter=1, residual_tol=10)
    assert not any(r["达标"] for r in reports.values())


def test_invalid_target():
    with pytest.raises(ValueError, match="^残差容差 residual_tol 必须大于 0$"):
        compare_methods(residual_tol=0)


def test_compare_ui():
    page = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"
    app = AppTest.from_file(str(page), default_timeout=15).run()
    app.radio[0].set_value("三种算法对比").run()
    app.button[0].click().run()
    assert not app.exception
    assert list(app.dataframe[0].value["验收"]) == ["残差超限", "达标", "达标"]
    app.number_input[0].set_value(2.0)
    app.button[0].click().run()
    assert not app.exception and app.warning
    assert list(app.dataframe[0].value["算法"]) == ["牛顿法"]


def test_invalid_residual_limit_in_page():
    page = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"
    app = AppTest.from_file(str(page), default_timeout=15).run()
    app.radio[0].set_value("三种算法对比").run()
    target = next(field for field in app.number_input if field.label == "共同残差上限")
    target.set_value(0.0)
    app.button[0].click().run()
    assert not app.exception
    assert "残差容差 residual_tol 必须大于 0" in app.error[0].value


def test_float_zero_does_not_certify_residual():
    for report in compare_methods(tol=1e-30, residual_tol=1e-30).values():
        assert report["结果"]["残差"] == 0
        assert report["验算残差"] == pytest.approx(4.722524963509892e-17, abs=1e-30)
        assert not report["达标"]


@pytest.mark.parametrize("second", [2.0, 1e200])
def test_first_point_zero_skips_second_evaluation(second):
    root = 1.5213797068045676
    reports = compare_methods(a=root, b=second)
    for key in ("bisection", "secant"):
        r = reports[key]
        assert r["结果"]["根"] == root
        assert r["结果"]["迭代次数"] == 0
        assert r["函数调用"] == 1 and r["求值残差"] == [0.0]


def test_strict_target_in_page():
    page = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"
    app = AppTest.from_file(str(page), default_timeout=15).run()
    app.radio[0].set_value("三种算法对比").run()
    for field in app.number_input:
        if field.label in ("位置或步长容差", "共同残差上限"):
            field.set_value(1e-30)
    app.button[0].click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table["验收"]) == ["残差超限"] * 3
    assert all(table["浮点残差"].astype(float) == 0)
    assert all(table["验算残差"].astype(float) > 1e-30)


def test_residual_display_near_limit():
    page = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"
    app = AppTest.from_file(str(page), default_timeout=15).run()
    app.radio[0].set_value("三种算法对比").run()
    for target, message in [
        (4.7225e-17, "4.722524963509892e-17 超过 4.7225e-17"),
        (2.9786546250190115e-08, "转为浮点数后两者显示相同"),
    ]:
        field = next(i for i in app.number_input if i.label == "共同残差上限")
        field.set_value(target)
        app.button[0].click().run()
        assert not app.exception
        assert any(message in item.value for item in app.info)
