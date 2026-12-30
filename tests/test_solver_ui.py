"""检查页面切换和算法调用是否一致。"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from backend.core.registry import solve


PAGE = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"


def test_switch_methods():
    app = AppTest.from_file(str(PAGE), default_timeout=15).run()
    for name, key, inputs, iterations in [
        ("二分法", "bisection", {"a": 1, "b": 2}, 26),
        ("牛顿法", "newton", {"x0": 1.5}, 4),
        ("割线法", "secant", {"x0": 1, "x1": 2}, 7),
    ]:
        app.selectbox[0].select(name).run()
        assert not app.metric
        app.button[0].click().run()
        assert not app.exception and app.success
        expected = solve(key, **inputs)
        assert json.loads(app.json[0].value) == expected
        assert int(app.metric[1].value) == iterations
        assert app.metric[3].label == ("误差上界" if key == "bisection" else "最后步长")
        assert len(app.dataframe[0].value) == iterations


def test_invalid_points_and_iteration_limit():
    app = AppTest.from_file(str(PAGE), default_timeout=15).run()
    app.selectbox[0].select("割线法").run()
    app.number_input(key="secant_x1").set_value(1.0)
    app.button[0].click().run()
    assert "必须不同" in app.error[0].value and not app.exception
    app.number_input(key="secant_x1").set_value(2.0)
    app.number_input(key="limit").set_value(1)
    app.button[0].click().run()
    assert app.warning and not app.success
    assert app.metric[0].label == "最后有效点"


def test_unknown_method():
    with pytest.raises(ValueError, match="不支持"):
        solve("unknown")
