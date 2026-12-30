"""一元方程求根实验。"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.comparison import comparison_page
from backend.core.models import SUCCESS_REASONS, SolverResult
from backend.core.registry import METHODS, solve


def show_result(result: SolverResult):
    reason = result["停止原因"]
    success = reason in SUCCESS_REASONS
    st.subheader("计算结果")
    if success:
        st.success(SUCCESS_REASONS[reason])
    else:
        st.warning("尚未确认收敛，下面保留最后一个有效点。")
    if result.get("说明"):
        st.info(result["说明"])
    elif not success:
        st.info("已达到最大迭代次数，可增加迭代上限后重试。")

    st.metric("近似根" if success else "最后有效点", repr(result["根"]))
    cols = st.columns(3)
    cols[0].metric("迭代次数", result["迭代次数"])
    cols[1].metric("残差 |f(x)|", f"{result['残差']:.3e}")
    if "区间" in result:
        bound = result["误差上界"]
        cols[2].metric("误差上界", "无法确定" if bound is None else f"{bound:.3e}")
        st.markdown(f"**最终区间** `{result['区间']}`")
    else:
        step = result["步长"]
        cols[2].metric("最后步长", "未更新" if step is None else f"{step:.3e}")
        st.caption("步长衡量两次近似值的距离，不能作为位置误差上界。")

    history = pd.DataFrame(result["迭代记录"])
    if history.empty:
        st.caption("未发生迭代，无迭代曲线。")
    else:
        st.subheader("迭代过程")
        if "f(中点)" in history:
            history["残差"] = history["f(中点)"].abs()
            st.caption("每行记录本轮折半前的中点。结果栏还会验算最终区间的中点。")
        else:
            st.caption("每行的残差对应本轮求出的下一点。")
        st.dataframe(history, width="stretch", hide_index=True)
        st.subheader("残差变化")
        st.line_chart(history, x="迭代", y="残差")
    with st.expander("查看完整结果"):
        st.json(result)


st.set_page_config(page_title="数值求根实验", page_icon="📐")
st.title("一元方程求根实验")
st.latex(r"f(x) = x^3 - x - 2 = 0")
if st.radio('实验模式', ['单算法求根', '三种算法对比'], horizontal=True) == '三种算法对比':
    comparison_page()
    st.stop()

names = {method.name: key for key, method in METHODS.items()}
selection = st.selectbox("求根方法", list(names))
key = names[selection]
hints = {
    "bisection": "给出左右端点，要求端点为根或两端函数值异号。",
    "newton": "给出一个初值，使用导数 f′(x) = 3x² − 1 更新。",
    "secant": "给出两个不同的初值，无需导数，也无需端点异号。",
}
st.caption(hints[key])
labels = {"a": "左端点 a", "b": "右端点 b", "x0": "初值 x0", "x1": "初值 x1"}
initial = METHODS[key].initial
params = {}
for col, (field, default) in zip(st.columns(len(initial)), initial):
    params[field] = col.number_input(labels[field], value=default, format="%.17g",
                                     key=f"{key}_{field}")

interval = key == "bisection"
cols = st.columns(2 if interval else 3)
params["tol"] = cols[0].number_input("位置容差" if interval else "步长容差",
                                    value=1e-8, format="%.17g", step=None)
if not interval:
    params["residual_tol"] = cols[1].number_input("残差容差", value=1e-8,
                                                 format="%.17g", step=None)
params["max_iter"] = cols[-1].number_input("最大迭代次数", value=100, min_value=1, step=1, key="limit")
st.caption("实际输入　" + "，".join(f"{name} = {value!r}" for name, value in params.items()))

if st.button("开始计算", type="primary"):
    try:
        result = solve(key, **params)
    except ValueError as exc:
        st.error(str(exc))
    else:
        show_result(result)
