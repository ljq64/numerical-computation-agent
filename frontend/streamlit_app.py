"""二分法求解 x^3 - x - 2 = 0 的 Streamlit 前端页面。"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# 把项目根目录加入模块搜索路径, 保证从任意目录启动/直接运行脚本都能导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.algorithms.bisection import bisection


def format_real(value):
    """用 17 位有效数字显示, 避免不同浮点值因四舍五入显示成相同文本。"""
    return f"{value:.17g}"


def bound_text(bound):
    """误差上界文本; 无法严格确定(返回 None)时显示为“无法确定”。"""
    if bound is None:
        return "无法确定"
    return f"{bound:.3e}"


st.set_page_config(page_title="二分法求根", page_icon="📐", layout="centered")

st.title("二分法求解方程")
st.latex(r"f(x) = x^3 - x - 2 = 0")
st.caption("在给定区间 [a, b] 内用二分法求根，要求两端函数值异号。")

col_a, col_b = st.columns(2)
with col_a:
    a = st.number_input("左端点 a", value=1.0, format="%.17g")
with col_b:
    b = st.number_input("右端点 b", value=2.0, format="%.17g")

col_tol, col_iter = st.columns(2)
with col_tol:
    tol = st.number_input(
        "容差 tol",
        value=1e-8,
        min_value=0.0,
        format="%.12g",
        step=None,
        help="区间半宽小于容差时停止迭代",
    )
with col_iter:
    max_iter = st.number_input("最大迭代次数", value=100, min_value=1, step=1)

# 显示实际参与计算的输入值, 便于核对控件显示与实际提交值是否一致
st.caption(f"实际输入：a = {a!r}，b = {b!r}，tol = {tol!r}，max_iter = {int(max_iter)}")

# 停止原因到中文说明的映射
STOP_REASON_TEXT = {
    "interval_tolerance": "位置误差上界满足容差",
    "exact_root": "浮点计算下函数值为零",
    "max_iter": "达到最大迭代次数（可能未收敛）",
    "precision_limit": "达到浮点精度限制（区间无法继续缩小）",
}

if st.button("开始计算", type="primary"):
    # 输入校验与错误文案统一由 bisection() 负责, 页面只负责原样展示
    try:
        result = bisection(a, b, tol, int(max_iter))
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.subheader("计算结果")
        row1 = st.columns(3)
        row1[0].metric("近似根", format_real(result["根"]))
        row1[1].metric("迭代次数", result["迭代次数"])
        row1[2].metric("误差上界", bound_text(result["误差上界"]))

        row2 = st.columns(2)
        row2[0].metric("残差 |f(x)|", f"{result['残差']:.3e}")
        row2[1].metric(
            "停止原因",
            STOP_REASON_TEXT.get(result["停止原因"], result["停止原因"]),
        )
        st.markdown(
            f"**最终区间**：`[{format_real(result['区间'][0])}, {format_real(result['区间'][1])}]`"
        )

        # 算法在浮点命中/精度限制等情况下给出的说明, 如实展示
        if result.get("说明"):
            st.info(result["说明"])

        if result["停止原因"] == "max_iter":
            st.warning("达到最大迭代次数仍未满足容差，结果可能未收敛，可增大迭代上限或放宽容差。")

        # 迭代记录转为 DataFrame，用于表格与残差曲线
        history = pd.DataFrame(result["迭代记录"])

        st.subheader("迭代过程")
        if history.empty:
            # 零次迭代: 跳过表格与曲线, 按停止原因给出对应说明
            if result["停止原因"] == "exact_root":
                st.info("未发生迭代：初始区间的端点或中点处浮点函数值为零，无需折半。")
            elif result["停止原因"] == "interval_tolerance":
                st.info("未发生迭代：初始区间的位置误差上界已满足容差。")
            else:
                st.info("未发生迭代（迭代记录为空）。")
        else:
            st.dataframe(history, width="stretch", hide_index=True)

            st.subheader("残差变化")
            history["残差"] = history["f(中点)"].abs()  # 纵轴取 |f(中点)|
            st.line_chart(history, x="迭代", y="残差")
            st.caption("横轴为迭代次数，纵轴为 |f(中点)|。残差越小，表示近似值代回方程后越接近满足等式；但这并不代表实际绝对误差一定越小。")

        with st.expander("查看完整结果"):
            st.json(result)
