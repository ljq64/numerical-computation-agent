"""展示同一方程上的三种求根方法。"""

import altair as alt
import pandas as pd
import streamlit as st

from backend.core.comparison import compare_methods
from backend.core.models import SUCCESS_REASONS
from backend.core.registry import METHODS


def comparison_page():
    st.caption("二分法使用区间 [a, b]，割线法用 a、b 作初值，牛顿法单独指定初值。")
    with st.form("compare"):
        left, right, start = st.columns(3)
        a = left.number_input("左端点 a", value=1.0, format="%.17g")
        b = right.number_input("右端点 b", value=2.0, format="%.17g")
        x0 = start.number_input("牛顿法初值", value=1.5, format="%.17g")
        position, residual, limit = st.columns(3)
        tol = position.number_input("位置或步长容差", value=1e-8, format="%.17g", step=None)
        target = residual.number_input("共同残差上限", value=1e-8, format="%.17g", step=None)
        max_iter = limit.number_input("最大迭代次数", value=100, min_value=1, step=1)
        submitted = st.form_submit_button("运行对比", type="primary")
    st.caption("验收要求算法正常停止，且将最终点精确代入原多项式后的残差不超过共同上限。验收只检查残差，不保证根的位置精度。")
    if not submitted:
        return
    try:
        reports = compare_methods(a, b, x0, tol, target, max_iter)
    except ValueError as exc:
        st.error(str(exc))
        return

    rows, points = [], []
    for method, report in reports.items():
        name = METHODS[method].name
        if "错误" in report:
            st.warning(f"{name}未运行。{report['错误']}")
            continue
        result = report["结果"]
        reason = result["停止原因"]
        passed = report["达标"]
        status = "达标" if passed else "残差超限" if reason in SUCCESS_REASONS else "未收敛"
        low, high = report["耗时范围"]
        rows.append({
            "算法": name, "验收": status, "迭代": result["迭代次数"],
            "验算残差": repr(report["验算残差"]),
            "浮点残差": f"{result['残差']:.4e}",
            "中位耗时 (μs)": round(report["耗时中位数"], 2),
            "函数调用": report["函数调用"], "导数调用": report["导数调用"],
            "耗时范围 (μs)": f"{low:.2f} – {high:.2f}", "最终点": repr(result["根"]),
            "停止原因": SUCCESS_REASONS.get(reason, result.get("说明", reason)),
        })
        if status == "残差超限":
            hint = "当前浮点计算已舍入为零，继续减小容差可能无效。" if reason == "exact_root" else ""
            checked = report["验算残差"]
            # 精确分数可能略高于上限，但转回 float 后两者相等。
            if checked == target:
                st.info(f"{name}精确验算残差略高于上限 {target!r}，转为浮点数后两者显示相同。{hint}")
            else:
                st.info(f"{name}验算残差 {checked!r} 超过 {target!r}。{hint}")
        elif not passed:
            st.warning(f"{name}未收敛。{result.get('说明', reason)}")
        for i, value in enumerate(report["求值残差"], 1):
            points.append({"算法": name, "函数调用序号": i, "残差": value})

    if not rows:
        return
    st.subheader("对比结果")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("向右滚动可查看停止原因。预热后每组运行 10 次，展示 5 组单次平均耗时的中位数和范围。计时包含结果构建，调用次数单独统计。")
    if points:
        st.subheader("每次函数求值的浮点残差")
        data = pd.DataFrame(points)
        lines = alt.Chart(data).mark_line(point=True).encode(
            x=alt.X("函数调用序号:Q", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("残差:Q", scale=alt.Scale(type="symlog", constant=1e-16),
                    axis=alt.Axis(format=".1e")),
            color=alt.Color("算法:N", legend=alt.Legend(orient="top")),
            tooltip=["算法:N", "函数调用序号:Q", alt.Tooltip("残差:Q", format=".5e")],
        )
        threshold = alt.Chart(pd.DataFrame({"上限": [target]})).mark_rule(
            strokeDash=[5, 4], color="#888"
        ).encode(y="上限:Q")
        st.altair_chart(lines + threshold, width="stretch")
        st.caption("横轴包含初始点和最终验算，不计导数调用。纵轴使用对称对数刻度以保留零值，虚线为共同残差上限。曲线记录浮点求值，最终验收另用精确运算。")
