"""三种求根算法共用的结果。保留原有中文 JSON 字段。"""

from typing import NotRequired, TypedDict


class SolverResult(TypedDict):
    根: float
    迭代次数: int
    残差: float
    误差上界: float | None
    停止原因: str
    迭代记录: list[dict]
    区间: NotRequired[list[float]]
    步长: NotRequired[float | None]
    说明: NotRequired[str]
    失败位置: NotRequired[float]
    失败阶段: NotRequired[str]
    停滞修正量: NotRequired[float]


SUCCESS_REASONS = {
    "interval_tolerance": "位置误差上界满足容差",
    "exact_root": "浮点计算下函数值为零",
    "step_and_residual_tolerance": "步长和残差均达标",
    "correction_and_residual_tolerance": "修正量和残差均达标",
}


def make_result(root: float, value: float, records: list[dict], reason: str, *,
                interval: list[float] | None = None, bound: float | None = None,
                message: str = "") -> SolverResult:
    """二分法保留区间，开放式迭代保留最后一次实际移动的步长。"""
    result: SolverResult = {
        "根": root, "残差": abs(value), "迭代次数": len(records),
        "误差上界": bound, "停止原因": reason, "迭代记录": records,
    }
    if interval is not None:
        result["区间"] = interval
    else:
        result["步长"] = records[-1]["步长"] if records else None
    if message:
        result["说明"] = message
    return result
