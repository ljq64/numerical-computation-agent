"""只接受一个方法、一组明确参数和可选的固定方程。"""

import re
from dataclasses import dataclass

from backend.agent.method_aliases import ALIASES
from backend.core.registry import METHODS
from backend.core.validators import parse_number

METHOD = re.compile("|".join(sorted(ALIASES, key=len, reverse=True)))
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
PAIR = rf"({NUMBER})[,、~到至和与]({NUMBER})"
INITIAL = r"(?:初始值|初始点|初值|起始点|起点)(?:分别)?[为是:=]?"
PATTERNS = {
    "bisection": [
        rf"(?:区间[为是:=]?)?\[{PAIR}\]",
        rf"(?:区间[为是:=]?)?\({PAIR}\)",
        rf"(?:区间[为是:=]?)?{PAIR}",
    ],
    "newton": [rf"(?:{INITIAL})?x0[为是:=]({NUMBER})", rf"{INITIAL}({NUMBER})"],
    "secant": [
        rf"(?:{INITIAL})?x0[为是:=]({NUMBER})[,、和与]x1[为是:=]({NUMBER})",
        rf"(?:两个)?{INITIAL}{PAIR}",
        rf"(?:两个)?{INITIAL}\[{PAIR}\]",
        rf"(?:两个)?{INITIAL}\({PAIR}\)",
    ],
}
HINTS = {
    "bisection": "没识别到区间，请只给一组端点，例如：用二分法在 1 到 2 之间求根。",
    "newton": "牛顿法需要一个初值，例如：用牛顿法求根，初值为 1.5。",
    "secant": "割线法需要两个初值，例如：用割线法求根，初值为 1 和 2。",
}
SIMPLE = "当前版本只支持简单的求根指令，请一次指定一种方法和一组参数。"
EQUATION = "当前版本不支持自定义方程，只支持方程 x^3 - x - 2 = 0。"
# 只允许这些词出现在参数前后，避免从长句中截取一段就执行。
WORDS = r"(?:请|帮我|使用|采用|用|在|从|求解|求|计算|方程|的|根|零点|之间|内|上|开始|[,。 ])"


@dataclass(frozen=True)
class SolveRequest:
    method: str
    params: dict[str, float]


def parse_request(text: str) -> SolveRequest:
    text = text.strip().lower().translate(str.maketrans({
        "³": "^3", "²": "^2", "−": "-", "–": "-", "—": "-", "，": ",",
        "（": "(", "）": ")", "：": ":", "～": "~", "₀": "0", "₁": "1", "＝": "=",
    })).replace("**", "^")
    if not text:
        raise ValueError("请输入一句话，例如：用二分法在 1 到 2 之间求根")
    # 在清理语句空格前拦截被拆开的数字，保留方程运算符两边的正常空格。
    if re.search(r"[\d.]\s+[\d.e]|e\s+[+\-\d]|e[+-]\s+\d", text):
        raise ValueError("数字内部不能有空格，多个数字请用逗号或“和”分隔。")
    text = re.sub(r"\s+", "", text)
    methods = METHOD.findall(text)
    if len(methods) > 1 or re.search("不|别用|无需|取消|解释|原理|为什么|比较|对比|区别|哪个|是什么|介绍|怎么|如何", text):
        raise ValueError(SIMPLE)
    if not methods:
        raise ValueError("没听懂，请指定二分法、牛顿法或割线法。")
    method = ALIASES[methods[0]]
    if re.search("容差|tol|精度|eps", text):
        raise ValueError("自然语言入口暂不支持指定容差，请通过前端页面设置容差。")
    if re.search("最大迭代|迭代次数|迭代上限|max_?iter", text):
        raise ValueError("自然语言入口暂不支持指定最大迭代次数，请通过前端页面设置。")

    text = METHOD.sub(" ", text)
    text = re.sub(r"(?<![\d.+*/^-])x\^3-x-2(?:=0)?(?![\d.e=+*/^-])", " ", text, count=1)
    if re.search(r"x(?![01][为是:=])|\^", text):
        raise ValueError(EQUATION)
    for pattern in PATTERNS[method]:
        match = re.fullmatch(rf"{WORDS}*{pattern}{WORDS}*", text)
        if match:
            fields = (field for field, _ in METHODS[method].initial)
            params = {
                field: parse_number(token, field)
                for field, token in zip(fields, match.groups(), strict=True)
            }
            return SolveRequest(method, params)
    raise ValueError(HINTS[method])
