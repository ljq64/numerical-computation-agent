"""自然语言命令行版：识别句子里提到的方法和区间，调用 bisection() 求根。

当前只支持“二分法 + 固定方程 x^3 - x - 2 = 0 + 默认容差/迭代次数”的简单求根指令；
对自定义方程、指定容差/迭代次数、讲解/比较/否定类输入采取保守处理，不执行计算。
"""

import json
import re
import sys
from pathlib import Path

# 把项目根目录加入模块搜索路径, 保证直接运行本文件时也能导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.algorithms.bisection import bisection

NUMBER = r"-?\d+(?:\.\d+)?"
SEPARATOR = r"\s*(?:,|，|、|~|～|到|至|和)\s*"

INTERVAL_PATTERNS = [
    re.compile(rf"[\[（(]\s*({NUMBER})\s*{SEPARATOR}\s*({NUMBER})\s*[\]）)]"),
    re.compile(rf"({NUMBER})\s*{SEPARATOR}\s*({NUMBER})\s*之间"),
    re.compile(rf"在\s*({NUMBER})\s*{SEPARATOR}\s*({NUMBER})"),
]

OTHER_METHODS = ("牛顿", "割线", "弦截", "试位", "迭代法")

# 受支持的固定方程（归一化去空格后的写法, 带或不带 "=0" 均可）
SUPPORTED_EQUATIONS = ("x^3-x-2=0", "x^3-x-2")

# 归一化时把常见上标/减号写法统一
NORMALIZE_MAP = {
    "²": "^2",
    "³": "^3",
    "−": "-",
    "–": "-",
    "—": "-",
}

# 表示“讲解 / 比较 / 否定”等非求根意图的关键词
AMBIGUOUS_KEYWORDS = (
    "不要", "别用", "不用", "不使用", "无需", "取消",
    "解释", "原理", "为什么", "比较", "对比", "区别",
    "哪个", "是什么", "介绍", "怎么", "如何",
)

# 指定容差 / 指定最大迭代次数的关键词
TOL_KEYWORDS = ("容差", "tol", "精度", "epsilon", "eps")
MAX_ITER_KEYWORDS = ("最大迭代", "迭代次数", "迭代上限", "max_iter", "maxiter")


def normalize(text):
    """归一化文本: 小写、统一上标与减号、把 ** 视作 ^、去掉所有空白。"""
    result = text.strip().lower()
    for source, target in NORMALIZE_MAP.items():
        result = result.replace(source, target)
    result = result.replace("**", "^")
    result = re.sub(r"\s+", "", result)
    return result


def parse_interval(text):
    """从（已归一化的）文本中解析区间端点, 解析不到返回 None。"""
    for pattern in INTERVAL_PATTERNS:
        match = pattern.search(text)
        if match:
            return float(match.group(1)), float(match.group(2))
    return None


def has_unsupported_equation(normalized):
    """去掉受支持方程后, 若仍残留 x 或 =, 视为用户指定了其它方程。"""
    residual = normalized
    for equation in SUPPORTED_EQUATIONS:
        residual = residual.replace(equation, "", 1)
    return ("x" in residual) or ("=" in residual)


def handle_line(text):
    normalized = normalize(text)
    if not normalized:
        print("请输入一句话，例如：用二分法在 1 到 2 之间求根")
        return

    # 讲解 / 比较 / 否定类输入, 或同时提到其它方法: 不执行计算
    mentions_other_method = any(name in normalized for name in OTHER_METHODS)
    if ("二分" in normalized and mentions_other_method) or any(
        keyword in normalized for keyword in AMBIGUOUS_KEYWORDS
    ):
        print("当前版本只支持简单的求根指令，例如：用二分法在 1 到 2 之间求根。")
        return

    if "二分" not in normalized:
        if mentions_other_method:
            print("暂不支持该方法，目前只支持二分法。")
        else:
            print("没听懂：请在句子里说明使用二分法，例如：用二分法在 1 到 2 之间求根。")
        return

    # 指定容差 / 指定最大迭代次数: 明确提示不支持, 不使用默认值静默计算
    if any(keyword in normalized for keyword in TOL_KEYWORDS):
        print("自然语言入口暂不支持指定容差，请通过前端页面设置容差。")
        return
    if any(keyword in normalized for keyword in MAX_ITER_KEYWORDS):
        print("自然语言入口暂不支持指定最大迭代次数，请通过前端页面设置。")
        return

    # 自定义方程: 明确提示不支持, 不继续计算默认方程
    if has_unsupported_equation(normalized):
        print("当前版本不支持自定义方程，只支持方程 x^3 - x - 2 = 0。")
        return

    interval = parse_interval(normalized)
    if interval is None:
        print("没识别到区间，请包含形如 [1, 2] 或“1 到 2”的描述。")
        return

    left, right = interval
    print(f"识别结果：方法=二分法，区间=[{left:g}, {right:g}]")
    try:
        result = bisection(left, right)
    except ValueError as exc:
        # 参数校验与错误文案统一由 bisection() 提供, 这里只负责原样展示
        print(exc)
        return
    print(json.dumps(result, indent=4, ensure_ascii=False, allow_nan=False))


def main():
    if hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("自然语言求根命令行（输入 exit 退出）")
    print("当前支持算法：二分法")
    print("当前支持方程：x^3 - x - 2 = 0")
    print("默认容差：1e-8")
    print("默认最大迭代次数：100")
    print("示例：用二分法在 1 到 2 之间求根")

    while True:
        try:
            text = input("> ")
        except EOFError:
            break
        if text.strip().lower() in ("exit", "quit", "退出"):
            break
        handle_line(text)


if __name__ == "__main__":
    main()
