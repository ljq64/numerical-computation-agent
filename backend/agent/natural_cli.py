"""中文求根命令行。运行 python -m backend.agent.natural_cli。"""

import json
import sys
from pathlib import Path

# 把项目根目录加入模块搜索路径, 保证直接运行本文件时也能导入 backend 包
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.parser import parse_request
from backend.core.models import SUCCESS_REASONS
from backend.core.registry import METHODS, solve


def handle_line(text):
    try:
        request = parse_request(text)
        params = "，".join(f"{k}={v!r}" for k, v in request.params.items())
        print(f"识别结果：方法={METHODS[request.method].name}，{params}")
        result = solve(request.method, **request.params)
    except ValueError as exc:
        print(exc)
        return

    reason = result["停止原因"]
    print(SUCCESS_REASONS.get(reason, "尚未确认收敛，根字段为最后一个有效点。"))
    print(json.dumps(result, indent=4, ensure_ascii=False, allow_nan=False))


def main():
    if hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("自然语言求根命令行（输入 exit 退出）")
    print("当前支持算法：二分法、牛顿法、割线法")
    print("当前支持方程：x^3 - x - 2 = 0")
    print("默认容差：1e-8")
    print("默认最大迭代次数：100")
    print("示例：用二分法在 1 到 2 之间求根")

    print("示例：用牛顿法求根，初值为 1.5")
    print("示例：用割线法求根，初值为 1 和 2")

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
