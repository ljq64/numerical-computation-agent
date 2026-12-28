"""默认目标函数及其导函数。

算法通过参数接收目标函数(依赖注入), 同一个算法就能用于不同方程;
这里集中存放二分法的默认方程 f(x) = x^3 - x - 2 及其导数, 供命令行、前端与测试共用。
"""


def default_function(x: float) -> float:
    """默认目标函数 f(x) = x^3 - x - 2。"""
    return x ** 3 - x - 2


def default_derivative(x: float) -> float:
    """默认目标函数的导函数 f'(x) = 3x^2 - 1。"""
    return 3 * x ** 2 - 1
