# 数值计算实验智能体 · Numerical Computation Agent

输入一句“用二分法在 1 到 2 之间求根”，查看近似根、每一步如何缩小区间，以及程序为什么停在第 26 次迭代。

第一版聚焦一个可复现的数值分析实验，用**二分法**求解固定方程 **x³ − x − 2 = 0**。可以在命令行输入中文指令，也可以在 Streamlit 页面调整参数、查看迭代表格和残差曲线。

> **第二阶段进度**　Streamlit 下拉框和 Python 算法层已支持[二分法](docs/bisection.md)、[牛顿迭代法](docs/newton.md)和[割线法](docs/secant.md)。在项目根目录运行 `python -m backend.algorithms.newton` 或 `python -m backend.algorithms.secant` 可查看默认实验。

> **网页和自然语言入口**　自然语言命令行支持三种方法，通过关键词和正则表达式识别简单指令，计算由 Python 算法完成。当前无需模型密钥，尚未接入大语言模型，也不支持自定义方程或自动选择算法。

## 一次实验能看出什么？

在区间 `[1, 2]` 上设置容差 `1e-8`，最多迭代 100 次。两端的函数值分别为 −2 和 4，函数在区间内连续，因此至少有一个根。

| 实验结果 | 本次取值 |
| --- | --- |
| 近似根 | 1.5213797017931938 |
| 迭代次数 | 26 |
| 最终区间 | [1.5213796943426132, 1.5213797092437744] |
| 根的位置误差上界 | 约 7.45 × 10⁻⁹ |
| 残差 | 约 2.98 × 10⁻⁸ |
| 停止原因 | 区间半宽满足容差（`interval_tolerance`） |

**残差比容差大，为什么可以停止？** 这次要求的是根的位置精度。程序取最终区间的中点作为近似根，真根即使在区间边缘，离中点也只有半个区间那么远。第 25 次折半后，半宽约为 1.49 × 10⁻⁸。再折半一次，半宽降至 7.45 × 10⁻⁹，第一次达到要求。

残差衡量把近似根代回方程后，函数值离零有多远。它可以暂时增大。试着看迭代表的前两行，中点从 1.5 变成 1.75，残差从 0.125 增至 1.609375，而区间长度已经减半。

## 快速开始

### 首次安装

以下命令适用于已安装 Git 和 Conda 的 Windows 电脑。在 Anaconda Prompt 中逐行执行。仓库里的 [environment.yml](environment.yml) 包含 Windows 平台依赖。

```bat
git clone https://github.com/ljq64/numerical-computation-agent.git
cd numerical-computation-agent
conda env create -f environment.yml
conda activate numerical-agent
```

如果已有项目和环境，在 Anaconda Prompt 逐行执行。**必须先切换到项目根目录**，否则相对路径 `frontend/streamlit_app.py` 会从当前文件夹查找并报“文件不存在”。

```bat
conda activate D:\conda_envs\numerical-agent
cd /d D:\毕设数值计算实验
```

确认提示符显示项目目录后，再运行下面的 Streamlit 启动命令。

### 在网页上做实验

```bat
python -m streamlit run frontend/streamlit_app.py
```

打开终端显示的本地地址，选择实验模式并点击运行按钮。按 `Ctrl+C` 停止服务。

切换到牛顿法时默认初值为 1.5，割线法默认初值为 1 和 2。两者可以分别调整步长和残差容差。最后步长不代表根的位置误差上界。

使用二分法时可以改动一个参数，观察以下情况。

| 改动 | 预期现象 |
| --- | --- |
| 将最大迭代次数改为 3 | 返回 3 次迭代后的结果，提示尚未满足容差 |
| 将区间改为 `[2, 3]` | 两端函数值同号，无法通过异号条件保证有根 |
| 将区间改为 `[2, 1]` | 提示左端点必须小于右端点 |

在网页顶部选择 **三种算法对比**，点击 **运行对比**，查看验收结果、计时与调用次数。[实验说明](docs/algorithm_comparison.md) 解释了为什么二分法可能满足位置容差却超过共同残差上限。

### 在命令行输入中文指令

```bat
python -m backend.agent.natural_cli
```

启动后输入下面任意一句，输入 `exit` 退出。

```text
用二分法在 1 到 2 之间求根
用折半法求根，区间[1,2]
用牛顿法求根，初值为 1.5
用割线法求根，初值为 1 和 2
```

命令行使用默认容差 `1e-8` 和最大迭代次数 `100`。每次输入一种方法和一组参数。支持科学计数法及“折半法”“牛顿迭代法”“弦截法”等别名。需要调整精度或迭代上限时，请使用网页。

## 代码如何组织

网页和命令行共用 [registry.py](backend/core/registry.py) 选择算法。[models.py](backend/core/models.py) 统一构建三种算法的结果。算法调用公共校验函数，计算完成后将结果和迭代记录一起返回。

| 入口或模块 | 职责 |
| --- | --- |
| [frontend/streamlit_app.py](frontend/streamlit_app.py) | 用 Streamlit 和 pandas 展示指标、表格和曲线 |
| [backend/agent/natural_cli.py](backend/agent/natural_cli.py) | 通过 [parser.py](backend/agent/parser.py) 提取方法、区间或初值，再调用求根函数 |
| [backend/algorithms/bisection.py](backend/algorithms/bisection.py) | 执行二分法，记录每轮中点和停止原因 |
| [backend/core/validators.py](backend/core/validators.py) | 检查参数、非有限数值和函数求值异常 |
| [tests/](tests/) | 验证求根、输入校验和指令识别 |
| [docs/](docs/) | 保存算法推导、实验说明和阶段总结 |

## 运行测试

在已激活的 Python 3.11 环境中执行以下命令。

```bat
python -m pytest -q
```

测试覆盖页面切换、正常收敛、端点命中、反向区间、迭代上限、特殊数值、牛顿法振荡及中文指令识别等情况。

## 后续计划

- [ ] **算法对比**　增加自定义方程输入，在相同验收标准下对比收敛过程和计算成本。
- [ ] **自动求解**　搜索候选含根区间，在算法失败后按条件调整参数或切换方法，记录每次尝试。
- [ ] **智能分析**　接入大语言模型和工具调用，用 LangGraph 编排多智能体协作，结合 RAG 数学知识库解释实验结果。
- [ ] **实验管理**　使用 Vue 3 和 FastAPI 提供前后端服务，支持历史记录查询和实验报告导出。

进一步阅读 [第二阶段总结](docs/数值计算实验智能体-第二阶段总结.md) · [二分法原理与实验](docs/bisection.md) · [项目设计与规划](docs/project_overview.md)
