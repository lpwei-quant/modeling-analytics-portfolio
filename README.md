# 魏来平 · 储能调度与农业风险建模

微网调度中，删掉 144 个二元变量，最优购电费保持不变。种植规划中，加入相关性假设后，扩展方案在 3,000 条路径中只有 2 条超过基线。

| 研究问题 | 结果 | 查看依据 |
|---|---|---|
| 储能调度的降费是否只靠少数几天？ | 334 天中有 317 天现金费用更低，日差额中位数为 1,173.89 元 | [逐日账本](projects/microgrid-2026/data/F06_q2_annual.csv) |
| 扩展种植模型后，模拟利润是否更高？ | 同一模拟环境下，原方案七年平均利润高 7.30 万元，下尾 CVaR 高 7.72 万元 | [同路径比较](projects/agriculture-2024/data/q3_common_paths_profits.csv) |

**离线复核**　运行 `python scripts/compare_plans.py` 可直接对比两组方案，仅用 Python 标准库。[代码](scripts/compare_plans.py)按日期和情景编号配对，拒绝缺失或重复的记录。

这份作品集收录 **2026 年全国大学生数学建模竞赛 C 题**与 **2024 年 C 题训练**，展示数据口径、策略分析、收益风险评价和可复现验证。我在团队中负责**建模方案审查、研究推进与成果整理**。

**先看：** [六页中文作品集 PDF](output/pdf/modeling-analytics-portfolio.pdf) · [验证范围](docs/verification.md) · [分工与工具说明](docs/contribution-and-ai.md)

## 01 · 微网购电与储能调度：预测不确定性下的策略分析

**2026 年 9 月 · 正式竞赛 · 上海赛区本科组二等奖（团队）**

在负载与光伏存在预测偏差时，如何安排购电承诺、储能和日内合同调整？项目基于官方数据完成 334 日历史回放，把总费用拆成计划费、改约费与紧急购电费，并同时比较末库存。

![微网策略费用构成](assets/microgrid-costs.png)

- **分析发现：**F-fast 相对场景固定调度的现金费用降低 3.59%，合计约 51.24 万元，主要来自紧急购电费用下降；两方案末库存分别为 8264.39 与 8221.73 kWh。
- **模型重构：**发现初版用 144 个二元变量描述充放电互斥，推动重审后改写为 289 个连续变量的精确线性规划（原 865 个变量），代表日费用较无储能降低 26.90%。
- **个人工作：**审查建模方案并主动推动重做第一问，主导修订取舍、审阅意见整合与成果核验。
- **适用条件：**同年回顾性策略比较，基于题给量测与电价信息条件。

[阅读案例与复现代码 →](projects/microgrid-2026/README.md) · [关键研究记录](projects/microgrid-2026/research-history.md)

## 02 · 农业种植规划：收益与风险的情景分析

**2026 年 8 月 · 采用 2024 年国赛 C 题训练**

面对销量、亩产、成本和价格的不确定性，如何评价 54 个地块、41 种作物的种植方案？研究使用 60 个优化情景生成方案，再以 3000 条模拟样本外路径评价固定方案。

![相关风险强度与收益风险](assets/agriculture-risk.png)

- **分析发现：**在统一相关风险环境中，Q3 候选的均值和下尾 CVaR 均未超过冻结 Q2，因此保留有证据支持的基线。
- **研究取舍：**共同冲击增强主要压低下尾收益；复杂方法有助于风险披露，但未自动带来更优方案。
- **个人工作：**负责模型与假设审查、阶段方案采纳与结果冻结，以及论文和图表的证据整理。
- **适用条件：**利润来自设定随机模型下的七年名义模拟评价，相关因子与弹性为情景设定参数。

[阅读案例与复现代码 →](projects/agriculture-2024/README.md) · [关键研究记录](projects/agriculture-2024/research-history.md)

## 本仓库能说明什么

| 能力 | 可查看的证据 |
|---|---|
| 数据口径与质量意识 | 原始来源、单位与时间映射、规范化计算基础、输入哈希 |
| 指标与策略分析 | 费用拆分、收益与下尾风险、相同环境下的基线比较 |
| 研究判断 | 约束来源审查、模型结构简化、保留负结果和方法适用条件 |
| 成果表达 | 图表、案例说明与完整论文 |
| 可复现协作 | 源码、锁定依赖、独立运行入口与验证记录 |

## 快速复现

重建模型和图表使用 **Python 3.12**。在新的环境中安装已验证的依赖；以下命令均从仓库根执行。

```shell
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python projects/microgrid-2026/verify_representative.py
python projects/agriculture-2024/scripts/reproduce.py
python scripts/build_figures.py
python scripts/build_portfolio.py
```

农业入口重算两个固定方案的 3000 条共同路径，可能需要数分钟。PDF 脚本在 Windows 使用系统微软雅黑；其他系统可通过 `PORTFOLIO_FONT`、`PORTFOLIO_BOLD_FONT` 指定兼容中文 TrueType 字体，或使用内置中文 CID 字体回退。字体文件不随仓库分发。

在**未重新生成文件的干净副本**中运行 `python scripts/check_portfolio.py` 可校验发布清单、链接、PDF 与数值摘要。重新生成的图或 PDF 可能因依赖和时间戳而改变字节。

完整优化与官方附件获取分别见[微网复现说明](projects/microgrid-2026/reproduction/README.md)和[农业复现说明](projects/agriculture-2024/reproducibility.md)。历史全量优化的证据与本次代表性复现分开记录。

## 文件导航与来源

- `projects/`：两个案例、研究演进、派生数据、代码和核验记录。
- `assets/`：可从 CSV 重建的图表，附输入输出哈希。
- [完整论文](papers/README.md)：冻结版本的深入阅读入口与哈希。
- `output/pdf/`：六页中文作品集。

赛题和附件来自全国大学生数学建模竞赛官方发布，原始工作簿不在本仓库重复分发。详见[来源与使用说明](NOTICE.md)。
