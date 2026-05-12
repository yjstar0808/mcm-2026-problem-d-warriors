Task 2A: 赛季前球员获取策略模型

基于球员价值增量系数的Q函数优化框架

Golden State Warriors 2023-24赛季案例

# 第一章：问题背景与模型定位

## 1.1 问题描述

本模型针对ICM Problem D中的Task 2：制定下赛季获取球员的策略。决策时间点为赛季开始前，可用的决策手段包括选秀(Draft)、自由球员签约(Free Agency)和交易(Trade)。

核心问题：在预算约束下，如何选择最优的球员获取组合，使得球队的综合目标函数Q最大化？

## 1.2 与主模型的关系

本模型保持主模型Q函数的整体架构不变，关键创新在于引入球员价值增量系数ΔV_player，作为乘数因子作用于Net_Profit：

Q = α × Net_Profit × (1 + η × ΔV_player) + β × Team_Value

其中η为放大因子，反映阵容提升对商业价值的边际贡献。

# 第二章：模型架构

## 2.1 Q函数层级结构

| 层级 | 组件 | 说明 |
| --- | --- | --- |
| 第一层 | Q函数 | Q = α×Net_Profit_adj + β×Team_Value |
| 调整因子 | Net_Profit_adj | Net_Profit × (1 + η×ΔV_player) |
| 第二层 | Net_Profit | Revenue - Cost (各子模型不变) |
| 第二层 | Team_Value | f(Win_Rate, Market, Brand, Revenue) |
| 第三层 | Win_Rate | 固定值：上赛季常规赛胜率 |
| 决策层 | ΔV_player | 来自Draft/FA/Trade决策的价值增量 |

## 2.2 关键变量定义

2.2.1 球员价值增量 ΔV_player

ΔV_player = Σᵢ (V_in,i - V_out,i) / V_roster_baseline

其中V_in为引进球员的PCA表现评分，V_out为离队球员的评分，V_roster_baseline为原阵容总价值基准。

2.2.2 放大因子 η 的经济学含义

η > 0 表示阵容提升带来的额外商业价值，包括：球星效应带来的票房提升、周边商品销售增长、赞助商关注度提高等。建议取值范围：η ∈ [0.1, 0.5]。

# 第三章：三种决策的得分函数

## 3.1 选秀得分 (Draft Score)

Draft_Score = V_performance / (salary_m)^κ

该函数衡量新秀的性价比：V_performance为PCA综合评分，salary_m为新秀合同薪资，κ为成本敏感度参数。

## 3.2 自由球员签约得分 (FA Score)

FA_Score = (V_performance - cost_exp_m) × η

衡量自由球员的预期价值减去签约成本后的净收益。

## 3.3 交易得分 (Trade Score)

Trade_Score = ΔPV - λ×ΔCost - μ×Penalty_structure

其中ΔPV为球员价值变化，ΔCost为薪资变化，Penalty_structure为阵容结构惩罚（位置平衡）。

# 第四章：约束条件

| 约束类型 | 数学表达 | 说明 |
| --- | --- | --- |
| 预算约束 | Σ salary ≤ Salary_Cap | 或接受奢侈税 |
| 阵容规模 | 13 ≤ roster_size ≤ 15 | NBA规则 |
| 位置要求 | nG ≥ 4, nF ≥ 4, nC ≥ 2 | 最小位置深度 |
| 薪资匹配 | |S_in - S_out| / S_out ≤ 20% | 交易薪资匹配规则 |

# 第五章：优化算法

## 5.1 Monte Carlo模拟框架

算法流程：

1. 初始化：加载当前阵容、候选球员池、薪资数据

2. 对每次模拟(共N_SIM次)：

- 为球员表现添加随机扰动：V' = V × exp(ε), ε ~ N(-σ²/2, σ)

- 为FA签约成本添加竞价不确定性：cost' ~ U(cost×0.8, cost×1.2)

- 随机确定Trade包的可用性：P(available) = 0.30

3. 评估三种策略：Draft-first, FA-first, Trade-first

4. 汇总统计：E[ΔV], Std(ΔV), CVaR_10%, Pr(feasible)

## 5.2 策略选择准则

Best_Strategy = argmax E[Q | strategy], s.t. Pr(feasible) > threshold

# 第六章：勇士队案例分析

## 6.1 当前阵容评估

| 球员 | V_performance | 薪资() | 位置 |
| --- | --- | --- | --- |
| Stephen Curry | 100.0 | 55.76 | G |
| Jonathan Kuminga | 85.79 | 7.64 | F |
| Andrew Wiggins | 72.86 | 26.28 | F |
| Trayce Jackson-Davis | 56.11 | 1.89 | C |
| Brandin Podziemski | 46.12 | 3.52 | G |
| Moses Moody | 45.54 | 5.80 | G |
| Kevon Looney | 44.45 | 8.00 | C |
| Draymond Green | 34.85 | 24.11 | F |

V_roster_baseline = Σ V_i ≈ 580

## 6.2 决策示例

假设通过Monte Carlo模拟得到以下结果：

| 策略 | E[ΔV] | Std(ΔV) | Pr(feasible) |
| --- | --- | --- | --- |
| Draft-first | +12.3 | 8.5 | 0.92 |
| FA-first | +18.7 | 15.2 | 0.78 |
| Trade-first | +8.9 | 6.3 | 0.95 |

# 第七章：结论与建议

7.1 模型优势

- 将球员决策与财务模型统一：ΔV_player系数直接作用于Net_Profit

- Monte Carlo模拟考虑了多种不确定性来源

- 约束条件完整覆盖NBA规则

7.2 模型局限

- η参数需要历史数据校准

- 假设Win_Rate为固定值，未考虑阵容变化对胜率的影响

- 交易市场的动态博弈未充分建模

7.3 后续扩展

- 引入多期动态规划，考虑合同年限

- 对η进行敏感性分析

- 结合Task 2B的Win_Rate建模方法，评估阵容变化对胜率的影响

— Task 2A 文档结束 —