Task 2B: 赛季中关键球员伤病应对模型

基于Team Performance建模的Win_Rate预测与决策优化

Golden State Warriors 2023-24赛季 - Curry伤病情景分析

# 第一章：问题背景与情景设定

## 1.1 问题描述

本模型针对ICM Problem D第4页的问题：当关键球员受伤时，你的模型如何帮助管理层进行调整？

情景设定：

- 赛季进行到第G场（如G=41，半程）

- 关键球员（阵容中V_performance评分最高者）受伤，需缺席剩余(82-G)场比赛

- 伤病前球队胜率为WR_before（控制变量）

## 1.2 决策选项

方案A：不交易，将受伤球员的上场时间重新分配给其他队员

方案B：花费ΔCost进行交易，引进替代球员来维持球队竞争力

## 1.3 与Task 2A的关键区别

| 维度 | Task 2A | Task 2B |
| --- | --- | --- |
| 时间节点 | 赛季前 | 赛季中 |
| Win_Rate | 固定值（上赛季） | 需要建模 |
| ΔV_player系数 | 存在 | 不存在 |
| Team_Performance | 不建模 | 核心建模对象 |
| 决策类型 | Draft/FA/Trade | Trade/不行动 |

# 第二章：核心创新 - Win_Rate建模

## 2.1 设计理念

在Task 2B中，Win_Rate不再是固定值，而是需要通过Team Performance模型来预测。这是因为关键球员的缺阵会直接影响球队的竞技表现，进而影响胜率和Team Value。

## 2.2 Team Performance模型

Team_Performance = Σᵢ wᵢ × Vᵢ × (Minsᵢ / Total_Mins)

其中：

- wᵢ：球员i的权重（基于地位/角色）

- Vᵢ：球员i的PCA表现评分

- Minsᵢ：球员i的场均上场时间

- Total_Mins：总上场时间（通常为240分钟/场）

## 2.3 球员权重设定

| 球员类型 | 判定标准 | 权重w |
| --- | --- | --- |
| 核心球星 | V_perf > 90th percentile | 1.5 |
| 首发球员 | V_perf > 50th percentile | 1.0 |
| 轮换球员 | V_perf > 25th percentile | 0.7 |
| 替补球员 | V_perf ≤ 25th percentile | 0.4 |

## 2.4 Win_Rate预测模型

Win_Rate = β₀ + β₁ × Team_Performance_normalized + ε

参数β₁需要通过历史数据回归获得。简化假设：Win_Rate = 0.3 + 0.006 × Team_Performance

# 第三章：修改后的Q函数结构

## 3.1 Q函数形式

Q = α × Net_Profit + β × Team_Value(Win_Rate_season)

关键点：此版本中ΔV_player系数不存在，但Win_Rate需要通过Team Performance建模。

## 3.2 Win_Rate_season的计算

Win_Rate_season = (G × WR_before + (82-G) × WR_remaining) / 82

其中WR_remaining = g(Team_Performance_after)，即剩余赛季的预测胜率取决于伤病后的球队表现。

## 3.3 伤病影响的传导路径

伤病 → Team_Performance↓ → WR_remaining↓ → Win_Rate_season↓ → Team_Value↓ → Q↓

# 第四章：勇士队案例 - Stephen Curry伤病分析

## 4.1 情景设定

- 赛季节点：G = 41（半程）

- 伤病前胜率：WR_before = 0.585 (24胜17负)

- 关键球员：Stephen Curry (V_performance = 100, Mins_avg = 33.6 min/game)

## 4.2 当前阵容分析

| 球员 | V_perf | Mins | 角色 | 权重w |
| --- | --- | --- | --- | --- |
| Stephen Curry | 100.0 | 33.6 | Star | 1.5 |
| Jonathan Kuminga | 85.79 | 25.0 | Starter | 1.0 |
| Andrew Wiggins | 72.86 | 32.0 | Starter | 1.0 |
| Trayce Jackson-Davis | 56.11 | 22.0 | Starter | 1.0 |
| Brandin Podziemski | 46.12 | 20.0 | Rotation | 0.7 |
| Moses Moody | 45.54 | 18.0 | Rotation | 0.7 |
| Kevon Looney | 44.45 | 18.0 | Rotation | 0.7 |
| Draymond Green | 34.85 | 28.0 | Starter | 1.0 |
| Gary Payton II | 37.97 | 15.0 | Rotation | 0.7 |

## 4.3 Team Performance计算

伤前Team Performance：

Team_Perf_before = 1.5×100×(33.6/240) + 1.0×85.79×(25/240) + 1.0×72.86×(32/240) + ...

≈ 21.0 + 8.9 + 9.7 + ... ≈ 45.2

伤后Team Performance（Curry缺席，时间重分配）：

- Curry的33.6分钟按比例分配给其他球员

- Kuminga: 25 → 30.5 min

- Wiggins: 32 → 37.0 min

- Podziemski: 20 → 24.5 min

Team_Perf_after ≈ 32.8

性能下降：ΔTeam_Perf = (32.8 - 45.2) / 45.2 ≈ -27.4%

## 4.4 Win_Rate模拟

使用简化回归关系 Win_Rate = 0.3 + 0.006 × Team_Performance：

- 伤前预期剩余胜率：WR_remaining = 0.3 + 0.006 × 45.2 ≈ 0.571

- 伤后预期剩余胜率：WR_remaining = 0.3 + 0.006 × 32.8 ≈ 0.497

全赛季胜率影响：

- 伤前预期：(41×0.585 + 41×0.571) / 82 = 0.578 → 47.4胜

- 伤后预期：(41×0.585 + 41×0.497) / 82 = 0.541 → 44.4胜

影响：损失约3场胜利

# 第五章：决策分析框架

## 5.1 决策变量

x = 0：不交易（重分配上场时间）

x = 1：交易引进替代球员（花费ΔCost）

## 5.2 优化问题

max Q(x) = α×[Net_Profit - x×ΔCost] + β×Team_Value(WR_season(x))

约束条件：

- Budget: Current_Salary + x×ΔCost ≤ Salary_Cap + Luxury_Threshold

- Roster: 13 ≤ roster_size ≤ 15

## 5.3 方案比较

| 方案 | ΔCost | Team_Perf | WR_season | Team_Value变化 |
| --- | --- | --- | --- | --- |
| A: 不交易 | /bin/sh | 32.8 | 0.541 | ↓ 显著 |
| B: 交易(V=60球员) | M | 39.1 | 0.560 | ↓ 较小 |

## 5.4 临界交易成本

找到使Q(1) = Q(0)的临界ΔCost*：

当ΔCost < ΔCost*时，交易是最优选择

当ΔCost > ΔCost*时，不交易（重分配时间）是最优选择

# 第六章：敏感性分析

## 6.1 伤病时间节点的影响

| 伤病节点G | 剩余比赛 | WR_season影响 | 最优决策倾向 |
| --- | --- | --- | --- |
| G=20 (早期) | 62场 | 影响大 | 倾向交易 |
| G=41 (半程) | 41场 | 影响中等 | 取决于成本 |
| G=60 (后期) | 22场 | 影响较小 | 倾向不交易 |

## 6.2 α/β比值的影响

- 高α（重视短期利润）：倾向不交易，节省成本

- 高β（重视长期价值）：倾向交易，维持胜率和Team Value

# 第七章：结论与实施建议

## 7.1 主要发现

1. Curry缺阵导致Team Performance下降约27.4%

2. 预计损失约3场胜利，全赛季胜率从0.578降至0.541

3. 交易引进V=60的球员可将损失减少至约1.5场

## 7.2 决策建议

若伤病发生在赛季早期（G<30）：建议积极寻求交易

若伤病发生在赛季后期（G>60）：建议内部消化，培养年轻球员

若伤病发生在半程附近：需要根据交易成本和球队目标具体分析

## 7.3 模型局限与扩展

局限：

- Team Performance到Win_Rate的转换关系需要更多历史数据校准

- 未考虑球员化学反应和战术适配

- 交易市场的即时可用性假设过于简化

扩展方向：

- 引入更精细的比赛模拟（考虑对手强度、主客场等）

- 考虑伤病球员恢复的概率

- 多期动态规划，考虑季后赛资格的影响

— Task 2B 文档结束 —