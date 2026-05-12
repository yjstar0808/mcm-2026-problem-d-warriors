# Task 2B: 伤病应对决策模型

> 基于PPO强化学习的NBA球队交易成本优化系统
> Golden State Warriors 2023-24赛季 - Stephen Curry伤病情景分析

## 🎯 项目概述

本系统解决ICM Problem D中的关键问题：**当核心球员（Stephen Curry）在赛季中期受伤时，球队管理层如何在预算约束下，通过交易引进替代球员，最大化球队的综合价值Q？**

### 核心创新

1. **动态Win_Rate建模**：通过Team Performance预测胜率变化
2. **PPO强化学习**：优化连续的交易成本决策空间  
3. **统一Q函数框架**：平衡短期利润与长期价值
4. **完整的伤病影响分析**：球员 → 团队表现 → 胜率 → 估值的因果链

---

## 📦 系统架构

### 模块组成

```
injury_task_model/
├── data/
│   └── data_loader.py          # 数据加载模块
├── models/
│   ├── team_performance.py     # Team Performance模型
│   ├── win_rate.py             # Win Rate预测模型
│   └── q_function.py           # Q函数计算器
├── agents/
│   ├── ppo_agent.py            # PPO智能体
│   └── trade_environment.py    # 交易决策环境
├── utils/
│   └── visualization.py        # 可视化工具
├── results/                    # 输出结果
│   ├── summary_table.csv
│   ├── results.json
│   └── *.png (图表)
└── main.py                     # 主程序
```

### 数据流向

```
原始数据 → 数据加载器 → 球员阵容 + 权重
          ↓
球员阵容 → Team Performance模型 → 伤前/伤后表现
          ↓
Team Performance → Win Rate模型 → 赛季胜率预测
          ↓
胜率 + 成本 → Q函数 → 综合价值评分
          ↓
Q函数 → PPO智能体 → 最优交易成本
```

---

## 🔬 核心模型

### 1. Team Performance模型

**公式：**
```
Team_Performance = Σᵢ wᵢ × Vᵢ × (Minsᵢ / 240)
```

**参数：**
- `wᵢ`: 球员权重 (核心1.5/首发1.0/轮换0.7/替补0.4)
- `Vᵢ`: 球员V_performance评分（PCA综合评分）
- `Minsᵢ`: 球员场均上场时间
- `240`: 单场比赛总时间

**关键功能：**
- `calculate_team_performance()`: 计算球队整体表现
- `redistribute_minutes()`: 重新分配受伤球员上场时间
- `analyze_injury_impact()`: 分析伤病影响
- `simulate_trade_impact()`: 模拟交易效果

---

### 2. Win Rate预测模型

**公式：**
```
Win_Rate = β₀ + β₁ × Team_Performance
Win_Rate_season = (G × WR_before + (82-G) × WR_remaining) / 82
```

**参数：**
- `β₀ = 0.30` (基准截距)
- `β₁ = 0.006` (Team Performance系数)
- `G`: 伤病发生节点（场次）

**关键功能：**
- `predict_win_rate()`: 预测单一时期胜率
- `predict_season_win_rate()`: 预测整个赛季胜率
- `compare_scenarios()`: 对比不交易vs交易情景

---

### 3. Q函数计算器

**目标函数：**
```
Q = α × Net_Profit + β × Team_Value
```

**子模型：**
```
Net_Profit = Revenue - Cost - ΔCost - Luxury_Tax
Team_Value = f(Win_Rate, Revenue, Market, Brand)
Luxury_Tax = 累进税率 (1.5x - 4.75x)
```

**关键功能：**
- `calculate_q_value()`: 计算Q值
- `evaluate_trade_decision()`: 评估交易决策
- `find_break_even_cost()`: 找到临界交易成本

---

### 4. PPO强化学习智能体

**状态空间 (State):**
- `s₁`: win_rate_before (伤前胜率)
- `s₂`: team_perf_after (伤后Team Performance)
- `s₃`: current_salary (当前薪资)
- `s₄`: games_before_injury (伤病节点)

**动作空间 (Action):**
- `ΔCost ∈ [0, $30M]` (连续)

**奖励函数 (Reward):**
- `Reward = Q(Win_Rate_with_trade, ΔCost)`

**网络结构：**
- Policy Network: `State(4) → Hidden(64) → Hidden(64) → (Mean, Log_Std)`
- Value Network: `State(4) → Hidden(64) → Hidden(64) → Value(1)`

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install numpy pandas matplotlib seaborn python-docx openpyxl --break-system-packages
```

### 2. 运行主程序

```bash
cd /home/claude/injury_task_model
python main.py
```

### 3. 查看结果

结果保存在 `results/` 目录：
- `summary_table.csv`: 结果摘要表
- `results.json`: 详细JSON数据
- `*.png`: 可视化图表

---

## 📊 Curry伤病分析结果

### 关键发现

| 指标 | 伤前基准 | 伤后不交易 | 变化 |
|------|---------|----------|-----|
| Team Performance | 43.73 | 37.74 | **-13.71%** |
| 剩余赛季胜率 | 0.585 | 0.526 | -0.059 |
| 全赛季胜率 | 0.585 | 0.556 | -0.029 |
| 预期总胜场 | 48.0 | 45.6 | **-2.4场** |

### 决策建议

1. **短期利润导向 (α=0.7)**：不交易，节省成本
2. **平衡型 (α=0.5)**：不交易，损失可控
3. **长期价值导向 (α=0.3)**：交易$14.69M，引进V=78的球员

---

## 📈 敏感性分析

### α/β权重影响

| α (利润权重) | β (估值权重) | 最优交易成本 | 最优Q值 |
|------------|------------|------------|---------|
| 0.3 | 0.7 | $14.69M | 6105.32 |
| 0.5 | 0.5 | $0.00M | 4343.08 |
| 0.7 | 0.3 | $0.00M | 2587.64 |

**结论**：球队战略导向（利润vs价值）显著影响最优决策

---

## 🎓 使用示例

### 自定义参数

```python
from main import InjuryAnalysisPipeline
from data.data_loader import GoldenStateDataLoader

# 加载数据
loader = GoldenStateDataLoader(
    pca_file='nba_2023_24_all_players_pca.csv',
    salary_file='espn_nba_salaries_2023_24.csv',
    forbes_file='gsw_forbes_2016_2025_with_costs__1_.xlsx'
)

# 创建分析流程
pipeline = InjuryAnalysisPipeline(
    data_loader=loader,
    injured_player_name='Stephen Curry',
    games_before_injury=41,
    win_rate_before=0.585,
    alpha=0.5,  # 利润权重
    beta=0.5,   # 估值权重
    max_cost=30.0
)

# 运行分析
results = pipeline.run_full_analysis(
    train_ppo=True,
    n_episodes=200
)

# 保存结果
pipeline.save_results('results/')
```

### 生成可视化

```python
from utils.visualization import InjuryVisualization

viz = InjuryVisualization(results, output_dir='results/')
viz.generate_all_plots()
```

---

## ⚠️ 模型局限

1. **数据校准**：Team Performance到Win_Rate的转换关系需要更多历史数据
2. **简化假设**：未考虑球员化学反应和战术适配
3. **市场假设**：交易市场即时可用性过于简化
4. **技术限制**：PPO使用简化的数值梯度（缺乏PyTorch等自动微分库）

---

## 🔮 未来扩展

1. **精细化比赛模拟**：考虑对手强度、主客场因素
2. **伤病恢复概率**：引入球员康复时间表
3. **多期动态规划**：考虑季后赛资格影响
4. **完整RL实现**：使用PyTorch/TensorFlow实现PPO（需要网络支持）

---

## 📚 参考文献

### 数据来源

- **球员PCA评分**: `nba_2023_24_all_players_pca.csv` (466名球员)
- **球员薪资**: `espn_nba_salaries_2023_24.csv` (ESPN数据)
- **Forbes财务数据**: `gsw_forbes_2016_2025_with_costs__1_.xlsx` (2016-2025)

### 技术参考

- **PPO算法**: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)
- **NBA薪资帽**: NBA Collective Bargaining Agreement 2023-24
- **Forbes估值模型**: Forbes NBA Team Valuations Methodology

---

## 📄 许可证

本项目用于MCM/ICM数学建模竞赛，遵循学术诚信原则。

---

## 👥 作者

ICM 2026 Team | Problem D: Managing Sports for Success

---

## 📞 联系方式

如有问题，请参考：
- **系统架构文档**: `Task2B_系统架构说明文档.docx`
- **代码注释**: 每个模块都有详细的docstring
- **结果文件**: `results/` 目录下的JSON和CSV文件

---

**最后更新**: 2026-02-02
