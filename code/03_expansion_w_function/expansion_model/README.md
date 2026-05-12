# ICM Problem D: League Expansion W-Function Module

## 概述 (Overview)

本模块实现了用于量化NBA联盟扩张对现有球队影响的统一W函数框架。

### 核心公式

$$W(\mathbf{z}) = \sum_{j=1}^{k} w_j(d_j, M_j, \pi_j^{est}) + h(\Delta S)$$

其中每支扩张球队的贡献为：

$$w_j = \phi(d_j) \cdot M_j^{\gamma} \cdot (1 + \lambda \cdot \pi_j^{est})$$

距离衰减函数：

$$\phi(d) = \exp\left(-\frac{d^2}{2\sigma^2}\right)$$

## 文件结构

```
expansion_model/
├── __init__.py          # 包初始化
├── w_function.py        # W函数核心实现
├── w_integration.py     # 与需求模型和RL的集成
└── README.md            # 本文档
```

## 快速开始

### 基本使用

```python
from expansion_model import (
    WFunction, 
    ExpansionTeam, 
    TeamLocation,
    create_warriors_location,
    create_standard_expansion_teams
)

# 创建勇士队位置
warriors = create_warriors_location()

# 获取标准扩张球队配置
expansion_teams = create_standard_expansion_teams()

# 创建W函数计算器
w_func = WFunction(warriors)

# 计算拉斯维加斯扩张的影响
w_value = w_func.compute([expansion_teams['las_vegas']])
print(f"W Value: {w_value:.4f}")

# 打印详细报告
w_func.print_report()
```

### 场景比较

```python
from expansion_model import compare_scenarios, create_warriors_location

warriors = create_warriors_location()
results = compare_scenarios(warriors)

for scenario, data in results.items():
    print(f"{scenario}: W = {data['w_value']:.4f}")
```

### 与需求模型集成

```python
from expansion_model import (
    DemandModelIntegration,
    create_standard_expansion_teams
)

# 创建需求模型集成器
integration = DemandModelIntegration()

# 获取扩张球队
teams = create_standard_expansion_teams()
expansion_list = [teams['las_vegas'], teams['seattle']]

# 计算调整后的需求参数
adjusted_params = integration.adjust_params(expansion_list)

print(f"原始 A_0: {adjusted_params.original.A_0}")
print(f"调整后 A_0: {adjusted_params.adjusted_A_0}")

# 计算最优票价
opt_price, opt_revenue = adjusted_params.optimal_price(win_pct=0.6)
print(f"最优票价: ${opt_price:.0f}")
```

### RL状态空间扩展

```python
from expansion_model import (
    BaseRLState, 
    RLStateAugmenter,
    WFunction,
    create_warriors_location,
    create_standard_expansion_teams
)

# 设置
warriors = create_warriors_location()
teams = create_standard_expansion_teams()
expansion_list = [teams['las_vegas']]

w_func = WFunction(warriors)
augmenter = RLStateAugmenter(w_func, expansion_list)

# 创建基础状态
base_state = BaseRLState(
    game_number=41,
    win_pct=0.585,
    opponent_rank=15,
    opponent_popularity=0.6,
    day_of_week=5,
    is_weekend=True,
    is_rivalry_game=False,
    days_since_last_home=3,
    season_phase='mid',
    recent_attendance_avg=17500
)

# 扩展状态
augmented = augmenter.augment(base_state, opponent_name="Las Vegas Knights")
state_vector = augmented.to_vector()
print(f"状态向量维度: {len(state_vector)}")
```

## 参数说明

### W函数参数 (WFunctionParams)

| 参数 | 默认值 | 说明 |
|-----|--------|-----|
| `sigma` | 300.0 | 距离衰减参数（英里）|
| `gamma` | 0.5 | 市场规模弹性 |
| `lambda_competitive` | 0.5 | 竞争强度修正系数 |
| `schedule_coef` | 0.001 | 赛程影响系数 |
| `w_max` | 1.5 | 归一化上限 |
| `normalize` | True | 是否归一化到[0,1] |

### 传导参数 (TransmissionParams)

| 参数 | 默认值 | 说明 |
|-----|--------|-----|
| `beta_demand` | 0.05 | 需求冲击系数: A₀' = A₀ × (1 - β × W) |
| `eta_salary` | 0.03 | 薪资通胀系数: C' = C × (1 + η × W) |
| `delta_wins` | 2.0 | 胜场调整: E[Wins]' = E[Wins] - δ × W |

## 案例研究结果

### 勇士队面对不同扩张场景

| 场景 | W值 | 需求影响 | 薪资影响 |
|-----|-----|---------|---------|
| 仅拉斯维加斯 | 0.586 | -2.93% | +1.76% |
| 仅西雅图 | 0.346 | -1.73% | +1.04% |
| 双城扩张 | 0.932 | -4.66% | +2.80% |

### 关键发现

1. **地理邻近性主导**：尽管西雅图市场更大，但由于高斯衰减效应，拉斯维加斯对勇士的威胁是西雅图的1.7倍。

2. **媒体收入稀释**：30队扩张到32队，每队媒体分成损失6.25%（这是确定性的lump-sum效应，不影响边际决策）。

3. **差异化策略**：
   - 对拉斯维加斯：优先投资球迷留存，差异化定价
   - 对西雅图：关注联盟层面效应，探索交易机会

## 与论文的对应关系

| 论文章节 | 代码模块 |
|---------|---------|
| 第三章：W函数数学规格 | `w_function.py` |
| 第四章：传导机制 | `TransmissionParams`, `QFunctionCalculator` |
| 第五章：案例研究 | `create_standard_expansion_teams()` |
| 第七章：RL框架 | `RLStateAugmenter`, `AugmentedRLState` |
| 第八章：决策空间 | `DemandModelIntegration` |

## 下一步

1. **门票定价RL模型**：将`RLStateAugmenter`集成到现有的PPO/DQN环境中
2. **阵容优化模型**：使用`QFunctionCalculator`中的薪资传导系数
3. **敏感性分析**：使用`sensitivity_analysis()`探索参数影响

## 依赖

- Python 3.8+
- NumPy
- (可选) Matplotlib 用于可视化
