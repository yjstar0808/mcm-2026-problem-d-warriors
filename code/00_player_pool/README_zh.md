# NBA 2023-24 全联盟球员数据PCA分析

## 项目概述

本项目用于获取NBA 2023-24赛季所有球员的统计数据，并使用PCA主成分分析对球员进行综合评分。

---

## 文件说明

```
nba_player_pool/
├── nba_player_pca_analysis.py    # 主程序（支持多种数据源）
├── nba_all_players_fetcher.py    # NBA API专用版本
├── README.md                      # 本说明文档
└── outputs/                       # 输出目录
    ├── nba_2023_24_all_players_raw.csv    # 原始数据
    ├── nba_2023_24_all_players_pca.csv    # PCA评分结果
    ├── player_score_distribution.png       # 评分分布图
    ├── top30_players.png                  # Top 30球员图
    └── pca_scatter.png                    # PCA散点图
```

---

## 安装依赖

```bash
pip install nba_api pandas numpy scikit-learn matplotlib openpyxl
```

---

## 使用方法

### 方案A: 通过NBA API获取数据（推荐）

```bash
python nba_player_pca_analysis.py --mode api --output ./outputs
```

**注意**: NBA API可能会有访问限制，如果失败请使用方案B。

### 方案B: 从CSV文件加载数据

1. **下载数据**:
   - 访问 https://www.basketball-reference.com/leagues/NBA_2024_totals.html
   - 点击表格上方的 "Share & Export" → "Get table as CSV"
   - 保存为 `totals.csv`
   - 同样方法从 https://www.basketball-reference.com/leagues/NBA_2024_per_game.html 下载 `pergame.csv`

2. **运行分析**:
```bash
python nba_player_pca_analysis.py --mode csv --totals totals.csv --pergame pergame.csv --output ./outputs
```

### 方案C: Kaggle数据集

1. 从 https://www.kaggle.com/datasets/vivovinco/2023-2024-nba-player-stats 下载数据
2. 修改代码中的加载方式

### 演示模式（测试用）

```bash
python nba_player_pca_analysis.py --mode demo --output ./outputs
```

---

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--mode` | 数据获取模式: api/csv/demo | api |
| `--totals` | Totals CSV文件路径 | - |
| `--pergame` | PerGame CSV文件路径 | - |
| `--output` | 输出目录 | . |
| `--min_games` | 最小出场数（筛选条件）| 10 |
| `--min_minutes` | 最小总上场时间（筛选条件）| 100 |

---

## 输出变量说明

### 原始数据变量

| 变量 | 含义 |
|------|------|
| MIN_TOTAL / MIN_AVG | 总上场时间 / 场均上场时间 |
| PTS_TOTAL / PTS_AVG | 总得分 / 场均得分 |
| AST_TOTAL / AST_AVG | 总助攻 / 场均助攻 |
| REB_TOTAL / REB_AVG | 总篮板 / 场均篮板 |
| FGM_TOTAL / FGM_AVG | 投篮命中总数 / 场均命中 |
| FGA_TOTAL / FGA_AVG | 投篮出手总数 / 场均出手 |
| FG3M_TOTAL / FG3M_AVG | 三分命中总数 / 场均命中 |
| FG3A_TOTAL / FG3A_AVG | 三分出手总数 / 场均出手 |
| FTM_TOTAL / FTM_AVG | 罚球命中总数 / 场均命中 |
| FTA_TOTAL / FTA_AVG | 罚球出手总数 / 场均出手 |
| OREB_TOTAL / OREB_AVG | 进攻篮板总数 / 场均 |
| DREB_TOTAL / DREB_AVG | 防守篮板总数 / 场均 |
| STL_TOTAL / STL_AVG | 抢断总数 / 场均 |
| BLK_TOTAL / BLK_AVG | 盖帽总数 / 场均 |
| PF_TOTAL / PF_AVG | 犯规总数 / 场均 |
| PLUS_MINUS_TOTAL / PLUS_MINUS_AVG | 正负值总计 / 场均 |
| FG_PCT | 投篮命中率 |
| FG3_PCT | 三分命中率 |
| FT_PCT | 罚球命中率 |

### PCA输出变量

| 变量 | 含义 |
|------|------|
| PC1 - PC5 | 主成分得分 |
| V_performance | 综合评分 (0-100) |
| Player_Type | 球员类型分类 |

---

## PCA方法说明

### 输入变量（13个场均指标）

```python
pca_vars = [
    'PTS_AVG',      # 场均得分
    'AST_AVG',      # 场均助攻
    'REB_AVG',      # 场均篮板
    'STL_AVG',      # 场均抢断
    'BLK_AVG',      # 场均盖帽
    'FGM_AVG',      # 场均投篮命中
    'FG3M_AVG',     # 场均三分命中
    'FTM_AVG',      # 场均罚球命中
    'OREB_AVG',     # 场均进攻篮板
    'DREB_AVG',     # 场均防守篮板
    'FG_PCT',       # 投篮命中率
    'FG3_PCT',      # 三分命中率
    'FT_PCT',       # 罚球命中率
]
```

### 综合评分计算

```
V_performance = Σ(方差解释率_i × PC_i)
```

然后标准化到0-100区间。

### 球员类型分类

| 类型 | V_performance范围 |
|------|------------------|
| 超级巨星 | ≥ 80 |
| 全明星级 | 65 - 80 |
| 优质首发 | 50 - 65 |
| 轮换球员 | 35 - 50 |
| 替补球员 | 20 - 35 |
| 边缘球员 | < 20 |

---

## 与ICM Problem D的整合

### 1. 全联盟球员评分可用于：

- **交易分析**: 评估潜在交易目标的价值
- **自由球员签约**: 确定球员市场价值
- **薪资谈判**: 基于客观数据的报价依据

### 2. 与勇士队数据结合

```python
# 加载全联盟数据
df_league = pd.read_csv('nba_2023_24_all_players_pca.csv')

# 筛选勇士球员
df_gsw = df_league[df_league['TEAM_ABBREVIATION'] == 'GSW']

# 计算勇士球员在联盟中的排名
df_gsw['League_Rank'] = df_gsw['V_performance'].rank(ascending=False)
```

### 3. 球员价值定位

```python
# 找出与某球员价值相近的其他球员
target_player = 'Stephen Curry'
target_score = df_league[df_league['PLAYER_NAME'] == target_player]['V_performance'].values[0]

# 相似价值球员（±5分）
similar_players = df_league[
    (df_league['V_performance'] >= target_score - 5) &
    (df_league['V_performance'] <= target_score + 5)
]
```

---

## 常见问题

### Q1: NBA API连接失败？

A: 可能是网络限制或API限流，解决方案：
1. 使用VPN
2. 增加请求间隔时间
3. 改用CSV方案（从Basketball-Reference下载）

### Q2: 数据变量缺失？

A: 不同数据源的列名可能不同，检查并修改映射关系。

### Q3: 如何自定义PCA变量？

A: 修改 `PlayerPCAAnalyzer.prepare_features()` 方法中的 `pca_vars` 列表。

---

## 预期结果示例

### Top 10 球员（2023-24赛季）

| 排名 | 球员 | 球队 | 场均得分 | V_performance |
|------|------|------|---------|---------------|
| 1 | Luka Doncic | DAL | 33.9 | ~95 |
| 2 | Giannis Antetokounmpo | MIL | 30.4 | ~92 |
| 3 | Shai Gilgeous-Alexander | OKC | 30.1 | ~90 |
| 4 | Nikola Jokic | DEN | 26.4 | ~88 |
| 5 | Jayson Tatum | BOS | 26.9 | ~86 |

---

## 参考资料

- NBA官方API文档: https://github.com/swar/nba_api
- Basketball Reference: https://www.basketball-reference.com
- Kaggle NBA数据集: https://www.kaggle.com/datasets/vivovinco/2023-2024-nba-player-stats
