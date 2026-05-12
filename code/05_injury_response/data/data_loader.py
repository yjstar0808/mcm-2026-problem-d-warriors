"""
数据加载模块
负责加载和预处理勇士队2023-24赛季的所有数据
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class GoldenStateDataLoader:
    """勇士队2023-24赛季数据加载器"""
    
    def __init__(
        self,
        pca_file: str,
        salary_file: str,
        forbes_file: str
    ):
        """
        初始化数据加载器
        
        Args:
            pca_file: 球员PCA评分文件路径
            salary_file: 球员薪资文件路径
            forbes_file: Forbes财务数据文件路径
        """
        self.pca_file = pca_file
        self.salary_file = salary_file
        self.forbes_file = forbes_file
        
        # 加载数据
        self.pca_df = pd.read_csv(pca_file)
        self.salary_df = pd.read_csv(salary_file)
        self.forbes_df = pd.read_excel(forbes_file)
        
        # 提取勇士队数据
        self.gsw_players = self._extract_gsw_players()
        self.gsw_financials = self._extract_gsw_financials()
        
    def _extract_gsw_players(self) -> pd.DataFrame:
        """提取勇士队球员数据并合并薪资信息"""
        # 提取勇士队球员
        gsw = self.pca_df[self.pca_df['TEAM_ABBREVIATION'] == 'GSW'].copy()
        
        # 合并薪资数据
        salary_gsw = self.salary_df[
            self.salary_df['team'] == 'Golden State Warriors'
        ].copy()
        
        gsw = gsw.merge(
            salary_gsw[['player_name', 'salary']],
            left_on='PLAYER_NAME',
            right_on='player_name',
            how='left'
        )
        
        # 填充缺失薪资
        gsw['salary'] = gsw['salary'].fillna(0)
        
        # 按V_performance排序
        gsw = gsw.sort_values('V_performance', ascending=False)
        
        return gsw
    
    def _extract_gsw_financials(self) -> Dict:
        """提取勇士队2023-24赛季财务数据"""
        # 2024年对应2023-24赛季
        season_2024 = self.forbes_df[self.forbes_df['year'] == 2024].iloc[0]
        
        return {
            'team_value': season_2024['value_usd'] / 1e6,  # $M
            'revenue': season_2024['revenue_usd'] / 1e6,   # $M
            'operating_income': season_2024['operating_income_usd'] / 1e6,  # $M
            'player_expenses': season_2024['player_expenses_usd'] / 1e6,    # $M
            'total_costs': season_2024['total_operating_costs_usd'] / 1e6,  # $M
            'other_costs': season_2024['other_operating_costs_usd'] / 1e6,  # $M
            'operating_margin': season_2024['operating_margin']
        }
    
    def get_player_roster(self) -> List[Dict]:
        """
        获取球员阵容信息
        
        Returns:
            球员列表，每个球员包含: name, v_perf, minutes, salary
        """
        roster = []
        for _, row in self.gsw_players.iterrows():
            roster.append({
                'name': row['PLAYER_NAME'],
                'v_performance': row['V_performance'],
                'minutes_avg': row['MIN_AVG'],
                'games_played': row['GP'],
                'salary': row['salary'] / 1e6,  # 转换为$M
                'player_type': row['Player_Type']
            })
        return roster
    
    def get_team_salary_info(self) -> Dict:
        """获取球队薪资信息"""
        total_salary = self.gsw_players['salary'].sum() / 1e6
        
        return {
            'total_salary': total_salary,
            'salary_cap': 136.021,        # 2023-24 salary cap
            'luxury_tax_line': 165.294,   # 2023-24 luxury tax threshold
            'over_luxury_tax': total_salary - 165.294,
            'available_space': 165.294 - total_salary if total_salary < 165.294 else 0
        }
    
    def get_league_percentiles(self) -> Dict:
        """获取联盟V_performance百分位数"""
        v_perf_values = self.pca_df['V_performance'].values
        
        return {
            'p25': np.percentile(v_perf_values, 25),
            'p50': np.percentile(v_perf_values, 50),
            'p75': np.percentile(v_perf_values, 75),
            'p90': np.percentile(v_perf_values, 90)
        }
    
    def get_key_player(self) -> Dict:
        """
        获取关键球员（V_performance最高的球员）
        
        Returns:
            关键球员信息字典
        """
        key_player = self.gsw_players.iloc[0]  # 已经按V_performance排序
        
        return {
            'name': key_player['PLAYER_NAME'],
            'v_performance': key_player['V_performance'],
            'minutes_avg': key_player['MIN_AVG'],
            'games_played': key_player['GP'],
            'salary': key_player['salary'] / 1e6
        }
    
    def assign_player_weights(self) -> Dict[str, float]:
        """
        分配球员权重
        
        基于球员表现、上场时间和球队地位
        权重规则:
        - 核心球星 (w=1.5): Stephen Curry
        - 首发球员 (w=1.0): Green, Kuminga, Wiggins, TJD
        - 轮换球员 (w=0.7): Podziemski, Looney, Thompson, Paul
        - 替补球员 (w=0.4): 其他球员
        
        Returns:
            球员名字到权重的映射
        """
        weights = {}
        
        # 手动定义核心阵容权重
        core_weights = {
            'Stephen Curry': 1.5,           # 核心球星
            'Draymond Green': 1.0,          # 首发
            'Trayce Jackson-Davis': 1.0,   # 首发
            'Jonathan Kuminga': 1.0,        # 首发
            'Andrew Wiggins': 1.0,          # 首发
            'Brandin Podziemski': 0.7,      # 轮换
            'Kevon Looney': 0.7,            # 轮换
            'Klay Thompson': 0.7,           # 轮换
            'Chris Paul': 0.7,              # 轮换
        }
        
        # 应用核心权重
        for player_name, weight in core_weights.items():
            weights[player_name] = weight
        
        # 其他球员为替补 (w=0.4)
        for _, row in self.gsw_players.iterrows():
            if row['PLAYER_NAME'] not in weights:
                weights[row['PLAYER_NAME']] = 0.4
        
        return weights
    
    def get_summary(self) -> str:
        """获取数据摘要"""
        roster = self.get_player_roster()
        salary_info = self.get_team_salary_info()
        financials = self.gsw_financials
        
        summary = f"""
勇士队2023-24赛季数据摘要
{'='*60}
球员阵容:
  - 总人数: {len(roster)}
  - 平均V_performance: {np.mean([p['v_performance'] for p in roster]):.2f}
  - 平均上场时间: {np.mean([p['minutes_avg'] for p in roster]):.2f}分钟

薪资情况:
  - 总薪资: ${salary_info['total_salary']:.2f}M
  - 工资帽: ${salary_info['salary_cap']:.2f}M
  - 奢侈税线: ${salary_info['luxury_tax_line']:.2f}M
  - 超出奢侈税: ${salary_info['over_luxury_tax']:.2f}M

财务数据:
  - 球队估值: ${financials['team_value']:.0f}M
  - 总营收: ${financials['revenue']:.0f}M
  - 净利润: ${financials['operating_income']:.0f}M
  - 运营利润率: {financials['operating_margin']*100:.2f}%
{'='*60}
"""
        return summary


if __name__ == "__main__":
    # 测试数据加载
    loader = GoldenStateDataLoader(
        pca_file='/mnt/user-data/uploads/nba_2023_24_all_players_pca.csv',
        salary_file='/mnt/user-data/uploads/espn_nba_salaries_2023_24.csv',
        forbes_file='/mnt/user-data/uploads/gsw_forbes_2016_2025_with_costs__1_.xlsx'
    )
    
    print(loader.get_summary())
    
    # 显示关键球员
    key_player = loader.get_key_player()
    print(f"\n关键球员: {key_player['name']}")
    print(f"  V_performance: {key_player['v_performance']:.2f}")
    print(f"  场均时间: {key_player['minutes_avg']:.1f}分钟")
    
    # 显示球员权重
    weights = loader.assign_player_weights()
    print("\n球员权重分配:")
    for name, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {name:<25} w={weight:.1f}")
