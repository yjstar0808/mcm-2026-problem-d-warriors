#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA球队数据加载模块
加载球员PCA评分、薪资数据、Forbes财务数据
"""

import pandas as pd
import numpy as np
from typing import Dict, List

class GoldenStateDataLoader:
    """
    Golden State Warriors数据加载器
    
    加载并处理：
    1. 球员PCA评分数据
    2. 球员薪资数据
    3. Forbes财务数据
    """
    
    def __init__(self, pca_file: str, salary_file: str, forbes_file: str):
        """
        初始化数据加载器
        
        Args:
            pca_file: PCA评分CSV文件路径
            salary_file: 薪资CSV文件路径
            forbes_file: Forbes财务Excel文件路径
        """
        print("=" * 70)
        print("加载数据...")
        print("=" * 70)
        
        # 加载PCA评分数据
        self.pca_df = pd.read_csv(pca_file)
        print(f"✓ PCA数据: {len(self.pca_df)} 名球员")
        
        # 加载薪资数据
        self.salary_df = pd.read_csv(salary_file)
        print(f"✓ 薪资数据: {len(self.salary_df)} 名球员")
        
        # 加载Forbes数据
        self.forbes_df = pd.read_excel(forbes_file)
        print(f"✓ Forbes数据: {len(self.forbes_df)} 年份")
        
        # 筛选Golden State Warriors球员
        self.gsw_players = self._filter_gsw_players()
        print(f"✓ 勇士队球员: {len(self.gsw_players)} 人")
        print()
    
    def _filter_gsw_players(self) -> pd.DataFrame:
        """筛选Golden State Warriors的球员"""
        # 从PCA数据中筛选勇士队
        gsw_pca = self.pca_df[self.pca_df['TEAM_ABBREVIATION'] == 'GSW'].copy()
        
        # 合并薪资信息（注意salary文件列名是小写）
        gsw_with_salary = pd.merge(
            gsw_pca,
            self.salary_df[['player_name', 'salary']],
            left_on='PLAYER_NAME',
            right_on='player_name',
            how='left'
        )
        
        # 薪资单位转换：从美元转为百万美元
        gsw_with_salary['SALARY'] = gsw_with_salary['salary'] / 1e6
        
        # 填充缺失薪资（用最低工资）
        gsw_with_salary['SALARY'].fillna(1.0, inplace=True)
        
        return gsw_with_salary
    
    def get_player_roster(self) -> List[Dict]:
        """
        获取球员名单（用于Team Performance计算）
        
        Returns:
            球员信息列表，每个元素包含：
            - name: 球员姓名
            - v_performance: PCA评分
            - minutes: 场均上场时间
            - salary: 年薪（$M）
        """
        roster = []
        for _, row in self.gsw_players.iterrows():
            roster.append({
                'name': row['PLAYER_NAME'],
                'v_performance': row['V_performance'],
                'minutes': row['MIN_AVG'],
                'salary': row['SALARY']
            })
        
        return roster
    
    def assign_player_weights(self) -> Dict[str, float]:
        """
        分配球员权重（基于角色）
        
        权重系统：
        - 核心球星（Curry）: 1.5
        - 首发球员: 1.0
        - 轮换球员: 0.7
        - 替补球员: 0.4
        
        Returns:
            {球员名: 权重} 字典
        """
        weights = {}
        
        # 核心球星
        core_stars = ['Stephen Curry']
        
        # 首发球员（基于上场时间）
        starters = self.gsw_players.nlargest(5, 'MIN_AVG')['PLAYER_NAME'].tolist()
        
        # 轮换球员（基于上场时间）
        rotation = self.gsw_players.nlargest(9, 'MIN_AVG')['PLAYER_NAME'].tolist()
        
        for _, player in self.gsw_players.iterrows():
            name = player['PLAYER_NAME']
            
            if name in core_stars:
                weights[name] = 1.5  # 核心
            elif name in starters:
                weights[name] = 1.0  # 首发
            elif name in rotation:
                weights[name] = 0.7  # 轮换
            else:
                weights[name] = 0.4  # 替补
        
        return weights
    
    def get_team_salary(self) -> float:
        """获取球队总薪资（$M）"""
        return self.gsw_players['SALARY'].sum()
    
    def get_player_by_name(self, name: str) -> Dict:
        """根据姓名获取球员信息"""
        player = self.gsw_players[self.gsw_players['PLAYER_NAME'] == name]
        if len(player) == 0:
            raise ValueError(f"找不到球员: {name}")
        
        row = player.iloc[0]
        return {
            'name': row['PLAYER_NAME'],
            'v_performance': row['V_performance'],
            'minutes': row['MIN_AVG'],
            'salary': row['SALARY']
        }
    
    def get_forbes_data(self, year: int = 2024) -> Dict:
        """获取指定年份的Forbes财务数据"""
        forbes_year = self.forbes_df[self.forbes_df['year'] == year]
        if len(forbes_year) == 0:
            raise ValueError(f"找不到{year}年的Forbes数据")
        
        row = forbes_year.iloc[0]
        return {
            'year': row['year'],
            'value': row['value_usd'] / 1e6,  # 转换为$M
            'revenue': row['revenue_usd'] / 1e6,
            'operating_income': row['operating_income_usd'] / 1e6
        }
    
    def summary(self):
        """打印数据摘要"""
        print("=" * 70)
        print("数据摘要")
        print("=" * 70)
        
        print(f"\n球员数量: {len(self.gsw_players)}")
        print(f"球队总薪资: ${self.get_team_salary():.1f}M")
        print(f"平均V_performance: {self.gsw_players['V_performance'].mean():.2f}")
        print(f"平均上场时间: {self.gsw_players['MIN_AVG'].mean():.1f}分钟")
        
        print(f"\n前5名球员（按V_performance）:")
        top5 = self.gsw_players.nlargest(5, 'V_performance')[['PLAYER_NAME', 'V_performance', 'MIN_AVG', 'SALARY']]
        print(top5.to_string(index=False))
        
        print(f"\nForbes数据（2024年）:")
        forbes_2024 = self.get_forbes_data(2024)
        print(f"  估值: ${forbes_2024['value']:.0f}M")
        print(f"  收入: ${forbes_2024['revenue']:.0f}M")
        print(f"  营业利润: ${forbes_2024['operating_income']:.0f}M")
        print()


if __name__ == "__main__":
    # 测试代码
    loader = GoldenStateDataLoader(
        pca_file='../data/nba_2023_24_all_players_pca.csv',
        salary_file='../data/espn_nba_salaries_2023_24.csv',
        forbes_file='../data/gsw_forbes_2016_2025_with_costs__1_.xlsx'
    )
    
    loader.summary()
    
    # 测试获取球员
    curry = loader.get_player_by_name('Stephen Curry')
    print(f"\nCurry信息: {curry}")
    
    # 测试权重分配
    weights = loader.assign_player_weights()
    print(f"\n权重分配示例:")
    for name, weight in list(weights.items())[:5]:
        print(f"  {name}: {weight}")
