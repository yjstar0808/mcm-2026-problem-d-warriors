#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成的Injury决策模型
基于主模型的Q函数进行伤病场景决策优化
"""

import numpy as np
from typing import Dict, List, Tuple
from models.main_model import MainModel
from models.team_performance import TeamPerformanceModel
from models.win_rate import WinRatePredictor


class IntegratedInjuryModel:
    """
    集成的伤病决策模型
    
    核心功能：
    1. 评估关键球员伤病对Team Performance的影响
    2. 预测伤病对Win_Rate的影响
    3. 使用主模型Q函数评估交易决策
    4. 优化交易成本（ΔCost）
    
    与主模型集成：
    - Revenue通过主模型计算（Curry效应）
    - Cost通过主模型计算（含奢侈税）
    - Team_Value通过主模型计算（基于Win_Rate）
    - Q函数由主模型统一提供
    """
    
    def __init__(
        self,
        main_model: MainModel,
        roster: List[Dict],
        weights: Dict[str, float],
        injured_player_name: str,
        games_before_injury: int,
        win_rate_before: float,
        max_trade_cost: float = 30.0
    ):
        """
        初始化集成伤病模型
        
        Args:
            main_model: 主模型实例
            roster: 球员名单
            weights: 球员权重
            injured_player_name: 受伤球员姓名
            games_before_injury: 伤病发生在第几场
            win_rate_before: 伤前胜率
            max_trade_cost: 最大交易成本 ($M)
        """
        self.main_model = main_model
        self.roster = roster
        self.weights = weights
        self.injured_player_name = injured_player_name
        self.G = games_before_injury
        self.WR_before = win_rate_before
        self.max_cost = max_trade_cost
        
        # 初始化子模型
        self.team_perf_model = TeamPerformanceModel()
        self.win_rate_model = WinRatePredictor()
        
        # 分析伤病影响
        self.injury_impact = self._analyze_injury_impact()
        
        # 计算不交易情景
        self.win_rate_no_trade_result = self.win_rate_model.predict_season_win_rate(
            self.G,
            self.WR_before,
            self.injury_impact['team_perf_after']
        )
        self.win_rate_no_trade = self.win_rate_no_trade_result['win_rate_season']
        
        # 使用主模型计算不交易Q值
        self.q_no_trade_result = self.main_model.calculate_q(
            win_rate=self.win_rate_no_trade,
            delta_salary=0,
            curry_healthy=False  # Curry受伤
        )
        self.q_no_trade = self.q_no_trade_result['q_value']
        
        print("=" * 70)
        print(f"集成伤病模型初始化完成")
        print("=" * 70)
        print(f"受伤球员: {injured_player_name}")
        print(f"伤病节点: 第{games_before_injury}场")
        print(f"伤前胜率: {win_rate_before:.3f}")
        print(f"伤后胜率: {self.win_rate_no_trade:.3f}")
        print(f"不交易Q值: {self.q_no_trade:.2f}")
        print()
    
    def _analyze_injury_impact(self) -> Dict:
        """分析伤病对Team Performance的影响"""
        return self.team_perf_model.analyze_injury_impact(
            self.roster,
            self.weights,
            self.injured_player_name
        )
    
    def evaluate_trade(self, trade_cost: float) -> Dict:
        """
        评估特定交易成本的效果
        
        Args:
            trade_cost: 交易成本 ($M)
        
        Returns:
            评估结果字典
        """
        # 确保交易成本在有效范围
        trade_cost = np.clip(trade_cost, 0, self.max_cost)
        
        # 计算交易球员的能力
        # 假设：每$1M薪资对应约V=3.0点
        new_player_v = 42 + trade_cost * 3.0
        new_player_v = min(new_player_v, 85)  # 上限85
        
        # 模拟交易后的Team Performance
        trade_result = self.team_perf_model.simulate_trade_impact(
            self.injury_impact['adjusted_roster'],
            self.weights,
            new_player_v=new_player_v,
            new_player_minutes=25.0,
            new_player_weight=1.0
        )
        
        team_perf_with_trade = trade_result['team_perf_after_trade']
        
        # 预测交易后的Win Rate
        win_rate_result = self.win_rate_model.predict_season_win_rate(
            self.G,
            self.WR_before,
            team_perf_with_trade
        )
        
        win_rate_with_trade = win_rate_result['win_rate_season']
        
        # 使用主模型计算交易后的Q值
        q_result = self.main_model.calculate_q(
            win_rate=win_rate_with_trade,
            delta_salary=trade_cost,
            curry_healthy=False  # Curry受伤
        )
        
        q_with_trade = q_result['q_value']
        
        # 计算Q值改善
        delta_q = q_with_trade - self.q_no_trade
        
        return {
            'trade_cost': trade_cost,
            'new_player_v': new_player_v,
            'team_perf_with_trade': team_perf_with_trade,
            'win_rate_with_trade': win_rate_with_trade,
            'q_with_trade': q_with_trade,
            'delta_q': delta_q,
            'should_trade': delta_q > 0,
            'q_details': q_result
        }
    
    def optimize_trade_cost(self, n_samples: int = 100) -> Dict:
        """
        优化交易成本（网格搜索）
        
        Args:
            n_samples: 采样点数
        
        Returns:
            最优结果字典
        """
        print("=" * 70)
        print("优化交易成本...")
        print("=" * 70)
        
        # 生成候选成本
        costs = np.linspace(0, self.max_cost, n_samples)
        
        best_cost = 0
        best_q = self.q_no_trade
        best_result = None
        
        results = []
        
        for cost in costs:
            result = self.evaluate_trade(cost)
            results.append(result)
            
            if result['q_with_trade'] > best_q:
                best_q = result['q_with_trade']
                best_cost = cost
                best_result = result
        
        print(f"✓ 最优交易成本: ${best_cost:.2f}M")
        print(f"✓ 最优Q值: {best_q:.2f}")
        print(f"✓ Q值提升: {best_q - self.q_no_trade:+.2f}")
        print()
        
        return {
            'optimal_cost': best_cost,
            'optimal_q': best_q,
            'optimal_result': best_result,
            'all_results': results
        }
    
    def sensitivity_analysis(self, alpha_values: List[float]) -> Dict:
        """
        敏感性分析（α/β权重）
        
        Args:
            alpha_values: α值列表
        
        Returns:
            敏感性分析结果
        """
        print("=" * 70)
        print("敏感性分析...")
        print("=" * 70)
        
        results = {}
        
        for alpha in alpha_values:
            beta = 1.0 - alpha
            
            # 创建新的主模型实例
            temp_model = MainModel(
                alpha=alpha,
                beta=beta,
                base_salary=self.main_model.base_salary,
                luxury_tax_line=self.main_model.luxury_tax_line
            )
            
            # 创建临时伤病模型
            temp_injury_model = IntegratedInjuryModel(
                main_model=temp_model,
                roster=self.roster,
                weights=self.weights,
                injured_player_name=self.injured_player_name,
                games_before_injury=self.G,
                win_rate_before=self.WR_before,
                max_trade_cost=self.max_cost
            )
            
            # 优化
            opt_result = temp_injury_model.optimize_trade_cost(n_samples=50)
            
            results[alpha] = {
                'alpha': alpha,
                'beta': beta,
                'optimal_cost': opt_result['optimal_cost'],
                'optimal_q': opt_result['optimal_q']
            }
            
            print(f"α={alpha:.1f}, β={beta:.1f}: 最优成本=${opt_result['optimal_cost']:.2f}M, Q={opt_result['optimal_q']:.2f}")
        
        print()
        return results


if __name__ == "__main__":
    # 测试集成模型
    from data.data_loader import GoldenStateDataLoader
    
    # 加载数据
    loader = GoldenStateDataLoader(
        pca_file='../data/nba_2023_24_all_players_pca.csv',
        salary_file='../data/espn_nba_salaries_2023_24.csv',
        forbes_file='../data/gsw_forbes_2016_2025_with_costs__1_.xlsx'
    )
    
    roster = loader.get_player_roster()
    weights = loader.assign_player_weights()
    
    # 创建主模型
    main_model = MainModel(alpha=0.5, beta=0.5)
    
    # 创建伤病模型
    injury_model = IntegratedInjuryModel(
        main_model=main_model,
        roster=roster,
        weights=weights,
        injured_player_name='Stephen Curry',
        games_before_injury=41,
        win_rate_before=0.585,
        max_trade_cost=30.0
    )
    
    # 优化交易成本
    opt_result = injury_model.optimize_trade_cost(n_samples=100)
    
    # 敏感性分析
    sens_result = injury_model.sensitivity_analysis([0.3, 0.5, 0.7])
