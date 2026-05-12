#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA球队伤病应对决策系统 - 主程序
集成主模型与伤病模型，进行完整分析
"""

import os
import sys
import pandas as pd
import json
from datetime import datetime
from typing import Dict

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import GoldenStateDataLoader
from models.main_model import MainModel
from agents.integrated_injury_model import IntegratedInjuryModel


class ComprehensiveAnalysisPipeline:
    """
    完整分析流程
    
    功能：
    1. 加载数据
    2. 初始化主模型和伤病模型
    3. 分析伤病影响
    4. 优化交易决策
    5. 敏感性分析
    6. 生成报告
    """
    
    def __init__(
        self,
        data_loader: GoldenStateDataLoader,
        injured_player_name: str,
        games_before_injury: int,
        win_rate_before: float,
        alpha: float = 0.5,
        beta: float = 0.5,
        max_trade_cost: float = 30.0
    ):
        """初始化分析流程"""
        self.loader = data_loader
        self.injured_player = injured_player_name
        self.G = games_before_injury
        self.WR_before = win_rate_before
        self.alpha = alpha
        self.beta = beta
        self.max_cost = max_trade_cost
        
        # 获取数据
        self.roster = self.loader.get_player_roster()
        self.weights = self.loader.assign_player_weights()
        
        # 初始化主模型
        self.main_model = MainModel(alpha=alpha, beta=beta)
        
        # 初始化伤病模型
        self.injury_model = IntegratedInjuryModel(
            main_model=self.main_model,
            roster=self.roster,
            weights=self.weights,
            injured_player_name=injured_player_name,
            games_before_injury=games_before_injury,
            win_rate_before=win_rate_before,
            max_trade_cost=max_trade_cost
        )
        
        self.results = {}
    
    def run_full_analysis(self) -> Dict:
        """运行完整分析"""
        print("\n" + "=" * 70)
        print("NBA球队伤病应对决策系统 - 完整分析")
        print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        # Step 1: 伤病影响分析
        print("\n【步骤1】分析伤病影响")
        print("-" * 70)
        injury_impact = self.injury_model.injury_impact
        print(f"受伤球员: {self.injured_player}")
        print(f"  V_performance: {injury_impact['injured_player']['v_performance']:.2f}")
        print(f"  场均时间: {injury_impact['injured_player']['minutes']:.1f}分钟")
        print(f"\nTeam Performance变化:")
        print(f"  伤前: {injury_impact['team_perf_before']:.2f}")
        print(f"  伤后: {injury_impact['team_perf_after']:.2f}")
        print(f"  下降: {injury_impact['team_perf_change']:.2f} ({injury_impact['team_perf_change_pct']:.2f}%)")
        
        # Step 2: 胜率影响
        print("\n【步骤2】预测胜率影响")
        print("-" * 70)
        wr_no_trade = self.injury_model.win_rate_no_trade_result
        print(f"伤病发生在第{self.G}场，伤前胜率{self.WR_before:.3f}")
        print(f"\n不交易情景:")
        print(f"  剩余赛季预测胜率: {wr_no_trade['win_rate_remaining']:.3f}")
        print(f"  全赛季预测胜率: {wr_no_trade['win_rate_season']:.3f}")
        print(f"  预期总胜场: {wr_no_trade['expected_wins_season']:.1f}胜")
        print(f"  损失胜场: {self.WR_before*82 - wr_no_trade['expected_wins_season']:.1f}场")
        
        # Step 3: 主模型Q值分析
        print("\n【步骤3】主模型Q值分析")
        print("-" * 70)
        
        # 计算伤前Q值（基准）
        q_before = self.main_model.calculate_q(
            win_rate=self.WR_before,
            delta_salary=0,
            curry_healthy=True
        )
        
        # 不交易Q值
        q_no_trade = self.injury_model.q_no_trade_result
        
        print(f"伤前基准（Curry健康）:")
        print(f"  Revenue: ${q_before['revenue']:.2f}M")
        print(f"  Cost: ${q_before['cost']:.2f}M")
        print(f"  Net_Profit: ${q_before['net_profit']:.2f}M")
        print(f"  Team_Value: ${q_before['team_value']:.0f}M")
        print(f"  Q值: {q_before['q_value']:.2f}")
        
        print(f"\n伤后不交易（Curry受伤）:")
        print(f"  Revenue: ${q_no_trade['revenue']:.2f}M (降低${q_before['revenue']-q_no_trade['revenue']:.2f}M)")
        print(f"    - R_sponsor: ${q_no_trade['revenue_details']['R_sponsor']:.2f}M (Curry效应={q_no_trade['revenue_details']['star_factor']:.1f})")
        print(f"  Team_Value: ${q_no_trade['team_value']:.0f}M (降低${q_before['team_value']-q_no_trade['team_value']:.0f}M)")
        print(f"  Q值: {q_no_trade['q_value']:.2f}")
        
        # Step 4: 优化交易成本
        print("\n【步骤4】优化交易成本")
        print("-" * 70)
        opt_result = self.injury_model.optimize_trade_cost(n_samples=100)
        
        optimal_cost = opt_result['optimal_cost']
        optimal_result = opt_result['optimal_result']
        
        if optimal_cost > 0:
            print(f"最优策略: 交易${optimal_cost:.2f}M球员")
            print(f"  新球员能力: V={optimal_result['new_player_v']:.1f}")
            print(f"  Team Performance: {injury_impact['team_perf_after']:.2f} → {optimal_result['team_perf_with_trade']:.2f}")
            print(f"  Win Rate: {self.injury_model.win_rate_no_trade:.3f} → {optimal_result['win_rate_with_trade']:.3f}")
            print(f"  Q值: {self.injury_model.q_no_trade:.2f} → {optimal_result['q_with_trade']:.2f}")
            print(f"  Q值提升: {optimal_result['delta_q']:+.2f}")
            
            # 显示成本明细
            q_details = optimal_result['q_details']
            print(f"\n成本明细:")
            print(f"  交易成本: ${optimal_cost:.2f}M")
            print(f"  奢侈税: ${q_details['cost_details']['C_luxury']:.2f}M")
            print(f"  总成本: ${optimal_cost + q_details['cost_details']['C_luxury']:.2f}M")
            print(f"  有效税率: {q_details['cost_details']['effective_tax_rate']:.2f}x")
        else:
            print("最优策略: 不交易")
            print("  原因: 交易成本超过收益")
        
        # Step 5: 敏感性分析
        print("\n【步骤5】敏感性分析（α/β权重）")
        print("-" * 70)
        sens_result = self.injury_model.sensitivity_analysis([0.3, 0.5, 0.7])
        
        # 保存结果
        self.results = {
            'injury_impact': injury_impact,
            'win_rate_no_trade': wr_no_trade,
            'q_before': q_before,
            'q_no_trade': q_no_trade,
            'optimization': opt_result,
            'sensitivity': sens_result
        }
        
        return self.results
    
    def generate_summary_table(self) -> pd.DataFrame:
        """生成结果摘要表"""
        injury_impact = self.results['injury_impact']
        wr_no_trade = self.results['win_rate_no_trade']
        q_before = self.results['q_before']
        q_no_trade = self.results['q_no_trade']
        opt_result = self.results['optimization']['optimal_result']
        optimal_cost = self.results['optimization']['optimal_cost']
        
        # 判断是否交易
        if optimal_cost > 0:
            trade_team_perf = opt_result['team_perf_with_trade']
            trade_wr = opt_result['win_rate_with_trade']
            trade_wins = trade_wr * 82
            trade_cost_str = f"${optimal_cost:.2f}"
            trade_q = opt_result['q_with_trade']
        else:
            trade_team_perf = injury_impact['team_perf_after']
            trade_wr = self.injury_model.win_rate_no_trade
            trade_wins = trade_wr * 82
            trade_cost_str = "$0"
            trade_q = self.injury_model.q_no_trade
        
        data = {
            '指标': [
                'Team Performance',
                '剩余赛季胜率',
                '全赛季胜率',
                '预期总胜场',
                '交易成本 ($M)',
                'Revenue ($M)',
                'Team_Value ($M)',
                'Q值'
            ],
            '伤前基准': [
                f"{injury_impact['team_perf_before']:.2f}",
                f"{self.WR_before:.3f}",
                f"{self.WR_before:.3f}",
                f"{self.WR_before * 82:.1f}",
                '-',
                f"{q_before['revenue']:.2f}",
                f"{q_before['team_value']:.0f}",
                f"{q_before['q_value']:.2f}"
            ],
            '伤后不交易': [
                f"{injury_impact['team_perf_after']:.2f}",
                f"{wr_no_trade['win_rate_remaining']:.3f}",
                f"{wr_no_trade['win_rate_season']:.3f}",
                f"{wr_no_trade['expected_wins_season']:.1f}",
                '$0',
                f"{q_no_trade['revenue']:.2f}",
                f"{q_no_trade['team_value']:.0f}",
                f"{q_no_trade['q_value']:.2f}"
            ],
            '伤后交易': [
                f"{trade_team_perf:.2f}",
                f"{trade_wr:.3f}",
                f"{trade_wr:.3f}",
                f"{trade_wins:.1f}",
                trade_cost_str,
                f"{opt_result['q_details']['revenue']:.2f}" if optimal_cost > 0 else f"{q_no_trade['revenue']:.2f}",
                f"{opt_result['q_details']['team_value']:.0f}" if optimal_cost > 0 else f"{q_no_trade['team_value']:.0f}",
                f"{trade_q:.2f}"
            ]
        }
        
        return pd.DataFrame(data)
    
    def save_results(self, output_dir: str = 'results'):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存摘要表
        summary_df = self.generate_summary_table()
        summary_df.to_csv(f"{output_dir}/summary_table.csv", index=False, encoding='utf-8-sig')
        
        # 保存详细结果（JSON）
        # 转换numpy类型为Python原生类型
        def convert_types(obj):
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(i) for i in obj]
            else:
                return obj
        
        results_clean = convert_types(self.results)
        
        with open(f"{output_dir}/detailed_results.json", 'w', encoding='utf-8') as f:
            json.dump(results_clean, f, indent=2, ensure_ascii=False)
        
        print("\n" + "=" * 70)
        print(f"✓ 结果已保存到: {output_dir}/")
        print("=" * 70)


def main():
    """主函数"""
    # 加载数据
    loader = GoldenStateDataLoader(
        pca_file='C:\\Users\\yj\\Desktop\\MCM\\NBA_Model_FIXED\\nba_integrated_model_final\\data\\nba_2023_24_all_players_pca.csv',
        salary_file='C:\\Users\\yj\\Desktop\\MCM\\NBA_Model_FIXED\\nba_integrated_model_final\\data\\espn_nba_salaries_2023_24.csv',
        forbes_file='C:\\Users\\yj\\Desktop\\MCM\\NBA_Model_FIXED\\nba_integrated_model_final\\data\\gsw_forbes_2016_2025_with_costs__1_.xlsx'
    )
    
    # 创建分析流程
    pipeline = ComprehensiveAnalysisPipeline(
        data_loader=loader,
        injured_player_name='Stephen Curry',
        games_before_injury=41,
        win_rate_before=0.585,
        alpha=0.5,
        beta=0.5,
        max_trade_cost=30.0
    )
    
    # 运行分析
    results = pipeline.run_full_analysis()
    
    # 显示摘要表
    summary_df = pipeline.generate_summary_table()
    print("\n" + "=" * 70)
    print("最终结果摘要表")
    print("=" * 70)
    print("\n" + summary_df.to_string(index=False))
    print()
    
    # 保存结果
    pipeline.save_results('results')


if __name__ == "__main__":
    main()
