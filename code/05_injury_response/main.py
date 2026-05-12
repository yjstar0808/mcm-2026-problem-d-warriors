"""
主程序：Curry伤病情景完整分析
整合所有模块，运行PPO优化，生成结果报告
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import sys
import os

# 添加项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from data.data_loader import GoldenStateDataLoader
from models.team_performance import TeamPerformanceModel
from models.win_rate import WinRatePredictor
from models.q_function import QFunctionCalculator
from agents.ppo_agent import PPOAgent
from agents.trade_environment import InjuryTradeEnvironment


class InjuryAnalysisPipeline:
    """伤病分析完整流程"""
    
    def __init__(
        self,
        data_loader: GoldenStateDataLoader,
        injured_player_name: str = None,
        games_before_injury: int = 41,
        win_rate_before: float = 0.585,
        alpha: float = 0.5,
        beta: float = 0.5,
        max_cost: float = 30.0
    ):
        """
        初始化分析流程
        
        Args:
            data_loader: 数据加载器
            injured_player_name: 受伤球员（None则自动选择关键球员）
            games_before_injury: 伤病发生节点
            win_rate_before: 伤前胜率
            alpha: Q函数利润权重
            beta: Q函数估值权重
            max_cost: 最大交易成本
        """
        self.loader = data_loader
        self.roster = data_loader.get_player_roster()
        self.weights = data_loader.assign_player_weights()
        
        # 确定受伤球员
        if injured_player_name is None:
            key_player = data_loader.get_key_player()
            self.injured_player_name = key_player['name']
        else:
            self.injured_player_name = injured_player_name
        
        self.G = games_before_injury
        self.WR_before = win_rate_before
        self.alpha = alpha
        self.beta = beta
        self.max_cost = max_cost
        
        # 初始化模型
        self.team_perf_model = TeamPerformanceModel()
        self.win_rate_model = WinRatePredictor()
        self.q_calculator = QFunctionCalculator(alpha=alpha, beta=beta)
        
        # 创建环境
        self.env = InjuryTradeEnvironment(
            roster=self.roster,
            weights=self.weights,
            injured_player_name=self.injured_player_name,
            games_before_injury=self.G,
            win_rate_before=self.WR_before,
            current_salary=215.3,
            max_cost=self.max_cost,
            alpha=alpha,
            beta=beta
        )
        
        # 结果存储
        self.results = {}
    
    def step1_analyze_injury_impact(self):
        """步骤1: 分析伤病影响"""
        print("\n" + "=" * 70)
        print("步骤1: 分析伤病影响")
        print("=" * 70)
        
        impact = self.team_perf_model.analyze_injury_impact(
            self.roster,
            self.weights,
            self.injured_player_name
        )
        
        # 保存结果
        self.results['injury_impact'] = impact
        
        print(f"\n受伤球员: {self.injured_player_name}")
        print(f"  V_performance: {impact['injured_player']['v_performance']:.2f}")
        print(f"  场均时间: {impact['injured_player']['minutes_avg']:.1f}分钟")
        print(f"  对Team Perf贡献: {impact['injured_contribution']:.2f}")
        
        print(f"\nTeam Performance变化:")
        print(f"  伤前: {impact['team_perf_before']:.2f}")
        print(f"  伤后: {impact['team_perf_after']:.2f}")
        print(f"  下降: {impact['delta_perf']:.2f} ({impact['delta_perf_pct']:.2f}%)")
        
        return impact
    
    def step2_predict_win_rate(self):
        """步骤2: 预测胜率影响"""
        print("\n" + "=" * 70)
        print("步骤2: 预测胜率影响")
        print("=" * 70)
        
        impact = self.results['injury_impact']
        
        # 不交易情景
        wr_result = self.win_rate_model.predict_season_win_rate(
            self.G,
            self.WR_before,
            impact['team_perf_after']
        )
        
        self.results['win_rate_no_trade'] = wr_result
        
        print(f"\n伤病发生在第{self.G}场，伤前胜率{self.WR_before:.3f}")
        print(f"\n不交易情景:")
        print(f"  剩余赛季预测胜率: {wr_result['win_rate_remaining']:.3f}")
        print(f"  全赛季预测胜率: {wr_result['win_rate_season']:.3f}")
        print(f"  预期总胜场: {wr_result['expected_wins_season']:.1f}胜")
        print(f"  基准胜场 (保持0.585): {wr_result['baseline_wins']:.1f}胜")
        print(f"  损失胜场: {wr_result['wins_lost']:.1f}场")
        
        return wr_result
    
    def step3_grid_search_optimal(self):
        """步骤3: 网格搜索最优交易成本"""
        print("\n" + "=" * 70)
        print("步骤3: 网格搜索最优解 (基准对比)")
        print("=" * 70)
        
        optimal_grid = self.env.get_optimal_action_grid_search(n_samples=100)
        
        self.results['optimal_grid'] = optimal_grid
        
        print(f"\n网格搜索结果:")
        print(f"  最优交易成本: ${optimal_grid['optimal_cost']:.2f}M")
        print(f"  最优Q值: {optimal_grid['optimal_reward']:.2f}")
        print(f"  不交易Q值: {self.env.q_no_trade:.2f}")
        print(f"  Q值提升: {optimal_grid['optimal_reward'] - self.env.q_no_trade:.2f}")
        
        return optimal_grid
    
    def step4_train_ppo(self, n_episodes: int = 200):
        """步骤4: 训练PPO智能体"""
        print("\n" + "=" * 70)
        print(f"步骤4: 训练PPO智能体 ({n_episodes} episodes)")
        print("=" * 70)
        
        # 初始化PPO智能体
        agent = PPOAgent(
            state_dim=4,
            max_cost=self.max_cost,
            gamma=0.99,
            clip_epsilon=0.2,
            policy_lr=0.001,
            value_lr=0.003
        )
        
        # 训练
        print("\n开始训练...")
        agent.train(self.env, n_episodes=n_episodes, verbose=True)
        
        # 测试最优策略
        print("\n测试训练后的策略...")
        state = self.env('reset')
        action_info = agent.select_action(state, deterministic=True)
        
        reward, _, _ = self.env('step', action_info['action'])
        
        self.results['ppo_agent'] = agent
        self.results['ppo_optimal'] = {
            'cost': action_info['action'],
            'reward': reward
        }
        
        print(f"\nPPO最优策略:")
        print(f"  推荐交易成本: ${action_info['action']:.2f}M")
        print(f"  预期Q值: {reward:.2f}")
        print(f"  vs 网格搜索: ${self.results['optimal_grid']['optimal_cost']:.2f}M")
        
        return agent
    
    def step5_sensitivity_analysis(self):
        """步骤5: 敏感性分析"""
        print("\n" + "=" * 70)
        print("步骤5: 敏感性分析")
        print("=" * 70)
        
        # α/β权重敏感性
        alpha_values = [0.3, 0.5, 0.7]
        sensitivity_results = []
        
        print("\nα/β权重敏感性:")
        for alpha in alpha_values:
            beta = 1 - alpha
            
            # 重新创建环境
            temp_env = InjuryTradeEnvironment(
                roster=self.roster,
                weights=self.weights,
                injured_player_name=self.injured_player_name,
                games_before_injury=self.G,
                win_rate_before=self.WR_before,
                current_salary=215.3,
                max_cost=self.max_cost,
                alpha=alpha,
                beta=beta
            )
            
            # 网格搜索
            optimal = temp_env.get_optimal_action_grid_search(n_samples=50)
            
            sensitivity_results.append({
                'alpha': alpha,
                'beta': beta,
                'optimal_cost': optimal['optimal_cost'],
                'optimal_q': optimal['optimal_reward']
            })
            
            print(f"  α={alpha:.1f}, β={beta:.1f}: 最优成本=${optimal['optimal_cost']:.2f}M, Q={optimal['optimal_reward']:.2f}")
        
        self.results['sensitivity'] = sensitivity_results
        
        return sensitivity_results
    
    def generate_summary_table(self) -> pd.DataFrame:
        """生成结果摘要表"""
        
        impact = self.results['injury_impact']
        wr_no_trade = self.results['win_rate_no_trade']
        grid_optimal = self.results['optimal_grid']
        
        # 计算交易后的指标
        optimal_cost = grid_optimal['optimal_cost']
        
        # 模拟最优交易
        new_player_v = 50 + optimal_cost * 2.0
        new_player_v = min(new_player_v, 80)
        
        trade_result = self.team_perf_model.simulate_trade_impact(
            impact['adjusted_roster'],
            self.weights,
            new_player_v=new_player_v,
            new_player_minutes=25.0
        )
        
        wr_with_trade = self.win_rate_model.predict_season_win_rate(
            self.G,
            self.WR_before,
            trade_result['team_perf_after_trade']
        )
        
        # 构建表格
        data = {
            '指标': [
                'Team Performance',
                '剩余赛季胜率',
                '全赛季胜率',
                '预期总胜场',
                '交易成本 ($M)',
                'Q值'
            ],
            '伤前基准': [
                f"{impact['team_perf_before']:.2f}",
                f"{self.WR_before:.3f}",
                f"{self.WR_before:.3f}",
                f"{self.WR_before * 82:.1f}",
                '-',
                f"{self.env.q_no_trade:.2f}"
            ],
            '伤后不交易': [
                f"{impact['team_perf_after']:.2f}",
                f"{wr_no_trade['win_rate_remaining']:.3f}",
                f"{wr_no_trade['win_rate_season']:.3f}",
                f"{wr_no_trade['expected_wins_season']:.1f}",
                '$0',
                f"{self.env.q_no_trade:.2f}"
            ],
            '伤后交易': [
                f"{trade_result['team_perf_after_trade']:.2f}",
                f"{wr_with_trade['win_rate_remaining']:.3f}",
                f"{wr_with_trade['win_rate_season']:.3f}",
                f"{wr_with_trade['expected_wins_season']:.1f}",
                f"${optimal_cost:.2f}",
                f"{grid_optimal['optimal_reward']:.2f}"
            ]
        }
        
        df = pd.DataFrame(data)
        return df
    
    def save_results(self, output_dir: str):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存摘要表
        summary_df = self.generate_summary_table()
        summary_df.to_csv(f"{output_dir}/summary_table.csv", index=False)
        
        # 保存详细结果
        import json
        
        results_json = {
            'injured_player': self.injured_player_name,
            'games_before_injury': self.G,
            'win_rate_before': self.WR_before,
            'injury_impact': {
                'team_perf_before': float(self.results['injury_impact']['team_perf_before']),
                'team_perf_after': float(self.results['injury_impact']['team_perf_after']),
                'delta_perf_pct': float(self.results['injury_impact']['delta_perf_pct'])
            },
            'optimal_grid': {
                'cost': float(self.results['optimal_grid']['optimal_cost']),
                'q_value': float(self.results['optimal_grid']['optimal_reward'])
            }
        }
        
        if 'ppo_optimal' in self.results:
            results_json['ppo_optimal'] = {
                'cost': float(self.results['ppo_optimal']['cost']),
                'q_value': float(self.results['ppo_optimal']['reward'])
            }
        
        with open(f"{output_dir}/results.json", 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\n结果已保存到: {output_dir}/")
    
    def run_full_analysis(self, train_ppo: bool = True, n_episodes: int = 200):
        """运行完整分析流程"""
        print("\n" + "=" * 70)
        print("勇士队 Curry 伤病情景完整分析")
        print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        # 步骤1: 伤病影响
        self.step1_analyze_injury_impact()
        
        # 步骤2: 胜率预测
        self.step2_predict_win_rate()
        
        # 步骤3: 网格搜索
        self.step3_grid_search_optimal()
        
        # 步骤4: PPO训练（可选）
        if train_ppo:
            self.step4_train_ppo(n_episodes=n_episodes)
        
        # 步骤5: 敏感性分析
        self.step5_sensitivity_analysis()
        
        # 生成摘要
        print("\n" + "=" * 70)
        print("分析结果摘要")
        print("=" * 70)
        
        summary_df = self.generate_summary_table()
        print("\n" + summary_df.to_string(index=False))
        
        return self.results


def main():
    """主函数"""
    
    # 加载数据
    print("加载数据...")
    loader = GoldenStateDataLoader(
         pca_file='C:\\Users\\yj\\Desktop\\MCM\\injury_task_model_complete\\injury_task_model_code\\nba_2023_24_all_players_pca.csv',
    salary_file='C:\\Users\\yj\\Desktop\\MCM\\injury_task_model_complete\\injury_task_model_code\\espn_nba_salaries_2023_24.csv',
    forbes_file='C:\\Users\\yj\\Desktop\\MCM\\injury_task_model_complete\\injury_task_model_code\\gsw_forbes_2016_2025_with_costs (1).xlsx'
    )
    
    # 创建分析流程
    pipeline = InjuryAnalysisPipeline(
        data_loader=loader,
        injured_player_name=None,  # 自动选择关键球员
        games_before_injury=41,
        win_rate_before=0.585,
        alpha=0.5,
        beta=0.5,
        max_cost=30.0
    )
    
    # 运行完整分析
    results = pipeline.run_full_analysis(
        train_ppo=True,
        n_episodes=200
    )
    
    # 保存结果
    output_dir = "/home/claude/injury_task_model/results"
    pipeline.save_results(output_dir)
    
    print("\n" + "=" * 70)
    print("✓ 分析完成！")
    print("=" * 70)
    
    return pipeline, results


if __name__ == "__main__":
    pipeline, results = main()
