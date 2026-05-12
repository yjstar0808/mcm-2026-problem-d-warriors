"""
交易决策环境
为PPO智能体提供交互接口
"""

import numpy as np
from typing import Dict, Tuple
import sys
import os

# 添加模块路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.team_performance import TeamPerformanceModel
from models.win_rate import WinRatePredictor
from models.q_function import QFunctionCalculator


class InjuryTradeEnvironment:
    """
    伤病交易决策环境
    
    状态空间:
    - win_rate_before: 伤前胜率
    - team_perf_after_injury: 伤后Team Performance (不交易)
    - current_salary: 当前薪资
    - games_before_injury: 伤病发生时的比赛数
    
    动作空间:
    - delta_cost: 交易额外成本 [0, max_cost] (连续)
    
    奖励:
    - reward = Q_value (with trade)
    """
    
    def __init__(
        self,
        roster: list,
        weights: dict,
        injured_player_name: str,
        games_before_injury: int = 41,
        win_rate_before: float = 0.585,
        current_salary: float = 215.3,
        max_cost: float = 30.0,
        alpha: float = 0.5,
        beta: float = 0.5
    ):
        """
        初始化环境
        
        Args:
            roster: 球员阵容
            weights: 球员权重
            injured_player_name: 受伤球员
            games_before_injury: 伤病发生节点
            win_rate_before: 伤前胜率
            current_salary: 当前薪资
            max_cost: 最大交易成本
            alpha: Q函数利润权重
            beta: Q函数估值权重
        """
        self.roster = roster
        self.weights = weights
        self.injured_player_name = injured_player_name
        self.games_before_injury = games_before_injury
        self.win_rate_before = win_rate_before
        self.current_salary = current_salary
        self.max_cost = max_cost
        
        # 初始化模型
        self.team_perf_model = TeamPerformanceModel()
        self.win_rate_model = WinRatePredictor()
        self.q_calculator = QFunctionCalculator(
            alpha=alpha,
            beta=beta,
            base_win_rate=win_rate_before
        )
        
        # 分析伤病影响
        self.injury_impact = self.team_perf_model.analyze_injury_impact(
            roster,
            weights,
            injured_player_name
        )
        
        self.team_perf_no_trade = self.injury_impact['team_perf_after']
        
        # 预测不交易时的胜率
        self.win_rate_no_trade_result = self.win_rate_model.predict_season_win_rate(
            games_before_injury,
            win_rate_before,
            self.team_perf_no_trade
        )
        
        self.win_rate_no_trade = self.win_rate_no_trade_result['win_rate_season']
        
        # 计算不交易的Q值（作为基准）
        q_no_trade_eval = self.q_calculator.evaluate_trade_decision(
            self.win_rate_no_trade,
            self.win_rate_no_trade,
            trade_cost=0,
            current_salary=current_salary
        )
        
        self.q_no_trade = q_no_trade_eval['no_trade']['q_value']
        
        # 状态维度
        self.state_dim = 4
        
        # 当前状态
        self.current_state = None
        
        self._reset()
    
    def _reset(self):
        """重置环境"""
        self.current_state = np.array([
            self.win_rate_before,
            self.team_perf_no_trade,
            self.current_salary,
            float(self.games_before_injury)
        ])
        return self.current_state
    
    def _step(self, action: float) -> Tuple[float, np.ndarray, bool]:
        """
        执行动作
        
        Args:
            action: 交易成本 (ΔCost)
        
        Returns:
            (reward, next_state, done)
        """
        # 确保动作在有效范围内
        action = np.clip(action, 0.0, self.max_cost)
        
        # 模拟交易：假设每$1M可以买到V=5的球员能力
        # 这是一个简化假设，实际应该有更复杂的球员市场模型
        new_player_v = 50 + action * 2.0  # 基础50，每$1M增加2点
        new_player_v = min(new_player_v, 80)  # 上限80
        
        # 计算交易后的Team Performance
        trade_result = self.team_perf_model.simulate_trade_impact(
            self.injury_impact['adjusted_roster'],
            self.weights,
            new_player_v=new_player_v,
            new_player_minutes=25.0,
            new_player_weight=1.0
        )
        
        team_perf_with_trade = trade_result['team_perf_after_trade']
        
        # 预测交易后的胜率
        win_rate_with_trade_result = self.win_rate_model.predict_season_win_rate(
            self.games_before_injury,
            self.win_rate_before,
            team_perf_with_trade
        )
        
        win_rate_with_trade = win_rate_with_trade_result['win_rate_season']
        
        # 计算交易后的Q值
        q_eval = self.q_calculator.evaluate_trade_decision(
            self.win_rate_no_trade,
            win_rate_with_trade,
            trade_cost=action,
            current_salary=self.current_salary
        )
        
        q_with_trade = q_eval['with_trade']['q_value']
        
        # 奖励 = Q值
        reward = q_with_trade
        
        # 下一个状态（单步决策，状态不变）
        next_state = self.current_state
        
        # 完成标志（单步决策，总是完成）
        done = True
        
        return reward, next_state, done
    
    def __call__(self, mode: str, action: float = None):
        """
        环境调用接口
        
        Args:
            mode: 'reset' 或 'step'
            action: 动作值（仅在step模式）
        
        Returns:
            reset模式: state
            step模式: (reward, next_state, done)
        """
        if mode == 'reset':
            return self._reset()
        elif mode == 'step':
            return self._step(action)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def get_optimal_action_grid_search(self, n_samples: int = 100) -> Dict:
        """
        网格搜索最优动作（作为PPO的对比基准）
        
        Args:
            n_samples: 采样点数
        
        Returns:
            最优动作信息
        """
        costs = np.linspace(0, self.max_cost, n_samples)
        rewards = []
        
        for cost in costs:
            reward, _, _ = self._step(cost)
            rewards.append(reward)
        
        best_idx = np.argmax(rewards)
        best_cost = costs[best_idx]
        best_reward = rewards[best_idx]
        
        return {
            'optimal_cost': best_cost,
            'optimal_reward': best_reward,
            'all_costs': costs,
            'all_rewards': rewards
        }
    
    def get_info(self) -> Dict:
        """获取环境信息"""
        return {
            'injured_player': self.injured_player_name,
            'games_before_injury': self.games_before_injury,
            'win_rate_before': self.win_rate_before,
            'team_perf_before': self.injury_impact['team_perf_before'],
            'team_perf_after': self.team_perf_no_trade,
            'win_rate_no_trade': self.win_rate_no_trade,
            'q_no_trade': self.q_no_trade,
            'delta_perf_pct': self.injury_impact['delta_perf_pct'],
            'expected_wins_no_trade': self.win_rate_no_trade_result['expected_wins_season']
        }


if __name__ == "__main__":
    # 测试环境
    import sys
    sys.path.append('/home/claude/injury_task_model')
    
    from data.data_loader import GoldenStateDataLoader
    
    print("=" * 70)
    print("交易决策环境测试")
    print("=" * 70)
    
    # 加载数据
    loader = GoldenStateDataLoader(
        pca_file='/mnt/user-data/uploads/nba_2023_24_all_players_pca.csv',
        salary_file='/mnt/user-data/uploads/espn_nba_salaries_2023_24.csv',
        forbes_file='/mnt/user-data/uploads/gsw_forbes_2016_2025_with_costs__1_.xlsx'
    )
    
    roster = loader.get_player_roster()
    weights = loader.assign_player_weights()
    key_player = loader.get_key_player()
    
    # 创建环境
    env = InjuryTradeEnvironment(
        roster=roster,
        weights=weights,
        injured_player_name=key_player['name'],
        games_before_injury=41,
        win_rate_before=0.585,
        current_salary=215.3,
        max_cost=30.0,
        alpha=0.5,
        beta=0.5
    )
    
    # 测试环境信息
    info = env.get_info()
    print(f"\n环境信息:")
    print(f"  受伤球员: {info['injured_player']}")
    print(f"  伤病节点: 第{info['games_before_injury']}场")
    print(f"  伤前胜率: {info['win_rate_before']:.3f}")
    print(f"  伤前Team Perf: {info['team_perf_before']:.2f}")
    print(f"  伤后Team Perf: {info['team_perf_after']:.2f}")
    print(f"  性能下降: {info['delta_perf_pct']:.2f}%")
    print(f"  不交易胜率: {info['win_rate_no_trade']:.3f}")
    print(f"  不交易预期胜场: {info['expected_wins_no_trade']:.1f}胜")
    print(f"  不交易Q值: {info['q_no_trade']:.2f}")
    
    # 测试单步执行
    print(f"\n测试交易决策:")
    state = env('reset')
    print(f"  初始状态: {state}")
    
    test_cost = 10.0
    reward, next_state, done = env('step', test_cost)
    print(f"  测试成本: ${test_cost:.2f}M")
    print(f"  获得奖励 (Q值): {reward:.2f}")
    print(f"  完成标志: {done}")
    
    # 网格搜索最优解
    print(f"\n网格搜索最优交易成本...")
    optimal = env.get_optimal_action_grid_search(n_samples=50)
    print(f"  最优成本: ${optimal['optimal_cost']:.2f}M")
    print(f"  最优Q值: {optimal['optimal_reward']:.2f}")
    print(f"  Q值提升: {optimal['optimal_reward'] - info['q_no_trade']:.2f}")
    
    print("\n✓ 环境测试完成")
