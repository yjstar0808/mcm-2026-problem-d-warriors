"""
Win Rate 预测模型
基于Team Performance预测球队胜率
"""

import numpy as np
from typing import Dict


class WinRatePredictor:
    """
    胜率预测模型
    
    模型: Win_Rate = β₀ + β₁ × Team_Performance
    
    简化假设:
    - β₀ = 0.30 (基准截距)
    - β₁ = 0.006 (Team Performance系数)
    """
    
    def __init__(self, beta_0: float = 0.30, beta_1: float = 0.006):
        """
        初始化胜率预测模型
        
        Args:
            beta_0: 回归截距
            beta_1: Team Performance的系数
        """
        self.beta_0 = beta_0
        self.beta_1 = beta_1
    
    def predict_win_rate(self, team_performance: float) -> float:
        """
        预测单一时期的胜率
        
        Args:
            team_performance: Team Performance分数
        
        Returns:
            预测的Win Rate (0-1之间)
        """
        win_rate = self.beta_0 + self.beta_1 * team_performance
        
        # 限制在[0, 1]范围内
        return np.clip(win_rate, 0.0, 1.0)
    
    def predict_season_win_rate(
        self,
        games_before_injury: int,
        win_rate_before: float,
        team_perf_after: float,
        total_games: int = 82
    ) -> Dict:
        """
        预测整个赛季的胜率
        
        考虑伤病时间节点，加权平均伤前和伤后的胜率
        
        Args:
            games_before_injury: 伤病发生前已进行的比赛数 (G)
            win_rate_before: 伤病前的实际胜率 (控制变量)
            team_perf_after: 伤病后的Team Performance
            total_games: 赛季总比赛数 (默认82场)
        
        Returns:
            胜率预测结果字典
        """
        # 计算剩余比赛数
        games_remaining = total_games - games_before_injury
        
        # 预测剩余赛季的胜率
        win_rate_remaining = self.predict_win_rate(team_perf_after)
        
        # 计算整个赛季的加权胜率
        win_rate_season = (
            games_before_injury * win_rate_before +
            games_remaining * win_rate_remaining
        ) / total_games
        
        # 计算预期胜场数
        expected_wins_before = games_before_injury * win_rate_before
        expected_wins_remaining = games_remaining * win_rate_remaining
        expected_wins_season = win_rate_season * total_games
        
        # 与全赛季保持伤前胜率的基准对比
        baseline_wins = total_games * win_rate_before
        wins_lost = baseline_wins - expected_wins_season
        
        return {
            'games_before_injury': games_before_injury,
            'games_remaining': games_remaining,
            'win_rate_before': win_rate_before,
            'win_rate_remaining': win_rate_remaining,
            'win_rate_season': win_rate_season,
            'expected_wins_season': expected_wins_season,
            'baseline_wins': baseline_wins,
            'wins_lost': wins_lost,
            'team_perf_after': team_perf_after
        }
    
    def compare_scenarios(
        self,
        games_before_injury: int,
        win_rate_before: float,
        team_perf_no_trade: float,
        team_perf_with_trade: float,
        total_games: int = 82
    ) -> Dict:
        """
        比较不交易 vs 交易两种情景下的胜率预测
        
        Args:
            games_before_injury: 伤病发生前的比赛数
            win_rate_before: 伤病前的胜率
            team_perf_no_trade: 不交易情况下的Team Performance
            team_perf_with_trade: 交易情况下的Team Performance
            total_games: 赛季总场次
        
        Returns:
            两种情景的对比结果
        """
        # 预测不交易情景
        no_trade_result = self.predict_season_win_rate(
            games_before_injury,
            win_rate_before,
            team_perf_no_trade,
            total_games
        )
        
        # 预测交易情景
        with_trade_result = self.predict_season_win_rate(
            games_before_injury,
            win_rate_before,
            team_perf_with_trade,
            total_games
        )
        
        # 计算交易带来的改善
        win_rate_improvement = (
            with_trade_result['win_rate_season'] -
            no_trade_result['win_rate_season']
        )
        
        wins_saved = (
            with_trade_result['expected_wins_season'] -
            no_trade_result['expected_wins_season']
        )
        
        return {
            'no_trade': no_trade_result,
            'with_trade': with_trade_result,
            'win_rate_improvement': win_rate_improvement,
            'wins_saved': wins_saved
        }
    
    def sensitivity_analysis(
        self,
        team_performance: float,
        beta_0_range: tuple = (0.25, 0.35),
        beta_1_range: tuple = (0.004, 0.008),
        n_samples: int = 5
    ) -> Dict:
        """
        敏感性分析：测试不同β参数下的胜率预测
        
        Args:
            team_performance: Team Performance分数
            beta_0_range: β₀的取值范围
            beta_1_range: β₁的取值范围
            n_samples: 每个参数的采样点数
        
        Returns:
            敏感性分析结果
        """
        results = []
        
        beta_0_values = np.linspace(beta_0_range[0], beta_0_range[1], n_samples)
        beta_1_values = np.linspace(beta_1_range[0], beta_1_range[1], n_samples)
        
        for beta_0 in beta_0_values:
            for beta_1 in beta_1_values:
                win_rate = beta_0 + beta_1 * team_performance
                win_rate = np.clip(win_rate, 0.0, 1.0)
                
                results.append({
                    'beta_0': beta_0,
                    'beta_1': beta_1,
                    'win_rate': win_rate
                })
        
        # 计算统计量
        win_rates = [r['win_rate'] for r in results]
        
        return {
            'results': results,
            'mean': np.mean(win_rates),
            'std': np.std(win_rates),
            'min': np.min(win_rates),
            'max': np.max(win_rates),
            'range': np.max(win_rates) - np.min(win_rates)
        }


if __name__ == "__main__":
    # 测试Win Rate预测模型
    
    predictor = WinRatePredictor(beta_0=0.30, beta_1=0.006)
    
    print("=" * 60)
    print("Win Rate 预测模型测试")
    print("=" * 60)
    
    # 测试单一胜率预测
    team_perf = 45.2
    win_rate = predictor.predict_win_rate(team_perf)
    print(f"\nTeam Performance = {team_perf:.2f}")
    print(f"预测 Win Rate = {win_rate:.3f} ({win_rate*100:.1f}%)")
    
    # 测试赛季胜率预测
    print("\n" + "=" * 60)
    print("Curry伤病情景分析 (G=41, WR_before=0.585)")
    print("=" * 60)
    
    season_result = predictor.predict_season_win_rate(
        games_before_injury=41,
        win_rate_before=0.585,
        team_perf_after=32.8  # Curry伤后的Team Performance
    )
    
    print(f"\n伤病前已进行: {season_result['games_before_injury']}场")
    print(f"剩余比赛: {season_result['games_remaining']}场")
    print(f"伤前胜率: {season_result['win_rate_before']:.3f}")
    print(f"预测剩余胜率: {season_result['win_rate_remaining']:.3f}")
    print(f"全赛季胜率: {season_result['win_rate_season']:.3f}")
    print(f"预期总胜场: {season_result['expected_wins_season']:.1f}胜")
    print(f"基准胜场 (保持0.585): {season_result['baseline_wins']:.1f}胜")
    print(f"损失胜场: {season_result['wins_lost']:.1f}场")
    
    # 测试交易对比
    print("\n" + "=" * 60)
    print("交易决策对比")
    print("=" * 60)
    
    comparison = predictor.compare_scenarios(
        games_before_injury=41,
        win_rate_before=0.585,
        team_perf_no_trade=32.8,   # 不交易
        team_perf_with_trade=39.1  # 交易引进V=60球员
    )
    
    print(f"\n不交易:")
    print(f"  全赛季胜率: {comparison['no_trade']['win_rate_season']:.3f}")
    print(f"  预期胜场: {comparison['no_trade']['expected_wins_season']:.1f}胜")
    
    print(f"\n交易引进新球员:")
    print(f"  全赛季胜率: {comparison['with_trade']['win_rate_season']:.3f}")
    print(f"  预期胜场: {comparison['with_trade']['expected_wins_season']:.1f}胜")
    
    print(f"\n交易收益:")
    print(f"  胜率提升: {comparison['win_rate_improvement']:.3f}")
    print(f"  挽救胜场: {comparison['wins_saved']:.1f}场")
