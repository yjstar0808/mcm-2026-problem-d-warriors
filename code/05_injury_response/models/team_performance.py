"""
Team Performance 模型
计算球队整体表现，考虑球员能力、上场时间和角色权重
"""

import numpy as np
from typing import Dict, List, Tuple


class TeamPerformanceModel:
    """
    球队表现模型
    
    公式: Team_Performance = Σᵢ wᵢ × Vᵢ × (Minsᵢ / 240)
    
    其中:
    - wᵢ: 球员i的权重 (基于角色: 1.5核心/1.0首发/0.7轮换/0.4替补)
    - Vᵢ: 球员i的V_performance评分
    - Minsᵢ: 球员i的场均上场时间
    - 240: 单场比赛总时间 (48分钟 × 5人)
    """
    
    def __init__(self, total_game_minutes: float = 240.0):
        """
        初始化模型
        
        Args:
            total_game_minutes: 单场比赛总上场时间 (默认240分钟)
        """
        self.total_game_minutes = total_game_minutes
    
    def calculate_team_performance(
        self,
        roster: List[Dict],
        weights: Dict[str, float]
    ) -> float:
        """
        计算球队整体表现
        
        Args:
            roster: 球员列表，每个球员包含 name, v_performance, minutes_avg
            weights: 球员权重字典 {player_name: weight}
        
        Returns:
            Team Performance 分数
        """
        team_perf = 0.0
        
        for player in roster:
            name = player['name']
            v = player['v_performance']
            mins = player['minutes_avg']
            w = weights.get(name, 0.4)  # 默认替补权重
            
            contribution = w * v * (mins / self.total_game_minutes)
            team_perf += contribution
        
        return team_perf
    
    def calculate_player_contribution(
        self,
        player_name: str,
        v_performance: float,
        minutes_avg: float,
        weight: float
    ) -> float:
        """
        计算单个球员对Team Performance的贡献
        
        Args:
            player_name: 球员名字
            v_performance: 球员V评分
            minutes_avg: 场均上场时间
            weight: 球员权重
        
        Returns:
            球员贡献值
        """
        return weight * v_performance * (minutes_avg / self.total_game_minutes)
    
    def redistribute_minutes(
        self,
        roster: List[Dict],
        injured_player_name: str,
        method: str = 'proportional'
    ) -> List[Dict]:
        """
        重新分配受伤球员的上场时间给其他球员
        
        Args:
            roster: 原始球员阵容
            injured_player_name: 受伤球员名字
            method: 分配方法
                - 'proportional': 按原有时间比例分配 (推荐)
                - 'ability': 按球员能力优先分配
        
        Returns:
            调整后的球员阵容
        """
        # 找到受伤球员
        injured_player = None
        remaining_players = []
        
        for player in roster:
            if player['name'] == injured_player_name:
                injured_player = player
            else:
                remaining_players.append(player.copy())
        
        if injured_player is None:
            raise ValueError(f"未找到球员: {injured_player_name}")
        
        injured_minutes = injured_player['minutes_avg']
        
        if method == 'proportional':
            # 方法A: 按原有时间比例分配
            total_remaining_mins = sum(p['minutes_avg'] for p in remaining_players)
            
            for player in remaining_players:
                additional_mins = injured_minutes * (
                    player['minutes_avg'] / total_remaining_mins
                )
                player['minutes_avg'] += additional_mins
                
                # 限制最大上场时间不超过40分钟
                player['minutes_avg'] = min(player['minutes_avg'], 40.0)
        
        elif method == 'ability':
            # 方法B: 按球员能力优先分配
            # 按V_performance排序
            sorted_players = sorted(
                remaining_players,
                key=lambda p: p['v_performance'],
                reverse=True
            )
            
            remaining_mins_to_distribute = injured_minutes
            
            for player in sorted_players:
                if remaining_mins_to_distribute <= 0:
                    break
                
                # 计算该球员可增加的时间 (上限40分钟)
                max_increase = 40.0 - player['minutes_avg']
                actual_increase = min(max_increase, remaining_mins_to_distribute)
                
                player['minutes_avg'] += actual_increase
                remaining_mins_to_distribute -= actual_increase
        
        else:
            raise ValueError(f"未知的分配方法: {method}")
        
        return remaining_players
    
    def analyze_injury_impact(
        self,
        roster: List[Dict],
        weights: Dict[str, float],
        injured_player_name: str,
        redistribution_method: str = 'proportional'
    ) -> Dict:
        """
        分析球员伤病对球队表现的完整影响
        
        Args:
            roster: 原始球员阵容
            weights: 球员权重
            injured_player_name: 受伤球员
            redistribution_method: 时间重分配方法
        
        Returns:
            影响分析结果字典
        """
        # 计算伤前Team Performance
        team_perf_before = self.calculate_team_performance(roster, weights)
        
        # 找到受伤球员信息
        injured_player = next(
            (p for p in roster if p['name'] == injured_player_name),
            None
        )
        
        if injured_player is None:
            raise ValueError(f"未找到球员: {injured_player_name}")
        
        # 计算受伤球员的贡献
        injured_contribution = self.calculate_player_contribution(
            injured_player['name'],
            injured_player['v_performance'],
            injured_player['minutes_avg'],
            weights[injured_player['name']]
        )
        
        # 重新分配上场时间
        adjusted_roster = self.redistribute_minutes(
            roster,
            injured_player_name,
            method=redistribution_method
        )
        
        # 计算伤后Team Performance
        team_perf_after = self.calculate_team_performance(
            adjusted_roster,
            weights
        )
        
        # 计算影响
        delta_perf = team_perf_after - team_perf_before
        delta_perf_pct = (delta_perf / team_perf_before) * 100
        
        return {
            'team_perf_before': team_perf_before,
            'team_perf_after': team_perf_after,
            'delta_perf': delta_perf,
            'delta_perf_pct': delta_perf_pct,
            'injured_player': injured_player,
            'injured_contribution': injured_contribution,
            'adjusted_roster': adjusted_roster,
            'redistribution_method': redistribution_method
        }
    
    def simulate_trade_impact(
        self,
        injured_roster: List[Dict],
        weights: Dict[str, float],
        new_player_v: float,
        new_player_minutes: float = 25.0,
        new_player_weight: float = 1.0
    ) -> Dict:
        """
        模拟交易引进新球员后的Team Performance变化
        
        Args:
            injured_roster: 伤病后的球员阵容 (已重新分配时间)
            weights: 球员权重
            new_player_v: 新球员的V_performance
            new_player_minutes: 新球员的上场时间
            new_player_weight: 新球员的权重
        
        Returns:
            交易影响分析
        """
        # 计算交易前的Team Performance
        team_perf_before_trade = self.calculate_team_performance(
            injured_roster,
            weights
        )
        
        # 添加新球员
        new_roster = injured_roster.copy()
        new_player = {
            'name': 'New_Player_Trade',
            'v_performance': new_player_v,
            'minutes_avg': new_player_minutes,
            'salary': 0  # 成本在Q函数中单独计算
        }
        new_roster.append(new_player)
        
        # 更新权重
        new_weights = weights.copy()
        new_weights['New_Player_Trade'] = new_player_weight
        
        # 计算交易后的Team Performance
        team_perf_after_trade = self.calculate_team_performance(
            new_roster,
            new_weights
        )
        
        delta_perf = team_perf_after_trade - team_perf_before_trade
        delta_perf_pct = (delta_perf / team_perf_before_trade) * 100
        
        return {
            'team_perf_before_trade': team_perf_before_trade,
            'team_perf_after_trade': team_perf_after_trade,
            'delta_perf': delta_perf,
            'delta_perf_pct': delta_perf_pct,
            'new_player': new_player,
            'updated_roster': new_roster
        }


if __name__ == "__main__":
    # 测试Team Performance模型
    
    # 模拟勇士队阵容
    roster = [
        {'name': 'Stephen Curry', 'v_performance': 48.87, 'minutes_avg': 32.7},
        {'name': 'Draymond Green', 'v_performance': 54.44, 'minutes_avg': 27.1},
        {'name': 'Jonathan Kuminga', 'v_performance': 46.57, 'minutes_avg': 26.3},
        {'name': 'Andrew Wiggins', 'v_performance': 40.55, 'minutes_avg': 27.0},
        {'name': 'Klay Thompson', 'v_performance': 35.96, 'minutes_avg': 29.7},
    ]
    
    weights = {
        'Stephen Curry': 1.5,
        'Draymond Green': 1.0,
        'Jonathan Kuminga': 1.0,
        'Andrew Wiggins': 1.0,
        'Klay Thompson': 0.7,
    }
    
    model = TeamPerformanceModel()
    
    print("=" * 60)
    print("Team Performance 模型测试")
    print("=" * 60)
    
    # 计算伤前表现
    team_perf_before = model.calculate_team_performance(roster, weights)
    print(f"\n伤前 Team Performance: {team_perf_before:.2f}")
    
    # 分析Curry伤病影响
    injury_impact = model.analyze_injury_impact(
        roster,
        weights,
        'Stephen Curry',
        redistribution_method='proportional'
    )
    
    print(f"\nCurry伤病影响分析:")
    print(f"  伤前: {injury_impact['team_perf_before']:.2f}")
    print(f"  伤后: {injury_impact['team_perf_after']:.2f}")
    print(f"  变化: {injury_impact['delta_perf']:.2f} ({injury_impact['delta_perf_pct']:.2f}%)")
