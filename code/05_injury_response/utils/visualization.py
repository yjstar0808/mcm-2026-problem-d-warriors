"""
可视化工具
生成分析结果的图表
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

sns.set_style("whitegrid")
sns.set_palette("husl")


class InjuryVisualization:
    """伤病分析可视化类"""
    
    def __init__(self, results: Dict, output_dir: str = "/home/claude/injury_task_model/results"):
        """
        初始化可视化
        
        Args:
            results: 分析结果字典
            output_dir: 输出目录
        """
        self.results = results
        self.output_dir = output_dir
    
    def plot_team_performance_comparison(self, save: bool = True):
        """绘制Team Performance对比图"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        impact = self.results['injury_impact']
        
        categories = ['Before Injury', 'After Injury\n(No Trade)']
        values = [
            impact['team_perf_before'],
            impact['team_perf_after']
        ]
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold'
            )
        
        # 添加变化百分比
        delta_pct = impact['delta_perf_pct']
        ax.text(
            0.5, max(values) * 0.5,
            f'{delta_pct:.1f}%',
            ha='center', fontsize=20, fontweight='bold',
            color='red', transform=ax.transData
        )
        
        ax.set_ylabel('Team Performance', fontsize=12, fontweight='bold')
        ax.set_title('Team Performance Comparison', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/team_performance_comparison.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_win_rate_projection(self, save: bool = True):
        """绘制胜率变化趋势图"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        wr_result = self.results['win_rate_no_trade']
        G = wr_result['games_before_injury']
        WR_before = wr_result['win_rate_before']
        WR_remaining = wr_result['win_rate_remaining']
        
        # x轴：比赛场次
        games = np.arange(1, 83)
        
        # 伤前胜率（恒定）
        wr_before_line = np.full(G, WR_before)
        
        # 伤后胜率
        wr_after_line = np.full(82 - G, WR_remaining)
        
        # 绘制
        ax.plot(games[:G], wr_before_line, 'g-', linewidth=3, label=f'Before Injury (WR={WR_before:.3f})')
        ax.plot(games[G:], wr_after_line, 'r--', linewidth=3, label=f'After Injury (WR={WR_remaining:.3f})')
        
        # 标记伤病时间点
        ax.axvline(x=G, color='black', linestyle=':', linewidth=2, label=f'Injury (Game {G})')
        
        # 填充区域
        ax.fill_between(games[:G], 0, wr_before_line, alpha=0.2, color='green')
        ax.fill_between(games[G:], 0, wr_after_line, alpha=0.2, color='red')
        
        ax.set_xlabel('Game Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Win Rate', fontsize=12, fontweight='bold')
        ax.set_title('Season Win Rate Projection', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3)
        
        # 设置y轴范围
        ax.set_ylim(0.4, 0.65)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/win_rate_projection.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_cost_vs_q_value(self, save: bool = True):
        """绘制交易成本 vs Q值曲线"""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        grid_result = self.results['optimal_grid']
        costs = grid_result['all_costs']
        q_values = grid_result['all_rewards']
        optimal_cost = grid_result['optimal_cost']
        optimal_q = grid_result['optimal_reward']
        
        # 绘制曲线
        ax.plot(costs, q_values, 'b-', linewidth=2, label='Q-Value Curve')
        
        # 标记最优点
        ax.scatter([optimal_cost], [optimal_q], color='red', s=200, zorder=5, label=f'Optimal (${optimal_cost:.2f}M)')
        
        # 标记不交易的Q值
        q_no_trade = self.results['win_rate_no_trade']  # 需要从环境获取
        # 简化：假设costs[0]=0时的Q值为不交易Q值
        ax.axhline(y=q_values[0], color='green', linestyle='--', linewidth=2, label=f'No Trade Q={q_values[0]:.2f}')
        
        ax.set_xlabel('Trade Cost ($M)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Q-Value', fontsize=12, fontweight='bold')
        ax.set_title('Trade Cost vs Q-Value', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/cost_vs_q_value.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_sensitivity_alpha_beta(self, save: bool = True):
        """绘制α/β权重敏感性分析"""
        if 'sensitivity' not in self.results:
            print("未找到敏感性分析结果")
            return None
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        sensitivity = self.results['sensitivity']
        alphas = [s['alpha'] for s in sensitivity]
        optimal_costs = [s['optimal_cost'] for s in sensitivity]
        optimal_qs = [s['optimal_q'] for s in sensitivity]
        
        # 左图：α vs 最优成本
        ax1.plot(alphas, optimal_costs, 'o-', linewidth=2, markersize=10, color='#3498db')
        ax1.set_xlabel('α (Profit Weight)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Optimal Trade Cost ($M)', fontsize=12, fontweight='bold')
        ax1.set_title('α vs Optimal Cost', fontsize=14, fontweight='bold')
        ax1.grid(alpha=0.3)
        
        # 右图：α vs 最优Q值
        ax2.plot(alphas, optimal_qs, 's-', linewidth=2, markersize=10, color='#e74c3c')
        ax2.set_xlabel('α (Profit Weight)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Optimal Q-Value', fontsize=12, fontweight='bold')
        ax2.set_title('α vs Optimal Q', fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/sensitivity_alpha_beta.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_ppo_training_curve(self, save: bool = True):
        """绘制PPO训练曲线"""
        if 'ppo_agent' not in self.results:
            print("未找到PPO训练结果")
            return None
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        agent = self.results['ppo_agent']
        stats = agent.training_stats
        
        episodes = stats['episodes']
        rewards = stats['rewards']
        costs = stats['costs']
        
        # 左图：奖励曲线
        ax1.plot(episodes, rewards, linewidth=1, alpha=0.6, color='blue')
        # 添加移动平均
        window = min(20, len(rewards) // 5)
        if window > 1:
            rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(episodes[:len(rewards_smooth)], rewards_smooth, linewidth=2, color='red', label='Moving Avg')
        
        ax1.set_xlabel('Episode', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Reward (Q-Value)', fontsize=12, fontweight='bold')
        ax1.set_title('PPO Training Rewards', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # 右图：成本曲线
        ax2.plot(episodes, costs, linewidth=1, alpha=0.6, color='green')
        # 添加移动平均
        if window > 1:
            costs_smooth = np.convolve(costs, np.ones(window)/window, mode='valid')
            ax2.plot(episodes[:len(costs_smooth)], costs_smooth, linewidth=2, color='orange', label='Moving Avg')
        
        ax2.set_xlabel('Episode', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Trade Cost ($M)', fontsize=12, fontweight='bold')
        ax2.set_title('PPO Training Costs', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/ppo_training_curve.png', dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_all_plots(self):
        """生成所有图表"""
        print("生成可视化图表...")
        
        self.plot_team_performance_comparison()
        print("  ✓ Team Performance对比图")
        
        self.plot_win_rate_projection()
        print("  ✓ 胜率变化趋势图")
        
        self.plot_cost_vs_q_value()
        print("  ✓ 成本-Q值曲线")
        
        self.plot_sensitivity_alpha_beta()
        print("  ✓ α/β敏感性分析")
        
        self.plot_ppo_training_curve()
        print("  ✓ PPO训练曲线")
        
        print(f"\n所有图表已保存到: {self.output_dir}/")


if __name__ == "__main__":
    # 测试可视化（需要先运行main.py生成结果）
    import sys
    import os
    
    # 这里仅作为示例，实际使用时需要从main.py获取results
    print("可视化工具已就绪")
    print("使用方法：")
    print("  from utils.visualization import InjuryVisualization")
    print("  viz = InjuryVisualization(results)")
    print("  viz.generate_all_plots()")
