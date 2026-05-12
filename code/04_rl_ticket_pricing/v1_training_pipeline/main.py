"""
NBA门票动态定价 - 主运行脚本
Main Script for NBA Ticket Dynamic Pricing using Reinforcement Learning

运行方式:
    python main.py

作者: [Your Name]
日期: 2025年1月
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# 设置随机种子
np.random.seed(42)

# 导入项目模块
from data_preprocessing import load_and_process_data, create_state_features, print_data_summary
from environment import NBATicketPricingEnv, DemandModelParams, demand_function, calculate_revenue
from dqn_agent import DQNAgent
from train import (
    train_dqn, evaluate_policy, compare_strategies,
    plot_training_history, plot_policy_visualization, run_single_season
)


def main():
    """
    主函数
    """
    
    print("=" * 70)
    print("NBA门票动态定价 - 深度强化学习模型")
    print("Dynamic Ticket Pricing for NBA using Deep Reinforcement Learning")
    print("=" * 70)
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # ============================================================
    # 第1步: 数据加载与预处理
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第1步: 数据加载与预处理")
    print("=" * 50)
    
    data_path = "/mnt/user-data/uploads/gsw_2023_24_game_by_game.xlsx"
    
    if os.path.exists(data_path):
        print(f"加载数据: {data_path}")
        game_info = load_and_process_data(data_path)
        states, feature_names = create_state_features(game_info)
        print_data_summary(game_info)
    else:
        print(f"警告: 数据文件不存在，使用模拟数据")
        game_info = None
        n_games = 41
        states = np.zeros((n_games, 5))
        for i in range(n_games):
            states[i] = [
                0.4 + 0.2 * (i / n_games),
                np.random.choice([0, 0.03, 0.06, 0.10]),
                (i + 1) / n_games,
                np.random.choice([0, 1]),
                np.random.choice([0, 1], p=[0.15, 0.85])
            ]
        feature_names = ['win_rate', 'opponent_heat', 'game_progress', 'is_weekend', 'curry_playing']
    
    print(f"\n状态特征矩阵: {states.shape}")
    print(f"特征: {feature_names}")
    
    # ============================================================
    # 第2步: 创建环境
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第2步: 创建强化学习环境")
    print("=" * 50)
    
    # 定价档位
    price_levels = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600]
    
    env = NBATicketPricingEnv(states, price_levels=price_levels)
    
    print(f"球馆容量: {env.params.CAPACITY:,}")
    print(f"票价档位: {price_levels}")
    print(f"状态维度: {env.observation_space.shape}")
    print(f"动作数量: {env.action_space.n}")
    
    # 打印需求模型参数
    print("\n需求模型参数:")
    print(f"  A_0 (基础需求系数): {env.params.A_0}")
    print(f"  β_win (胜率系数): {env.params.BETA_WIN}")
    print(f"  β_opp (对手热度系数): {env.params.BETA_OPPONENT}")
    print(f"  β_price (价格弹性): {env.params.BETA_PRICE}")
    print(f"  β_weekend (周末效应): {env.params.BETA_WEEKEND}")
    print(f"  β_curry (库里效应): {env.params.BETA_CURRY}")
    
    # ============================================================
    # 第3步: 创建DQN智能体
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第3步: 创建DQN智能体")
    print("=" * 50)
    
    agent = DQNAgent(
        state_dim=5,
        action_dim=len(price_levels),
        learning_rate=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=50000,
        batch_size=64,
        target_update_freq=10,
        hidden_dims=[128, 128, 64]
    )
    
    print(f"计算设备: {agent.device}")
    print(f"学习率: {1e-3}")
    print(f"折扣因子: {agent.gamma}")
    print(f"探索率: {agent.epsilon} → {agent.epsilon_end}")
    print(f"批量大小: {agent.batch_size}")
    print(f"网络结构: 5 → 128 → 128 → 64 → {len(price_levels)}")
    
    # ============================================================
    # 第4步: 训练
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第4步: 训练DQN智能体")
    print("=" * 50)
    
    n_episodes = 5000
    print(f"训练轮数: {n_episodes}")
    
    history = train_dqn(
        env, agent,
        n_episodes=n_episodes,
        update_freq=1,
        verbose=True,
        save_path="/home/claude/nba_rl_project/best_model.pth"
    )
    
    # 保存训练曲线
    plot_training_history(history, "/home/claude/nba_rl_project/training_curves.png")
    
    # ============================================================
    # 第5步: 评估
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第5步: 策略评估")
    print("=" * 50)
    
    eval_results = evaluate_policy(env, agent, n_episodes=100, verbose=True)
    
    # ============================================================
    # 第6步: 策略比较
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第6步: 策略比较")
    print("=" * 50)
    
    strategies = compare_strategies(env, agent, n_episodes=100)
    
    print("\n" + "=" * 70)
    print("策略比较结果")
    print("=" * 70)
    print(f"{'策略':<20} {'赛季收入':<15} {'平均票价':<12} {'上座率':<12}")
    print("-" * 70)
    
    for name, result in sorted(strategies.items(), key=lambda x: x[1]['revenue'], reverse=True):
        print(f"{name:<20} ${result['revenue']/1e6:<14.2f}M ${result['avg_price']:<11.0f} {result['attendance']*100:<11.1f}%")
    
    # 计算DQN相对于固定$250的提升
    dqn_revenue = strategies['DQN']['revenue']
    fixed_250_revenue = strategies['Fixed $250']['revenue']
    improvement = (dqn_revenue - fixed_250_revenue) / fixed_250_revenue * 100
    
    print(f"\nDQN策略相对于固定$250的收入提升: {improvement:.1f}%")
    
    # ============================================================
    # 第7步: 详细赛季分析
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第7步: 详细赛季分析")
    print("=" * 50)
    
    season = run_single_season(env, agent, verbose=True)
    
    # ============================================================
    # 第8步: 可视化
    # ============================================================
    
    print("\n" + "=" * 50)
    print("第8步: 生成可视化")
    print("=" * 50)
    
    if game_info is not None:
        plot_policy_visualization(
            env, agent, states, game_info,
            "/home/claude/nba_rl_project/policy_visualization.png"
        )
    
    # 创建额外的分析图表
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 策略比较柱状图
    ax1 = axes[0]
    strategy_names = list(strategies.keys())
    revenues = [strategies[s]['revenue']/1e6 for s in strategy_names]
    colors = ['green' if 'DQN' in s else 'steelblue' if 'Fixed' in s else 'gray' for s in strategy_names]
    bars = ax1.bar(strategy_names, revenues, color=colors, alpha=0.8)
    ax1.set_ylabel('Season Revenue ($M)')
    ax1.set_title('Strategy Comparison')
    ax1.tick_params(axis='x', rotation=45)
    
    # 在柱子上添加数值
    for bar, rev in zip(bars, revenues):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'${rev:.1f}M', ha='center', va='bottom', fontsize=9)
    
    # 训练收敛曲线
    ax2 = axes[1]
    revenues_history = np.array(history['episode_revenues']) / 1e6
    window = 100
    smoothed = np.convolve(revenues_history, np.ones(window)/window, mode='valid')
    ax2.plot(smoothed, 'b-', linewidth=2)
    ax2.axhline(y=dqn_revenue/1e6, color='g', linestyle='--', label=f'Final: ${dqn_revenue/1e6:.1f}M')
    ax2.axhline(y=fixed_250_revenue/1e6, color='r', linestyle='--', label=f'Fixed $250: ${fixed_250_revenue/1e6:.1f}M')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Season Revenue ($M)')
    ax2.set_title('Training Convergence')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/nba_rl_project/strategy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("可视化已保存:")
    print("  - training_curves.png")
    print("  - policy_visualization.png")
    print("  - strategy_comparison.png")
    
    # ============================================================
    # 完成
    # ============================================================
    
    print("\n" + "=" * 70)
    print("训练和评估完成！")
    print("=" * 70)
    
    print("\n生成的文件:")
    for f in os.listdir("/home/claude/nba_rl_project/"):
        print(f"  - {f}")
    
    # 返回结果供文档生成使用
    return {
        'history': history,
        'eval_results': eval_results,
        'strategies': strategies,
        'season': season,
        'game_info': game_info,
        'states': states,
        'agent': agent,
        'env': env
    }


if __name__ == "__main__":
    results = main()
