"""
NBA门票动态定价 - 训练模块
Training Module for NBA Ticket Dynamic Pricing

本模块负责训练DQN智能体
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from environment import NBATicketPricingEnv, DemandModelParams
from dqn_agent import DQNAgent
from data_preprocessing import load_and_process_data, create_state_features


def train_dqn(
    env,
    agent,
    n_episodes=5000,
    update_freq=1,
    verbose=True,
    save_path=None
):
    """
    训练DQN智能体
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : DQNAgent
        智能体
    n_episodes : int
        训练轮数
    update_freq : int
        每多少步更新一次网络
    verbose : bool
        是否打印训练信息
    save_path : str
        模型保存路径
    
    Returns:
    --------
    dict : 训练历史
    """
    
    # 训练历史
    history = {
        'episode_rewards': [],
        'episode_revenues': [],
        'avg_prices': [],
        'attendance_rates': [],
        'epsilons': [],
        'losses': []
    }
    
    best_revenue = 0
    
    # 进度条
    pbar = tqdm(range(n_episodes), desc="Training") if verbose else range(n_episodes)
    
    for episode in pbar:
        state, info = env.reset()
        episode_reward = 0
        step = 0
        
        while True:
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 存储经验
            agent.store_transition(state, action, next_state, reward, float(done))
            
            # 更新网络
            if step % update_freq == 0:
                loss = agent.update()
                if loss is not None:
                    history['losses'].append(loss)
            
            episode_reward += reward
            state = next_state
            step += 1
            
            if done:
                break
        
        # 获取赛季总结
        summary = env.get_season_summary()
        
        # 记录历史
        history['episode_rewards'].append(episode_reward)
        history['episode_revenues'].append(summary['total_revenue'])
        history['avg_prices'].append(summary['avg_price'])
        history['attendance_rates'].append(summary['attendance_rate'])
        history['epsilons'].append(agent.epsilon)
        
        # 结束episode
        agent.end_episode()
        
        # 保存最佳模型
        if summary['total_revenue'] > best_revenue:
            best_revenue = summary['total_revenue']
            if save_path:
                agent.save(save_path)
        
        # 更新进度条
        if verbose and episode % 100 == 0:
            avg_reward = np.mean(history['episode_rewards'][-100:])
            avg_revenue = np.mean(history['episode_revenues'][-100:])
            pbar.set_postfix({
                'Avg Reward': f'{avg_reward:.2f}',
                'Avg Revenue': f'${avg_revenue/1e6:.2f}M',
                'ε': f'{agent.epsilon:.3f}'
            })
    
    return history


def evaluate_policy(env, agent, n_episodes=100, verbose=True):
    """
    评估策略
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : DQNAgent
        智能体
    n_episodes : int
        评估轮数
    verbose : bool
        是否打印信息
    
    Returns:
    --------
    dict : 评估结果
    """
    
    results = {
        'revenues': [],
        'avg_prices': [],
        'attendance_rates': [],
        'sellout_rates': [],
        'price_distributions': []
    }
    
    for episode in range(n_episodes):
        state, info = env.reset()
        
        while True:
            # 使用贪婪策略（无探索）
            action = agent.select_action(state, evaluate=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state
            
            if terminated or truncated:
                break
        
        summary = env.get_season_summary()
        results['revenues'].append(summary['total_revenue'])
        results['avg_prices'].append(summary['avg_price'])
        results['attendance_rates'].append(summary['attendance_rate'])
        results['sellout_rates'].append(summary['sellout_games'] / 41)
        results['price_distributions'].append(summary['prices'])
    
    if verbose:
        print("\n" + "=" * 60)
        print("策略评估结果")
        print("=" * 60)
        print(f"平均赛季总收入: ${np.mean(results['revenues'])/1e6:.2f}M ± ${np.std(results['revenues'])/1e6:.2f}M")
        print(f"平均票价: ${np.mean(results['avg_prices']):.2f}")
        print(f"平均上座率: {np.mean(results['attendance_rates'])*100:.1f}%")
        print(f"售罄场次比例: {np.mean(results['sellout_rates'])*100:.1f}%")
    
    return results


def compare_strategies(env, agent, n_episodes=100):
    """
    比较不同策略
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : DQNAgent
        智能体
    n_episodes : int
        评估轮数
    
    Returns:
    --------
    dict : 各策略的结果
    """
    
    strategies = {}
    
    # 1. DQN策略
    print("评估 DQN 策略...")
    dqn_results = evaluate_policy(env, agent, n_episodes, verbose=False)
    strategies['DQN'] = {
        'revenue': np.mean(dqn_results['revenues']),
        'avg_price': np.mean(dqn_results['avg_prices']),
        'attendance': np.mean(dqn_results['attendance_rates']),
        'sellout': np.mean(dqn_results['sellout_rates'])
    }
    
    # 2. 固定价格策略
    for fixed_price in [200, 250, 300, 350, 400]:
        print(f"评估固定价格 ${fixed_price} 策略...")
        revenues = []
        attendances = []
        
        for _ in range(n_episodes):
            state, info = env.reset()
            
            while True:
                # 找到最接近固定价格的动作
                action = np.argmin(np.abs(np.array(env.price_levels) - fixed_price))
                next_state, reward, terminated, truncated, info = env.step(action)
                state = next_state
                
                if terminated or truncated:
                    break
            
            summary = env.get_season_summary()
            revenues.append(summary['total_revenue'])
            attendances.append(summary['attendance_rate'])
        
        strategies[f'Fixed ${fixed_price}'] = {
            'revenue': np.mean(revenues),
            'avg_price': fixed_price,
            'attendance': np.mean(attendances),
            'sellout': np.nan
        }
    
    # 3. 随机策略
    print("评估随机策略...")
    revenues = []
    prices = []
    attendances = []
    
    for _ in range(n_episodes):
        state, info = env.reset()
        episode_prices = []
        
        while True:
            action = env.action_space.sample()
            episode_prices.append(env.price_levels[action])
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state
            
            if terminated or truncated:
                break
        
        summary = env.get_season_summary()
        revenues.append(summary['total_revenue'])
        prices.append(np.mean(episode_prices))
        attendances.append(summary['attendance_rate'])
    
    strategies['Random'] = {
        'revenue': np.mean(revenues),
        'avg_price': np.mean(prices),
        'attendance': np.mean(attendances),
        'sellout': np.nan
    }
    
    return strategies


def plot_training_history(history, save_path=None):
    """
    绘制训练历史
    
    Parameters:
    -----------
    history : dict
        训练历史
    save_path : str
        保存路径
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 收入曲线
    ax1 = axes[0, 0]
    revenues = np.array(history['episode_revenues']) / 1e6
    window = min(100, len(revenues) // 10)
    if window > 1:
        smoothed = np.convolve(revenues, np.ones(window)/window, mode='valid')
        ax1.plot(smoothed, 'b-', linewidth=2, label='Moving Average')
    ax1.plot(revenues, 'b-', alpha=0.3, label='Episode Revenue')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Season Revenue ($M)')
    ax1.set_title('Training: Season Revenue')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 平均票价
    ax2 = axes[0, 1]
    prices = history['avg_prices']
    if window > 1:
        smoothed = np.convolve(prices, np.ones(window)/window, mode='valid')
        ax2.plot(smoothed, 'g-', linewidth=2, label='Moving Average')
    ax2.plot(prices, 'g-', alpha=0.3, label='Episode Avg Price')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Average Ticket Price ($)')
    ax2.set_title('Training: Average Ticket Price')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 探索率
    ax3 = axes[1, 0]
    ax3.plot(history['epsilons'], 'r-', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Epsilon')
    ax3.set_title('Exploration Rate Decay')
    ax3.grid(True, alpha=0.3)
    
    # 4. 损失曲线
    ax4 = axes[1, 1]
    if history['losses']:
        losses = history['losses']
        window_loss = min(100, len(losses) // 10)
        if window_loss > 1:
            smoothed = np.convolve(losses, np.ones(window_loss)/window_loss, mode='valid')
            ax4.plot(smoothed, 'purple', linewidth=2)
        ax4.plot(losses, 'purple', alpha=0.3)
    ax4.set_xlabel('Training Step')
    ax4.set_ylabel('Loss')
    ax4.set_title('Training Loss')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存到: {save_path}")
    
    plt.close()
    return fig


def plot_policy_visualization(env, agent, states_data, game_info, save_path=None):
    """
    可视化学习到的策略
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : DQNAgent
        智能体
    states_data : np.ndarray
        状态数据
    game_info : pd.DataFrame
        比赛信息
    save_path : str
        保存路径
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 获取每场比赛的最优定价
    optimal_prices = []
    q_values_all = []
    
    for state in states_data:
        q_values = agent.get_q_values(state)
        q_values_all.append(q_values)
        action = np.argmax(q_values)
        optimal_prices.append(env.price_levels[action])
    
    # 1. 每场比赛的最优票价
    ax1 = axes[0, 0]
    games = range(1, 42)
    colors = ['green' if game_info.iloc[i]['result'] == 'W' else 'red' for i in range(41)]
    ax1.bar(games, optimal_prices, color=colors, alpha=0.7)
    ax1.axhline(y=np.mean(optimal_prices), color='blue', linestyle='--', label=f'Avg: ${np.mean(optimal_prices):.0f}')
    ax1.set_xlabel('Game Number')
    ax1.set_ylabel('Optimal Price ($)')
    ax1.set_title('Optimal Ticket Price per Game\n(Green=Win, Red=Loss)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 票价与胜率的关系
    ax2 = axes[0, 1]
    win_rates = states_data[:, 0]
    ax2.scatter(win_rates, optimal_prices, c=range(41), cmap='viridis', s=100, alpha=0.7)
    ax2.set_xlabel('Win Rate')
    ax2.set_ylabel('Optimal Price ($)')
    ax2.set_title('Price vs Win Rate')
    ax2.grid(True, alpha=0.3)
    
    # 添加趋势线
    z = np.polyfit(win_rates, optimal_prices, 1)
    p = np.poly1d(z)
    ax2.plot(np.sort(win_rates), p(np.sort(win_rates)), 'r--', label=f'Trend')
    ax2.legend()
    
    # 3. 票价与对手热度的关系
    ax3 = axes[1, 0]
    opponent_heats = states_data[:, 1]
    unique_heats = sorted(set(opponent_heats))
    
    prices_by_heat = {h: [] for h in unique_heats}
    for i, h in enumerate(opponent_heats):
        prices_by_heat[h].append(optimal_prices[i])
    
    heat_labels = ['普通\n(0.00)', '中等\n(0.03)', '高热度\n(0.06)', '顶级\n(0.10)']
    box_data = [prices_by_heat.get(h, []) for h in [0.0, 0.03, 0.06, 0.10]]
    box_data = [d for d in box_data if d]  # 移除空列表
    
    ax3.boxplot(box_data, labels=heat_labels[:len(box_data)])
    ax3.set_xlabel('Opponent Heat Level')
    ax3.set_ylabel('Optimal Price ($)')
    ax3.set_title('Price Distribution by Opponent')
    ax3.grid(True, alpha=0.3)
    
    # 4. Q值热力图（对于特定状态）
    ax4 = axes[1, 1]
    q_matrix = np.array(q_values_all)
    im = ax4.imshow(q_matrix.T, aspect='auto', cmap='RdYlGn')
    ax4.set_xlabel('Game Number')
    ax4.set_ylabel('Price Level Index')
    ax4.set_yticks(range(len(env.price_levels)))
    ax4.set_yticklabels([f'${p}' for p in env.price_levels])
    ax4.set_title('Q-Values Heatmap')
    plt.colorbar(im, ax=ax4, label='Q-Value')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"策略可视化已保存到: {save_path}")
    
    plt.close()
    return fig


def run_single_season(env, agent, verbose=True):
    """
    运行单个赛季并详细输出
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : DQNAgent
        智能体
    verbose : bool
        是否详细输出
    
    Returns:
    --------
    dict : 赛季详情
    """
    
    state, info = env.reset()
    season_details = []
    
    while True:
        action = agent.select_action(state, evaluate=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        
        season_details.append({
            'game': info['game_num'],
            'price': info['price'],
            'demand': info['potential_demand'],
            'sales': info['actual_sales'],
            'revenue': info['revenue'],
            'sold_out': info['sold_out']
        })
        
        state = next_state
        
        if terminated or truncated:
            break
    
    summary = env.get_season_summary()
    
    if verbose:
        print("\n" + "=" * 80)
        print("单赛季详细结果")
        print("=" * 80)
        print(f"{'Game':<6} {'Price':>8} {'Demand':>10} {'Sales':>10} {'Revenue':>12} {'Status':<10}")
        print("-" * 80)
        
        for detail in season_details:
            status = "SOLD OUT" if detail['sold_out'] else ""
            print(f"{detail['game']:<6} ${detail['price']:>7} {detail['demand']:>10,.0f} "
                  f"{detail['sales']:>10,.0f} ${detail['revenue']:>11,.0f} {status:<10}")
        
        print("-" * 80)
        print(f"{'TOTAL':<6} ${summary['avg_price']:>7.0f} {'-':>10} "
              f"{summary['avg_attendance']*41:>10,.0f} ${summary['total_revenue']:>11,.0f}")
        print(f"\n赛季总收入: ${summary['total_revenue']/1e6:.2f}M")
        print(f"售罄场次: {summary['sellout_games']}/41")
    
    return {
        'details': season_details,
        'summary': summary
    }


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    import sys
    
    # 检查数据文件
    data_path = "/mnt/user-data/uploads/gsw_2023_24_game_by_game.xlsx"
    
    if not os.path.exists(data_path):
        print(f"数据文件不存在: {data_path}")
        print("使用模拟数据进行测试...")
        
        # 创建模拟数据
        np.random.seed(42)
        n_games = 41
        
        test_states = np.zeros((n_games, 5))
        for i in range(n_games):
            test_states[i] = [
                0.4 + 0.2 * (i / n_games),  # win_rate
                np.random.choice([0, 0.03, 0.06, 0.10]),  # opponent_heat
                (i + 1) / n_games,  # game_progress
                np.random.choice([0, 1]),  # is_weekend
                np.random.choice([0, 1], p=[0.15, 0.85])  # curry_playing
            ]
        
        game_info = None
    else:
        print("加载真实数据...")
        game_info = load_and_process_data(data_path)
        test_states, feature_names = create_state_features(game_info)
        print(f"成功加载 {len(game_info)} 场主场比赛数据")
    
    # 创建环境
    print("\n创建环境...")
    env = NBATicketPricingEnv(test_states)
    
    # 创建智能体
    print("创建DQN智能体...")
    agent = DQNAgent(
        state_dim=5,
        action_dim=len(env.price_levels),
        learning_rate=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_freq=10
    )
    
    # 训练
    print("\n开始训练...")
    n_episodes = 3000
    history = train_dqn(
        env, agent, 
        n_episodes=n_episodes,
        save_path="/home/claude/nba_rl_project/best_model.pth"
    )
    
    # 绘制训练曲线
    print("\n绘制训练曲线...")
    plot_training_history(history, "/home/claude/nba_rl_project/training_curves.png")
    
    # 评估
    print("\n评估策略...")
    eval_results = evaluate_policy(env, agent, n_episodes=100)
    
    # 策略比较
    print("\n比较不同策略...")
    strategies = compare_strategies(env, agent, n_episodes=50)
    
    print("\n" + "=" * 70)
    print("策略比较结果")
    print("=" * 70)
    print(f"{'Strategy':<20} {'Revenue ($M)':<15} {'Avg Price':<12} {'Attendance':<12}")
    print("-" * 70)
    for name, result in sorted(strategies.items(), key=lambda x: x[1]['revenue'], reverse=True):
        print(f"{name:<20} ${result['revenue']/1e6:<14.2f} ${result['avg_price']:<11.0f} {result['attendance']*100:<11.1f}%")
    
    # 运行单个赛季
    if game_info is not None:
        print("\n运行单个赛季...")
        season = run_single_season(env, agent)
        
        # 可视化策略
        print("\n可视化策略...")
        plot_policy_visualization(
            env, agent, test_states, game_info,
            "/home/claude/nba_rl_project/policy_visualization.png"
        )
    
    print("\n训练完成！")
