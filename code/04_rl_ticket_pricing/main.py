"""
NBA门票动态定价 - 主程序 (v2.0)
Main Script for NBA Ticket Dynamic Pricing using Reinforcement Learning

更新内容:
- 高精度离散化动作空间 (51个价格档位)
- 消费者剩余驱动的STH模型
- 复合奖励函数优化

运行方式:
    python main.py

作者: Marcus
版本: 2.0
日期: 2025年1月
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

np.random.seed(42)

# ============================================================
# 导入环境模块
# ============================================================

from environment import (
    NBATicketPricingEnv, 
    DemandModelParams, 
    STHModelParams,
    create_env_with_custom_params
)

# ============================================================
# 数据处理
# ============================================================

OPPONENT_HEAT = {
    'LAL': 0.10, 'BOS': 0.10, 'MIA': 0.10,
    'PHX': 0.06, 'DAL': 0.06, 'DEN': 0.06, 'MIL': 0.06, 
    'BKN': 0.06, 'NYK': 0.06, 'PHI': 0.06,
    'LAC': 0.03, 'MEM': 0.03, 'MIN': 0.03, 'CLE': 0.03, 
    'ATL': 0.03, 'CHI': 0.03,
}


def load_data(path):
    """加载并处理数据"""
    df = pd.read_excel(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    games = df.groupby(['GAME_ID', 'GAME_DATE', 'MATCHUP', 'WL']).agg({
        'PLAYER_NAME': list
    }).reset_index()
    
    games = games.sort_values('GAME_DATE').reset_index(drop=True)
    games['win'] = (games['WL'] == 'W').astype(int)
    games['cum_wins'] = games['win'].cumsum()
    games['game_num'] = range(1, len(games) + 1)
    games['W_g'] = games['cum_wins'] / games['game_num']
    
    games['is_home'] = games['MATCHUP'].str.contains('vs.')
    games['opponent'] = games['MATCHUP'].apply(
        lambda x: x.split('vs.')[-1].strip() if 'vs.' in x else x.split('@')[-1].strip()
    )
    
    home = games[games['is_home']].copy().reset_index(drop=True)
    home['home_game_num'] = range(1, len(home) + 1)
    home['D_g_opp'] = home['opponent'].apply(lambda x: OPPONENT_HEAT.get(x, 0.0))
    
    curry_games = set(df[df['PLAYER_NAME'] == 'Stephen Curry']['GAME_ID'].unique())
    home['curry'] = home['GAME_ID'].isin(curry_games).astype(int)
    home['weekend'] = home['GAME_DATE'].dt.dayofweek.isin([4, 5, 6]).astype(int)
    
    return home


def create_states(home_df):
    """创建状态矩阵"""
    states = np.zeros((len(home_df), 5))
    for i, row in home_df.iterrows():
        states[i] = [
            row['W_g'],
            row['D_g_opp'],
            row['home_game_num'] / 41,
            row['weekend'],
            row['curry']
        ]
    return states


# ============================================================
# Q-Learning智能体 (支持大动作空间)
# ============================================================

class QLearningAgent:
    """
    表格型Q-Learning智能体
    
    支持高精度动作空间 (51个价格档位)
    """
    
    def __init__(self, n_games, n_actions, lr=0.1, gamma=0.95, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.n_games = n_games
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Q表: 游戏场次 × 动作数
        self.q_table = np.zeros((n_games, n_actions))
        
        self.episode_count = 0
    
    def select_action(self, game_idx, evaluate=False):
        """选择动作"""
        if not evaluate and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[game_idx])
    
    def update(self, game_idx, action, reward, next_game_idx, done):
        """Q-Learning更新"""
        current_q = self.q_table[game_idx, action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_game_idx])
        
        self.q_table[game_idx, action] += self.lr * (target - current_q)
        return (target - current_q) ** 2
    
    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_optimal_actions(self):
        """获取每场比赛的最优动作"""
        return np.argmax(self.q_table, axis=1)


# ============================================================
# 训练函数
# ============================================================

def train(env, agent, n_episodes=5000, verbose=True):
    """
    训练Q-Learning智能体
    
    Parameters:
    -----------
    env : NBATicketPricingEnv
        环境
    agent : QLearningAgent
        智能体
    n_episodes : int
        训练轮数
    verbose : bool
        是否显示进度
    
    Returns:
    --------
    dict : 训练历史
    """
    history = {
        'rewards': [],
        'revenues': [],
        'total_rewards': [],
        'avg_prices': [],
        'consumer_surplus': [],
        'sth_values': [],
        'epsilons': []
    }
    
    iterator = tqdm(range(n_episodes), desc="Training") if verbose else range(n_episodes)
    
    for ep in iterator:
        env.reset()
        total_reward = 0
        game_idx = 0
        
        while True:
            action = agent.select_action(game_idx)
            _, reward, done, _, info = env.step(action)
            
            next_game_idx = game_idx + 1 if not done else game_idx
            agent.update(game_idx, action, reward, next_game_idx, done)
            
            total_reward += reward
            game_idx = next_game_idx
            
            if done:
                break
        
        summary = env.get_season_summary()
        
        history['rewards'].append(total_reward)
        history['revenues'].append(summary['total_revenue'])
        history['total_rewards'].append(summary['total_reward'])
        history['avg_prices'].append(summary['avg_price'])
        history['consumer_surplus'].append(summary['total_consumer_surplus'])
        history['sth_values'].append(summary['total_sth_value'])
        history['epsilons'].append(agent.epsilon)
        
        agent.decay_epsilon()
        agent.episode_count += 1
        
        if verbose and (ep + 1) % 500 == 0:
            avg_rev = np.mean(history['revenues'][-100:])
            avg_cs = np.mean(history['consumer_surplus'][-100:])
            iterator.set_postfix({
                'Rev': f'${avg_rev/1e6:.2f}M',
                'CS': f'${avg_cs:.0f}',
                'ε': f'{agent.epsilon:.3f}'
            })
    
    return history


def evaluate(env, agent, n_episodes=100):
    """评估策略"""
    results = {
        'revenues': [],
        'total_rewards': [],
        'avg_prices': [],
        'consumer_surplus': [],
        'sth_values': [],
        'sellout_rates': []
    }
    
    for _ in range(n_episodes):
        env.reset()
        game_idx = 0
        
        while True:
            action = agent.select_action(game_idx, evaluate=True)
            _, _, done, _, _ = env.step(action)
            game_idx += 1
            if done:
                break
        
        summary = env.get_season_summary()
        results['revenues'].append(summary['total_revenue'])
        results['total_rewards'].append(summary['total_reward'])
        results['avg_prices'].append(summary['avg_price'])
        results['consumer_surplus'].append(summary['total_consumer_surplus'])
        results['sth_values'].append(summary['total_sth_value'])
        results['sellout_rates'].append(summary['sellout_games'] / 41)
    
    return results


def run_baseline_strategies(env, n_episodes=100):
    """运行基准策略"""
    strategies = {}
    
    # 固定价格策略
    for fixed_price in [200, 250, 300, 350, 400, 450, 500]:
        # 找到最接近的动作
        action = np.argmin(np.abs(np.array(env.price_levels) - fixed_price))
        actual_price = env.price_levels[action]
        
        revenues = []
        total_rewards = []
        cs_list = []
        
        for _ in range(n_episodes):
            env.reset()
            while True:
                _, _, done, _, _ = env.step(action)
                if done:
                    break
            summary = env.get_season_summary()
            revenues.append(summary['total_revenue'])
            total_rewards.append(summary['total_reward'])
            cs_list.append(summary['total_consumer_surplus'])
        
        strategies[f'Fixed ${actual_price}'] = {
            'revenue': np.mean(revenues),
            'total_reward': np.mean(total_rewards),
            'consumer_surplus': np.mean(cs_list),
            'avg_price': actual_price
        }
    
    # 随机策略
    revenues = []
    total_rewards = []
    prices = []
    
    for _ in range(n_episodes):
        env.reset()
        ep_prices = []
        while True:
            action = np.random.randint(env.n_actions)
            ep_prices.append(env.price_levels[action])
            _, _, done, _, _ = env.step(action)
            if done:
                break
        summary = env.get_season_summary()
        revenues.append(summary['total_revenue'])
        total_rewards.append(summary['total_reward'])
        prices.append(np.mean(ep_prices))
    
    strategies['Random'] = {
        'revenue': np.mean(revenues),
        'total_reward': np.mean(total_rewards),
        'consumer_surplus': 0,
        'avg_price': np.mean(prices)
    }
    
    return strategies


# ============================================================
# 可视化
# ============================================================

def plot_results(history, strategies, agent, env, home_df, save_dir):
    """生成结果可视化"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 1. 训练收敛曲线 - 收入
    ax1 = axes[0, 0]
    revenues = np.array(history['revenues']) / 1e6
    window = 100
    smoothed = np.convolve(revenues, np.ones(window)/window, mode='valid')
    ax1.plot(smoothed, 'b-', linewidth=2, label='Revenue')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Season Revenue ($M)')
    ax1.set_title('Training: Revenue Convergence')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 训练收敛曲线 - 消费者剩余
    ax2 = axes[0, 1]
    cs = np.array(history['consumer_surplus'])
    smoothed_cs = np.convolve(cs, np.ones(window)/window, mode='valid')
    ax2.plot(smoothed_cs, 'g-', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Consumer Surplus ($)')
    ax2.set_title('Training: Consumer Surplus')
    ax2.grid(True, alpha=0.3)
    
    # 3. 策略比较 - 收入
    ax3 = axes[0, 2]
    names = list(strategies.keys())
    values = [strategies[n]['revenue']/1e6 for n in names]
    colors = ['green' if 'Q-Learning' in n else 'steelblue' if 'Fixed' in n else 'gray' for n in names]
    bars = ax3.bar(range(len(names)), values, color=colors, alpha=0.8)
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels(names, rotation=45, ha='right')
    ax3.set_ylabel('Season Revenue ($M)')
    ax3.set_title('Strategy Comparison: Revenue')
    for bar, v in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'${v:.1f}M', ha='center', fontsize=8)
    
    # 4. Q表热力图
    ax4 = axes[1, 0]
    # 降采样显示（每5个价格档位显示一个）
    q_display = agent.q_table[:, ::5]
    im = ax4.imshow(q_display.T, aspect='auto', cmap='RdYlGn')
    ax4.set_xlabel('Game Number')
    ax4.set_ylabel('Price Level')
    price_labels = [f'${p}' for p in env.price_levels[::5]]
    ax4.set_yticks(range(len(price_labels)))
    ax4.set_yticklabels(price_labels, fontsize=7)
    ax4.set_title('Learned Q-Values (Sampled)')
    plt.colorbar(im, ax=ax4, label='Q-Value')
    
    # 5. 最优定价策略
    ax5 = axes[1, 1]
    optimal_actions = agent.get_optimal_actions()
    optimal_prices = [env.price_levels[a] for a in optimal_actions]
    
    if home_df is not None:
        # 按对手热度着色
        colors = []
        for i in range(41):
            heat = home_df.iloc[i]['D_g_opp']
            if heat >= 0.10:
                colors.append('red')
            elif heat >= 0.06:
                colors.append('orange')
            elif heat >= 0.03:
                colors.append('yellow')
            else:
                colors.append('lightblue')
        ax5.bar(range(1, 42), optimal_prices, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    else:
        ax5.bar(range(1, 42), optimal_prices, color='steelblue', alpha=0.7)
    
    ax5.axhline(y=np.mean(optimal_prices), color='black', linestyle='--', 
                label=f'Avg: ${np.mean(optimal_prices):.0f}')
    ax5.set_xlabel('Game Number')
    ax5.set_ylabel('Optimal Price ($)')
    ax5.set_title('Learned Pricing Strategy\n(Red=Top Opponent, Orange=High, Yellow=Mid, Blue=Normal)')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. 策略比较 - 复合奖励
    ax6 = axes[1, 2]
    total_rewards = [strategies[n]['total_reward'] for n in names]
    bars = ax6.bar(range(len(names)), total_rewards, color=colors, alpha=0.8)
    ax6.set_xticks(range(len(names)))
    ax6.set_xticklabels(names, rotation=45, ha='right')
    ax6.set_ylabel('Total Reward (Revenue + STH)')
    ax6.set_title('Strategy Comparison: Total Reward')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'results_v2.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"保存: results_v2.png")


def plot_detailed_season(env, agent, home_df, save_dir):
    """绘制单赛季详细分析"""
    
    env.reset()
    
    for i in range(41):
        action = agent.select_action(i, evaluate=True)
        env.step(action)
    
    summary = env.get_season_summary()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 每场收入与消费者剩余
    ax1 = axes[0, 0]
    games = range(1, 42)
    ax1.bar(games, np.array(summary['revenues'])/1e6, color='steelblue', alpha=0.7, label='Revenue')
    ax1.set_xlabel('Game Number')
    ax1.set_ylabel('Revenue ($M)', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(games, summary['consumer_surplus_history'], 'g-', linewidth=2, label='Consumer Surplus')
    ax1_twin.set_ylabel('Consumer Surplus ($)', color='green')
    ax1_twin.tick_params(axis='y', labelcolor='green')
    ax1_twin.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    ax1.set_title('Revenue and Consumer Surplus per Game')
    
    # 2. 价格分布直方图
    ax2 = axes[0, 1]
    ax2.hist(summary['prices'], bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=np.mean(summary['prices']), color='red', linestyle='--', 
                label=f'Mean: ${np.mean(summary["prices"]):.0f}')
    ax2.set_xlabel('Ticket Price ($)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Price Distribution')
    ax2.legend()
    
    # 3. 累计收入曲线
    ax3 = axes[1, 0]
    cumulative_revenue = np.cumsum(summary['revenues']) / 1e6
    ax3.plot(games, cumulative_revenue, 'b-', linewidth=2)
    ax3.fill_between(games, 0, cumulative_revenue, alpha=0.3)
    ax3.set_xlabel('Game Number')
    ax3.set_ylabel('Cumulative Revenue ($M)')
    ax3.set_title(f'Cumulative Revenue: ${summary["total_revenue"]/1e6:.2f}M')
    ax3.grid(True, alpha=0.3)
    
    # 4. 价格vs对手热度
    ax4 = axes[1, 1]
    if home_df is not None:
        heats = home_df['D_g_opp'].values
        prices = summary['prices']
        
        heat_price = {}
        for h, p in zip(heats, prices):
            if h not in heat_price:
                heat_price[h] = []
            heat_price[h].append(p)
        
        heat_labels = ['Normal\n(0.00)', 'Medium\n(0.03)', 'High\n(0.06)', 'Top\n(0.10)']
        heat_values = [0.00, 0.03, 0.06, 0.10]
        
        box_data = [heat_price.get(h, [np.mean(prices)]) for h in heat_values]
        bp = ax4.boxplot(box_data, labels=heat_labels, patch_artist=True)
        
        colors_box = ['lightblue', 'yellow', 'orange', 'red']
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax4.set_xlabel('Opponent Heat Level')
        ax4.set_ylabel('Ticket Price ($)')
        ax4.set_title('Price Distribution by Opponent')
        ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'season_analysis_v2.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"保存: season_analysis_v2.png")


# ============================================================
# 主函数
# ============================================================

def main():
    """主函数"""
    
    print("=" * 70)
    print("NBA门票动态定价 - 强化学习模型 v2.0")
    print("=" * 70)
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 创建输出目录
    save_dir = '/home/claude/nba_rl_v2'
    os.makedirs(save_dir, exist_ok=True)
    
    # 加载数据
    data_path = "/mnt/user-data/uploads/gsw_2023_24_game_by_game.xlsx"
    
    if os.path.exists(data_path):
        print("\n加载真实数据...")
        home_df = load_data(data_path)
        states = create_states(home_df)
        print(f"加载 {len(home_df)} 场主场比赛")
    else:
        print("\n使用模拟数据...")
        states = np.zeros((41, 5))
        for i in range(41):
            states[i] = [
                0.4 + 0.2 * (i / 41),
                np.random.choice([0, 0.03, 0.06, 0.10]),
                (i + 1) / 41,
                np.random.choice([0, 1]),
                np.random.choice([0, 1], p=[0.15, 0.85])
            ]
        home_df = None
    
    # 创建环境 (高精度离散化: $150-$650, 步长$10)
    print("\n" + "=" * 50)
    print("创建环境 (v2.0)")
    print("=" * 50)
    
    env = NBATicketPricingEnv(states)
    
    print(f"票价档位数: {env.n_actions}")
    print(f"票价范围: ${env.price_levels[0]} - ${env.price_levels[-1]}")
    print(f"票价步长: ${env.price_levels[1] - env.price_levels[0]}")
    print(f"STH模型参数:")
    print(f"  - α (剩余系数): {env.sth_params.ALPHA_SURPLUS}")
    print(f"  - β (负剩余系数): {env.sth_params.BETA_DEFICIT}")
    print(f"  - η (转化效率): {env.sth_params.ETA_CONVERSION}")
    print(f"  - LTV: ${env.sth_params.LTV}")
    print(f"  - λ (STH权重): {env.sth_params.LAMBDA_STH}")
    
    # 创建智能体
    print("\n" + "=" * 50)
    print("创建Q-Learning智能体")
    print("=" * 50)
    
    agent = QLearningAgent(
        n_games=41,
        n_actions=env.n_actions,
        lr=0.12,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.997  # 稍慢衰减，因为动作空间更大
    )
    
    print(f"Q表维度: {agent.q_table.shape}")
    print(f"学习率: {agent.lr}")
    print(f"折扣因子: {agent.gamma}")
    
    # 训练
    print("\n" + "=" * 50)
    print("开始训练...")
    print("=" * 50)
    
    history = train(env, agent, n_episodes=8000, verbose=True)
    
    # 评估
    print("\n" + "=" * 50)
    print("策略评估")
    print("=" * 50)
    
    eval_results = evaluate(env, agent, n_episodes=100)
    
    print(f"\nQ-Learning策略:")
    print(f"  收入: ${np.mean(eval_results['revenues'])/1e6:.2f}M ± ${np.std(eval_results['revenues'])/1e6:.2f}M")
    print(f"  平均票价: ${np.mean(eval_results['avg_prices']):.0f}")
    print(f"  消费者剩余: ${np.mean(eval_results['consumer_surplus']):.0f}")
    print(f"  STH价值: ${np.mean(eval_results['sth_values']):.2f}")
    print(f"  售罄率: {np.mean(eval_results['sellout_rates'])*100:.1f}%")
    
    # 基准策略
    print("\n基准策略对比:")
    strategies = run_baseline_strategies(env, n_episodes=100)
    
    # 添加Q-Learning结果
    strategies['Q-Learning'] = {
        'revenue': np.mean(eval_results['revenues']),
        'total_reward': np.mean(eval_results['total_rewards']),
        'consumer_surplus': np.mean(eval_results['consumer_surplus']),
        'avg_price': np.mean(eval_results['avg_prices'])
    }
    
    print("\n" + "-" * 70)
    print(f"{'策略':<20} {'收入':>15} {'消费者剩余':>15} {'平均票价':>12}")
    print("-" * 70)
    
    for name, result in sorted(strategies.items(), key=lambda x: x[1]['revenue'], reverse=True):
        print(f"{name:<20} ${result['revenue']/1e6:>14.2f}M ${result['consumer_surplus']:>14.0f} ${result['avg_price']:>11.0f}")
    
    # 可视化
    print("\n" + "=" * 50)
    print("生成可视化")
    print("=" * 50)
    
    plot_results(history, strategies, agent, env, home_df, save_dir)
    plot_detailed_season(env, agent, home_df, save_dir)
    
    # 打印单赛季详情
    print("\n" + "=" * 70)
    print("单赛季详细结果 (Q-Learning策略)")
    print("=" * 70)
    
    env.reset()
    print(f"{'Game':<6} {'Opponent':<6} {'Price':>8} {'Demand':>10} {'Sales':>10} {'Revenue':>12} {'CS':>10}")
    print("-" * 75)
    
    for i in range(41):
        action = agent.select_action(i, evaluate=True)
        _, _, done, _, info = env.step(action)
        opp = home_df.iloc[i]['opponent'] if home_df is not None else 'N/A'
        print(f"{info['game_num']:<6} {opp:<6} ${info['price']:>7} {info['potential_demand']:>10,.0f} "
              f"{info['actual_sales']:>10,.0f} ${info['revenue']:>11,.0f} ${info['consumer_surplus']:>9.2f}")
    
    summary = env.get_season_summary()
    print("-" * 75)
    print(f"TOTAL: Revenue=${summary['total_revenue']/1e6:.2f}M, "
          f"Avg Price=${summary['avg_price']:.0f}, "
          f"CS=${summary['total_consumer_surplus']:.0f}, "
          f"Sellouts={summary['sellout_games']}")
    
    # 保存结果
    np.savez(os.path.join(save_dir, 'training_results_v2.npz'),
             revenues=history['revenues'],
             consumer_surplus=history['consumer_surplus'],
             avg_prices=history['avg_prices'],
             q_table=agent.q_table)
    
    print("\n" + "=" * 50)
    print("训练完成！")
    print("=" * 50)
    
    return history, strategies, home_df, env, agent


if __name__ == "__main__":
    results = main()
