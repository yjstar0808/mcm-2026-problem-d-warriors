"""
NBA门票动态定价 - 简化版主运行脚本
Simplified Main Script (No PyTorch dependency)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

np.random.seed(42)

# ============================================================
# 常量和参数
# ============================================================

CHASE_CENTER_CAPACITY = 18064
REFERENCE_PRICE = 250

class DemandParams:
    CAPACITY = 18064
    P_REF = 250
    A_0 = 1.05
    BETA_WIN = 0.12
    BETA_OPP = 1.0
    BETA_PRICE = 0.06
    BETA_WEEKEND = 0.03
    BETA_CURRY = 0.08

OPPONENT_HEAT = {
    'LAL': 0.10, 'BOS': 0.10, 'MIA': 0.10,
    'PHX': 0.06, 'DAL': 0.06, 'DEN': 0.06, 'MIL': 0.06, 
    'BKN': 0.06, 'NYK': 0.06, 'PHI': 0.06,
    'LAC': 0.03, 'MEM': 0.03, 'MIN': 0.03, 'CLE': 0.03, 
    'ATL': 0.03, 'CHI': 0.03,
}

# ============================================================
# 数据处理
# ============================================================

def load_data(path):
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
    states = np.zeros((len(home_df), 5))
    for i, row in home_df.iterrows():
        states[i] = [row['W_g'], row['D_g_opp'], row['home_game_num'] / 41, row['weekend'], row['curry']]
    return states

# ============================================================
# 环境
# ============================================================

def demand_function(state, price, params=DemandParams):
    win_rate, opp_heat, progress, weekend, curry = state
    price_effect = params.BETA_PRICE * np.log(params.P_REF / max(price, 1))
    multiplier = (params.A_0 + params.BETA_WIN * win_rate + params.BETA_OPP * opp_heat +
                  price_effect + params.BETA_WEEKEND * weekend + params.BETA_CURRY * curry)
    return params.CAPACITY * multiplier

def calculate_revenue(state, price):
    demand = demand_function(state, price)
    sales = min(demand, DemandParams.CAPACITY)
    return price * sales, demand, sales

class TicketEnv:
    def __init__(self, states, price_levels=None):
        self.states = states
        self.n_games = len(states)
        self.price_levels = price_levels or [150, 200, 250, 300, 350, 400, 450, 500, 550, 600]
        self.n_actions = len(self.price_levels)
        self.current_game = 0
        self.history = {'prices': [], 'revenues': [], 'demands': [], 'sales': []}
    
    def reset(self):
        self.current_game = 0
        self.history = {'prices': [], 'revenues': [], 'demands': [], 'sales': []}
        return self.states[0]
    
    def step(self, action):
        state = self.states[self.current_game]
        price = self.price_levels[action]
        revenue, demand, sales = calculate_revenue(state, price)
        
        self.history['prices'].append(price)
        self.history['revenues'].append(revenue)
        self.history['demands'].append(demand)
        self.history['sales'].append(sales)
        
        self.current_game += 1
        done = self.current_game >= self.n_games
        next_state = np.zeros(5) if done else self.states[self.current_game]
        reward = revenue / 1e6
        
        return next_state, reward, done, {'price': price, 'demand': demand, 'sales': sales, 'revenue': revenue}
    
    def get_summary(self):
        return {
            'total_revenue': sum(self.history['revenues']),
            'avg_price': np.mean(self.history['prices']),
            'avg_sales': np.mean(self.history['sales']),
            'sellouts': sum(1 for s in self.history['sales'] if s >= DemandParams.CAPACITY)
        }

# ============================================================
# Q-Learning智能体
# ============================================================

class QLearningAgent:
    def __init__(self, n_actions, lr=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros((41, n_actions))
    
    def select_action(self, game_idx, evaluate=False):
        if not evaluate and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[game_idx])
    
    def update(self, game_idx, action, reward, next_game_idx, done):
        current_q = self.q_table[game_idx, action]
        target = reward if done else reward + self.gamma * np.max(self.q_table[next_game_idx])
        self.q_table[game_idx, action] += self.lr * (target - current_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# ============================================================
# 训练
# ============================================================

def train(env, agent, n_episodes=3000, verbose=True):
    history = {'rewards': [], 'revenues': [], 'avg_prices': []}
    iterator = tqdm(range(n_episodes), desc="Training") if verbose else range(n_episodes)
    
    for ep in iterator:
        env.reset()
        total_reward = 0
        game_idx = 0
        
        while True:
            action = agent.select_action(game_idx)
            _, reward, done, _ = env.step(action)
            next_game_idx = game_idx + 1 if not done else game_idx
            agent.update(game_idx, action, reward, next_game_idx, done)
            total_reward += reward
            game_idx = next_game_idx
            if done:
                break
        
        summary = env.get_summary()
        history['rewards'].append(total_reward)
        history['revenues'].append(summary['total_revenue'])
        history['avg_prices'].append(summary['avg_price'])
        agent.decay_epsilon()
        
        if verbose and (ep + 1) % 500 == 0:
            avg_rev = np.mean(history['revenues'][-100:])
            iterator.set_postfix({'Avg Rev': f'${avg_rev/1e6:.2f}M', 'ε': f'{agent.epsilon:.3f}'})
    
    return history

def evaluate(env, agent, n_episodes=100):
    revenues = []
    for _ in range(n_episodes):
        env.reset()
        game_idx = 0
        while True:
            action = agent.select_action(game_idx, evaluate=True)
            _, _, done, _ = env.step(action)
            game_idx += 1
            if done:
                break
        revenues.append(env.get_summary()['total_revenue'])
    return np.mean(revenues), np.std(revenues)

def run_fixed_price(env, fixed_price, n_episodes=100):
    action = np.argmin(np.abs(np.array(env.price_levels) - fixed_price))
    revenues = []
    for _ in range(n_episodes):
        env.reset()
        while True:
            _, _, done, _ = env.step(action)
            if done:
                break
        revenues.append(env.get_summary()['total_revenue'])
    return np.mean(revenues)

# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 70)
    print("NBA门票动态定价 - 强化学习模型")
    print("=" * 70)
    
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
            states[i] = [0.4 + 0.2 * (i / 41), np.random.choice([0, 0.03, 0.06, 0.10]),
                         (i + 1) / 41, np.random.choice([0, 1]), np.random.choice([0, 1], p=[0.15, 0.85])]
        home_df = None
    
    price_levels = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600]
    env = TicketEnv(states, price_levels)
    
    agent = QLearningAgent(n_actions=len(price_levels), lr=0.15, gamma=0.95, 
                           epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.998)
    
    print("\n开始训练...")
    history = train(env, agent, n_episodes=5000, verbose=True)
    
    print("\n策略评估...")
    rl_mean, rl_std = evaluate(env, agent, n_episodes=100)
    print(f"Q-Learning策略: ${rl_mean/1e6:.2f}M ± ${rl_std/1e6:.2f}M")
    
    strategies = {'Q-Learning': rl_mean}
    print("\n固定价格策略对比:")
    for fp in [200, 250, 300, 350, 400]:
        rev = run_fixed_price(env, fp, 100)
        strategies[f'Fixed ${fp}'] = rev
        print(f"  Fixed ${fp}: ${rev/1e6:.2f}M")
    
    random_revs = []
    for _ in range(100):
        env.reset()
        while True:
            action = np.random.randint(env.n_actions)
            _, _, done, _ = env.step(action)
            if done:
                break
        random_revs.append(env.get_summary()['total_revenue'])
    strategies['Random'] = np.mean(random_revs)
    print(f"  Random: ${np.mean(random_revs)/1e6:.2f}M")
    
    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    revenues = np.array(history['revenues']) / 1e6
    window = 100
    smoothed = np.convolve(revenues, np.ones(window)/window, mode='valid')
    ax1.plot(smoothed, 'b-', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Season Revenue ($M)')
    ax1.set_title('Training: Revenue Convergence')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    names = list(strategies.keys())
    values = [strategies[n]/1e6 for n in names]
    colors = ['green' if 'Q-Learning' in n else 'steelblue' if 'Fixed' in n else 'gray' for n in names]
    bars = ax2.bar(names, values, color=colors, alpha=0.8)
    ax2.set_ylabel('Season Revenue ($M)')
    ax2.set_title('Strategy Comparison')
    ax2.tick_params(axis='x', rotation=45)
    for bar, v in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'${v:.1f}M', ha='center', fontsize=9)
    
    ax3 = axes[1, 0]
    im = ax3.imshow(agent.q_table.T, aspect='auto', cmap='RdYlGn')
    ax3.set_xlabel('Game Number')
    ax3.set_ylabel('Price Level')
    ax3.set_yticks(range(len(price_levels)))
    ax3.set_yticklabels([f'${p}' for p in price_levels])
    ax3.set_title('Learned Q-Values')
    plt.colorbar(im, ax=ax3)
    
    ax4 = axes[1, 1]
    optimal_prices = [price_levels[np.argmax(agent.q_table[i])] for i in range(41)]
    ax4.bar(range(1, 42), optimal_prices, color='steelblue', alpha=0.7)
    ax4.axhline(y=np.mean(optimal_prices), color='red', linestyle='--', label=f'Avg: ${np.mean(optimal_prices):.0f}')
    ax4.set_xlabel('Game Number')
    ax4.set_ylabel('Optimal Price ($)')
    ax4.set_title('Learned Pricing Strategy')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/nba_rl_project/results.png', dpi=150, bbox_inches='tight')
    print("\n保存: results.png")
    
    # 单赛季详情
    print("\n" + "=" * 60)
    print("单赛季详细结果")
    print("=" * 60)
    
    env.reset()
    print(f"{'Game':<6} {'Opponent':<6} {'Price':>8} {'Demand':>10} {'Sales':>10} {'Revenue':>12}")
    print("-" * 60)
    
    for i in range(41):
        action = agent.select_action(i, evaluate=True)
        _, _, done, info = env.step(action)
        opp = home_df.iloc[i]['opponent'] if home_df is not None else 'N/A'
        print(f"{i+1:<6} {opp:<6} ${info['price']:>7} {info['demand']:>10,.0f} {info['sales']:>10,.0f} ${info['revenue']:>11,.0f}")
    
    summary = env.get_summary()
    print("-" * 60)
    print(f"TOTAL: Revenue = ${summary['total_revenue']/1e6:.2f}M, Avg Price = ${summary['avg_price']:.0f}, Sellouts = {summary['sellouts']}")
    
    np.savez('/home/claude/nba_rl_project/training_results.npz', 
             revenues=history['revenues'], avg_prices=history['avg_prices'],
             q_table=agent.q_table, optimal_prices=optimal_prices)
    
    print("\n训练完成!")
    return history, strategies, home_df, env, agent

if __name__ == "__main__":
    results = main()
