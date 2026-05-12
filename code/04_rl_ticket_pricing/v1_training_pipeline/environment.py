"""
NBA门票动态定价 - 环境模块
Environment Module for NBA Ticket Dynamic Pricing

本模块实现强化学习的环境，包括需求模型和状态转移
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ============================================================
# 模型参数（基于文献校准）
# ============================================================

class DemandModelParams:
    """
    需求模型参数
    
    文献依据:
    - Coates & Humphreys (2007): NBA票价弹性约 -0.119
    - Humphreys & Johnson (2020): 超级巨星效应显著
    - 行业通识: 周末效应约3%
    """
    
    # 球馆容量
    CAPACITY = 18064
    
    # 参考票价
    P_REF = 250
    
    # 基础需求系数 (A_0 = 1.05 表示基础需求超过容量5%)
    A_0 = 1.05
    
    # 胜率系数 (来源: Coates & Humphreys 2007)
    BETA_WIN = 0.12
    
    # 对手热度系数 (来源: Humphreys & Johnson 2020)
    BETA_OPPONENT = 1.0
    
    # 价格弹性系数 (来源: Coates & Humphreys 2007, NBA弹性约0.119)
    BETA_PRICE = 0.06
    
    # 周末效应系数
    BETA_WEEKEND = 0.03
    
    # 库里效应系数 (来源: Humphreys & Johnson 2020 超级巨星效应)
    BETA_CURRY = 0.08


def demand_function(state, price, params=None):
    """
    潜在需求函数
    
    D_g = Cap × (A_0 + β_1·W_g + β_2·D_g^opp + β_3·ln(P_ref/P_g) + β_4·Weekend + β_5·Curry)
    
    Parameters:
    -----------
    state : np.ndarray
        状态向量 [win_rate, opponent_heat, game_progress, is_weekend, curry_playing]
    price : float
        票价
    params : DemandModelParams, optional
        模型参数
    
    Returns:
    --------
    float : 潜在需求人数
    """
    if params is None:
        params = DemandModelParams()
    
    win_rate = state[0]
    opponent_heat = state[1]
    # game_progress = state[2]  # 暂不使用
    is_weekend = state[3]
    curry_playing = state[4]
    
    # 价格效应（对数形式）
    price_effect = params.BETA_PRICE * np.log(params.P_REF / max(price, 1))
    
    # 需求乘数
    demand_multiplier = (
        params.A_0 +
        params.BETA_WIN * win_rate +
        params.BETA_OPPONENT * opponent_heat +
        price_effect +
        params.BETA_WEEKEND * is_weekend +
        params.BETA_CURRY * curry_playing
    )
    
    # 潜在需求 = 容量 × 需求乘数
    potential_demand = params.CAPACITY * demand_multiplier
    
    return potential_demand


def actual_sales(potential_demand, capacity=18064):
    """
    实际售出票数（受容量限制）
    
    S_g = min(D_g, Cap)
    """
    return min(potential_demand, capacity)


def calculate_revenue(price, state, params=None):
    """
    计算单场比赛收入
    
    R_g = P_g × min(D_g, Cap)
    """
    if params is None:
        params = DemandModelParams()
    
    potential = demand_function(state, price, params)
    sales = actual_sales(potential, params.CAPACITY)
    revenue = price * sales
    
    return revenue, potential, sales


# ============================================================
# 强化学习环境
# ============================================================

class NBATicketPricingEnv(gym.Env):
    """
    NBA门票动态定价环境
    
    状态空间: [win_rate, opponent_heat, game_progress, is_weekend, curry_playing]
    动作空间: 票价 (离散化为多个档位)
    奖励: 单场门票收入
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, states_data, price_levels=None, params=None):
        """
        初始化环境
        
        Parameters:
        -----------
        states_data : np.ndarray
            所有主场比赛的状态矩阵 (41 x 5)
        price_levels : list, optional
            票价档位列表，默认 [150, 200, 250, 300, 350, 400, 450, 500, 550, 600]
        params : DemandModelParams, optional
            需求模型参数
        """
        super().__init__()
        
        self.states_data = states_data
        self.n_games = len(states_data)
        self.params = params if params else DemandModelParams()
        
        # 票价档位
        if price_levels is None:
            self.price_levels = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600]
        else:
            self.price_levels = price_levels
        
        # 动作空间: 离散，对应票价档位索引
        self.action_space = spaces.Discrete(len(self.price_levels))
        
        # 状态空间: 连续，5维
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
            high=np.array([1.0, 0.15, 1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        # 当前比赛索引
        self.current_game = 0
        
        # 记录历史
        self.history = {
            'prices': [],
            'revenues': [],
            'demands': [],
            'sales': [],
            'states': []
        }
    
    def reset(self, seed=None, options=None):
        """
        重置环境（开始新赛季）
        """
        super().reset(seed=seed)
        
        self.current_game = 0
        self.history = {
            'prices': [],
            'revenues': [],
            'demands': [],
            'sales': [],
            'states': []
        }
        
        state = self.states_data[self.current_game].astype(np.float32)
        info = {'game_num': self.current_game + 1}
        
        return state, info
    
    def step(self, action):
        """
        执行一步（定价决策）
        
        Parameters:
        -----------
        action : int
            票价档位索引
        
        Returns:
        --------
        observation : np.ndarray
            下一个状态
        reward : float
            收入（奖励）
        terminated : bool
            赛季是否结束
        truncated : bool
            是否被截断
        info : dict
            额外信息
        """
        # 获取当前状态和选择的票价
        current_state = self.states_data[self.current_game]
        price = self.price_levels[action]
        
        # 计算收入
        revenue, potential_demand, actual_sold = calculate_revenue(
            price, current_state, self.params
        )
        
        # 记录历史
        self.history['prices'].append(price)
        self.history['revenues'].append(revenue)
        self.history['demands'].append(potential_demand)
        self.history['sales'].append(actual_sold)
        self.history['states'].append(current_state.copy())
        
        # 奖励 = 收入 (可以归一化)
        reward = revenue / 1e6  # 以百万美元为单位
        
        # 移动到下一场比赛
        self.current_game += 1
        
        # 检查是否结束
        terminated = self.current_game >= self.n_games
        truncated = False
        
        # 获取下一个状态
        if terminated:
            next_state = np.zeros(5, dtype=np.float32)  # 终止状态
        else:
            next_state = self.states_data[self.current_game].astype(np.float32)
        
        info = {
            'game_num': self.current_game,
            'price': price,
            'potential_demand': potential_demand,
            'actual_sales': actual_sold,
            'revenue': revenue,
            'sold_out': actual_sold >= self.params.CAPACITY
        }
        
        return next_state, reward, terminated, truncated, info
    
    def get_season_summary(self):
        """
        获取赛季总结
        """
        if len(self.history['revenues']) == 0:
            return None
        
        return {
            'total_revenue': sum(self.history['revenues']),
            'avg_price': np.mean(self.history['prices']),
            'avg_attendance': np.mean(self.history['sales']),
            'attendance_rate': np.mean(self.history['sales']) / self.params.CAPACITY,
            'sellout_games': sum(1 for s in self.history['sales'] if s >= self.params.CAPACITY),
            'prices': self.history['prices'].copy(),
            'revenues': self.history['revenues'].copy()
        }
    
    def render(self, mode='human'):
        """
        渲染当前状态
        """
        if self.current_game > 0:
            last_game = self.current_game
            print(f"Game {last_game}: Price=${self.history['prices'][-1]}, "
                  f"Sales={self.history['sales'][-1]:,.0f}, "
                  f"Revenue=${self.history['revenues'][-1]:,.0f}")


# ============================================================
# 测试环境
# ============================================================

if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    
    # 模拟41场比赛的状态
    n_games = 41
    test_states = np.zeros((n_games, 5))
    
    for i in range(n_games):
        test_states[i] = [
            0.4 + 0.2 * np.random.random(),  # win_rate: 0.4-0.6
            np.random.choice([0, 0.03, 0.06, 0.10]),  # opponent_heat
            (i + 1) / n_games,  # game_progress
            np.random.choice([0, 1]),  # is_weekend
            np.random.choice([0, 1], p=[0.1, 0.9])  # curry_playing (90%出战)
        ]
    
    # 创建环境
    env = NBATicketPricingEnv(test_states)
    
    # 测试运行
    state, info = env.reset()
    total_reward = 0
    
    print("=" * 60)
    print("环境测试")
    print("=" * 60)
    
    for i in range(5):  # 测试前5场
        action = env.action_space.sample()  # 随机动作
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        print(f"Game {info['game_num']}: Action={action}, Price=${info['price']}, "
              f"Demand={info['potential_demand']:,.0f}, Sales={info['actual_sales']:,.0f}, "
              f"Revenue=${info['revenue']:,.0f}, Sold Out={info['sold_out']}")
        
        if terminated:
            break
    
    print(f"\n前5场总收入: ${total_reward:.2f}M")
