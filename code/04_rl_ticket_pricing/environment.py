"""
NBA门票动态定价 - 环境模块 (v2.0)
Environment Module for NBA Ticket Dynamic Pricing

更新内容:
- 引入消费者剩余(Consumer Surplus)驱动的STH模型
- 复合奖励函数：即时收入 + STH价值贡献
- 高精度动作空间支持

作者: Marcus
版本: 2.0
日期: 2025年1月
"""

import numpy as np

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


class STHModelParams:
    """
    季票持有者(STH)模型参数
    
    基于消费者剩余理论设计
    """
    
    # 消费者剩余系数 (供不应求时的剩余放大因子)
    ALPHA_SURPLUS = 0.1
    
    # 消费者负剩余系数 (供过于求时的负面影响)
    BETA_DEFICIT = 0.15
    
    # 满意度到STH转化效率
    ETA_CONVERSION = 0.01
    
    # 季票持有者终身价值 (美元)
    LTV = 5000
    
    # STH奖励权重
    LAMBDA_STH = 1.0
    
    # 初始STH数量 (估计值)
    INITIAL_STH = 10000
    
    # 总比赛场次 (用于LTV摊销)
    TOTAL_GAMES = 41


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


def calculate_consumer_surplus(demand, capacity, price, p_ref, sth_params=None):
    """
    计算消费者剩余
    
    基于供需关系计算平均消费者剩余:
    - 供不应求 (D > Cap): 消费者获得正剩余，说明定价"便宜"
    - 供过于求 (D < Cap): 消费者体验负面，说明定价"贵"
    
    Parameters:
    -----------
    demand : float
        潜在需求
    capacity : int
        球馆容量
    price : float
        实际票价
    p_ref : float
        参考票价
    sth_params : STHModelParams
        STH模型参数
    
    Returns:
    --------
    float : 消费者剩余 (可正可负)
    """
    if sth_params is None:
        sth_params = STHModelParams()
    
    demand_ratio = demand / capacity
    
    if demand > capacity:
        # 供不应求：消费者获得正剩余
        # CS = α × (D/Cap - 1) × P_ref
        consumer_surplus = sth_params.ALPHA_SURPLUS * (demand_ratio - 1) * p_ref
    else:
        # 供过于求：消费者体验负面
        # CS = -β × (1 - D/Cap) × P_ref
        consumer_surplus = -sth_params.BETA_DEFICIT * (1 - demand_ratio) * p_ref
    
    return consumer_surplus


def calculate_sth_value_change(consumer_surplus, sales, sth_params=None):
    """
    计算STH价值变化
    
    ΔSTHValue = CS × η × (LTV / 41)
    
    Parameters:
    -----------
    consumer_surplus : float
        消费者剩余
    sales : float
        实际售出票数
    sth_params : STHModelParams
        STH模型参数
    
    Returns:
    --------
    float : STH价值变化 (美元)
    """
    if sth_params is None:
        sth_params = STHModelParams()
    
    # 摊销的LTV
    ltv_per_game = sth_params.LTV / sth_params.TOTAL_GAMES
    
    # STH价值变化 = 消费者剩余 × 转化效率 × 摊销LTV × (销量/容量)
    # 乘以(销量/容量)是因为只有实际观赛的人才能产生满意度
    attendance_ratio = sales / DemandModelParams.CAPACITY
    
    delta_sth_value = consumer_surplus * sth_params.ETA_CONVERSION * ltv_per_game * attendance_ratio
    
    return delta_sth_value


def calculate_revenue(price, state, demand_params=None):
    """
    计算单场比赛收入
    
    Parameters:
    -----------
    price : float
        票价
    state : np.ndarray
        状态向量
    demand_params : DemandModelParams
        需求模型参数
    
    Returns:
    --------
    tuple : (revenue, potential_demand, actual_sales)
    """
    if demand_params is None:
        demand_params = DemandModelParams()
    
    potential_demand = demand_function(state, price, demand_params)
    actual_sales = min(potential_demand, demand_params.CAPACITY)
    revenue = price * actual_sales
    
    return revenue, potential_demand, actual_sales


# ============================================================
# 强化学习环境
# ============================================================

class NBATicketPricingEnv:
    """
    NBA门票动态定价环境 (v2.0)
    
    新特性:
    - 消费者剩余驱动的STH模型
    - 复合奖励函数
    - 支持高精度动作空间
    
    状态空间: [win_rate, opponent_heat, game_progress, is_weekend, curry_playing]
    动作空间: 票价 (可配置的离散档位)
    奖励: 即时收入 + STH价值贡献
    """
    
    def __init__(self, states_data, price_levels=None, demand_params=None, sth_params=None):
        """
        初始化环境
        
        Parameters:
        -----------
        states_data : np.ndarray
            所有主场比赛的状态矩阵 (41 x 5)
        price_levels : list, optional
            票价档位列表
            默认: 高精度离散化 [$150, $160, ..., $650] (51个档位)
        demand_params : DemandModelParams, optional
            需求模型参数
        sth_params : STHModelParams, optional
            STH模型参数
        """
        self.states_data = states_data
        self.n_games = len(states_data)
        
        # 模型参数
        self.demand_params = demand_params if demand_params else DemandModelParams()
        self.sth_params = sth_params if sth_params else STHModelParams()
        
        # 票价档位 - 高精度离散化
        if price_levels is None:
            # 从$150到$650，步长$10，共51个档位
            self.price_levels = list(range(150, 651, 10))
        else:
            self.price_levels = price_levels
        
        self.n_actions = len(self.price_levels)
        
        # 当前比赛索引
        self.current_game = 0
        
        # STH累计数据
        self.cumulative_consumer_surplus = 0
        self.cumulative_sth_value = 0
        
        # 记录历史
        self.history = {
            'prices': [],
            'revenues': [],
            'demands': [],
            'sales': [],
            'consumer_surplus': [],
            'sth_value_change': [],
            'rewards': [],
            'states': []
        }
    
    def reset(self, seed=None):
        """
        重置环境（开始新赛季）
        
        Returns:
        --------
        state : np.ndarray
            初始状态
        info : dict
            额外信息
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.current_game = 0
        self.cumulative_consumer_surplus = 0
        self.cumulative_sth_value = 0
        
        self.history = {
            'prices': [],
            'revenues': [],
            'demands': [],
            'sales': [],
            'consumer_surplus': [],
            'sth_value_change': [],
            'rewards': [],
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
            复合奖励 = 即时收入 + λ × STH价值变化
        terminated : bool
            赛季是否结束
        truncated : bool
            是否被截断
        info : dict
            详细信息
        """
        # 获取当前状态和选择的票价
        current_state = self.states_data[self.current_game]
        price = self.price_levels[action]
        
        # 计算收入
        revenue, potential_demand, actual_sales = calculate_revenue(
            price, current_state, self.demand_params
        )
        
        # 计算消费者剩余
        consumer_surplus = calculate_consumer_surplus(
            potential_demand, 
            self.demand_params.CAPACITY,
            price,
            self.demand_params.P_REF,
            self.sth_params
        )
        
        # 计算STH价值变化
        sth_value_change = calculate_sth_value_change(
            consumer_surplus, 
            actual_sales,
            self.sth_params
        )
        
        # 累计
        self.cumulative_consumer_surplus += consumer_surplus
        self.cumulative_sth_value += sth_value_change
        
        # 复合奖励函数
        # R = Revenue + λ × ΔSTHValue
        # 归一化：以百万美元为单位
        reward_revenue = revenue / 1e6
        reward_sth = self.sth_params.LAMBDA_STH * sth_value_change / 1e6
        reward = reward_revenue + reward_sth
        
        # 记录历史
        self.history['prices'].append(price)
        self.history['revenues'].append(revenue)
        self.history['demands'].append(potential_demand)
        self.history['sales'].append(actual_sales)
        self.history['consumer_surplus'].append(consumer_surplus)
        self.history['sth_value_change'].append(sth_value_change)
        self.history['rewards'].append(reward)
        self.history['states'].append(current_state.copy())
        
        # 移动到下一场比赛
        self.current_game += 1
        
        # 检查是否结束
        terminated = self.current_game >= self.n_games
        truncated = False
        
        # 获取下一个状态
        if terminated:
            next_state = np.zeros(5, dtype=np.float32)
        else:
            next_state = self.states_data[self.current_game].astype(np.float32)
        
        # 详细信息
        info = {
            'game_num': self.current_game,
            'price': price,
            'potential_demand': potential_demand,
            'actual_sales': actual_sales,
            'revenue': revenue,
            'consumer_surplus': consumer_surplus,
            'sth_value_change': sth_value_change,
            'reward_breakdown': {
                'revenue_component': reward_revenue,
                'sth_component': reward_sth
            },
            'sold_out': actual_sales >= self.demand_params.CAPACITY,
            'cumulative_consumer_surplus': self.cumulative_consumer_surplus,
            'cumulative_sth_value': self.cumulative_sth_value
        }
        
        return next_state, reward, terminated, truncated, info
    
    def get_season_summary(self):
        """
        获取赛季总结
        
        Returns:
        --------
        dict : 赛季统计数据
        """
        if len(self.history['revenues']) == 0:
            return None
        
        return {
            # 收入指标
            'total_revenue': sum(self.history['revenues']),
            'avg_revenue_per_game': np.mean(self.history['revenues']),
            
            # 价格指标
            'avg_price': np.mean(self.history['prices']),
            'min_price': min(self.history['prices']),
            'max_price': max(self.history['prices']),
            'price_std': np.std(self.history['prices']),
            
            # 上座率指标
            'avg_attendance': np.mean(self.history['sales']),
            'attendance_rate': np.mean(self.history['sales']) / self.demand_params.CAPACITY,
            'sellout_games': sum(1 for s in self.history['sales'] if s >= self.demand_params.CAPACITY),
            
            # STH指标
            'total_consumer_surplus': self.cumulative_consumer_surplus,
            'total_sth_value': self.cumulative_sth_value,
            'avg_consumer_surplus': np.mean(self.history['consumer_surplus']),
            
            # 奖励指标
            'total_reward': sum(self.history['rewards']),
            
            # 原始数据
            'prices': self.history['prices'].copy(),
            'revenues': self.history['revenues'].copy(),
            'consumer_surplus_history': self.history['consumer_surplus'].copy()
        }
    
    def render(self, mode='human'):
        """渲染当前状态"""
        if self.current_game > 0:
            last_idx = self.current_game - 1
            print(f"Game {self.current_game}: "
                  f"Price=${self.history['prices'][last_idx]}, "
                  f"Sales={self.history['sales'][last_idx]:,.0f}, "
                  f"Revenue=${self.history['revenues'][last_idx]:,.0f}, "
                  f"CS=${self.history['consumer_surplus'][last_idx]:.2f}")


# ============================================================
# 工具函数
# ============================================================

def create_env_with_custom_params(states_data, beta_curry=None, beta_price=None, 
                                   price_step=10, lambda_sth=1.0):
    """
    创建具有自定义参数的环境（用于敏感性分析）
    
    Parameters:
    -----------
    states_data : np.ndarray
        状态数据
    beta_curry : float, optional
        库里效应系数
    beta_price : float, optional
        价格弹性系数
    price_step : int
        价格步长
    lambda_sth : float
        STH奖励权重
    
    Returns:
    --------
    NBATicketPricingEnv : 环境实例
    """
    # 创建自定义需求参数
    demand_params = DemandModelParams()
    if beta_curry is not None:
        demand_params.BETA_CURRY = beta_curry
    if beta_price is not None:
        demand_params.BETA_PRICE = beta_price
    
    # 创建自定义STH参数
    sth_params = STHModelParams()
    sth_params.LAMBDA_STH = lambda_sth
    
    # 价格档位
    price_levels = list(range(150, 651, price_step))
    
    return NBATicketPricingEnv(
        states_data, 
        price_levels=price_levels,
        demand_params=demand_params,
        sth_params=sth_params
    )


# ============================================================
# 测试
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("NBA门票动态定价环境 v2.0 测试")
    print("=" * 70)
    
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
    
    # 创建环境
    env = NBATicketPricingEnv(test_states)
    
    print(f"\n环境配置:")
    print(f"  票价档位数: {env.n_actions}")
    print(f"  票价范围: ${env.price_levels[0]} - ${env.price_levels[-1]}")
    print(f"  票价步长: ${env.price_levels[1] - env.price_levels[0]}")
    
    # 测试运行
    state, info = env.reset()
    
    print(f"\n测试前5场比赛:")
    print("-" * 90)
    print(f"{'Game':<6} {'Price':>8} {'Demand':>10} {'Sales':>10} {'Revenue':>12} {'CS':>10} {'STH':>10}")
    print("-" * 90)
    
    for i in range(5):
        action = env.n_actions // 2  # 选择中间价格
        next_state, reward, terminated, truncated, info = env.step(action)
        
        print(f"{info['game_num']:<6} ${info['price']:>7} {info['potential_demand']:>10,.0f} "
              f"{info['actual_sales']:>10,.0f} ${info['revenue']:>11,.0f} "
              f"${info['consumer_surplus']:>9.2f} ${info['sth_value_change']:>9.2f}")
    
    print(f"\n累计消费者剩余: ${env.cumulative_consumer_surplus:.2f}")
    print(f"累计STH价值: ${env.cumulative_sth_value:.2f}")
