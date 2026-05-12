"""
NBA门票动态定价 - 数据预处理模块
Data Preprocessing Module for NBA Ticket Dynamic Pricing

本模块负责从原始数据中提取强化学习所需的状态特征
"""

import pandas as pd
import numpy as np
from datetime import datetime

# ============================================================
# 常量定义
# ============================================================

# Chase Center 球馆容量
CHASE_CENTER_CAPACITY = 18064

# 参考票价（美元）
REFERENCE_PRICE = 250

# 对手热度分类
OPPONENT_HEAT = {
    # 顶级热门 (D_g = 0.10)
    'LAL': 0.10, 'BOS': 0.10, 'MIA': 0.10,
    
    # 高热度 (D_g = 0.06)
    'PHX': 0.06, 'DAL': 0.06, 'DEN': 0.06, 'MIL': 0.06, 
    'BKN': 0.06, 'NYK': 0.06, 'PHI': 0.06,
    
    # 中等热度 (D_g = 0.03)
    'LAC': 0.03, 'MEM': 0.03, 'MIN': 0.03, 'CLE': 0.03, 
    'ATL': 0.03, 'CHI': 0.03,
    
    # 普通 (D_g = 0.00) - 其他所有球队默认值
}

def get_opponent_heat(opponent_abbr):
    """获取对手热度值"""
    return OPPONENT_HEAT.get(opponent_abbr, 0.00)


def load_and_process_data(game_data_path, attendance_data_path=None):
    """
    加载并处理比赛数据
    
    Parameters:
    -----------
    game_data_path : str
        球员比赛数据Excel路径 (gsw_2023_24_game_by_game.xlsx)
    attendance_data_path : str, optional
        上座率数据路径 (sportsref_download.xls)
    
    Returns:
    --------
    pd.DataFrame : 处理后的主场比赛数据
    """
    
    # 读取比赛数据
    df = pd.read_excel(game_data_path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 提取比赛级别信息
    games = df.groupby(['GAME_ID', 'GAME_DATE', 'MATCHUP', 'WL']).agg({
        'PLAYER_NAME': list
    }).reset_index()
    
    # 按时间排序（所有比赛）
    games = games.sort_values('GAME_DATE').reset_index(drop=True)
    
    # 计算累计胜率 W_g
    games['win'] = (games['WL'] == 'W').astype(int)
    games['cum_wins'] = games['win'].cumsum()
    games['game_num'] = range(1, len(games) + 1)
    games['W_g'] = games['cum_wins'] / games['game_num']
    
    # 标记主场比赛
    games['is_home'] = games['MATCHUP'].str.contains('vs.')
    
    # 提取对手缩写
    games['opponent'] = games['MATCHUP'].apply(
        lambda x: x.split('vs.')[-1].strip() if 'vs.' in x else x.split('@')[-1].strip()
    )
    
    # 筛选主场比赛
    home_games = games[games['is_home']].copy()
    home_games = home_games.reset_index(drop=True)
    home_games['home_game_num'] = range(1, len(home_games) + 1)  # g: 第几场主场
    
    # 计算对手热度
    home_games['D_g_opp'] = home_games['opponent'].apply(get_opponent_heat)
    
    # 检查库里是否出战
    curry_games = set(df[df['PLAYER_NAME'] == 'Stephen Curry']['GAME_ID'].unique())
    home_games['curry_playing'] = home_games['GAME_ID'].isin(curry_games).astype(int)
    
    # 计算星期几和周末标记
    home_games['day_of_week'] = home_games['GAME_DATE'].dt.dayofweek  # 0=Monday, 6=Sunday
    home_games['is_weekend'] = home_games['day_of_week'].isin([4, 5, 6]).astype(int)  # Fri, Sat, Sun
    
    # 选择需要的列
    result = home_games[[
        'home_game_num', 'GAME_DATE', 'opponent', 'WL', 
        'W_g', 'D_g_opp', 'is_weekend', 'curry_playing'
    ]].copy()
    
    result.columns = ['game_num', 'date', 'opponent', 'result', 
                      'win_rate', 'opponent_heat', 'is_weekend', 'curry_playing']
    
    return result


def create_state_features(home_games_df):
    """
    为每场主场比赛创建状态特征向量
    
    Parameters:
    -----------
    home_games_df : pd.DataFrame
        处理后的主场比赛数据
    
    Returns:
    --------
    np.ndarray : 状态特征矩阵 (41 x 5)
    list : 特征名称列表
    """
    
    feature_names = ['win_rate', 'opponent_heat', 'game_progress', 'is_weekend', 'curry_playing']
    
    states = []
    for idx, row in home_games_df.iterrows():
        state = np.array([
            row['win_rate'],                    # W_g: 累计胜率
            row['opponent_heat'],               # D_g^opp: 对手热度
            row['game_num'] / 41,               # 赛季进度 (归一化)
            row['is_weekend'],                  # 周末标记
            row['curry_playing']                # 库里出战标记
        ])
        states.append(state)
    
    return np.array(states), feature_names


def print_data_summary(home_games_df):
    """打印数据摘要"""
    print("=" * 60)
    print("NBA勇士队2023-24赛季主场比赛数据摘要")
    print("=" * 60)
    print(f"总主场比赛数: {len(home_games_df)}")
    print(f"胜场: {(home_games_df['result'] == 'W').sum()}")
    print(f"负场: {(home_games_df['result'] == 'L').sum()}")
    print(f"库里出战场次: {home_games_df['curry_playing'].sum()}")
    print(f"周末比赛场次: {home_games_df['is_weekend'].sum()}")
    print()
    print("对手热度分布:")
    print(home_games_df['opponent_heat'].value_counts().sort_index())
    print()
    print("前10场比赛:")
    print(home_games_df.head(10).to_string())


if __name__ == "__main__":
    # 测试数据加载
    import os
    
    # 假设数据文件路径
    game_data_path = "/mnt/user-data/uploads/gsw_2023_24_game_by_game.xlsx"
    
    if os.path.exists(game_data_path):
        home_games = load_and_process_data(game_data_path)
        print_data_summary(home_games)
        
        states, feature_names = create_state_features(home_games)
        print(f"\n状态特征矩阵形状: {states.shape}")
        print(f"特征名称: {feature_names}")
    else:
        print(f"数据文件不存在: {game_data_path}")
