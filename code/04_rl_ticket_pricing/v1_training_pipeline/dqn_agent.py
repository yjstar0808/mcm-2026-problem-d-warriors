"""
NBA门票动态定价 - DQN智能体模块
DQN Agent Module for NBA Ticket Dynamic Pricing

本模块实现Deep Q-Network算法
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple
import random

# 经验回放元组
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))


class ReplayBuffer:
    """
    经验回放缓冲区
    
    用于存储和采样训练经验，打破数据相关性
    """
    
    def __init__(self, capacity=50000):
        """
        Parameters:
        -----------
        capacity : int
            缓冲区最大容量
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, next_state, reward, done):
        """添加一条经验"""
        self.buffer.append(Transition(state, action, next_state, reward, done))
    
    def sample(self, batch_size):
        """随机采样一批经验"""
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))
        
        states = torch.FloatTensor(np.array(batch.state))
        actions = torch.LongTensor(batch.action)
        next_states = torch.FloatTensor(np.array(batch.next_state))
        rewards = torch.FloatTensor(batch.reward)
        dones = torch.FloatTensor(batch.done)
        
        return states, actions, next_states, rewards, dones
    
    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Q值网络
    
    输入: 状态向量 (5维)
    输出: 每个动作的Q值 (10维，对应10个票价档位)
    
    网络结构:
    - 输入层: 5个神经元
    - 隐藏层1: 128个神经元, ReLU激活
    - 隐藏层2: 128个神经元, ReLU激活
    - 隐藏层3: 64个神经元, ReLU激活
    - 输出层: 10个神经元 (票价档位数)
    """
    
    def __init__(self, state_dim, action_dim, hidden_dims=[128, 128, 64]):
        """
        Parameters:
        -----------
        state_dim : int
            状态维度
        action_dim : int
            动作数量
        hidden_dims : list
            隐藏层维度列表
        """
        super(QNetwork, self).__init__()
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """前向传播"""
        return self.network(x)


class DQNAgent:
    """
    DQN智能体
    
    实现Deep Q-Network算法，包括:
    - 经验回放
    - 目标网络
    - ε-贪婪探索
    """
    
    def __init__(
        self,
        state_dim,
        action_dim,
        learning_rate=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=50000,
        batch_size=64,
        target_update_freq=10,
        hidden_dims=[128, 128, 64],
        device=None
    ):
        """
        Parameters:
        -----------
        state_dim : int
            状态维度
        action_dim : int
            动作数量
        learning_rate : float
            学习率
        gamma : float
            折扣因子
        epsilon_start : float
            初始探索率
        epsilon_end : float
            最终探索率
        epsilon_decay : float
            探索率衰减系数
        buffer_size : int
            经验回放缓冲区大小
        batch_size : int
            批量大小
        target_update_freq : int
            目标网络更新频率（每多少个episode更新一次）
        hidden_dims : list
            隐藏层维度
        device : str
            计算设备 ('cpu' 或 'cuda')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # 设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Q网络和目标网络
        self.q_network = QNetwork(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # 经验回放
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # 训练统计
        self.training_step = 0
        self.episode_count = 0
        self.losses = []
    
    def select_action(self, state, evaluate=False):
        """
        选择动作
        
        Parameters:
        -----------
        state : np.ndarray
            当前状态
        evaluate : bool
            是否为评估模式（不使用探索）
        
        Returns:
        --------
        int : 动作索引
        """
        if not evaluate and random.random() < self.epsilon:
            # 探索：随机选择动作
            return random.randrange(self.action_dim)
        else:
            # 利用：选择Q值最大的动作
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax(dim=1).item()
    
    def store_transition(self, state, action, next_state, reward, done):
        """存储经验"""
        self.replay_buffer.push(state, action, next_state, reward, done)
    
    def update(self):
        """
        更新Q网络
        
        使用Bellman方程:
        Q(s,a) ← r + γ * max_a' Q_target(s', a')
        
        Returns:
        --------
        float : 损失值
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # 采样批量经验
        states, actions, next_states, rewards, dones = self.replay_buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_states = next_states.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)
        
        # 计算当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        # 计算损失
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        
        self.optimizer.step()
        
        self.training_step += 1
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def end_episode(self):
        """结束一个episode"""
        self.episode_count += 1
        self.decay_epsilon()
        
        # 定期更新目标网络
        if self.episode_count % self.target_update_freq == 0:
            self.update_target_network()
    
    def get_q_values(self, state):
        """
        获取状态的所有Q值
        
        Parameters:
        -----------
        state : np.ndarray
            状态向量
        
        Returns:
        --------
        np.ndarray : 所有动作的Q值
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().squeeze()
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode_count': self.episode_count,
            'training_step': self.training_step
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode_count = checkpoint['episode_count']
        self.training_step = checkpoint['training_step']


# ============================================================
# 测试智能体
# ============================================================

if __name__ == "__main__":
    # 创建智能体
    state_dim = 5
    action_dim = 10
    
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995
    )
    
    print("=" * 60)
    print("DQN智能体测试")
    print("=" * 60)
    print(f"设备: {agent.device}")
    print(f"Q网络结构:\n{agent.q_network}")
    
    # 测试动作选择
    test_state = np.array([0.5, 0.06, 0.5, 1, 1], dtype=np.float32)
    
    print(f"\n测试状态: {test_state}")
    print(f"Q值: {agent.get_q_values(test_state)}")
    
    for i in range(5):
        action = agent.select_action(test_state)
        print(f"选择的动作 (探索): {action}")
    
    action = agent.select_action(test_state, evaluate=True)
    print(f"选择的动作 (利用): {action}")
    
    # 测试经验存储
    for i in range(100):
        state = np.random.random(5).astype(np.float32)
        action = random.randrange(action_dim)
        next_state = np.random.random(5).astype(np.float32)
        reward = random.random() * 10
        done = random.random() > 0.9
        agent.store_transition(state, action, next_state, reward, done)
    
    print(f"\n经验回放缓冲区大小: {len(agent.replay_buffer)}")
    
    # 测试更新
    loss = agent.update()
    print(f"训练损失: {loss:.4f}" if loss else "缓冲区不足，未训练")
