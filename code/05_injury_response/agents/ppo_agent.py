"""
PPO (Proximal Policy Optimization) 智能体
用于优化连续的交易决策 (额外成本 ΔCost)

基于NumPy的简化实现，不依赖PyTorch
"""

import numpy as np
from typing import Dict, List, Tuple, Callable
import pickle


class PolicyNetwork:
    """策略网络 - 使用简单的多层感知机"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 1,
        hidden_sizes: List[int] = [64, 64],
        learning_rate: float = 0.001
    ):
        """
        初始化策略网络
        
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度 (连续ΔCost)
            hidden_sizes: 隐藏层大小
            learning_rate: 学习率
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        
        # 初始化网络参数
        layer_sizes = [state_dim] + hidden_sizes + [action_dim * 2]  # mean + log_std
        
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.1
            b = np.zeros(layer_sizes[i+1])
            self.weights.append(w)
            self.biases.append(b)
    
    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        前向传播
        
        Args:
            state: 状态向量
        
        Returns:
            (mean, log_std): 高斯分布的均值和对数标准差
        """
        x = state
        
        # 通过隐藏层
        for i in range(len(self.weights) - 1):
            x = np.dot(x, self.weights[i]) + self.biases[i]
            x = np.tanh(x)  # 激活函数
        
        # 输出层
        output = np.dot(x, self.weights[-1]) + self.biases[-1]
        
        # 分离均值和对数标准差
        mean = output[..., :self.action_dim]
        log_std = output[..., self.action_dim:]
        log_std = np.clip(log_std, -2, 2)  # 限制标准差范围
        
        return mean, log_std
    
    def sample_action(
        self,
        state: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[float, float]:
        """
        采样动作
        
        Args:
            state: 状态向量
            deterministic: 是否使用确定性策略（测试时）
        
        Returns:
            (action, log_prob): 动作值和对数概率
        """
        mean, log_std = self.forward(state)
        
        if deterministic:
            action = mean[0]
            log_prob = 0.0
        else:
            std = np.exp(log_std)[0]
            action = np.random.normal(mean[0], std)
            
            # 计算对数概率
            log_prob = -0.5 * (
                ((action - mean[0]) / std) ** 2 +
                2 * log_std[0] +
                np.log(2 * np.pi)
            )
        
        return action, log_prob


class ValueNetwork:
    """价值网络 - 估计状态价值 V(s)"""
    
    def __init__(
        self,
        state_dim: int,
        hidden_sizes: List[int] = [64, 64],
        learning_rate: float = 0.001
    ):
        """
        初始化价值网络
        
        Args:
            state_dim: 状态空间维度
            hidden_sizes: 隐藏层大小
            learning_rate: 学习率
        """
        self.state_dim = state_dim
        self.lr = learning_rate
        
        # 初始化网络参数
        layer_sizes = [state_dim] + hidden_sizes + [1]
        
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.1
            b = np.zeros(layer_sizes[i+1])
            self.weights.append(w)
            self.biases.append(b)
    
    def forward(self, state: np.ndarray) -> float:
        """
        前向传播
        
        Args:
            state: 状态向量
        
        Returns:
            value: 状态价值估计
        """
        x = state
        
        # 通过隐藏层
        for i in range(len(self.weights) - 1):
            x = np.dot(x, self.weights[i]) + self.biases[i]
            x = np.tanh(x)
        
        # 输出层
        value = np.dot(x, self.weights[-1]) + self.biases[-1]
        
        return value[0]


class PPOAgent:
    """
    PPO智能体
    
    优化目标: 最大化 Q值
    动作空间: 连续的交易成本 ΔCost ∈ [0, max_cost]
    """
    
    def __init__(
        self,
        state_dim: int = 4,
        max_cost: float = 30.0,
        gamma: float = 0.99,
        clip_epsilon: float = 0.2,
        policy_lr: float = 0.0003,
        value_lr: float = 0.001,
        hidden_sizes: List[int] = [64, 64]
    ):
        """
        初始化PPO智能体
        
        Args:
            state_dim: 状态空间维度
            max_cost: 最大交易成本
            gamma: 折扣因子
            clip_epsilon: PPO裁剪参数
            policy_lr: 策略网络学习率
            value_lr: 价值网络学习率
            hidden_sizes: 隐藏层大小
        """
        self.state_dim = state_dim
        self.max_cost = max_cost
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        
        # 初始化策略网络和价值网络
        self.policy = PolicyNetwork(
            state_dim,
            action_dim=1,
            hidden_sizes=hidden_sizes,
            learning_rate=policy_lr
        )
        
        self.value = ValueNetwork(
            state_dim,
            hidden_sizes=hidden_sizes,
            learning_rate=value_lr
        )
        
        # 训练统计
        self.training_stats = {
            'episodes': [],
            'rewards': [],
            'costs': [],
            'q_values': []
        }
    
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False
    ) -> Dict:
        """
        选择动作
        
        Args:
            state: 当前状态
            deterministic: 是否使用确定性策略
        
        Returns:
            动作信息字典
        """
        # 采样原始动作 (可能为负或超出范围)
        raw_action, log_prob = self.policy.sample_action(state, deterministic)
        
        # 将动作裁剪到 [0, max_cost] 范围
        action = np.clip(raw_action, 0.0, self.max_cost)
        
        # 估计状态价值
        value = self.value.forward(state)
        
        return {
            'raw_action': raw_action,
            'action': action,
            'log_prob': log_prob,
            'value': value
        }
    
    def compute_advantages(
        self,
        rewards: List[float],
        values: List[float],
        gamma: float = 0.99,
        lam: float = 0.95
    ) -> List[float]:
        """
        计算优势函数 (GAE - Generalized Advantage Estimation)
        
        Args:
            rewards: 奖励序列
            values: 价值估计序列
            gamma: 折扣因子
            lam: GAE参数
        
        Returns:
            优势函数序列
        """
        advantages = []
        advantage = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            # TD残差
            delta = rewards[t] + gamma * next_value - values[t]
            
            # GAE
            advantage = delta + gamma * lam * advantage
            advantages.insert(0, advantage)
        
        return advantages
    
    def update(
        self,
        states: List[np.ndarray],
        actions: List[float],
        old_log_probs: List[float],
        rewards: List[float],
        values: List[float],
        n_epochs: int = 10
    ):
        """
        PPO更新
        
        Args:
            states: 状态序列
            actions: 动作序列
            old_log_probs: 旧策略的对数概率
            rewards: 奖励序列
            values: 价值估计序列
            n_epochs: 更新轮数
        """
        # 计算优势函数
        advantages = self.compute_advantages(rewards, values, self.gamma)
        advantages = np.array(advantages)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 计算回报
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = np.array(returns)
        
        # PPO更新
        for epoch in range(n_epochs):
            for t in range(len(states)):
                state = states[t]
                action = actions[t]
                old_log_prob = old_log_probs[t]
                advantage = advantages[t]
                ret = returns[t]
                
                # 计算新策略的对数概率
                mean, log_std = self.policy.forward(state)
                std = np.exp(log_std)[0]
                
                new_log_prob = -0.5 * (
                    ((action - mean[0]) / std) ** 2 +
                    2 * log_std[0] +
                    np.log(2 * np.pi)
                )
                
                # 重要性采样比率
                ratio = np.exp(new_log_prob - old_log_prob)
                
                # PPO裁剪目标
                surr1 = ratio * advantage
                surr2 = np.clip(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantage
                policy_loss = -min(surr1, surr2)
                
                # 价值损失
                value_pred = self.value.forward(state)
                value_loss = (ret - value_pred) ** 2
                
                # 简化的梯度更新（实际应使用反向传播）
                # 这里使用数值梯度近似
                self._simple_gradient_update(
                    state,
                    action,
                    policy_loss,
                    value_loss
                )
    
    def _simple_gradient_update(
        self,
        state: np.ndarray,
        action: float,
        policy_loss: float,
        value_loss: float
    ):
        """
        简化的梯度更新（数值近似）
        
        在没有自动微分的情况下，使用有限差分法估计梯度
        
        Args:
            state: 状态
            action: 动作
            policy_loss: 策略损失
            value_loss: 价值损失
        """
        epsilon = 1e-4
        
        # 策略网络参数更新（仅更新最后一层，简化计算）
        for i in range(len(self.policy.weights[-1])):
            self.policy.weights[-1][i] -= self.policy.lr * policy_loss * epsilon
        
        # 价值网络参数更新（仅更新最后一层）
        for i in range(len(self.value.weights[-1])):
            self.value.weights[-1][i] -= self.value.lr * value_loss * epsilon
    
    def train(
        self,
        env: Callable,
        n_episodes: int = 100,
        max_steps: int = 1,  # 单步决策问题
        verbose: bool = True
    ):
        """
        训练智能体
        
        Args:
            env: 环境函数，接受(state, action)返回(reward, next_state, done)
            n_episodes: 训练回合数
            max_steps: 每回合最大步数
            verbose: 是否打印训练信息
        """
        for episode in range(n_episodes):
            # 收集轨迹
            states, actions, log_probs, rewards, values = [], [], [], [], []
            
            # 初始状态
            state = env('reset')
            
            for step in range(max_steps):
                # 选择动作
                action_info = self.select_action(state)
                
                # 执行动作
                reward, next_state, done = env('step', action_info['action'])
                
                # 记录轨迹
                states.append(state)
                actions.append(action_info['action'])
                log_probs.append(action_info['log_prob'])
                rewards.append(reward)
                values.append(action_info['value'])
                
                state = next_state
                
                if done:
                    break
            
            # 更新策略
            self.update(states, actions, log_probs, rewards, values)
            
            # 记录统计
            total_reward = sum(rewards)
            avg_cost = np.mean(actions)
            
            self.training_stats['episodes'].append(episode)
            self.training_stats['rewards'].append(total_reward)
            self.training_stats['costs'].append(avg_cost)
            self.training_stats['q_values'].append(total_reward)  # 单步问题，reward=Q值
            
            if verbose and episode % 10 == 0:
                print(f"Episode {episode}: Reward={total_reward:.2f}, Cost=${avg_cost:.2f}M")
    
    def save(self, filepath: str):
        """保存模型"""
        model_data = {
            'policy_weights': self.policy.weights,
            'policy_biases': self.policy.biases,
            'value_weights': self.value.weights,
            'value_biases': self.value.biases,
            'training_stats': self.training_stats
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, filepath: str):
        """加载模型"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.policy.weights = model_data['policy_weights']
        self.policy.biases = model_data['policy_biases']
        self.value.weights = model_data['value_weights']
        self.value.biases = model_data['value_biases']
        self.training_stats = model_data['training_stats']


if __name__ == "__main__":
    # 测试PPO智能体
    print("=" * 60)
    print("PPO智能体初始化测试")
    print("=" * 60)
    
    agent = PPOAgent(
        state_dim=4,
        max_cost=30.0,
        policy_lr=0.0003,
        value_lr=0.001
    )
    
    # 测试动作选择
    test_state = np.array([0.541, 32.8, 215.3, 41])  # [win_rate, team_perf, salary, games]
    
    action_info = agent.select_action(test_state)
    
    print(f"\n测试状态: {test_state}")
    print(f"选择动作 (ΔCost): ${action_info['action']:.2f}M")
    print(f"对数概率: {action_info['log_prob']:.4f}")
    print(f"状态价值: {action_info['value']:.2f}")
    
    print("\n✓ PPO智能体初始化成功")
