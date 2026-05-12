#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA球队主模型：Revenue、Cost、Team_Value计算
基于2023-24赛季Golden State Warriors真实数据
"""

import numpy as np
from typing import Dict, Tuple


class MainModel:
    """
    NBA球队综合价值评估主模型
    
    核心功能：
    1. Revenue计算（门票、媒体、赞助）
    2. Cost计算（薪资、运营、奢侈税）
    3. Team_Value计算（基于Win_Rate的线性模型）
    4. Q函数（决策目标函数）
    
    设计理念：
    - Revenue在伤病场景下为定值（大球市+售罄效应）
    - Win_Rate只影响Team_Value，不影响Net_Profit
    - 单赛季决策优化，非长期估值
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        base_salary: float = 215.3,
        luxury_tax_line: float = 165.294
    ):
        """
        初始化主模型
        
        Args:
            alpha: Net_Profit权重（短期利润）
            beta: Team_Value权重（长期价值）
            base_salary: 当前球队总薪资 ($M)
            luxury_tax_line: 奢侈税线 ($M)
        """
        self.alpha = alpha
        self.beta = beta
        self.base_salary = base_salary
        self.luxury_tax_line = luxury_tax_line
        
        # Revenue参数（基于2023-24赛季勇士队数据和RL最优结果）
        self.R_gate = 413.67  # Q-Learning动态定价最优收入 ($M)
        self.R_media = 150.0  # 媒体分成（全国+地方）($M)
        self.R_sponsor_base = 100.0  # 赞助基准收入 ($M)
        
        # Cost参数
        self.C_ops = 150.0  # 运营成本（不含薪资）($M)
        
        # ===== Team_Value参数（Forbes对数回归模型）=====
        # log(Value) = θ₀ + θ₁×log(Revenue) + θ₂×Win_Rate_season + θ₃×log(Market) + θ₄×Brand
        self.theta_0 = 1.8   # 截距
        self.theta_1 = 0.8   # Revenue弹性
        self.theta_2 = 0.5   # 胜率影响
        self.theta_3 = 0.3   # 市场规模
        self.theta_4 = 0.4   # 品牌溢价
        self.market = 4.7    # 湾区人口（百万）
        self.brand_premium = 1.2  # 勇士品牌系数
        
        print("=" * 70)
        print("主模型初始化完成")
        print("=" * 70)
        print(f"权重: α={alpha}, β={beta}")
        print(f"基础参数:")
        print(f"  门票收入: ${self.R_gate:.2f}M")
        print(f"  媒体收入: ${self.R_media:.2f}M")
        print(f"  赞助基准: ${self.R_sponsor_base:.2f}M")
        print(f"  运营成本: ${self.C_ops:.2f}M")
        print(f"  Team_Value: Forbes对数回归模型（θ={[self.theta_0, self.theta_1, self.theta_2, self.theta_3, self.theta_4]}）")
        print()
    
    def calculate_revenue(self, curry_healthy: bool = True) -> Tuple[float, Dict]:
        """
        计算Revenue（门票+媒体+赞助）
        
        关键假设（单赛季决策场景）：
        1. R_gate固定：Chase Center满座（100%售罄），已达容量上限
        2. R_media固定：多年合同，单赛季胜率不影响
        3. R_sponsor：只受Curry效应影响
        
        Args:
            curry_healthy: Curry是否健康
        
        Returns:
            (总收入, 明细字典)
        """
        # 门票收入（RL最优定价，不受Win_Rate影响）
        R_gate = self.R_gate
        
        # 媒体收入（合同固定）
        R_media = self.R_media
        
        # 赞助收入（Curry效应）
        star_factor = 1.0 if curry_healthy else 0.6
        R_sponsor = self.R_sponsor_base * star_factor
        
        revenue = R_gate + R_media + R_sponsor
        
        details = {
            'R_gate': R_gate,
            'R_media': R_media,
            'R_sponsor': R_sponsor,
            'curry_healthy': curry_healthy,
            'star_factor': star_factor
        }
        
        return revenue, details
    
    def calculate_luxury_tax(self, delta_salary: float) -> float:
        """
        计算奢侈税（增量方法）
        
        NBA奢侈税累进税率：
        - $0-5M: 1.5x
        - $5-10M: 1.75x
        - $10-15M: 2.5x
        - $15-20M: 3.25x
        - $20M+: 4.75x
        
        Args:
            delta_salary: 新增薪资 ($M)
        
        Returns:
            增量奢侈税 ($M)
        """
        if delta_salary <= 0:
            return 0.0
        
        # 当前超出金额
        current_over = max(self.base_salary - self.luxury_tax_line, 0)
        
        # 新增后超出金额
        new_over = max(self.base_salary + delta_salary - self.luxury_tax_line, 0)
        
        # 如果原本和新增后都没超
        if new_over == 0:
            return 0.0
        
        # 税率分档
        brackets = [
            (5, 1.5),
            (5, 1.75),
            (5, 2.5),
            (5, 3.25),
            (float('inf'), 4.75)
        ]
        
        # 计算原有超出的税
        tax_before = 0.0
        remaining = current_over
        for bracket_size, rate in brackets:
            if remaining <= 0:
                break
            taxable = min(remaining, bracket_size)
            tax_before += taxable * rate
            remaining -= taxable
        
        # 计算新增后的税
        tax_after = 0.0
        remaining = new_over
        for bracket_size, rate in brackets:
            if remaining <= 0:
                break
            taxable = min(remaining, bracket_size)
            tax_after += taxable * rate
            remaining -= taxable
        
        # 返回增量税
        return tax_after - tax_before
    
    def calculate_cost(self, delta_salary: float = 0) -> Tuple[float, Dict]:
        """
        计算Cost（薪资+运营+奢侈税）
        
        Args:
            delta_salary: 新增薪资（交易成本）($M)
        
        Returns:
            (总成本, 明细字典)
        """
        # 薪资成本
        C_salary = self.base_salary + delta_salary
        
        # 运营成本
        C_ops = self.C_ops
        
        # 奢侈税（增量）
        C_luxury = self.calculate_luxury_tax(delta_salary)
        
        cost = C_salary + C_ops + C_luxury
        
        details = {
            'C_salary': C_salary,
            'C_ops': C_ops,
            'C_luxury': C_luxury,
            'delta_salary': delta_salary,
            'effective_tax_rate': C_luxury / delta_salary if delta_salary > 0 else 0
        }
        
        return cost, details
    
    def calculate_team_value(self, win_rate: float, revenue: float) -> Tuple[float, Dict]:
        """
        计算Team_Value（Forbes对数回归模型）
        
        模型：log(Value) = θ₀ + θ₁×log(Revenue) + θ₂×Win_Rate_5yr + 
                           θ₃×log(Market) + θ₄×Brand_Premium
        
        简化为单赛季决策版本：
        log(Value) = θ₀ + θ₁×log(Revenue) + θ₂×Win_Rate_season + 
                     θ₃×log(Market) + θ₄×Brand_Premium
        
        参数说明：
        - θ₀ = 1.8（截距）
        - θ₁ = 0.8（收入弹性）
        - θ₂ = 0.5（胜率影响）- 原本用5年均值，这里用当前赛季胜率
        - θ₃ = 0.3（市场规模）
        - θ₄ = 0.4（品牌溢价）
        
        固定参数：
        - Market = 4.7M（湾区人口，百万）
        - Brand_Premium = 1.2（勇士队Dynasty品牌效应）
        - Revenue = 来自主模型计算（动态）
        
        Args:
            win_rate: 当前赛季胜率 (0-1)
            revenue: 年收入 ($M) - 来自主模型
        
        Returns:
            (球队估值, 明细字典)
        """
        import numpy as np
        
        # Forbes模型参数（基于历史数据回归）
        theta_0 = 1.8    # 截距
        theta_1 = 0.8    # log(Revenue)系数
        theta_2 = 0.5    # Win_Rate系数
        theta_3 = 0.3    # log(Market)系数
        theta_4 = 0.4    # Brand_Premium系数
        
        # 固定参数
        market = 4.7     # 湾区人口（百万）
        brand_premium = 1.2  # 勇士队品牌系数
        
        # Forbes对数回归模型
        log_value = (theta_0 + 
                     theta_1 * np.log(revenue) + 
                     theta_2 * win_rate + 
                     theta_3 * np.log(market) + 
                     theta_4 * brand_premium)
        
        # 转换回实际估值（$M）
        value = np.exp(log_value)
        
        details = {
            'log_value': log_value,
            'value': value,
            'win_rate': win_rate,
            'revenue': revenue,
            'market': market,
            'brand_premium': brand_premium,
            'theta_0': theta_0,
            'theta_1': theta_1,
            'theta_2': theta_2,
            'theta_3': theta_3,
            'theta_4': theta_4
        }
        
        return value, details
    
    def calculate_q(
        self,
        win_rate: float,
        delta_salary: float = 0,
        curry_healthy: bool = True
    ) -> Dict:
        """
        计算Q值（决策目标函数）
        
        Q = α × Net_Profit + β × Team_Value
        
        Args:
            win_rate: 当前赛季胜率
            delta_salary: 新增薪资（交易成本）
            curry_healthy: Curry是否健康
        
        Returns:
            完整评估结果字典
        """
        # 计算Revenue
        revenue, revenue_details = self.calculate_revenue(curry_healthy)
        
        # 计算Cost
        cost, cost_details = self.calculate_cost(delta_salary)
        
        # 计算Net_Profit
        net_profit = revenue - cost
        
        # 计算Team_Value（传入revenue）
        team_value, value_details = self.calculate_team_value(win_rate, revenue)
        
        # 计算Q值
        q_value = self.alpha * net_profit + self.beta * team_value
        
        return {
            'q_value': q_value,
            'net_profit': net_profit,
            'team_value': team_value,
            'revenue': revenue,
            'cost': cost,
            'win_rate': win_rate,
            'revenue_details': revenue_details,
            'cost_details': cost_details,
            'value_details': value_details
        }
    
    def compare_scenarios(
        self,
        win_rate_no_trade: float,
        win_rate_with_trade: float,
        trade_cost: float,
        curry_healthy: bool = True
    ) -> Dict:
        """
        对比交易vs不交易场景
        
        Args:
            win_rate_no_trade: 不交易时的胜率
            win_rate_with_trade: 交易后的胜率
            trade_cost: 交易成本
            curry_healthy: Curry是否健康
        
        Returns:
            对比结果字典
        """
        # 计算不交易Q值
        q_no_trade = self.calculate_q(win_rate_no_trade, 0, curry_healthy)
        
        # 计算交易后Q值
        q_with_trade = self.calculate_q(win_rate_with_trade, trade_cost, curry_healthy)
        
        # 计算差异
        delta_q = q_with_trade['q_value'] - q_no_trade['q_value']
        should_trade = delta_q > 0
        
        return {
            'no_trade': q_no_trade,
            'with_trade': q_with_trade,
            'delta_q': delta_q,
            'should_trade': should_trade,
            'trade_cost': trade_cost
        }


if __name__ == "__main__":
    # 测试主模型
    model = MainModel(alpha=0.5, beta=0.5)
    
    print("=" * 70)
    print("测试场景1：Curry健康，不交易")
    print("=" * 70)
    result1 = model.calculate_q(win_rate=0.585, delta_salary=0, curry_healthy=True)
    print(f"Q值: {result1['q_value']:.2f}")
    print(f"Net_Profit: ${result1['net_profit']:.2f}M")
    print(f"Team_Value: ${result1['team_value']:.0f}M")
    print(f"Revenue: ${result1['revenue']:.2f}M")
    print(f"Cost: ${result1['cost']:.2f}M")
    
    print("\n" + "=" * 70)
    print("测试场景2：Curry受伤，不交易")
    print("=" * 70)
    result2 = model.calculate_q(win_rate=0.556, delta_salary=0, curry_healthy=False)
    print(f"Q值: {result2['q_value']:.2f}")
    print(f"Net_Profit: ${result2['net_profit']:.2f}M")
    print(f"Team_Value: ${result2['team_value']:.0f}M")
    print(f"Revenue: ${result2['revenue']:.2f}M (降低 ${result1['revenue']-result2['revenue']:.2f}M)")
    
    print("\n" + "=" * 70)
    print("测试场景3：Curry受伤，交易$14M球员")
    print("=" * 70)
    result3 = model.calculate_q(win_rate=0.582, delta_salary=14.0, curry_healthy=False)
    print(f"Q值: {result3['q_value']:.2f}")
    print(f"Net_Profit: ${result3['net_profit']:.2f}M")
    print(f"Team_Value: ${result3['team_value']:.0f}M")
    print(f"奢侈税: ${result3['cost_details']['C_luxury']:.2f}M")
    print(f"有效税率: {result3['cost_details']['effective_tax_rate']:.2f}x")
    
    print(f"\nΔQ = {result3['q_value'] - result2['q_value']:+.2f} → 交易{'值得' if result3['q_value'] > result2['q_value'] else '不值得'}")
