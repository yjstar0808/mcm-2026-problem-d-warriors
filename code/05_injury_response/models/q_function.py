"""
Q函数模型
计算球队价值目标函数，整合净利润和球队估值
"""

import numpy as np
from typing import Dict


class QFunctionCalculator:
    """
    Q函数计算器
    
    Q = α × Net_Profit + β × Team_Value
    
    其中:
    - α: 利润权重
    - β: 估值权重
    - α + β = 1
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        base_net_profit: float = 142.0,  # $M
        base_team_value: float = 8800.0,  # $M
        base_win_rate: float = 0.585
    ):
        """
        初始化Q函数计算器
        
        Args:
            alpha: 净利润权重 (默认0.5)
            beta: 球队估值权重 (默认0.5)
            base_net_profit: 基准净利润 ($M)
            base_team_value: 基准球队估值 ($M)
            base_win_rate: 基准胜率
        """
        if not np.isclose(alpha + beta, 1.0):
            raise ValueError(f"α + β 必须等于 1, 当前: {alpha} + {beta} = {alpha + beta}")
        
        self.alpha = alpha
        self.beta = beta
        self.base_net_profit = base_net_profit
        self.base_team_value = base_team_value
        self.base_win_rate = base_win_rate
    
    def calculate_net_profit(
        self,
        base_profit: float,
        additional_cost: float,
        luxury_tax_penalty: float = 0.0
    ) -> float:
        """
        计算调整后的净利润
        
        Args:
            base_profit: 基准净利润 ($M)
            additional_cost: 额外交易成本 ($M)
            luxury_tax_penalty: 奢侈税惩罚 ($M)
        
        Returns:
            调整后的净利润 ($M)
        """
        return base_profit - additional_cost - luxury_tax_penalty
    
    def calculate_team_value(
        self,
        win_rate: float,
        revenue: float = 800.0,
        base_value: float = 8800.0
    ) -> float:
        """
        计算球队估值
        
        简化模型: 基于胜率和营收的线性估值模型
        
        Team_Value = base_value + win_rate_effect + revenue_effect
        
        Args:
            win_rate: 赛季胜率 (0-1)
            revenue: 年营收 ($M)
            base_value: 基准估值 ($M)
        
        Returns:
            球队估值 ($M)
        """
        # 胜率每提高1%, 估值增加约$50M
        # 基准胜率为0.585
        win_rate_effect = (win_rate - self.base_win_rate) * 5000
        
        # 营收每增加$1M, 估值增加约$10M
        # 基准营收为$800M
        revenue_effect = (revenue - 800.0) * 10
        
        team_value = base_value + win_rate_effect + revenue_effect
        
        return max(team_value, 0)  # 确保估值非负
    
    def calculate_luxury_tax(
        self,
        current_salary: float,
        additional_salary: float,
        luxury_tax_line: float = 165.294
    ) -> float:
        """
        计算奢侈税惩罚
        
        NBA奢侈税采用累进税率:
        - 第一档 ($0-5M): 1.5x
        - 第二档 ($5-10M): 1.75x
        - 第三档 ($10-15M): 2.5x
        - 第四档 ($15-20M): 3.25x
        - 第五档 ($20M+): 4.75x
        
        Args:
            current_salary: 当前总薪资 ($M)
            additional_salary: 额外薪资 ($M)
            luxury_tax_line: 奢侈税线 ($M)
        
        Returns:
            奢侈税总额 ($M)
        """
        total_salary = current_salary + additional_salary
        over_luxury = total_salary - luxury_tax_line
        
        if over_luxury <= 0:
            return 0.0
        
        # 累进税率计算
        tax = 0.0
        remaining = over_luxury
        
        # 税率分档
        brackets = [
            (5, 1.5),   # 第一档: $0-5M
            (5, 1.75),  # 第二档: $5-10M
            (5, 2.5),   # 第三档: $10-15M
            (5, 3.25),  # 第四档: $15-20M
            (float('inf'), 4.75)  # 第五档: $20M+
        ]
        
        for bracket_size, rate in brackets:
            if remaining <= 0:
                break
            
            taxable = min(remaining, bracket_size)
            tax += taxable * rate
            remaining -= taxable
        
        return tax
    
    def calculate_q_value(
        self,
        net_profit: float,
        team_value: float
    ) -> float:
        """
        计算Q值
        
        Args:
            net_profit: 净利润 ($M)
            team_value: 球队估值 ($M)
        
        Returns:
            Q值
        """
        return self.alpha * net_profit + self.beta * team_value
    
    def evaluate_trade_decision(
        self,
        win_rate_no_trade: float,
        win_rate_with_trade: float,
        trade_cost: float,
        current_salary: float = 215.3,
        revenue: float = 800.0
    ) -> Dict:
        """
        评估交易决策的完整Q值影响
        
        Args:
            win_rate_no_trade: 不交易时的胜率
            win_rate_with_trade: 交易后的胜率
            trade_cost: 交易成本 ($M)
            current_salary: 当前总薪资 ($M)
            revenue: 年营收 ($M)
        
        Returns:
            交易评估结果字典
        """
        # 情景A: 不交易
        profit_no_trade = self.calculate_net_profit(
            self.base_net_profit,
            additional_cost=0,
            luxury_tax_penalty=0
        )
        
        value_no_trade = self.calculate_team_value(
            win_rate_no_trade,
            revenue,
            self.base_team_value
        )
        
        q_no_trade = self.calculate_q_value(profit_no_trade, value_no_trade)
        
        # 情景B: 交易
        # 计算奢侈税惩罚
        luxury_tax = self.calculate_luxury_tax(
            current_salary,
            trade_cost
        )
        
        profit_with_trade = self.calculate_net_profit(
            self.base_net_profit,
            additional_cost=trade_cost,
            luxury_tax_penalty=luxury_tax
        )
        
        value_with_trade = self.calculate_team_value(
            win_rate_with_trade,
            revenue,
            self.base_team_value
        )
        
        q_with_trade = self.calculate_q_value(profit_with_trade, value_with_trade)
        
        # 计算Q值改善
        delta_q = q_with_trade - q_no_trade
        
        # 判断是否值得交易
        should_trade = delta_q > 0
        
        return {
            'no_trade': {
                'net_profit': profit_no_trade,
                'team_value': value_no_trade,
                'q_value': q_no_trade,
                'win_rate': win_rate_no_trade
            },
            'with_trade': {
                'net_profit': profit_with_trade,
                'team_value': value_with_trade,
                'q_value': q_with_trade,
                'win_rate': win_rate_with_trade,
                'trade_cost': trade_cost,
                'luxury_tax': luxury_tax,
                'total_cost': trade_cost + luxury_tax
            },
            'delta_q': delta_q,
            'should_trade': should_trade,
            'break_even_cost': None  # 将在后续计算
        }
    
    def find_break_even_cost(
        self,
        win_rate_no_trade: float,
        win_rate_with_trade: float,
        current_salary: float = 215.3,
        max_cost: float = 50.0,
        tolerance: float = 0.01
    ) -> float:
        """
        找到使Q值相等的临界交易成本
        
        Q(trade) = Q(no_trade) 时的 trade_cost
        
        Args:
            win_rate_no_trade: 不交易时的胜率
            win_rate_with_trade: 交易后的胜率
            current_salary: 当前薪资
            max_cost: 最大搜索成本
            tolerance: 容差
        
        Returns:
            临界交易成本 ($M)
        """
        # 二分搜索
        low, high = 0.0, max_cost
        
        # 计算不交易的Q值
        q_no_trade = self.evaluate_trade_decision(
            win_rate_no_trade,
            win_rate_no_trade,  # 不交易时胜率不变
            trade_cost=0,
            current_salary=current_salary
        )['no_trade']['q_value']
        
        while high - low > tolerance:
            mid = (low + high) / 2.0
            
            result = self.evaluate_trade_decision(
                win_rate_no_trade,
                win_rate_with_trade,
                trade_cost=mid,
                current_salary=current_salary
            )
            
            q_with_trade = result['with_trade']['q_value']
            
            if q_with_trade > q_no_trade:
                low = mid  # 可以承受更高成本
            else:
                high = mid  # 成本太高
        
        return (low + high) / 2.0


if __name__ == "__main__":
    # 测试Q函数计算器
    
    calculator = QFunctionCalculator(
        alpha=0.5,
        beta=0.5,
        base_net_profit=142.0,
        base_team_value=8800.0,
        base_win_rate=0.585
    )
    
    print("=" * 70)
    print("Q函数计算器测试")
    print("=" * 70)
    
    # 测试交易决策评估
    print("\n情景: Curry伤病，交易 vs 不交易")
    print("-" * 70)
    
    result = calculator.evaluate_trade_decision(
        win_rate_no_trade=0.541,     # 不交易，损失3场
        win_rate_with_trade=0.560,   # 交易后，仅损失1.5场
        trade_cost=8.0,              # 交易成本$8M
        current_salary=215.3
    )
    
    print("\n方案A - 不交易:")
    print(f"  净利润: ${result['no_trade']['net_profit']:.2f}M")
    print(f"  球队估值: ${result['no_trade']['team_value']:.0f}M")
    print(f"  胜率: {result['no_trade']['win_rate']:.3f}")
    print(f"  Q值: {result['no_trade']['q_value']:.2f}")
    
    print("\n方案B - 交易:")
    print(f"  交易成本: ${result['with_trade']['trade_cost']:.2f}M")
    print(f"  奢侈税: ${result['with_trade']['luxury_tax']:.2f}M")
    print(f"  总成本: ${result['with_trade']['total_cost']:.2f}M")
    print(f"  净利润: ${result['with_trade']['net_profit']:.2f}M")
    print(f"  球队估值: ${result['with_trade']['team_value']:.0f}M")
    print(f"  胜率: {result['with_trade']['win_rate']:.3f}")
    print(f"  Q值: {result['with_trade']['q_value']:.2f}")
    
    print(f"\n决策分析:")
    print(f"  ΔQ = {result['delta_q']:.2f}")
    print(f"  建议: {'交易' if result['should_trade'] else '不交易'}")
    
    # 测试临界成本
    print("\n" + "=" * 70)
    print("临界成本分析")
    print("-" * 70)
    
    break_even = calculator.find_break_even_cost(
        win_rate_no_trade=0.541,
        win_rate_with_trade=0.560,
        current_salary=215.3
    )
    
    print(f"\n使Q值相等的临界交易成本: ${break_even:.2f}M")
    print(f"当交易成本 < ${break_even:.2f}M 时，应该交易")
    print(f"当交易成本 > ${break_even:.2f}M 时，不应交易")
