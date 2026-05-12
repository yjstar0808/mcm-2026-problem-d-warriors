"""
ICM Problem D: W-Function Integration Module
=============================================

This module provides integration between the W-function and other model components:
1. Demand function parameter adjustment
2. RL environment state augmentation
3. Q-function component calculations

Author: ICM Team
Date: 2024
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from w_function import (
    WFunction, WFunctionParams, TransmissionParams,
    ExpansionTeam, TeamLocation,
    create_warriors_location, create_standard_expansion_teams
)


# =============================================================================
# Demand Model Integration
# =============================================================================

@dataclass
class DemandParams:
    """
    Parameters for the ticket demand function.
    
    Demand model: D(p) = A_0 * (1 + β_win*win_pct + β_opp*opp_pop) * exp(-α*p)
    
    These are the BASE parameters before W-adjustment.
    """
    # Base attendance (maximum potential demand)
    A_0: float = 18064  # Chase Center capacity
    
    # Price sensitivity (exponential decay rate)
    alpha: float = 0.008
    
    # Win percentage effect
    beta_win: float = 0.3  # 30% boost at 100% win rate
    
    # Opponent popularity effect  
    beta_opp: float = 0.15  # 15% boost for popular opponents
    
    # Minimum and maximum prices
    p_min: float = 50.0
    p_max: float = 500.0
    
    # Capacity constraint
    capacity: float = 18064


@dataclass
class AdjustedDemandParams:
    """
    Demand parameters after W-function adjustment.
    
    Contains both original and adjusted values for comparison.
    """
    original: DemandParams
    adjusted_A_0: float
    w_value: float
    transmission_beta: float
    
    @property
    def A_0(self) -> float:
        return self.adjusted_A_0
    
    @property
    def alpha(self) -> float:
        return self.original.alpha
    
    @property
    def beta_win(self) -> float:
        return self.original.beta_win
    
    @property
    def beta_opp(self) -> float:
        return self.original.beta_opp
    
    def demand_at_price(
        self, 
        price: float, 
        win_pct: float = 0.5,
        opp_popularity: float = 0.5
    ) -> float:
        """
        Calculate demand at given price point.
        
        Args:
            price: Ticket price
            win_pct: Team's current win percentage
            opp_popularity: Opponent's popularity index [0, 1]
            
        Returns:
            Expected attendance
        """
        quality_factor = 1 + self.beta_win * win_pct + self.beta_opp * opp_popularity
        demand = self.adjusted_A_0 * quality_factor * np.exp(-self.alpha * price)
        return min(demand, self.original.capacity)
    
    def revenue_at_price(
        self,
        price: float,
        win_pct: float = 0.5,
        opp_popularity: float = 0.5
    ) -> float:
        """Calculate revenue at given price point."""
        return price * self.demand_at_price(price, win_pct, opp_popularity)
    
    def optimal_price(
        self,
        win_pct: float = 0.5,
        opp_popularity: float = 0.5,
        resolution: int = 100
    ) -> Tuple[float, float]:
        """
        Find revenue-maximizing price via grid search.
        
        Returns:
            (optimal_price, maximum_revenue)
        """
        prices = np.linspace(self.original.p_min, self.original.p_max, resolution)
        revenues = [self.revenue_at_price(p, win_pct, opp_popularity) for p in prices]
        idx = np.argmax(revenues)
        return prices[idx], revenues[idx]


class DemandModelIntegration:
    """
    Integrates W-function with the demand model for ticket pricing.
    
    This class handles the transmission of expansion impact to demand parameters.
    """
    
    def __init__(
        self,
        base_params: Optional[DemandParams] = None,
        w_function: Optional[WFunction] = None
    ):
        """
        Initialize integration.
        
        Args:
            base_params: Base demand parameters (uses defaults if None)
            w_function: W-function calculator (creates default if None)
        """
        self.base_params = base_params or DemandParams()
        
        if w_function is None:
            warriors = create_warriors_location()
            self.w_function = WFunction(warriors)
        else:
            self.w_function = w_function
    
    def adjust_params(
        self,
        expansion_teams: List[ExpansionTeam]
    ) -> AdjustedDemandParams:
        """
        Compute adjusted demand parameters given expansion scenario.
        
        Args:
            expansion_teams: List of expansion teams
            
        Returns:
            AdjustedDemandParams object with modified A_0
        """
        # Compute W value
        w_value = self.w_function.compute(expansion_teams)
        
        # Get transmission coefficient
        beta_w = self.w_function.transmission.beta_demand
        
        # Adjust A_0: A_0' = A_0 * (1 - β_w * W)
        adjusted_A_0 = self.base_params.A_0 * (1 - beta_w * w_value)
        
        return AdjustedDemandParams(
            original=self.base_params,
            adjusted_A_0=adjusted_A_0,
            w_value=w_value,
            transmission_beta=beta_w
        )
    
    def compare_scenarios(
        self,
        scenarios: Dict[str, List[ExpansionTeam]],
        win_pct: float = 0.5,
        opp_popularity: float = 0.5
    ) -> Dict[str, Dict]:
        """
        Compare demand and optimal pricing across expansion scenarios.
        
        Args:
            scenarios: Dictionary of scenario_name -> expansion_teams
            win_pct: Team win percentage for comparison
            opp_popularity: Opponent popularity for comparison
            
        Returns:
            Comparison results
        """
        results = {}
        
        # Baseline (no expansion)
        baseline_price, baseline_revenue = self._compute_baseline_optimal(
            win_pct, opp_popularity
        )
        
        results['baseline'] = {
            'w_value': 0.0,
            'A_0': self.base_params.A_0,
            'optimal_price': baseline_price,
            'max_revenue': baseline_revenue,
            'revenue_change_pct': 0.0
        }
        
        for name, teams in scenarios.items():
            adjusted = self.adjust_params(teams)
            opt_price, opt_revenue = adjusted.optimal_price(win_pct, opp_popularity)
            
            results[name] = {
                'w_value': adjusted.w_value,
                'A_0': adjusted.adjusted_A_0,
                'A_0_change_pct': (adjusted.adjusted_A_0 / self.base_params.A_0 - 1) * 100,
                'optimal_price': opt_price,
                'price_change': opt_price - baseline_price,
                'max_revenue': opt_revenue,
                'revenue_change_pct': (opt_revenue / baseline_revenue - 1) * 100
            }
        
        return results
    
    def _compute_baseline_optimal(
        self,
        win_pct: float,
        opp_popularity: float
    ) -> Tuple[float, float]:
        """Compute optimal price and revenue with no expansion."""
        # Create dummy adjusted params with W=0
        adjusted = AdjustedDemandParams(
            original=self.base_params,
            adjusted_A_0=self.base_params.A_0,
            w_value=0.0,
            transmission_beta=0.0
        )
        return adjusted.optimal_price(win_pct, opp_popularity)


# =============================================================================
# RL State Augmentation
# =============================================================================

@dataclass
class BaseRLState:
    """
    Base state representation for ticket pricing RL.
    
    This represents the state BEFORE expansion augmentation.
    """
    game_number: int  # 1-82
    win_pct: float  # Current season win percentage
    opponent_rank: int  # 1-30 (opponent strength)
    opponent_popularity: float  # 0-1 (opponent drawing power)
    day_of_week: int  # 0-6 (Monday-Sunday)
    is_weekend: bool
    is_rivalry_game: bool
    days_since_last_home: int
    season_phase: str  # 'early', 'mid', 'late', 'playoffs'
    recent_attendance_avg: float  # Rolling average attendance
    
    def to_vector(self) -> np.ndarray:
        """Convert state to numpy array for RL."""
        return np.array([
            self.game_number / 82,  # Normalize to [0, 1]
            self.win_pct,
            self.opponent_rank / 30,
            self.opponent_popularity,
            self.day_of_week / 6,
            float(self.is_weekend),
            float(self.is_rivalry_game),
            min(self.days_since_last_home / 14, 1.0),  # Cap at 2 weeks
            {'early': 0.25, 'mid': 0.5, 'late': 0.75, 'playoffs': 1.0}.get(self.season_phase, 0.5),
            self.recent_attendance_avg / 18064  # Normalize by capacity
        ])


@dataclass
class AugmentedRLState:
    """
    Augmented state representation including expansion effects.
    
    Adds W-function value and expansion-specific features.
    """
    base_state: BaseRLState
    w_value: float  # Current W-function value
    is_expansion_opponent: bool  # Is opponent an expansion team?
    expansion_team_popularity: float  # If expansion opponent, their popularity
    
    def to_vector(self) -> np.ndarray:
        """Convert augmented state to numpy array."""
        base_vec = self.base_state.to_vector()
        expansion_vec = np.array([
            self.w_value,
            float(self.is_expansion_opponent),
            self.expansion_team_popularity
        ])
        return np.concatenate([base_vec, expansion_vec])
    
    @property
    def dimension(self) -> int:
        """State vector dimension."""
        return len(self.to_vector())


class RLStateAugmenter:
    """
    Augments RL states with expansion information.
    
    This class is used to modify the RL environment's state representation
    when league expansion occurs.
    """
    
    def __init__(
        self,
        w_function: WFunction,
        expansion_teams: List[ExpansionTeam]
    ):
        """
        Initialize state augmenter.
        
        Args:
            w_function: Configured W-function
            expansion_teams: List of expansion teams in the league
        """
        self.w_function = w_function
        self.expansion_teams = expansion_teams
        self.expansion_team_names = {t.name for t in expansion_teams}
        
        # Pre-compute W value (static for the season)
        self.w_value = w_function.compute(expansion_teams)
        
        # Estimate expansion team popularities (new teams start low)
        self.expansion_popularities = {
            t.name: 0.3 + 0.2 * t.projected_win_rate  # Low but win-dependent
            for t in expansion_teams
        }
    
    def augment(
        self,
        base_state: BaseRLState,
        opponent_name: Optional[str] = None
    ) -> AugmentedRLState:
        """
        Augment a base state with expansion information.
        
        Args:
            base_state: Original RL state
            opponent_name: Name of opponent team (to check if expansion)
            
        Returns:
            Augmented state
        """
        is_expansion_opp = opponent_name in self.expansion_team_names if opponent_name else False
        expansion_pop = self.expansion_popularities.get(opponent_name, 0.0) if is_expansion_opp else 0.0
        
        return AugmentedRLState(
            base_state=base_state,
            w_value=self.w_value,
            is_expansion_opponent=is_expansion_opp,
            expansion_team_popularity=expansion_pop
        )


# =============================================================================
# Q-Function Components
# =============================================================================

@dataclass
class SeasonFinancials:
    """
    Financial outcomes for a season.
    
    This represents the Net Profit component of the Q-function.
    """
    # Revenue components
    gate_revenue: float = 0.0
    media_revenue: float = 0.0
    sponsorship_revenue: float = 0.0
    merchandise_revenue: float = 0.0
    
    # Cost components
    salary_cost: float = 0.0
    operations_cost: float = 0.0
    luxury_tax: float = 0.0
    
    @property
    def total_revenue(self) -> float:
        return (self.gate_revenue + self.media_revenue + 
                self.sponsorship_revenue + self.merchandise_revenue)
    
    @property
    def total_cost(self) -> float:
        return self.salary_cost + self.operations_cost + self.luxury_tax
    
    @property
    def net_profit(self) -> float:
        return self.total_revenue - self.total_cost


class QFunctionCalculator:
    """
    Calculates the Q-function value combining Net Profit, Team Value, and Performance.
    
    Q = α·Net_Profit + β·Team_Value + γ·Performance
    """
    
    def __init__(
        self,
        alpha: float = 0.4,  # Weight on Net Profit
        beta: float = 0.35,  # Weight on Team Value
        gamma: float = 0.25,  # Weight on Performance
        w_function: Optional[WFunction] = None,
        expansion_teams: Optional[List[ExpansionTeam]] = None
    ):
        """
        Initialize Q-function calculator.
        
        Args:
            alpha, beta, gamma: Weights for the three objectives (must sum to 1)
            w_function: W-function for expansion impact
            expansion_teams: Current expansion teams (empty list if none)
        """
        assert abs(alpha + beta + gamma - 1.0) < 1e-6, "Weights must sum to 1"
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        self.w_function = w_function
        self.expansion_teams = expansion_teams or []
        
        # Pre-compute W if we have the components
        self.w_value = 0.0
        if w_function and expansion_teams:
            self.w_value = w_function.compute(expansion_teams)
    
    def compute_net_profit(
        self,
        gate_revenue: float,
        base_media_revenue: float,
        sponsorship_revenue: float,
        merchandise_revenue: float,
        base_salary_cost: float,
        operations_cost: float,
        luxury_tax: float,
        n_teams: int = 30
    ) -> SeasonFinancials:
        """
        Compute season financials with W-adjustments.
        
        Args:
            gate_revenue: Revenue from ticket sales (already W-adjusted via demand)
            base_media_revenue: Media revenue before dilution
            sponsorship_revenue: Sponsorship deals
            merchandise_revenue: Merchandise sales
            base_salary_cost: Salary before FA market inflation
            operations_cost: Fixed operations cost
            luxury_tax: Luxury tax payment
            n_teams: Current number of teams before expansion
            
        Returns:
            SeasonFinancials object
        """
        k = len(self.expansion_teams)
        
        # Media revenue dilution
        media_dilution = n_teams / (n_teams + k) if k > 0 else 1.0
        adjusted_media = base_media_revenue * media_dilution
        
        # Salary inflation from W
        if self.w_function:
            eta = self.w_function.transmission.eta_salary
            salary_multiplier = 1 + eta * self.w_value
        else:
            salary_multiplier = 1.0
        adjusted_salary = base_salary_cost * salary_multiplier
        
        return SeasonFinancials(
            gate_revenue=gate_revenue,
            media_revenue=adjusted_media,
            sponsorship_revenue=sponsorship_revenue,
            merchandise_revenue=merchandise_revenue,
            salary_cost=adjusted_salary,
            operations_cost=operations_cost,
            luxury_tax=luxury_tax
        )
    
    def compute_team_value(
        self,
        revenue: float,
        five_year_win_pct: float,
        market_size: float,
        championships: int,
        brand_premium: float = 1.0
    ) -> float:
        """
        Estimate team value using Forbes-style regression.
        
        log(Value) = θ_0 + θ_1·log(Revenue) + θ_2·Win% + θ_3·log(Market) + θ_4·Champs
        
        Args:
            revenue: Annual revenue in millions
            five_year_win_pct: 5-year rolling average win percentage
            market_size: Metro area population in millions
            championships: Number of championships
            brand_premium: Brand strength multiplier (1.0 = average)
            
        Returns:
            Estimated team value in millions
        """
        # Coefficients estimated from Forbes NBA valuations
        theta_0 = 5.0  # Intercept
        theta_1 = 0.8  # Revenue elasticity
        theta_2 = 0.5  # Win percentage effect
        theta_3 = 0.3  # Market size effect
        theta_4 = 0.05  # Championships effect
        
        log_value = (theta_0 + 
                     theta_1 * np.log(max(revenue, 1)) +
                     theta_2 * five_year_win_pct +
                     theta_3 * np.log(max(market_size, 0.1)) +
                     theta_4 * championships)
        
        return np.exp(log_value) * brand_premium
    
    def compute_performance(
        self,
        base_expected_wins: float,
        roster_quality: float = 0.0  # Deviation from league average
    ) -> float:
        """
        Compute expected wins with W-adjustment.
        
        Args:
            base_expected_wins: Expected wins without expansion
            roster_quality: Team strength relative to league average
            
        Returns:
            W-adjusted expected wins
        """
        # Apply W impact
        if self.w_function:
            delta = self.w_function.transmission.delta_wins
            wins_adjustment = delta * self.w_value
        else:
            wins_adjustment = 0.0
        
        return base_expected_wins - wins_adjustment + roster_quality
    
    def compute_q(
        self,
        net_profit: float,
        team_value: float,
        performance: float,
        normalize: bool = True
    ) -> float:
        """
        Compute the Q-function value.
        
        Args:
            net_profit: Season net profit in millions
            team_value: Team value in millions
            performance: Expected wins
            normalize: Whether to normalize components
            
        Returns:
            Q value
        """
        if normalize:
            # Normalize to comparable scales
            # Net profit: assume range [-50, 150] million
            norm_profit = (net_profit + 50) / 200
            
            # Team value: assume range [1000, 7000] million
            norm_value = (team_value - 1000) / 6000
            
            # Performance: assume range [15, 67] wins
            norm_perf = (performance - 15) / 52
            
            return (self.alpha * norm_profit + 
                    self.beta * norm_value + 
                    self.gamma * norm_perf)
        else:
            return (self.alpha * net_profit + 
                    self.beta * team_value + 
                    self.gamma * performance)


# =============================================================================
# Complete Integration Example
# =============================================================================

def run_integration_demo():
    """
    Demonstrate complete integration of W-function with other model components.
    """
    print("\n" + "=" * 70)
    print("W-FUNCTION INTEGRATION DEMONSTRATION")
    print("=" * 70)
    
    # Setup
    warriors = create_warriors_location()
    expansion_teams_dict = create_standard_expansion_teams()
    
    # Scenario: Dual expansion (Las Vegas + Seattle)
    expansion_teams = [
        expansion_teams_dict['las_vegas'],
        expansion_teams_dict['seattle']
    ]
    
    # Create W-function
    w_func = WFunction(warriors)
    w_value = w_func.compute(expansion_teams)
    
    print(f"\nExpansion Scenario: Las Vegas + Seattle")
    print(f"Computed W Value: {w_value:.4f}")
    
    # =========================================================================
    # 1. Demand Model Integration
    # =========================================================================
    print("\n" + "-" * 70)
    print("1. DEMAND MODEL INTEGRATION")
    print("-" * 70)
    
    demand_integration = DemandModelIntegration(w_function=w_func)
    adjusted_params = demand_integration.adjust_params(expansion_teams)
    
    print(f"\nBase A_0: {adjusted_params.original.A_0:.0f}")
    print(f"Adjusted A_0: {adjusted_params.adjusted_A_0:.0f}")
    print(f"Change: {(adjusted_params.adjusted_A_0/adjusted_params.original.A_0 - 1)*100:.2f}%")
    
    # Compare optimal pricing
    print("\nOptimal Pricing Comparison (win_pct=0.6, opp_pop=0.5):")
    
    # Baseline
    baseline_params = AdjustedDemandParams(
        original=DemandParams(),
        adjusted_A_0=DemandParams().A_0,
        w_value=0.0,
        transmission_beta=0.0
    )
    base_price, base_rev = baseline_params.optimal_price(0.6, 0.5)
    
    # With expansion
    exp_price, exp_rev = adjusted_params.optimal_price(0.6, 0.5)
    
    print(f"  Baseline - Price: ${base_price:.0f}, Revenue: ${base_rev/1e6:.2f}M")
    print(f"  Expansion - Price: ${exp_price:.0f}, Revenue: ${exp_rev/1e6:.2f}M")
    print(f"  Revenue Impact: {(exp_rev/base_rev - 1)*100:.2f}%")
    
    # =========================================================================
    # 2. RL State Augmentation
    # =========================================================================
    print("\n" + "-" * 70)
    print("2. RL STATE AUGMENTATION")
    print("-" * 70)
    
    augmenter = RLStateAugmenter(w_func, expansion_teams)
    
    # Create sample base state
    base_state = BaseRLState(
        game_number=41,
        win_pct=0.585,
        opponent_rank=15,
        opponent_popularity=0.6,
        day_of_week=5,  # Saturday
        is_weekend=True,
        is_rivalry_game=False,
        days_since_last_home=3,
        season_phase='mid',
        recent_attendance_avg=17500
    )
    
    # Augment - regular opponent
    aug_state_regular = augmenter.augment(base_state, "Los Angeles Lakers")
    print(f"\nBase state dimension: {len(base_state.to_vector())}")
    print(f"Augmented state dimension: {aug_state_regular.dimension}")
    
    # Augment - expansion opponent
    aug_state_expansion = augmenter.augment(base_state, "Las Vegas Knights")
    print(f"\nAgainst regular opponent (Lakers):")
    print(f"  is_expansion_opponent: {aug_state_regular.is_expansion_opponent}")
    print(f"\nAgainst expansion opponent (Las Vegas):")
    print(f"  is_expansion_opponent: {aug_state_expansion.is_expansion_opponent}")
    print(f"  expansion_team_popularity: {aug_state_expansion.expansion_team_popularity:.3f}")
    
    # =========================================================================
    # 3. Q-Function Calculation
    # =========================================================================
    print("\n" + "-" * 70)
    print("3. Q-FUNCTION CALCULATION")
    print("-" * 70)
    
    q_calc = QFunctionCalculator(
        alpha=0.4,
        beta=0.35,
        gamma=0.25,
        w_function=w_func,
        expansion_teams=expansion_teams
    )
    
    # Baseline scenario (no expansion)
    q_calc_baseline = QFunctionCalculator(alpha=0.4, beta=0.35, gamma=0.25)
    
    # Sample inputs (Warriors-like figures)
    base_inputs = {
        'gate_revenue': 150.0,  # million
        'base_media_revenue': 100.0,
        'sponsorship_revenue': 50.0,
        'merchandise_revenue': 30.0,
        'base_salary_cost': 180.0,
        'operations_cost': 50.0,
        'luxury_tax': 20.0
    }
    
    # Compute financials
    financials_baseline = q_calc_baseline.compute_net_profit(**base_inputs)
    financials_expansion = q_calc.compute_net_profit(**base_inputs)
    
    print(f"\nNet Profit Comparison:")
    print(f"  Baseline: ${financials_baseline.net_profit:.1f}M")
    print(f"  With Expansion: ${financials_expansion.net_profit:.1f}M")
    print(f"  Difference: ${financials_expansion.net_profit - financials_baseline.net_profit:.1f}M")
    
    print(f"\nBreakdown of Expansion Impact:")
    print(f"  Media Revenue: ${financials_baseline.media_revenue:.1f}M → ${financials_expansion.media_revenue:.1f}M")
    print(f"  Salary Cost: ${financials_baseline.salary_cost:.1f}M → ${financials_expansion.salary_cost:.1f}M")
    
    # Team value
    team_value = q_calc.compute_team_value(
        revenue=financials_expansion.total_revenue,
        five_year_win_pct=0.65,
        market_size=4.7,  # Bay Area
        championships=4,
        brand_premium=1.2  # Warriors premium
    )
    print(f"\nEstimated Team Value: ${team_value:.0f}M")
    
    # Performance
    base_wins = 48  # Expected wins pre-expansion
    adj_wins = q_calc.compute_performance(base_wins)
    print(f"\nExpected Wins: {base_wins} → {adj_wins:.1f} (W-adjusted)")
    
    # Final Q
    q_value = q_calc.compute_q(
        net_profit=financials_expansion.net_profit,
        team_value=team_value,
        performance=adj_wins,
        normalize=True
    )
    print(f"\nFinal Q Value (normalized): {q_value:.4f}")
    
    print("\n" + "=" * 70)
    print("INTEGRATION DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_integration_demo()
