"""
ICM Problem D: League Expansion Impact W-Function Module
=========================================================

This module implements the unified W-function framework for quantifying
the impact of league expansion on existing NBA teams.

Mathematical Framework:
    W(z) = Σⱼ wⱼ(dⱼ, Mⱼ, πⱼ) + h(ΔS)
    
    where:
    - wⱼ = φ(dⱼ) · Mⱼ^γ · (1 + λ · πⱼ)
    - φ(d) = exp(-d² / 2σ²)  [Gaussian decay]
    
Author: ICM Team
Date: 2024
Case Study: Golden State Warriors 2023-24 Season
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import json


# =============================================================================
# Data Classes for Structured Input
# =============================================================================

@dataclass
class TeamLocation:
    """Geographic location of a team."""
    name: str
    city: str
    latitude: float
    longitude: float
    
    def distance_to(self, other: 'TeamLocation') -> float:
        """
        Calculate great-circle distance in miles using Haversine formula.
        
        Args:
            other: Another TeamLocation object
            
        Returns:
            Distance in miles
        """
        R = 3959  # Earth's radius in miles
        
        lat1, lon1 = np.radians(self.latitude), np.radians(self.longitude)
        lat2, lon2 = np.radians(other.latitude), np.radians(other.longitude)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c


@dataclass
class ExpansionTeam:
    """
    Characteristics of a new expansion team.
    
    Attributes:
        name: Team name (e.g., "Las Vegas Knights")
        location: TeamLocation object with geographic data
        market_size: Metropolitan population in millions
        median_income: Median household income (for market power calculation)
        projected_win_rate: Expected first-season win percentage [0, 1]
        owner_type: Type of ownership (for scenario analysis, not used in W)
        additional_travel: Extra travel miles added to league schedule
    """
    name: str
    location: TeamLocation
    market_size: float  # in millions
    median_income: float = 70000  # USD, default US median
    projected_win_rate: float = 0.35  # typical expansion team
    owner_type: str = "standard"  # conservative, aggressive, standard
    additional_travel: float = 0.0  # miles added to schedule
    
    @property
    def market_power(self) -> float:
        """
        Combined market size metric: population × income index.
        Normalized so that average NBA market ≈ 1.0
        """
        income_index = self.median_income / 70000  # normalized to US median
        return self.market_size * income_index


@dataclass
class WFunctionParams:
    """
    Parameters for the W-function calculation.
    
    These parameters control the shape and scale of expansion impact.
    Default values are calibrated based on NBA market analysis.
    """
    # Distance decay parameter (miles)
    # σ = 300 means impact drops to ~37% at 300 miles, ~5% at 600 miles
    sigma: float = 300.0
    
    # Market size elasticity
    # γ = 0.5 means square-root scaling (diminishing returns)
    gamma: float = 0.5
    
    # Competitive strength modifier
    # λ = 0.5 means a 60% win team has 10% more impact than 40% win team
    lambda_competitive: float = 0.5
    
    # Schedule impact coefficient (per mile)
    # Converts additional travel miles to W-impact units
    schedule_coef: float = 0.001
    
    # Maximum W value (for normalization)
    w_max: float = 1.5
    
    # Whether to normalize W to [0, 1]
    normalize: bool = True


@dataclass
class TransmissionParams:
    """
    Parameters controlling how W transmits to various model components.
    
    These coefficients determine the magnitude of W's effect on:
    - Ticket demand baseline
    - Salary cost inflation  
    - Win expectation adjustment
    """
    # Demand impact: A₀' = A₀ × (1 - β_w × W)
    beta_demand: float = 0.05  # 5% demand reduction per unit W
    
    # Salary inflation: C' = C × (1 + η × W)
    eta_salary: float = 0.03  # 3% salary inflation per unit W
    
    # Win expectation: E[Wins]' = E[Wins] - δ × W
    delta_wins: float = 2.0  # 2 fewer wins per unit W
    
    # Media revenue dilution is calculated separately: n/(n+k)
    # It's deterministic and doesn't need a transmission coefficient


# =============================================================================
# Core W-Function Implementation
# =============================================================================

class WFunction:
    """
    Unified W-Function for League Expansion Impact Quantification.
    
    This class computes the aggregate impact of one or more expansion teams
    on a focal team (e.g., Golden State Warriors).
    
    Example usage:
        >>> warriors = TeamLocation("Warriors", "San Francisco", 37.7749, -122.4194)
        >>> vegas = ExpansionTeam("Las Vegas Knights", 
        ...                       TeamLocation("Knights", "Las Vegas", 36.1699, -115.1398),
        ...                       market_size=2.6, projected_win_rate=0.40)
        >>> w_func = WFunction(focal_team=warriors)
        >>> w_value = w_func.compute([vegas])
    """
    
    def __init__(
        self,
        focal_team: TeamLocation,
        params: Optional[WFunctionParams] = None,
        transmission: Optional[TransmissionParams] = None
    ):
        """
        Initialize W-Function calculator.
        
        Args:
            focal_team: The team we're analyzing impact on (e.g., Warriors)
            params: W-function parameters (uses defaults if None)
            transmission: Transmission coefficients (uses defaults if None)
        """
        self.focal_team = focal_team
        self.params = params or WFunctionParams()
        self.transmission = transmission or TransmissionParams()
        
        # Storage for detailed results
        self._last_computation: Optional[Dict] = None
    
    def phi(self, distance: float) -> float:
        """
        Gaussian distance decay function.
        
        φ(d) = exp(-d² / 2σ²)
        
        Args:
            distance: Distance in miles
            
        Returns:
            Decay factor in [0, 1]
        """
        sigma = self.params.sigma
        return np.exp(-distance**2 / (2 * sigma**2))
    
    def compute_individual_w(self, expansion_team: ExpansionTeam) -> Dict:
        """
        Compute W contribution from a single expansion team.
        
        wⱼ = φ(dⱼ) · Mⱼ^γ · (1 + λ · πⱼ)
        
        Args:
            expansion_team: ExpansionTeam object
            
        Returns:
            Dictionary with breakdown of W components
        """
        # Calculate distance
        distance = self.focal_team.distance_to(expansion_team.location)
        
        # Distance decay
        phi_d = self.phi(distance)
        
        # Market size effect (using market_power which includes income)
        market_effect = expansion_team.market_power ** self.params.gamma
        
        # Competitive strength modifier
        competitive_mod = 1 + self.params.lambda_competitive * expansion_team.projected_win_rate
        
        # Individual W contribution
        w_individual = phi_d * market_effect * competitive_mod
        
        return {
            'team_name': expansion_team.name,
            'distance_miles': distance,
            'phi_decay': phi_d,
            'market_size': expansion_team.market_size,
            'market_power': expansion_team.market_power,
            'market_effect': market_effect,
            'projected_win_rate': expansion_team.projected_win_rate,
            'competitive_modifier': competitive_mod,
            'w_contribution': w_individual
        }
    
    def compute_schedule_impact(self, expansion_teams: List[ExpansionTeam]) -> float:
        """
        Compute schedule-based W component.
        
        h(ΔS) = schedule_coef × Σ additional_travel
        
        Args:
            expansion_teams: List of expansion teams
            
        Returns:
            Schedule impact value
        """
        total_additional_travel = sum(t.additional_travel for t in expansion_teams)
        return self.params.schedule_coef * total_additional_travel
    
    def compute(
        self, 
        expansion_teams: List[ExpansionTeam],
        return_details: bool = False
    ) -> float:
        """
        Compute aggregate W-function value.
        
        W(z) = Σⱼ wⱼ(dⱼ, Mⱼ, πⱼ) + h(ΔS)
        
        Args:
            expansion_teams: List of ExpansionTeam objects
            return_details: If True, also return detailed breakdown
            
        Returns:
            Aggregate W value (normalized if params.normalize=True)
        """
        # Compute individual contributions
        individual_results = [
            self.compute_individual_w(team) for team in expansion_teams
        ]
        
        # Sum of team-specific impacts
        w_teams = sum(r['w_contribution'] for r in individual_results)
        
        # Schedule impact
        w_schedule = self.compute_schedule_impact(expansion_teams)
        
        # Total W (raw)
        w_total_raw = w_teams + w_schedule
        
        # Normalize if requested
        if self.params.normalize:
            w_total = min(w_total_raw, self.params.w_max) / self.params.w_max
        else:
            w_total = w_total_raw
        
        # Store detailed results
        self._last_computation = {
            'focal_team': self.focal_team.name,
            'num_expansion_teams': len(expansion_teams),
            'individual_contributions': individual_results,
            'w_teams_sum': w_teams,
            'w_schedule': w_schedule,
            'w_total_raw': w_total_raw,
            'w_total_normalized': w_total,
            'normalization_applied': self.params.normalize,
            'params': {
                'sigma': self.params.sigma,
                'gamma': self.params.gamma,
                'lambda': self.params.lambda_competitive,
                'schedule_coef': self.params.schedule_coef,
                'w_max': self.params.w_max
            }
        }
        
        if return_details:
            return w_total, self._last_computation
        return w_total
    
    def get_transmission_effects(self, w_value: float) -> Dict[str, float]:
        """
        Compute transmission effects of W on model components.
        
        Args:
            w_value: Computed W value
            
        Returns:
            Dictionary of transmission effects
        """
        return {
            'demand_multiplier': 1 - self.transmission.beta_demand * w_value,
            'salary_multiplier': 1 + self.transmission.eta_salary * w_value,
            'wins_adjustment': -self.transmission.delta_wins * w_value,
            'description': {
                'demand': f"A₀ → A₀ × {1 - self.transmission.beta_demand * w_value:.4f}",
                'salary': f"C → C × {1 + self.transmission.eta_salary * w_value:.4f}",
                'wins': f"E[Wins] → E[Wins] - {self.transmission.delta_wins * w_value:.2f}"
            }
        }
    
    def compute_media_dilution(
        self, 
        current_teams: int = 30,
        expansion_count: int = 2,
        current_media_revenue: float = 100.0  # in millions, placeholder
    ) -> Dict[str, float]:
        """
        Compute media revenue dilution effect.
        
        This is separate from W as it's a deterministic lump-sum effect
        that doesn't affect marginal decisions.
        
        Args:
            current_teams: Current number of teams in league
            expansion_count: Number of new teams
            current_media_revenue: Team's current media revenue share
            
        Returns:
            Dictionary with dilution calculations
        """
        new_total = current_teams + expansion_count
        dilution_factor = current_teams / new_total
        new_revenue = current_media_revenue * dilution_factor
        revenue_loss = current_media_revenue - new_revenue
        
        return {
            'current_teams': current_teams,
            'new_teams': expansion_count,
            'total_teams': new_total,
            'dilution_factor': dilution_factor,
            'current_revenue': current_media_revenue,
            'new_revenue': new_revenue,
            'revenue_loss': revenue_loss,
            'loss_percentage': (1 - dilution_factor) * 100
        }
    
    def print_report(self):
        """Print formatted report of last computation."""
        if self._last_computation is None:
            print("No computation has been performed yet.")
            return
        
        results = self._last_computation
        
        print("=" * 70)
        print("W-FUNCTION COMPUTATION REPORT")
        print("=" * 70)
        print(f"\nFocal Team: {results['focal_team']}")
        print(f"Number of Expansion Teams: {results['num_expansion_teams']}")
        print("\n" + "-" * 70)
        print("INDIVIDUAL TEAM CONTRIBUTIONS")
        print("-" * 70)
        
        for i, contrib in enumerate(results['individual_contributions'], 1):
            print(f"\n[{i}] {contrib['team_name']}")
            print(f"    Distance: {contrib['distance_miles']:.1f} miles")
            print(f"    φ(d) decay factor: {contrib['phi_decay']:.4f}")
            print(f"    Market size: {contrib['market_size']:.1f}M population")
            print(f"    Market power: {contrib['market_power']:.3f}")
            print(f"    Market effect (M^γ): {contrib['market_effect']:.4f}")
            print(f"    Projected win rate: {contrib['projected_win_rate']:.1%}")
            print(f"    Competitive modifier: {contrib['competitive_modifier']:.4f}")
            print(f"    W contribution: {contrib['w_contribution']:.4f}")
        
        print("\n" + "-" * 70)
        print("AGGREGATE RESULTS")
        print("-" * 70)
        print(f"\nSum of team impacts (Σwⱼ): {results['w_teams_sum']:.4f}")
        print(f"Schedule impact h(ΔS): {results['w_schedule']:.4f}")
        print(f"Total W (raw): {results['w_total_raw']:.4f}")
        
        if results['normalization_applied']:
            print(f"Total W (normalized): {results['w_total_normalized']:.4f}")
        
        print("\n" + "-" * 70)
        print("PARAMETERS USED")
        print("-" * 70)
        params = results['params']
        print(f"σ (distance decay): {params['sigma']} miles")
        print(f"γ (market elasticity): {params['gamma']}")
        print(f"λ (competitive modifier): {params['lambda']}")
        print(f"Schedule coefficient: {params['schedule_coef']}")
        print(f"W_max (normalization cap): {params['w_max']}")
        print("=" * 70)


# =============================================================================
# Scenario Analysis Tools
# =============================================================================

class ExpansionScenario(Enum):
    """Pre-defined expansion scenarios for analysis."""
    LAS_VEGAS_ONLY = "las_vegas_only"
    SEATTLE_ONLY = "seattle_only"
    DUAL_EXPANSION = "dual_expansion"
    CUSTOM = "custom"


def create_warriors_location() -> TeamLocation:
    """Create Golden State Warriors location (Chase Center, San Francisco)."""
    return TeamLocation(
        name="Golden State Warriors",
        city="San Francisco",
        latitude=37.7680,
        longitude=-122.3877
    )


def create_standard_expansion_teams() -> Dict[str, ExpansionTeam]:
    """
    Create standard expansion team configurations based on likely NBA expansion cities.
    
    Returns:
        Dictionary of ExpansionTeam objects keyed by city name
    """
    return {
        'las_vegas': ExpansionTeam(
            name="Las Vegas Knights",
            location=TeamLocation("Knights", "Las Vegas", 36.1699, -115.1398),
            market_size=2.6,  # Las Vegas metro population in millions
            median_income=62000,
            projected_win_rate=0.40,  # More competitive projection
            owner_type="aggressive",  # Likely well-funded ownership
            additional_travel=180  # Relatively close to many Western teams
        ),
        'seattle': ExpansionTeam(
            name="Seattle SuperSonics",
            location=TeamLocation("SuperSonics", "Seattle", 47.6062, -122.3321),
            market_size=4.0,  # Seattle metro population
            median_income=85000,  # Higher income tech market
            projected_win_rate=0.35,  # Typical expansion team
            owner_type="standard",
            additional_travel=320  # Further from most teams
        ),
        'mexico_city': ExpansionTeam(
            name="Mexico City Aztecas",
            location=TeamLocation("Aztecas", "Mexico City", 19.4326, -99.1332),
            market_size=21.0,  # Huge metro population
            median_income=25000,  # Lower income but massive market
            projected_win_rate=0.30,  # Harder to attract talent initially
            owner_type="conservative",
            additional_travel=450  # Significant travel
        ),
        'vancouver': ExpansionTeam(
            name="Vancouver Grizzlies",
            location=TeamLocation("Grizzlies", "Vancouver", 49.2827, -123.1207),
            market_size=2.5,
            median_income=60000,
            projected_win_rate=0.33,
            owner_type="standard",
            additional_travel=380
        ),
        'louisville': ExpansionTeam(
            name="Louisville Cardinals",
            location=TeamLocation("Cardinals", "Louisville", 38.2527, -85.7585),
            market_size=1.3,
            median_income=55000,
            projected_win_rate=0.32,
            owner_type="conservative",
            additional_travel=200
        )
    }


def run_scenario_analysis(
    focal_team: TeamLocation,
    scenario: ExpansionScenario,
    custom_teams: Optional[List[ExpansionTeam]] = None,
    params: Optional[WFunctionParams] = None
) -> Dict:
    """
    Run W-function analysis for a given expansion scenario.
    
    Args:
        focal_team: The team to analyze impact on
        scenario: Pre-defined scenario or CUSTOM
        custom_teams: List of ExpansionTeam objects if scenario is CUSTOM
        params: Optional custom parameters
        
    Returns:
        Analysis results dictionary
    """
    standard_teams = create_standard_expansion_teams()
    
    if scenario == ExpansionScenario.LAS_VEGAS_ONLY:
        expansion_teams = [standard_teams['las_vegas']]
    elif scenario == ExpansionScenario.SEATTLE_ONLY:
        expansion_teams = [standard_teams['seattle']]
    elif scenario == ExpansionScenario.DUAL_EXPANSION:
        expansion_teams = [standard_teams['las_vegas'], standard_teams['seattle']]
    elif scenario == ExpansionScenario.CUSTOM:
        if custom_teams is None:
            raise ValueError("custom_teams must be provided for CUSTOM scenario")
        expansion_teams = custom_teams
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    
    # Create W-function calculator
    w_func = WFunction(focal_team, params)
    
    # Compute W
    w_value, details = w_func.compute(expansion_teams, return_details=True)
    
    # Get transmission effects
    transmission = w_func.get_transmission_effects(w_value)
    
    # Get media dilution
    media_dilution = w_func.compute_media_dilution(
        current_teams=30,
        expansion_count=len(expansion_teams),
        current_media_revenue=100.0  # placeholder
    )
    
    return {
        'scenario': scenario.value,
        'w_value': w_value,
        'w_details': details,
        'transmission_effects': transmission,
        'media_dilution': media_dilution,
        'expansion_teams': [t.name for t in expansion_teams]
    }


def compare_scenarios(focal_team: TeamLocation) -> Dict[str, Dict]:
    """
    Compare W-function results across all standard scenarios.
    
    Args:
        focal_team: The team to analyze
        
    Returns:
        Dictionary of scenario results
    """
    scenarios = [
        ExpansionScenario.LAS_VEGAS_ONLY,
        ExpansionScenario.SEATTLE_ONLY,
        ExpansionScenario.DUAL_EXPANSION
    ]
    
    results = {}
    for scenario in scenarios:
        results[scenario.value] = run_scenario_analysis(focal_team, scenario)
    
    return results


# =============================================================================
# Sensitivity Analysis
# =============================================================================

def sensitivity_analysis(
    focal_team: TeamLocation,
    expansion_teams: List[ExpansionTeam],
    parameter_name: str,
    values: List[float]
) -> List[Dict]:
    """
    Perform sensitivity analysis on a single parameter.
    
    Args:
        focal_team: The team to analyze
        expansion_teams: List of expansion teams
        parameter_name: One of 'sigma', 'gamma', 'lambda', 'schedule_coef'
        values: List of parameter values to test
        
    Returns:
        List of results for each parameter value
    """
    results = []
    
    for value in values:
        params = WFunctionParams()
        
        if parameter_name == 'sigma':
            params.sigma = value
        elif parameter_name == 'gamma':
            params.gamma = value
        elif parameter_name == 'lambda':
            params.lambda_competitive = value
        elif parameter_name == 'schedule_coef':
            params.schedule_coef = value
        else:
            raise ValueError(f"Unknown parameter: {parameter_name}")
        
        w_func = WFunction(focal_team, params)
        w_value = w_func.compute(expansion_teams)
        
        results.append({
            'parameter': parameter_name,
            'value': value,
            'w_result': w_value
        })
    
    return results


# =============================================================================
# Main Demonstration
# =============================================================================

def main():
    """
    Demonstrate W-function usage with Golden State Warriors case study.
    """
    print("\n" + "=" * 70)
    print("ICM PROBLEM D: LEAGUE EXPANSION W-FUNCTION DEMONSTRATION")
    print("Case Study: Golden State Warriors 2023-24 Season")
    print("=" * 70)
    
    # Create Warriors location
    warriors = create_warriors_location()
    print(f"\nFocal Team: {warriors.name}")
    print(f"Location: {warriors.city} ({warriors.latitude:.4f}, {warriors.longitude:.4f})")
    
    # Get standard expansion teams
    expansion_teams = create_standard_expansion_teams()
    
    # =========================================================================
    # Scenario 1: Las Vegas Only
    # =========================================================================
    print("\n" + "=" * 70)
    print("SCENARIO 1: LAS VEGAS EXPANSION ONLY")
    print("=" * 70)
    
    w_func = WFunction(warriors)
    vegas_team = expansion_teams['las_vegas']
    
    w_vegas, _ = w_func.compute([vegas_team], return_details=True)
    w_func.print_report()
    
    print("\nTransmission Effects:")
    effects = w_func.get_transmission_effects(w_vegas)
    for key, desc in effects['description'].items():
        print(f"  {key}: {desc}")
    
    # =========================================================================
    # Scenario 2: Seattle Only
    # =========================================================================
    print("\n" + "=" * 70)
    print("SCENARIO 2: SEATTLE EXPANSION ONLY")
    print("=" * 70)
    
    seattle_team = expansion_teams['seattle']
    w_seattle, _ = w_func.compute([seattle_team], return_details=True)
    w_func.print_report()
    
    # =========================================================================
    # Scenario 3: Dual Expansion (Las Vegas + Seattle)
    # =========================================================================
    print("\n" + "=" * 70)
    print("SCENARIO 3: DUAL EXPANSION (LAS VEGAS + SEATTLE)")
    print("=" * 70)
    
    w_dual, _ = w_func.compute([vegas_team, seattle_team], return_details=True)
    w_func.print_report()
    
    print("\nMedia Revenue Dilution (30 → 32 teams):")
    dilution = w_func.compute_media_dilution(30, 2, 100.0)
    print(f"  Dilution factor: {dilution['dilution_factor']:.4f}")
    print(f"  Revenue loss: {dilution['loss_percentage']:.2f}%")
    
    # =========================================================================
    # Comparison Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("SCENARIO COMPARISON SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Scenario':<25} {'W Value':<12} {'Demand Impact':<15} {'Salary Impact':<15}")
    print("-" * 70)
    
    scenarios = [
        ("Las Vegas Only", w_vegas),
        ("Seattle Only", w_seattle),
        ("Dual Expansion", w_dual)
    ]
    
    for name, w in scenarios:
        effects = w_func.get_transmission_effects(w)
        demand_pct = (1 - effects['demand_multiplier']) * 100
        salary_pct = (effects['salary_multiplier'] - 1) * 100
        print(f"{name:<25} {w:<12.4f} {demand_pct:>6.2f}% drop    {salary_pct:>6.2f}% increase")
    
    print("\n" + "=" * 70)
    print("KEY FINDING")
    print("=" * 70)
    print(f"\nLas Vegas impact on Warriors: {w_vegas:.4f}")
    print(f"Seattle impact on Warriors:   {w_seattle:.4f}")
    print(f"Ratio (Vegas/Seattle):        {w_vegas/w_seattle:.1f}x")
    print("\n→ Despite Seattle's larger market, Las Vegas poses significantly")
    print("  greater threat due to geographic proximity (Gaussian decay effect).")
    
    # =========================================================================
    # Sensitivity Analysis
    # =========================================================================
    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS: σ (Distance Decay Parameter)")
    print("=" * 70)
    
    sigma_values = [200, 250, 300, 350, 400, 500]
    
    print(f"\n{'σ (miles)':<12} {'W (Vegas)':<12} {'W (Seattle)':<12} {'Ratio':<12}")
    print("-" * 50)
    
    for sigma in sigma_values:
        params = WFunctionParams(sigma=sigma)
        w_func_temp = WFunction(warriors, params)
        w_v = w_func_temp.compute([vegas_team])
        w_s = w_func_temp.compute([seattle_team])
        ratio = w_v / w_s if w_s > 0 else float('inf')
        print(f"{sigma:<12} {w_v:<12.4f} {w_s:<12.4f} {ratio:<12.1f}x")
    
    print("\n→ As σ increases, distance matters less, reducing Vegas's advantage.")


if __name__ == "__main__":
    main()
