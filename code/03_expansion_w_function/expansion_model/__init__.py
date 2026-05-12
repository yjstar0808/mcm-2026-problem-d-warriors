"""
ICM Problem D: League Expansion Impact Modeling Package
========================================================

This package provides tools for modeling the impact of NBA league expansion
on existing teams, with a focus on the Golden State Warriors case study.

Modules:
    - w_function: Core W-function implementation
    - w_integration: Integration with demand models and RL framework

Example Usage:
    from expansion_model import (
        WFunction, WFunctionParams,
        ExpansionTeam, TeamLocation,
        create_warriors_location,
        create_standard_expansion_teams
    )
    
    # Setup
    warriors = create_warriors_location()
    expansion_teams = create_standard_expansion_teams()
    
    # Compute W
    w_func = WFunction(warriors)
    w_value = w_func.compute([expansion_teams['las_vegas']])
    
    # Print report
    w_func.print_report()
"""

from .w_function import (
    # Core classes
    WFunction,
    WFunctionParams,
    TransmissionParams,
    
    # Data structures
    TeamLocation,
    ExpansionTeam,
    
    # Utilities
    create_warriors_location,
    create_standard_expansion_teams,
    run_scenario_analysis,
    compare_scenarios,
    sensitivity_analysis,
    
    # Enums
    ExpansionScenario
)

from .w_integration import (
    # Demand integration
    DemandParams,
    AdjustedDemandParams,
    DemandModelIntegration,
    
    # RL integration
    BaseRLState,
    AugmentedRLState,
    RLStateAugmenter,
    
    # Q-function
    SeasonFinancials,
    QFunctionCalculator
)

__version__ = "1.0.0"
__author__ = "ICM Team"
