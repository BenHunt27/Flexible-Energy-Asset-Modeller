"""Great Britain Grid-Scale Flexibility Simulator (Layer 2 + Open Data Lake)."""

from gbflex._compat import (
    AssetAction,
    BESSConfig,
    BoundaryZone,
    CausalMarketView,
    ElectrolyserAsset,
    ElectrolyserConfig,
    ElectrolyserMPCStrategy,
    GBMarketEnv,
    GBScenarioGenerator,
    H2MnFlowBattery,
    H2MnFlowConfig,
    H2MnFlowMPCStrategy,
    LiIonBESS,
    LocationConfig,
    MarketScenario,
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SBCRegime,
    SafeBESSGymEnv,
    SoCAwareHeuristicStrategy,
    build_gb_settlement_calendar,
    compute_bess_kpi,
    format_kpi_table,
    run_crn_episode,
    run_invariant_tests,
)
from gbflex.data.carbon_client import CarbonIntensityClient
from gbflex.data.elexon_client import ElexonInsightsClient
from gbflex.data.lake import GBDataLakeBuilder
from gbflex.data.neso_client import (
    NESODataClient,
    evaluate_statutory_droop_pu,
    integrate_frequency_droop_30min,
)
from gbflex.market.historical import (
    HistoricalCausalView,
    HistoricalGBMarketEnv,
    run_historical_crn_episode,
)

__all__ = [
    "AssetAction",
    "BESSConfig",
    "BoundaryZone",
    "CarbonIntensityClient",
    "CausalMarketView",
    "ElexonInsightsClient",
    "ElectrolyserAsset",
    "ElectrolyserConfig",
    "ElectrolyserMPCStrategy",
    "GBDataLakeBuilder",
    "GBMarketEnv",
    "GBScenarioGenerator",
    "H2MnFlowBattery",
    "H2MnFlowConfig",
    "H2MnFlowMPCStrategy",
    "HistoricalCausalView",
    "HistoricalGBMarketEnv",
    "LiIonBESS",
    "LocationConfig",
    "MarketScenario",
    "NESODataClient",
    "PRESET_LOCATIONS",
    "RollingMPCBESSStrategy",
    "SBCRegime",
    "SafeBESSGymEnv",
    "SoCAwareHeuristicStrategy",
    "build_gb_settlement_calendar",
    "compute_bess_kpi",
    "evaluate_statutory_droop_pu",
    "format_kpi_table",
    "integrate_frequency_droop_30min",
    "run_crn_episode",
    "run_historical_crn_episode",
    "run_invariant_tests",
]

from gbflex.forecasting.bm_acceptance import BMAcceptanceClassifier
from gbflex.forecasting.lear_baseline import LEARPriceForecaster
from gbflex.forecasting.lightgbm_forecaster import CausalForecasterConfig, CausalGBForecaster
from gbflex.forecasting.scenarios import CorrelatedScenarioEngine
from gbflex.forecasting.windfor_vintages import CausalVintageTable, slice_market_scenario
__all__ = list(__all__) + [
    'BMAcceptanceClassifier', 'CausalForecasterConfig', 'CausalGBForecaster',
    'CausalVintageTable', 'CorrelatedScenarioEngine', 'LEARPriceForecaster', 'slice_market_scenario',
]

from gbflex.benchmark.crn_runner import CRNMonteCarloRunner, StrategySpec
from gbflex.benchmark.financial_overlays import (
    BESSFinancialConfig, ElectrolyserFinancialConfig, LDESFinancialConfig,
    compute_irr, compute_npv, evaluate_bess_financials,
    evaluate_electrolyser_financials, evaluate_ldes_financials,
)
from gbflex.benchmark.scorecard import (
    compute_distribution_stats, format_mc_scorecard_table, load_mc_results, save_mc_results,
)
__all__ = list(__all__) + [
    'BESSFinancialConfig', 'CRNMonteCarloRunner', 'ElectrolyserFinancialConfig',
    'LDESFinancialConfig', 'StrategySpec', 'compute_distribution_stats', 'compute_irr',
    'compute_npv', 'evaluate_bess_financials', 'evaluate_electrolyser_financials',
    'evaluate_ldes_financials', 'format_mc_scorecard_table', 'load_mc_results', 'save_mc_results',
]

from gbflex.strategies.hybrid_sdp_mpc import (
    BellmanValueToGoSDP, HybridSDPMPCMBidderStrategy, solve_bess_bellman_terminal_milp,
)
from gbflex.strategies.safe_rl import (
    MaskedPolicyGradientAgent, SafeRLPolicyStrategy, train_safe_rl_bess,
)
from gbflex.strategies.stochastic_cvar_mpc import (
    TwoStageStochasticCVaRStrategy, solve_bess_two_stage_cvar_milp,
)
__all__ = list(__all__) + [
    'BellmanValueToGoSDP', 'HybridSDPMPCMBidderStrategy', 'MaskedPolicyGradientAgent',
    'SafeRLPolicyStrategy', 'TwoStageStochasticCVaRStrategy',
    'solve_bess_bellman_terminal_milp', 'solve_bess_two_stage_cvar_milp', 'train_safe_rl_bess',
]

from gbflex.dashboard.data_loader import (
    PolicyToggleConfig, apply_policy_toggles, discover_mc_runs,
    discover_yaml_configs, load_mc_run_for_dashboard,
)
from gbflex.dashboard.what_if import (
    WhatIfRequest, WhatIfResult, compare_policy_what_if, run_interactive_what_if,
)
__all__ = list(__all__) + [
    'PolicyToggleConfig', 'WhatIfRequest', 'WhatIfResult', 'apply_policy_toggles',
    'compare_policy_what_if', 'discover_mc_runs', 'discover_yaml_configs',
    'load_mc_run_for_dashboard', 'run_interactive_what_if',
]
