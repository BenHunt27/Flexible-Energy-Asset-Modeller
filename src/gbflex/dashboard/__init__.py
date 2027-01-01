"""Stage 7 interactive dashboard data loaders, figure builders & what-if studio."""

from gbflex.dashboard.data_loader import (
    PolicyToggleConfig,
    RunMetadata,
    apply_policy_toggles,
    discover_mc_runs,
    discover_yaml_configs,
    load_mc_run_for_dashboard,
    query_run_episodes,
)
from gbflex.dashboard.figures import (
    PlotSpec,
    build_panel1_revenue_stack_figure,
    build_panel2_dispatch_replay_figure,
    build_panel3_risk_return_frontier_figure,
    build_panel3_tail_risk_distribution_figure,
    build_panel4_bess_bankability_figure,
    build_panel4_electrolyser_lcoh_figure,
    build_panel4_h2mn_ldes_payoff_figure,
    build_panel4_policy_delta_figure,
    build_panel5_degradation_and_latency_figure,
    build_sample_window_warning,
    build_scorecard_csv,
    build_shareable_html_report,
)
from gbflex.dashboard.what_if import (
    WhatIfRequest,
    WhatIfResult,
    compare_policy_what_if,
    run_interactive_what_if,
)

__all__ = [
    "PlotSpec",
    "PolicyToggleConfig",
    "RunMetadata",
    "WhatIfRequest",
    "WhatIfResult",
    "apply_policy_toggles",
    "build_panel1_revenue_stack_figure",
    "build_panel2_dispatch_replay_figure",
    "build_panel3_risk_return_frontier_figure",
    "build_panel3_tail_risk_distribution_figure",
    "build_panel4_bess_bankability_figure",
    "build_panel4_electrolyser_lcoh_figure",
    "build_panel4_h2mn_ldes_payoff_figure",
    "build_panel4_policy_delta_figure",
    "build_panel5_degradation_and_latency_figure",
    "build_sample_window_warning",
    "build_scorecard_csv",
    "build_shareable_html_report",
    "compare_policy_what_if",
    "discover_mc_runs",
    "discover_yaml_configs",
    "load_mc_run_for_dashboard",
    "query_run_episodes",
    "run_interactive_what_if",
]
