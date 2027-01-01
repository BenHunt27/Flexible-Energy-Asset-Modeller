"""Interactive 5-panel Plotly figure builders (with CI-safe PlotSpec fallback)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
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

__all__ = [
    "PlotSpec",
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
]
