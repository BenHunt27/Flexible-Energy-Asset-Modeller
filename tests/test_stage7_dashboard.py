"""Offline-safe Stage 7 pytest suite (DuckDB/Parquet loaders, 5-panel Plotly builders, What-If)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    test_apply_policy_toggles_preserves_gb_regulatory_rules,
    test_discover_and_load_persisted_mc_runs_duckdb_and_fallback,
    test_discover_and_load_yaml_configs,
    test_panel1_revenue_stack_figure_builder,
    test_panel2_dispatch_replay_figure_builder,
    test_panel3_tail_risk_and_frontier_figure_builders,
    test_panel4_financial_bankability_figure_builders_all_assets,
    test_audit_remediation_capture_nan_stage6_guard_truncation_and_electrolyser_imbalance,
    test_panel5_degradation_and_latency_figure_builders,
    test_realistic_irr_calibration_cvar_zero_violations_and_directional_eac,
    test_shareable_html_report_and_csv_export,
    test_what_if_runner_bess_policy_toggles_and_causality,
    test_what_if_runner_electrolyser_bics_cliff_and_h2mn_ldes,
)
