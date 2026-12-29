"""Offline-safe Stage 4 pytest suite (WINDFOR vintages, LEAR, LightGBM, BM clf, copula)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import (
    test_bm_acceptance_classifier_calibration_and_monotonic_pricing,
    test_causal_forecaster_strict_zero_lookahead_scramble,
    test_direct_horizon_forecast_no_training_label_leak,
    test_lear_baseline_walk_forward_accuracy_and_causality,
    test_lightgbm_quantile_non_crossing_and_pinball_calibration,
    test_scenario_fan_generation_for_stochastic_mpc,
    test_stage4_electrolyser_and_h2mn_forecast_integration,
    test_stage4_forecaster_lifts_bess_capture_over_persistence,
    test_student_t_copula_tail_dependence_and_block_bootstrap,
    test_windfor_vintage_point_in_time_causality,
)
