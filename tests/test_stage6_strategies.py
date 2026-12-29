"""Offline-safe Stage 6 pytest suite (CVaR MPC, Bellman SDP, Safe RL, 7-Strategy Ladder)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    test_bellman_sdp_concavity_and_monotonic_marginal_value,
    test_bellman_terminal_milp_exact_parity_vs_flat_salvage,
    test_full_stage6_strategy_ladder_crn_integration,
    test_hybrid_bellman_sdp_strategy_causality_and_rollout,
    test_rockafellar_uryasev_cvar_exact_math_and_monotonicity,
    test_safe_rl_adversarial_masking_and_mid_efa_lock,
    test_safe_rl_strategy_causality_and_oos_rollout,
    test_safe_rl_training_improves_over_random_and_roundtrips_checkpoint,
    test_two_stage_cvar_non_anticipativity_and_single_sided_deliverability,
    test_two_stage_cvar_strategy_causality_and_rollout,
)
