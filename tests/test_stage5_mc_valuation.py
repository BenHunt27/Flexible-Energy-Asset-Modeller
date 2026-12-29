"""Offline-safe Stage 5 pytest suite (8-core CRN MC, CM/Triad/LCOH/LDES IRR, Parquet)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import (
    test_bess_financial_overlay_cm_triad_and_voltage_rules,
    test_block_bootstrap_mc_sweep_with_pypsa_reference,
    test_crn_mc_runner_bit_identical_reproducibility,
    test_distribution_stats_and_cvar_monotonicity,
    test_electrolyser_lcoh_and_bics_levy_cliff_overlay,
    test_h2mn_ldes_25yr_irr_and_asymmetric_cap_floor,
    test_irr_and_npv_exact_financial_math,
    test_multi_asset_mc_sweeps_electrolyser_and_h2mn,
    test_scorecard_parquet_and_json_persistence_roundtrip,
    test_windows_safe_parallel_matches_serial_bit_identically,
)
