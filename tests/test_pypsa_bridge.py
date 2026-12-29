"""Offline-safe Stage 3 pytest suite for the PyPSA-GB Layer 1 -> Layer 2 bridge."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pypsa_gb_bridge import (
    test_pypsa_carrier_mix_to_lchs_carbon_intensity,
    test_pypsa_directory_loader_csv_and_parquet_roundtrip,
    test_pypsa_eac_saturation_scaling_and_negative_drh,
    test_pypsa_hourly_to_30min_dst_46_48_50_sp_alignment,
    test_pypsa_multi_asset_2030_end_to_end_backtest,
    test_pypsa_native_30min_resolution_preserved,
    test_pypsa_p462_policy_toggle_and_curtailment_bid_floor,
    test_pypsa_schema_validation_and_gap_handling,
    test_pypsa_stage2_boundary_constraints_and_directional_flow,
    test_pypsa_zero_lookahead_causality_scramble,
)
