"""Offline-safe Stage 2 pytest suite (DST joins, NIV, droop curves, NESO EAC, zero-lookahead)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import (
    test_dst_46_and_50_sp_lake_alignment,
    test_elexon_and_carbon_mock_client_parsing,
    test_historical_causal_view_level_anchored_smoothness,
    test_historical_causal_view_zero_lookahead_scramble,
    test_historical_env_end_to_end_bess_backtest,
    test_neso_live_eac_ckan_mock_and_expansion,
    test_neso_local_csv_parsers_and_parquet_roundtrip,
    test_statutory_1s_frequency_droop_integration,
)
