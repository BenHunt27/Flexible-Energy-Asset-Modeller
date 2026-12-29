"""YAML config discovery & DuckDB/Pandas loader for Stage 5 persisted runs."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    PolicyToggleConfig,
    RunMetadata,
    apply_policy_toggles,
    discover_mc_runs,
    discover_yaml_configs,
    infer_asset_type,
    load_mc_run_for_dashboard,
    query_run_episodes,
)

__all__ = [
    "PolicyToggleConfig",
    "RunMetadata",
    "apply_policy_toggles",
    "discover_mc_runs",
    "discover_yaml_configs",
    "infer_asset_type",
    "load_mc_run_for_dashboard",
    "query_run_episodes",
]
