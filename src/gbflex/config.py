"""Pydantic v2 YAML configuration schemas & loaders."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (  # noqa: F401
    BESSConfigSchema,
    ElectrolyserConfigSchema,
    H2MnFlowConfigSchema,
    LocationConfigSchema,
    load_asset_config,
    load_location_config,
    validate_all_configs,
)
