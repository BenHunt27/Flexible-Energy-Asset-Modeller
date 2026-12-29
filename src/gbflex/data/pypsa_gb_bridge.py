"""Decoupled Layer 1 PyPSA-GB -> Layer 2 MarketScenario bridge."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pypsa_gb_bridge import (
    DEFAULT_CARRIER_EF_G_PER_KWH,
    PyPSAGBBridge,
    PyPSAGBBridgeConfig,
    compute_carrier_carbon_intensity,
    generate_mock_pypsa_2030_exports,
)

__all__ = [
    "DEFAULT_CARRIER_EF_G_PER_KWH",
    "PyPSAGBBridge",
    "PyPSAGBBridgeConfig",
    "compute_carrier_carbon_intensity",
    "generate_mock_pypsa_2030_exports",
]
