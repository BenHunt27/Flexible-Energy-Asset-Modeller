"""Keyless NESO UK Carbon Intensity API client (LCHS v4 30-min gate)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import CarbonIntensityClient

__all__ = ["CarbonIntensityClient"]
