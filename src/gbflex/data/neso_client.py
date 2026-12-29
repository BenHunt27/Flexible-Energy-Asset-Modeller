"""Rate-limited NESO CKAN client, CSV parsers & 1-second frequency droop integrator."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import (
    NESODataClient,
    evaluate_statutory_droop_pu,
    integrate_frequency_droop_30min,
)

__all__ = [
    "NESODataClient",
    "evaluate_statutory_droop_pu",
    "integrate_frequency_droop_30min",
]
