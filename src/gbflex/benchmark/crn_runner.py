"""Windows-safe multi-core CRN Monte Carlo execution harness."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import (
    CRNMonteCarloRunner,
    StrategySpec,
)

__all__ = ["CRNMonteCarloRunner", "StrategySpec"]
