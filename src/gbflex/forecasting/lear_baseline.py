"""LASSO Estimated AutoRegressive (LEAR) causal price forecasting benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import LEARPriceForecaster

__all__ = ["LEARPriceForecaster"]
