"""Fast interactive 7-day CRN policy what-if simulation studio."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    WhatIfRequest,
    WhatIfResult,
    compare_policy_what_if,
    run_interactive_what_if,
)

__all__ = [
    "WhatIfRequest",
    "WhatIfResult",
    "compare_policy_what_if",
    "run_interactive_what_if",
]
