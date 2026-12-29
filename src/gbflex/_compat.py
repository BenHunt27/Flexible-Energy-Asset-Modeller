"""Safe bridge allowing `src/gbflex/` to re-export the verified core engine."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gb_flex_sim import *  # noqa: F401, F403
