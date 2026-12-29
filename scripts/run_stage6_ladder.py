"""CLI entrypoint for the full 7-Strategy CRN Benchmark Ladder (Stage 6)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--demo")
    main()
