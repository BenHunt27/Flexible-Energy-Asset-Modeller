"""CLI entrypoint to convert offline PyPSA-GB Stage 1/2 exports & run 2030 backtests."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pypsa_gb_bridge import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--demo")
    main()
