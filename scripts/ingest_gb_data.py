"""CLI entrypoint to ingest live keyless GB market data & run a real-data backtest."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend(["--live-demo", "--days", "3"])
    main()
