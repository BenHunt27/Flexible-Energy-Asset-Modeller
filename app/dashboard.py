"""
Great Britain Grid-Scale Flexibility Simulator — Interactive 5-Panel Dashboard
Run locally with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import render_streamlit_app

if __name__ == "__main__":
    render_streamlit_app(
        configs_root=_REPO_ROOT / "configs",
        results_root=_REPO_ROOT / "results",
    )
