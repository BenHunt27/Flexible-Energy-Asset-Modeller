"""GB financial valuation overlays: Capacity Market, Triad EET, LCOH & 25-yr LDES IRR."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import (
    BESSFinancialConfig,
    CM_T4_COHORT_PRICES,
    ElectrolyserFinancialConfig,
    LDESFinancialConfig,
    capital_recovery_factor,
    compute_irr,
    compute_npv,
    default_gb_cm_derating,
    default_triad_eet_capture,
    evaluate_bess_financials,
    evaluate_electrolyser_financials,
    evaluate_ldes_financials,
)

__all__ = [
    "BESSFinancialConfig",
    "CM_T4_COHORT_PRICES",
    "ElectrolyserFinancialConfig",
    "LDESFinancialConfig",
    "capital_recovery_factor",
    "compute_irr",
    "compute_npv",
    "default_gb_cm_derating",
    "default_triad_eet_capture",
    "evaluate_bess_financials",
    "evaluate_electrolyser_financials",
    "evaluate_ldes_financials",
]
