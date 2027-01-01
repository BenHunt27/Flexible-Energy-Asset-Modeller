"""
Stage 5: Windows-Safe 8-Core CRN Monte Carlo Runner & Financial Overlays
========================================================================

Implements the Milestone 5 parallel benchmarking, tail-risk analytics, financial
valuation overlays, and Parquet/JSON result persistence for `FlexibilitySimulator`
(`src/gbflex/benchmark/`).

Key Components Implemented:
1. Exact Financial Math & Overlays (`financial_overlays.py`):
   - Pure-SciPy `compute_irr()` (robust Brent root-finding, zero extra deps) & `compute_npv()`.
   - BESS Overlay: Duration-based GB Capacity Market (T-4 de-rated revenue),
     distribution-only Embedded Export Tariff (EET) Triad credits, Fixed O&M,
     Rainflow-driven cell augmentation checks, and 15-year Pre-Tax Real IRR / NPV.
   - Electrolyser Overlay: Exact Levelized Cost of Hydrogen (LCOH in £/kg) split
     into CAPEX, Fixed O&M, Electricity + Levies, and Wear/Cold-Start components,
     HAR LCHA strike margin, LCHS v4 compliance, and BICS/EII levy cliff impact.
   - H2-Mn Flow & Ofgem LDES Overlay: Per-Monte-Carlo-year Cap-and-Floor Window 2
     settlement (preserving exact asymmetric Floor top-up & 30% Soft Cap sharing),
     decoupled Power + Tank CAPEX, 25-year Pre-Tax Real IRR, NPV at Ofgem's 4.47%
     CPIH-real benchmark, and Merchant-vs-LDES bankability lift.
2. Tail-Risk Distribution Scorecard & Persistence (`scorecard.py`):
   - Exact P10 / P50 / P90, VaR-5%, and CVaR-5% (Expected Shortfall) aggregation
     across Monte Carlo years.
   - Tidy Parquet + JSON persistence under `results/<run_id>/`:
     `scorecard.parquet`, `episodes.parquet`, `dispatch_sample.parquet`, `summary.json`
     ready for DuckDB, Polars, and the Stage 7 Streamlit Dashboard.
3. Windows-Safe 8-Core CRN Monte Carlo Runner (`crn_runner.py`):
   - Top-level picklable worker functions compatible with Windows `spawn`
     (`ProcessPoolExecutor(max_workers=...)`).
   - Worker initializer pins `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
     `MKL_NUM_THREADS=1`, `HIGHS_THREADS=1` to prevent CPU thread oversubscription.
   - Generates each Monte Carlo year's `MarketScenario` ONCE inside its worker
     (synthetic `GBScenarioGenerator` OR `CorrelatedScenarioEngine` block bootstrap
     from a real/PyPSA-GB reference scenario) and evaluates all strategies under
     strict Common Random Numbers (CRN) — guaranteeing bit-identical parity
     between serial (`max_workers=1`) and multi-core (`max_workers=8`) runs!
4. 10 Offline-Safe Verification Tests & Multi-Asset Parallel MC Demo.

CLI Usage:
    # 1. Wire modular files into src/gbflex/benchmark/, scripts/, tests/ & run 10 tests:
    python stage5_mc_and_valuation.py --install-modules --test

    # 2. Run the full 54-test pytest suite (16 core + 8 S2 + 10 S3 + 10 S4 + 10 S5):
    pytest -v

    # 3. Run an 8-core CRN Monte Carlo multi-asset valuation demo (saves to results/):
    python stage5_mc_and_valuation.py --demo --years 8 --days-per-year 7 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

# Optional columnar dependencies (graceful fallback for lightweight CI)
try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore[assignment]
    HAS_PANDAS = False

try:
    import pyarrow  # noqa: F401

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    import duckdb

    HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore[assignment]
    HAS_DUCKDB = False

from gb_flex_sim import (
    BESSConfig,
    ElectrolyserAsset,
    ElectrolyserConfig,
    ElectrolyserMPCStrategy,
    GBScenarioGenerator,
    H2MnFlowBattery,
    H2MnFlowConfig,
    H2MnFlowMPCStrategy,
    LiIonBESS,
    LocationConfig,
    MarketScenario,
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SoCAwareHeuristicStrategy,
    StepSettlement,
    compute_rainflow_fade_pct,
    run_crn_episode,
)
from pypsa_gb_bridge import (
    PyPSAGBBridge,
    PyPSAGBBridgeConfig,
    generate_mock_pypsa_2030_exports,
)
from stage2_data_pipeline import run_historical_crn_episode
from stage4_forecasting_pipeline import CorrelatedScenarioEngine


# =============================================================================
# 1. EXACT FINANCIAL MATH & TAIL-RISK DISTRIBUTION UTILITIES
# =============================================================================


def capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    """
    Compute exact annual Capital Recovery Factor:
        CRF(r, N) = r * (1 + r)^N / ((1 + r)^N - 1)   [or 1/N when r == 0].
    """
    if lifetime_years <= 0:
        raise ValueError(f"lifetime_years must be > 0, got {lifetime_years}.")
    if abs(discount_rate) < 1e-12:
        return 1.0 / float(lifetime_years)
    f = (1.0 + discount_rate) ** lifetime_years
    return float(discount_rate * f / (f - 1.0))


def compute_npv(discount_rate: float, cashflows: Sequence[float]) -> float:
    """Compute exact Net Present Value of cashflows `[CF_0, CF_1, ..., CF_N]`."""
    cf = np.asarray(cashflows, dtype=np.float64)
    if len(cf) == 0:
        return 0.0
    if discount_rate <= -1.0:
        return float("nan")
    t = np.arange(len(cf), dtype=np.float64)
    return float(np.sum(cf / np.power(1.0 + discount_rate, t)))


def compute_irr(
    cashflows: Sequence[float],
    low_bound: float = -0.95,
    high_bound: float = 5.0,
) -> float:
    """
    Compute exact Internal Rate of Return (real annual rate r solving NPV(r) = 0)
    using bracket-scanning + SciPy `brentq` (no `numpy_financial` dependency).
    Returns `float('nan')` if cashflows never change sign or have no real root in bounds.
    """
    cf = np.asarray(cashflows, dtype=np.float64)
    if len(cf) < 2 or not np.all(np.isfinite(cf)):
        return float("nan")
    if not (np.any(cf < -1e-9) and np.any(cf > 1e-9)):
        return float("nan")

    # Scan a dense grid for a clean sign-change bracket near realistic project IRRs first
    grid = np.concatenate([
        np.linspace(-0.90, -0.05, 18),
        np.linspace(-0.04, 0.35, 80),
        np.linspace(0.40, high_bound, 40),
    ])
    grid = grid[(grid >= low_bound) & (grid <= high_bound)]
    vals = np.array([compute_npv(float(r), cf) for r in grid], dtype=np.float64)

    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if abs(v0) < 1e-10:
            return float(grid[i])
        if np.isfinite(v0) and np.isfinite(v1) and (v0 * v1 < 0.0):
            return float(brentq(lambda r: compute_npv(r, cf), float(grid[i]), float(grid[i + 1]), xtol=1e-9))
    return float("nan")


def compute_distribution_stats(values: Sequence[float], alpha: float = 0.05) -> Dict[str, float]:
    """
    Compute standardized Monte Carlo distribution & downside tail-risk statistics.

    For profit distributions (higher = better):
      - `var_5`:  Lower-tail alpha quantile (5th percentile).
      - `cvar_5`: Expected Shortfall (mean of all realizations <= var_5; guaranteed
                  `cvar_5 <= var_5 <= p10 <= p50 <= p90` even for small sample sizes).
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "p05": float("nan"),
            "p10": float("nan"),
            "p25": float("nan"),
            "p50": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "var_5": float("nan"),
            "cvar_5": float("nan"),
        }

    p05, p10, p25, p50, p75, p90, p95 = np.percentile(arr, [5, 10, 25, 50, 75, 90, 95])
    var_a = float(np.percentile(arr, 100.0 * alpha))
    tail_mask = arr <= var_a + 1e-12
    cvar_a = float(np.mean(arr[tail_mask])) if np.any(tail_mask) else float(np.min(arr))
    # Guard against linear-interpolation quantile falling slightly below min/tail mean
    cvar_a = min(cvar_a, var_a)

    return {
        "n": float(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "p05": float(p05),
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "max": float(np.max(arr)),
        "var_5": var_a,
        "cvar_5": cvar_a,
    }


# =============================================================================
# 2. MULTI-ASSET FINANCIAL VALUATION OVERLAYS (CM, TRIAD EET, LCOH, LDES IRR)
# =============================================================================


def default_gb_cm_derating(duration_h: float) -> float:
    """
    Approximate GB Capacity Market (T-4) EFC de-rating factor by storage duration
    (late-2026 NESO EMR de-rating curve interpolation).
    """
    d = max(0.5, float(duration_h))
    xp = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
    fp = np.array([0.06, 0.115, 0.22, 0.32, 0.42, 0.56, 0.66, 0.78])
    return float(np.interp(d, xp, fp))


def default_triad_eet_capture(duration_h: float) -> float:
    """Empirical Triad EET capture share for distribution-connected BESS (1h ~33%, 2h+ ~85%)."""
    if duration_h < 1.5:
        return 0.33
    if duration_h < 3.0:
        return 0.85
    return 0.92


# Completed GB Capacity Market T-4 Auction Clearing Prices (£/kW/yr, EMR Delivery Body)
CM_T4_COHORT_PRICES: Dict[str, float] = {
    "2026/27": 63.00,
    "2027/28": 65.00,
    "2028/29": 60.00,
    "2029/30": 27.10,  # Cleared March 2026 at £27.10/kW/yr
}


@dataclass(frozen=True)
class BESSFinancialConfig:
    """GB BESS commercial & project-finance overlay assumptions (real 2026 £)."""

    cm_clearing_price_gbp_per_kw_yr: float = 27.10    # Latest 2029/30 T-4 CM clearing price (£27.10/kW/yr)
    cm_delivery_cohort: Optional[str] = None          # Optional cohort key in CM_T4_COHORT_PRICES (overrides price)
    cm_derating_factor: Optional[float] = None        # Auto-computed from duration if None
    eet_triad_tariff_gbp_per_mw_yr: float = 12_000.0  # Applies ONLY to distribution-connected BESS
    eet_capture_factor: Optional[float] = None        # Auto-computed from duration if None
    fixed_om_gbp_per_mw_yr: float = 12_000.0          # O&M + insurance + site lease
    rtm_optimizer_fee_pct: float = 0.0                # Route-to-market optimizer fee (% of positive merchant net)
    project_life_years: int = 15
    wacc_real: float = 0.08                           # 8% real merchant/hybrid BESS hurdle
    include_augmentation: bool = True                 # Add cell augmentation if fade reaches 20% EoL

    def resolved_cm_clearing_price(self) -> float:
        """Resolve effective T-4 CM clearing price (£/kW/yr) from delivery cohort or explicit price."""
        if self.cm_delivery_cohort is not None:
            if self.cm_delivery_cohort not in CM_T4_COHORT_PRICES:
                raise ValueError(
                    f"Unknown cm_delivery_cohort={self.cm_delivery_cohort!r}. "
                    f"Expected one of {sorted(CM_T4_COHORT_PRICES.keys())}."
                )
            return float(CM_T4_COHORT_PRICES[self.cm_delivery_cohort])
        return float(self.cm_clearing_price_gbp_per_kw_yr)


def evaluate_bess_financials(
    annual_merchant_net_gbp_per_mw_yr: Sequence[float],
    bess_cfg: BESSConfig,
    location: LocationConfig,
    fin_cfg: Optional[BESSFinancialConfig] = None,
    annual_rainflow_fade_pct_yr: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Apply GB BESS commercial overlays (Capacity Market, distribution-only Triad EET,
    Fixed O&M, cell augmentation) to a Monte Carlo distribution of annual merchant
    profits (£/MW/yr) and compute P10/P50/P90/CVaR-5% EBITDA, 15-yr Real IRR, and NPV.
    """
    fc = fin_cfg or BESSFinancialConfig()
    merch = np.asarray(annual_merchant_net_gbp_per_mw_yr, dtype=np.float64)
    duration_h = bess_cfg.e_max_mwh / max(bess_cfg.p_max_mw, 1e-9)

    derating = fc.cm_derating_factor if fc.cm_derating_factor is not None else default_gb_cm_derating(duration_h)
    cm_price_kw = fc.resolved_cm_clearing_price()
    cm_rev_mw_yr = derating * cm_price_kw * 1000.0

    # Strict GB regulatory rule: EET Triad credit applies ONLY to distribution-connected assets
    if location.connection_voltage == "distribution":
        eet_cap = fc.eet_capture_factor if fc.eet_capture_factor is not None else default_triad_eet_capture(duration_h)
        eet_rev_mw_yr = eet_cap * fc.eet_triad_tariff_gbp_per_mw_yr
    else:
        eet_rev_mw_yr = 0.0

    rtm_fee_frac = float(np.clip(fc.rtm_optimizer_fee_pct, 0.0, 50.0)) / 100.0
    rtm_fee_mw_yr = np.maximum(0.0, merch) * rtm_fee_frac
    ebitda_mw_yr = merch - rtm_fee_mw_yr + cm_rev_mw_yr + eet_rev_mw_yr - fc.fixed_om_gbp_per_mw_yr

    # CAPEX per MW: Power (£/kW * 1000) + Energy (£/kWh * 1000 * duration_h)
    capex_per_mw = (
        bess_cfg.capex_power_gbp_per_kw * 1000.0
        + bess_cfg.capex_energy_gbp_per_kwh * 1000.0 * duration_h
    )

    # Optional mid-life augmentation if Rainflow fade reaches 20% EoL before project end
    aug_year: Optional[int] = None
    aug_cost_per_mw = 0.0
    if fc.include_augmentation and annual_rainflow_fade_pct_yr is not None and len(annual_rainflow_fade_pct_yr) > 0:
        med_fade = float(np.median(annual_rainflow_fade_pct_yr))
        if med_fade > 1e-6:
            eol_yr = int(math.floor(20.0 / med_fade))
            if 2 <= eol_yr < fc.project_life_years:
                aug_year = eol_yr
                # Augment 25% of energy block at 75% of current replacement cost
                aug_cost_per_mw = 0.25 * 0.75 * bess_cfg.replacement_cost_gbp_per_mwh * duration_h

    def _project_cf(ann_ebitda: float) -> List[float]:
        cfs = [-capex_per_mw] + [float(ann_ebitda)] * fc.project_life_years
        if aug_year is not None:
            cfs[aug_year] -= aug_cost_per_mw
        return cfs

    ebitda_stats = compute_distribution_stats(ebitda_mw_yr)
    irr_series = [compute_irr(_project_cf(e)) for e in ebitda_mw_yr]
    npv_series = [compute_npv(fc.wacc_real, _project_cf(e)) for e in ebitda_mw_yr]

    irr_stats = compute_distribution_stats(irr_series)
    npv_stats = compute_distribution_stats(npv_series)
    payback_p50 = (capex_per_mw / ebitda_stats["p50"]) if ebitda_stats["p50"] > 1e-6 else float("inf")

    return {
        "duration_h": duration_h,
        "capex_gbp_per_mw": capex_per_mw,
        "cm_clearing_price_gbp_per_kw_yr": cm_price_kw,
        "cm_delivery_cohort": fc.cm_delivery_cohort,
        "cm_derating_factor": derating,
        "cm_rev_gbp_per_mw_yr": cm_rev_mw_yr,
        "eet_triad_rev_gbp_per_mw_yr": eet_rev_mw_yr,
        "fixed_om_gbp_per_mw_yr": fc.fixed_om_gbp_per_mw_yr,
        "rtm_optimizer_fee_pct": float(fc.rtm_optimizer_fee_pct),
        "rtm_fee_gbp_per_mw_yr_p50": float(np.median(rtm_fee_mw_yr)) if len(rtm_fee_mw_yr) > 0 else 0.0,
        "augmentation_year": aug_year,
        "augmentation_cost_gbp_per_mw": aug_cost_per_mw,
        "ebitda_gbp_per_mw_yr_stats": ebitda_stats,
        "irr_real_stats": irr_stats,
        "npv_gbp_per_mw_stats": npv_stats,
        "simple_payback_years_p50": payback_p50,
    }


@dataclass(frozen=True)
class ElectrolyserFinancialConfig:
    """GB PEM/Alkaline Electrolyser LCOH & HAR LCHA project-finance assumptions."""

    capex_gbp_per_kw: float = 1_350.0               # Installed PEM stack + BOP + compression
    fixed_om_pct_capex_yr: float = 0.035            # 3.5%/yr Fixed O&M + insurance
    stack_replacement_gbp_per_kw: float = 320.0     # Mid-life stack replacement (Year 8)
    stack_replacement_year: int = 8
    project_life_years: int = 15
    wacc_real: float = 0.075                        # 7.5% real LCHA-backed hurdle rate
    non_compliant_h2_price_gbp_per_kg: float = 2.00 # Unsubsidized value if LCHS v4 fails


def evaluate_electrolyser_financials(
    annual_h2_prod_kg: Sequence[float],
    annual_lchs_compliant_h2_kg: Sequence[float],
    annual_power_and_levy_cost_gbp: Sequence[float],
    annual_wear_and_start_cost_gbp: Sequence[float],
    elec_cfg: ElectrolyserConfig,
    fin_cfg: Optional[ElectrolyserFinancialConfig] = None,
) -> Dict[str, Any]:
    """
    Compute exact Levelized Cost of Hydrogen (LCOH in £/kg), HAR LCHA EBITDA,
    NPV, and Pre-Tax Real IRR across Monte Carlo years.
    """
    fc = fin_cfg or ElectrolyserFinancialConfig()
    h2_tot = np.asarray(annual_h2_prod_kg, dtype=np.float64)
    h2_ok = np.asarray(annual_lchs_compliant_h2_kg, dtype=np.float64)
    pwr_cost = np.asarray(annual_power_and_levy_cost_gbp, dtype=np.float64)
    wear_cost = np.asarray(annual_wear_and_start_cost_gbp, dtype=np.float64)

    capex_total = fc.capex_gbp_per_kw * 1000.0 * elec_cfg.p_max_mw
    stack_rep_total = fc.stack_replacement_gbp_per_kw * 1000.0 * elec_cfg.p_max_mw
    # Include PV of mid-life stack replacement in annualized LCOH capital charge
    pv_stack = stack_rep_total / ((1.0 + fc.wacc_real) ** fc.stack_replacement_year)
    crf = capital_recovery_factor(fc.wacc_real, fc.project_life_years)
    ann_capex = (capex_total + pv_stack) * crf
    ann_fom = capex_total * fc.fixed_om_pct_capex_yr

    lcoh_tot_list, lcoh_cap_list, lcoh_fom_list, lcoh_pwr_list, lcoh_wear_list = [], [], [], [], []
    ebitda_list, irr_list, npv_list, lchs_pct_list = [], [], [], []

    for i in range(len(h2_tot)):
        kg = max(float(h2_tot[i]), 1e-6)
        kg_ok = float(np.clip(h2_ok[i], 0.0, kg))
        kg_bad = max(0.0, kg - kg_ok)
        c_pwr = float(pwr_cost[i])
        c_wear = float(wear_cost[i])

        l_cap = ann_capex / kg
        l_fom = ann_fom / kg
        l_pwr = c_pwr / kg
        l_wear = c_wear / kg
        lcoh = l_cap + l_fom + l_pwr + l_wear

        rev_h2 = kg_ok * elec_cfg.lcha_strike_gbp_per_kg + kg_bad * fc.non_compliant_h2_price_gbp_per_kg
        ebitda = rev_h2 - c_pwr - c_wear - ann_fom

        cfs = [-capex_total] + [ebitda] * fc.project_life_years
        if 1 <= fc.stack_replacement_year < fc.project_life_years:
            cfs[fc.stack_replacement_year] -= stack_rep_total

        lcoh_tot_list.append(lcoh)
        lcoh_cap_list.append(l_cap)
        lcoh_fom_list.append(l_fom)
        lcoh_pwr_list.append(l_pwr)
        lcoh_wear_list.append(l_wear)
        ebitda_list.append(ebitda)
        irr_list.append(compute_irr(cfs))
        npv_list.append(compute_npv(fc.wacc_real, cfs))
        lchs_pct_list.append(100.0 * kg_ok / kg)

    return {
        "capex_total_gbp": capex_total,
        "annualized_capex_gbp_yr": ann_capex,
        "fixed_om_gbp_yr": ann_fom,
        "lcoh_gbp_per_kg_stats": compute_distribution_stats(lcoh_tot_list),
        "lcoh_breakdown_p50_gbp_per_kg": {
            "capex_and_stack": float(np.median(lcoh_cap_list)),
            "fixed_om": float(np.median(lcoh_fom_list)),
            "power_and_levies": float(np.median(lcoh_pwr_list)),
            "wear_and_starts": float(np.median(lcoh_wear_list)),
        },
        "ebitda_gbp_yr_stats": compute_distribution_stats(ebitda_list),
        "irr_real_stats": compute_distribution_stats(irr_list),
        "npv_gbp_stats": compute_distribution_stats(npv_list),
        "lchs_compliance_pct_mean": float(np.mean(lchs_pct_list)),
    }


@dataclass(frozen=True)
class LDESFinancialConfig:
    """Ofgem LDES Window 2 Cap-and-Floor & 25-Year Real IRR assumptions."""

    fixed_om_power_gbp_per_mw_yr: float = 14_000.0  # Stack/PCS/pumps Fixed O&M
    fixed_om_energy_gbp_per_mwh_yr: float = 1_500.0 # Tank/electrolyte maintenance (£1.5/kWh/yr)
    project_life_years: int = 25                    # Ofgem LDES 25-year Cap-and-Floor regime
    ofgem_cpih_real_benchmark: float = 0.0447       # 4.47% CPIH-real cost-of-debt benchmark
    equity_hurdle_real: float = 0.075               # 7.5% real regulated LDES equity hurdle
    realized_availability: float = 0.98             # >= 95% MAT required for Floor top-up


def evaluate_ldes_financials(
    annual_merchant_net_gbp_per_mw_yr: Sequence[float],
    flow_cfg: H2MnFlowConfig,
    fin_cfg: Optional[LDESFinancialConfig] = None,
) -> Dict[str, Any]:
    """
    Evaluate 25-year H2-Mn Flow Battery economics under BOTH Pure Merchant AND
    Ofgem LDES Window 2 Cap-and-Floor (per-year settlement preserves exact Floor
    top-up & 30% Soft Cap sharing asymmetry across Monte Carlo years).
    """
    fc = fin_cfg or LDESFinancialConfig()
    merch = np.asarray(annual_merchant_net_gbp_per_mw_yr, dtype=np.float64)
    flow_helper = H2MnFlowBattery(flow_cfg)

    settled_list: List[float] = []
    regimes: Dict[str, int] = {"FLOOR_TOPUP": 0, "MERCHANT_BAND": 0, "SOFT_CAP_SHARE": 0}
    for r_m in merch:
        cf_res = flow_helper.apply_ldes_cap_and_floor(float(r_m), realized_availability=fc.realized_availability)
        settled_list.append(float(cf_res["settled_gbp_per_mw_yr"]))
        regimes[str(cf_res["regime"])] += 1
    settled = np.asarray(settled_list, dtype=np.float64)

    capex_per_mw = (
        flow_cfg.capex_power_gbp_per_kw * 1000.0
        + flow_cfg.capex_energy_gbp_per_kwh * 1000.0 * flow_cfg.duration_h
    )
    fixed_om_per_mw = (
        fc.fixed_om_power_gbp_per_mw_yr
        + fc.fixed_om_energy_gbp_per_mwh_yr * flow_cfg.duration_h
    )

    ebitda_merch = merch - fixed_om_per_mw
    ebitda_ldes = settled - fixed_om_per_mw

    def _irr_and_npv(ebitda_arr: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        irrs, npvs_debt, npvs_eq = [], [], []
        for e in ebitda_arr:
            cfs = [-capex_per_mw] + [float(e)] * fc.project_life_years
            irrs.append(compute_irr(cfs))
            npvs_debt.append(compute_npv(fc.ofgem_cpih_real_benchmark, cfs))
            npvs_eq.append(compute_npv(fc.equity_hurdle_real, cfs))
        return (
            compute_distribution_stats(irrs),
            compute_distribution_stats(npvs_debt),
            compute_distribution_stats(npvs_eq),
        )

    irr_m, npv_m_debt, npv_m_eq = _irr_and_npv(ebitda_merch)
    irr_l, npv_l_debt, npv_l_eq = _irr_and_npv(ebitda_ldes)

    # Also compute a true multi-year stochastic path IRR (cycles through the MC years across 25 yrs)
    idx_25 = np.arange(fc.project_life_years) % max(len(ebitda_ldes), 1)
    path_irr_merch = compute_irr([-capex_per_mw] + [float(ebitda_merch[i]) for i in idx_25])
    path_irr_ldes = compute_irr([-capex_per_mw] + [float(ebitda_ldes[i]) for i in idx_25])

    n_yrs = max(len(merch), 1)
    return {
        "duration_h": flow_cfg.duration_h,
        "capex_gbp_per_mw": capex_per_mw,
        "fixed_om_gbp_per_mw_yr": fixed_om_per_mw,
        "merchant_rev_stats": compute_distribution_stats(merch),
        "ldes_settled_rev_stats": compute_distribution_stats(settled),
        "merchant_ebitda_stats": compute_distribution_stats(ebitda_merch),
        "ldes_ebitda_stats": compute_distribution_stats(ebitda_ldes),
        "merchant_irr_25yr_stats": irr_m,
        "ldes_irr_25yr_stats": irr_l,
        "ldes_npv_at_ofgem_447_stats": npv_l_debt,
        "ldes_npv_at_equity_hurdle_stats": npv_l_eq,
        "merchant_npv_at_ofgem_447_stats": npv_m_debt,
        "merchant_npv_at_equity_hurdle_stats": npv_m_eq,
        "sequence_25yr_irr_merchant": path_irr_merch,
        "sequence_25yr_irr_ldes": path_irr_ldes,
        "regime_share_pct": {k: round(100.0 * v / n_yrs, 2) for k, v in regimes.items()},
    }


# =============================================================================
# 3. MONTE CARLO EPISODE RESULT, SCORECARD & PARQUET/JSON PERSISTENCE
# =============================================================================


@dataclass(frozen=True)
class StrategySpec:
    """Picklable descriptor specifying a strategy to instantiate inside MC workers."""

    strategy_id: str        # "oracle_0skip", "oracle_47skip", "skip_aware_mpc", "naive_48h_mpc",
                            # "naive_24h_mpc", "heuristic", "electrolyser_mpc", "h2mn_mpc"
    label: str
    horizon_steps: int = 48
    alpha_bm_acc: float = 0.53
    terminal_val_gbp_per_mwh: float = 45.0
    realize_bm_skips: bool = True
    reopt_every_steps: int = 4
    eac_share: float = 0.35
    mip_rel_gap: float = 3e-3
    node_limit: Optional[int] = 4_000


@dataclass
class EpisodeSummary:
    """Single Monte Carlo year x strategy summary record (100% picklable)."""

    year_idx: int
    seed: int
    strategy_id: str
    strategy_label: str
    asset_type: str
    location_name: str
    n_steps: int
    ann_net_profit_k_mw_yr: float
    ann_wholesale_k_mw_yr: float
    ann_bm_k_mw_yr: float
    ann_eac_k_mw_yr: float
    ann_h2_lcha_k_mw_yr: float
    ann_imbalance_k_mw_yr: float
    ann_levies_k_mw_yr: float
    ann_deg_k_mw_yr: float
    capture_ratio_pct: float
    efc_per_day: float
    rainflow_fade_pct_yr: float
    median_solve_ms: float
    physics_violations: int
    # Electrolyser-specific annualized figures (0.0 for storage)
    ann_h2_prod_kg: float = 0.0
    ann_lchs_compliant_h2_kg: float = 0.0
    ann_power_and_levy_cost_gbp: float = 0.0
    ann_wear_and_start_cost_gbp: float = 0.0
    cold_starts: int = 0


@dataclass
class MonteCarloRunResult:
    """Complete aggregated output of a CRN Monte Carlo sweep."""

    run_id: str
    asset_type: str
    location_name: str
    n_years: int
    days_per_year: int
    max_workers: int
    elapsed_s: float
    episodes: List[EpisodeSummary]
    strategy_scorecards: List[Dict[str, Any]]
    financial_overlays: Dict[str, Dict[str, Any]]
    sample_dispatch: List[Dict[str, Any]] = field(default_factory=list)


def format_mc_scorecard_table(scorecards: Sequence[Dict[str, Any]]) -> str:
    """Format Monte Carlo P10/P50/P90/CVaR-5% KPI table for clean console reporting."""
    hdr = (
        f"{'Strategy':<34} | {'Mean':>6} | {'P10':>6} | {'P50':>6} | {'P90':>6} | "
        f"{'CVaR5':>6} | {'Cap%':>5} | {'EFC':>4} | {'RF%':>4} | {'ms':>5} | {'Viol':>4}"
    )
    sep = "-" * len(hdr)
    lines = [sep, hdr, sep]
    for sc in scorecards:
        lines.append(
            f"{sc['strategy_label']:<34} | "
            f"{sc['net_mean_k_mw_yr']:6.1f} | {sc['net_p10_k_mw_yr']:6.1f} | "
            f"{sc['net_p50_k_mw_yr']:6.1f} | {sc['net_p90_k_mw_yr']:6.1f} | "
            f"{sc['net_cvar5_k_mw_yr']:6.1f} | {sc['capture_ratio_mean_pct']:4.1f}% | "
            f"{sc['efc_per_day_mean']:4.2f} | {sc['rainflow_fade_mean_pct_yr']:4.2f} | "
            f"{sc['median_solve_ms']:5.1f} | {int(sc['total_physics_violations']):4d}"
        )
    lines.append(sep)
    return "\n".join(lines)


def save_mc_results(
    result: MonteCarloRunResult,
    output_root: Union[str, Path] = Path("results"),
) -> Path:
    """
    Persist Monte Carlo results cleanly to `results/<run_id>/`:
      - `scorecard.parquet` (or `.csv` if pyarrow absent)
      - `episodes.parquet`  (every year x strategy record)
      - `dispatch_sample.parquet` (half-hourly StepSettlement trace from year 0 if captured)
      - `summary.json` (metadata, scorecards, and financial overlays)
    """
    run_dir = Path(output_root) / result.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ep_dicts = [asdict(ep) for ep in result.episodes]
    sc_dicts = list(result.strategy_scorecards)

    if HAS_PANDAS and HAS_PYARROW:
        pd.DataFrame(sc_dicts).to_parquet(run_dir / "scorecard.parquet", index=False, compression="zstd")
        pd.DataFrame(ep_dicts).to_parquet(run_dir / "episodes.parquet", index=False, compression="zstd")
        if result.sample_dispatch:
            pd.DataFrame(result.sample_dispatch).to_parquet(
                run_dir / "dispatch_sample.parquet", index=False, compression="zstd"
            )
    else:
        for fname, rows in (("scorecard.csv", sc_dicts), ("episodes.csv", ep_dicts)):
            if rows:
                with (run_dir / fname).open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    summary_payload = {
        "run_id": result.run_id,
        "asset_type": result.asset_type,
        "location_name": result.location_name,
        "n_years": result.n_years,
        "days_per_year": result.days_per_year,
        "max_workers": result.max_workers,
        "elapsed_s": round(result.elapsed_s, 3),
        "strategy_scorecards": sc_dicts,
        "financial_overlays": result.financial_overlays,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
    return run_dir


def load_mc_results(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load a persisted Monte Carlo run directory (`summary.json` + scorecard/episodes tables)."""
    d = Path(run_dir)
    if not d.exists():
        raise FileNotFoundError(f"Monte Carlo result directory not found: {d.resolve()}")
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"summary": summary}

    if HAS_PANDAS and HAS_PYARROW:
        if (d / "scorecard.parquet").exists():
            out["scorecard_df"] = pd.read_parquet(d / "scorecard.parquet")
        if (d / "episodes.parquet").exists():
            out["episodes_df"] = pd.read_parquet(d / "episodes.parquet")
        if (d / "dispatch_sample.parquet").exists():
            out["dispatch_sample_df"] = pd.read_parquet(d / "dispatch_sample.parquet")
    else:
        if (d / "scorecard.csv").exists():
            with (d / "scorecard.csv").open("r", encoding="utf-8") as fh:
                out["scorecard_rows"] = list(csv.DictReader(fh))
        if (d / "episodes.csv").exists():
            with (d / "episodes.csv").open("r", encoding="utf-8") as fh:
                out["episodes_rows"] = list(csv.DictReader(fh))
    return out


# =============================================================================
# 4. WINDOWS-SAFE 8-CORE CRN MONTE CARLO WORKER KERNELS (TOP-LEVEL PICKLABLE)
# =============================================================================


def _worker_init_single_thread() -> None:
    """
    Pin BLAS/OpenMP/HiGHS to 1 thread per worker process so 8 parallel processes on
    an 8-core Windows CPU (e.g. Ryzen 7 5825U) scale linearly with zero thrashing.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "HIGHS_THREADS"):
        os.environ[var] = "1"


def _instantiate_strategy(
    spec: StrategySpec,
    asset_cfg: Any,
    location: LocationConfig,
) -> Any:
    """Construct a concrete `BaseStrategy` from a picklable `StrategySpec`."""
    sid = spec.strategy_id.lower().strip()
    if sid == "oracle_0skip":
        return RollingMPCBESSStrategy(
            spec.label,
            asset_cfg,
            horizon_steps=spec.horizon_steps,
            alpha_bm_acc=1.0,
            terminal_val_gbp_per_mwh=spec.terminal_val_gbp_per_mwh,
            uses_oracle=True,
            reopt_every_steps=spec.reopt_every_steps,
            mip_rel_gap=spec.mip_rel_gap,
            node_limit=spec.node_limit,
        )
    if sid == "oracle_47skip":
        return RollingMPCBESSStrategy(
            spec.label,
            asset_cfg,
            horizon_steps=spec.horizon_steps,
            alpha_bm_acc=1.0,
            terminal_val_gbp_per_mwh=spec.terminal_val_gbp_per_mwh,
            uses_oracle=True,
            reopt_every_steps=spec.reopt_every_steps,
            mip_rel_gap=spec.mip_rel_gap,
            node_limit=spec.node_limit,
        )
    if sid in ("skip_aware_mpc", "naive_48h_mpc", "naive_24h_mpc"):
        return RollingMPCBESSStrategy(
            spec.label,
            asset_cfg,
            horizon_steps=spec.horizon_steps,
            alpha_bm_acc=spec.alpha_bm_acc,
            terminal_val_gbp_per_mwh=spec.terminal_val_gbp_per_mwh,
            uses_oracle=False,
            reopt_every_steps=spec.reopt_every_steps,
            mip_rel_gap=spec.mip_rel_gap,
            node_limit=spec.node_limit,
        )
    if sid == "heuristic":
        return SoCAwareHeuristicStrategy(asset_cfg, eac_share=spec.eac_share)
    if sid == "electrolyser_mpc":
        return ElectrolyserMPCStrategy(
            asset_cfg,
            location,
            horizon_steps=spec.horizon_steps,
            reopt_every_steps=spec.reopt_every_steps,
        )
    if sid == "h2mn_mpc":
        return H2MnFlowMPCStrategy(
            asset_cfg,
            horizon_steps=spec.horizon_steps,
            alpha_bm_acc=spec.alpha_bm_acc,
            reopt_every_steps=spec.reopt_every_steps,
        )
    raise ValueError(f"Unknown StrategySpec strategy_id={spec.strategy_id!r}")


def _run_mc_year_task(payload: Dict[str, Any]) -> Tuple[List[EpisodeSummary], List[Dict[str, Any]]]:
    """
    Top-level Windows-picklable CRN Monte Carlo worker task.
    Generates ONE `MarketScenario` for `year_idx` and evaluates all requested
    strategies on that exact same scenario under Common Random Numbers.
    """
    year_idx: int = payload["year_idx"]
    year_seed: int = payload["year_seed"]
    start_date: dt.date = payload["start_date"]
    days_per_year: int = payload["days_per_year"]
    asset_type: str = payload["asset_type"]
    asset_cfg: Any = payload["asset_cfg"]
    location: LocationConfig = payload["location"]
    strategy_specs: List[StrategySpec] = payload["strategy_specs"]
    reference_scenario: Optional[MarketScenario] = payload["reference_scenario"]
    bootstrap_block_days: int = payload["bootstrap_block_days"]
    copula_df: float = payload["copula_df"]
    capture_dispatch: bool = payload["capture_dispatch"]

    # 1. Build this MC year's scenario (either bootstrapped from real/PyPSA ref or synthetic generator)
    use_historical_env = reference_scenario is not None
    if reference_scenario is not None:
        engine = CorrelatedScenarioEngine(copula_df=copula_df, block_days=bootstrap_block_days).fit(reference_scenario)
        scenario = engine.generate_bootstrapped_scenario(
            reference_scenario, start_date=start_date, n_days=days_per_year, seed=year_seed
        )
    else:
        scenario = GBScenarioGenerator(location, seed=year_seed).generate(
            start_date=start_date, n_days=days_per_year
        )

    # 2. Evaluate all strategies on the IDENTICAL scenario (strict CRN!)
    raw_summaries: List[EpisodeSummary] = []
    sample_dispatch: List[Dict[str, Any]] = []
    oracle_net_k: Optional[float] = None

    for spec in strategy_specs:
        if asset_type == "bess":
            asset: Any = LiIonBESS(asset_cfg)
        elif asset_type == "electrolyser":
            asset = ElectrolyserAsset(asset_cfg)
        elif asset_type == "h2mn_flow":
            asset = H2MnFlowBattery(asset_cfg)
        else:
            raise ValueError(f"Unsupported asset_type={asset_type!r}")

        strat = _instantiate_strategy(spec, asset_cfg, location)
        if use_historical_env:
            recs, done_asset = run_historical_crn_episode(
                asset, location, scenario, strat, realize_bm_skips=spec.realize_bm_skips
            )
        else:
            recs, done_asset = run_crn_episode(
                asset, location, scenario, strat, realize_bm_skips=spec.realize_bm_skips
            )

        n = len(recs)
        years = (n * done_asset.dt_hours) / 8760.0
        days = (n * done_asset.dt_hours) / 24.0
        scale_k = 1.0 / (asset_cfg.p_max_mw * 1000.0 * years)

        wh_k = sum(r.wholesale_gbp for r in recs) * scale_k
        bm_k = sum(r.bm_gbp for r in recs) * scale_k
        eac_k = sum(r.eac_gbp for r in recs) * scale_k
        h2_k = sum(r.h2_lcha_gbp for r in recs) * scale_k
        imb_k = sum(r.imbalance_gbp for r in recs) * scale_k
        lev_k = sum(r.levies_gbp for r in recs) * scale_k
        deg_k = sum(r.deg_gbp for r in recs) * scale_k
        net_k = sum(r.net_profit_gbp for r in recs) * scale_k

        if spec.strategy_id == "oracle_0skip" and oracle_net_k is None:
            oracle_net_k = net_k

        times = getattr(strat, "solve_times_ms", [])
        med_ms = float(np.median(times)) if len(times) > 0 else 0.0

        efc_d = 0.0
        rf_yr = 0.0
        ann_h2 = 0.0
        ann_lchs_h2 = 0.0
        ann_pwr_lev = 0.0
        ann_wear_st = 0.0
        cold_st = 0

        if isinstance(done_asset, LiIonBESS):
            efc_d = (done_asset.total_discharged_mwh / asset_cfg.e_max_mwh) / max(days, 1e-9)
            rf = compute_rainflow_fade_pct(
                done_asset.soc_trace,
                asset_cfg.xu_f,
                asset_cfg.xu_beta,
                asset_cfg.calendar_fade_pct_per_yr,
                n_steps=n,
            )
            rf_yr = float(rf["annualized_fade_pct_yr"])
        elif isinstance(done_asset, H2MnFlowBattery):
            efc_d = (done_asset.total_discharged_mwh / asset_cfg.e_max_mwh) / max(days, 1e-9)
        elif isinstance(done_asset, ElectrolyserAsset):
            ann_factor = 1.0 / max(years, 1e-9)
            ann_h2 = done_asset.total_h2_prod_kg * ann_factor
            ann_lchs_h2 = done_asset.lchs_compliant_h2_kg * ann_factor
            # Net electricity + BM + imbalance + levy expenditure (positive cost in £/yr)
            ann_pwr_lev = -sum(r.wholesale_gbp + r.bm_gbp + r.imbalance_gbp + r.levies_gbp for r in recs) * ann_factor
            ann_wear_st = -sum(r.deg_gbp for r in recs) * ann_factor
            cold_st = int(done_asset.cold_starts)

        raw_summaries.append(
            EpisodeSummary(
                year_idx=year_idx,
                seed=year_seed,
                strategy_id=spec.strategy_id,
                strategy_label=spec.label,
                asset_type=asset_type,
                location_name=location.name,
                n_steps=n,
                ann_net_profit_k_mw_yr=net_k,
                ann_wholesale_k_mw_yr=wh_k,
                ann_bm_k_mw_yr=bm_k,
                ann_eac_k_mw_yr=eac_k,
                ann_h2_lcha_k_mw_yr=h2_k,
                ann_imbalance_k_mw_yr=imb_k,
                ann_levies_k_mw_yr=lev_k,
                ann_deg_k_mw_yr=deg_k,
                capture_ratio_pct=0.0,  # Populated cleanly below once oracle_net_k is resolved
                efc_per_day=efc_d,
                rainflow_fade_pct_yr=rf_yr,
                median_solve_ms=med_ms,
                physics_violations=int(done_asset.physics_violations),
                ann_h2_prod_kg=ann_h2,
                ann_lchs_compliant_h2_kg=ann_lchs_h2,
                ann_power_and_levy_cost_gbp=ann_pwr_lev,
                ann_wear_and_start_cost_gbp=ann_wear_st,
                cold_starts=cold_st,
            )
        )

        # Capture half-hourly dispatch replay from year 0 for primary non-oracle strategy
        if capture_dispatch and year_idx == 0 and spec.strategy_id in ("skip_aware_mpc", "electrolyser_mpc", "h2mn_mpc"):
            for r in recs:
                sample_dispatch.append({
                    "t": r.t,
                    "timestamp_utc": str(scenario.timestamp_utc[r.t]),
                    "strategy_id": spec.strategy_id,
                    "da_price": float(scenario.da_price[r.t]),
                    "bm_bid_price": float(scenario.bm_bid_price[r.t]),
                    "bm_offer_price": float(scenario.bm_offer_price[r.t]),
                    "sip_price": float(scenario.sip_price[r.t]),
                    "grid_ci_g_per_kwh": float(scenario.grid_ci_g_per_kwh[r.t]),
                    "boundary_constrained": bool(scenario.boundary_constrained[r.t]),
                    "p_net_metered": float(r.p_net_metered),
                    "soc_or_tank": float(r.soc_or_tank),
                    "bm_skipped": bool(r.bm_skipped),
                    "wholesale_gbp": float(r.wholesale_gbp),
                    "bm_gbp": float(r.bm_gbp),
                    "eac_gbp": float(r.eac_gbp),
                    "imbalance_gbp": float(r.imbalance_gbp),
                    "net_profit_gbp": float(r.net_profit_gbp),
                })

    # Compute exact CRN capture ratios against this year's Oracle 0%-skip ceiling
    denom = oracle_net_k if (oracle_net_k is not None and abs(oracle_net_k) > 1e-6) else None
    for ep in raw_summaries:
        if denom is not None:
            ep.capture_ratio_pct = 100.0 * ep.ann_net_profit_k_mw_yr / denom
        else:
            ep.capture_ratio_pct = 100.0

    return raw_summaries, sample_dispatch


# =============================================================================
# 5. CRN MONTE CARLO RUNNER ORCHESTRATOR
# =============================================================================


class CRNMonteCarloRunner:
    """
    Windows-safe multi-core CRN Monte Carlo sweep runner supporting:
      - Li-Ion BESS (full Strategy Ladder + Capacity Market / Triad EET / 15-yr IRR)
      - 20 MW PEM/Alkaline Electrolyser (LCOH + HAR LCHA + LCHS v4 + BICS sensitivity)
      - 12h H2-Mn Flow Battery (Merchant vs. Ofgem LDES Window 2 25-yr Real IRR)
      - Both synthetic `GBScenarioGenerator` and `CorrelatedScenarioEngine` block
        bootstrap from real historical or PyPSA-GB 2030/2035 reference scenarios.
    """

    DEFAULT_BESS_LADDER: Tuple[StrategySpec, ...] = (
        StrategySpec("oracle_0skip", "0. Oracle MILP (0% Skip)", horizon_steps=48, alpha_bm_acc=1.0, realize_bm_skips=False),
        StrategySpec("oracle_47skip", "0b. Oracle MILP (47% Skips)", horizon_steps=48, alpha_bm_acc=1.0, realize_bm_skips=True),
        StrategySpec("skip_aware_mpc", "4. Skip-Aware 48h MPC", horizon_steps=48, alpha_bm_acc=0.53, realize_bm_skips=True),
        StrategySpec("naive_48h_mpc", "3. Naive 48h MPC (100% BM)", horizon_steps=48, alpha_bm_acc=1.0, realize_bm_skips=True),
        StrategySpec("heuristic", "1. SoC-Aware Heuristic", horizon_steps=48, alpha_bm_acc=0.0, realize_bm_skips=True),
    )

    def __init__(
        self,
        max_workers: Optional[int] = None,
        base_seed: int = 2026,
        output_root: Union[str, Path] = Path("results"),
    ):
        cpu_n = os.cpu_count() or 4
        self.max_workers = max(1, int(max_workers if max_workers is not None else min(8, cpu_n)))
        self.base_seed = int(base_seed)
        self.output_root = Path(output_root)

    def run_sweep(
        self,
        asset_type: str,
        asset_cfg: Any,
        location: LocationConfig,
        n_years: int = 8,
        days_per_year: int = 7,
        start_date: dt.date = dt.date(2026, 10, 18),
        strategy_specs: Optional[Sequence[StrategySpec]] = None,
        reference_scenario: Optional[MarketScenario] = None,
        bootstrap_block_days: int = 7,
        copula_df: float = 5.0,
        bess_fin_cfg: Optional[BESSFinancialConfig] = None,
        elec_fin_cfg: Optional[ElectrolyserFinancialConfig] = None,
        ldes_fin_cfg: Optional[LDESFinancialConfig] = None,
        run_id: Optional[str] = None,
        save_results: bool = False,
        capture_dispatch: bool = True,
    ) -> Tuple[MonteCarloRunResult, Optional[Path]]:
        """Execute `n_years` CRN Monte Carlo episodes in parallel (or serial when `max_workers=1`)."""
        t0 = time.perf_counter()
        if strategy_specs is None:
            if asset_type == "bess":
                specs = list(self.DEFAULT_BESS_LADDER)
            elif asset_type == "electrolyser":
                specs = [StrategySpec("electrolyser_mpc", "Electrolyser 3-Mode MPC", horizon_steps=48)]
            elif asset_type == "h2mn_flow":
                specs = [StrategySpec("h2mn_mpc", "H2-Mn Flow Multi-Day MPC", horizon_steps=96, alpha_bm_acc=0.53)]
            else:
                raise ValueError(f"Unsupported asset_type={asset_type!r}")
        else:
            specs = list(strategy_specs)

        tasks = [
            {
                "year_idx": y,
                "year_seed": self.base_seed + y * 1009,
                "start_date": start_date,
                "days_per_year": int(days_per_year),
                "asset_type": asset_type,
                "asset_cfg": asset_cfg,
                "location": location,
                "strategy_specs": specs,
                "reference_scenario": reference_scenario,
                "bootstrap_block_days": int(bootstrap_block_days),
                "copula_df": float(copula_df),
                "capture_dispatch": bool(capture_dispatch and y == 0),
            }
            for y in range(n_years)
        ]

        all_episodes: List[EpisodeSummary] = []
        sample_dispatch: List[Dict[str, Any]] = []
        eff_workers = min(self.max_workers, max(1, n_years))

        if eff_workers <= 1:
            _worker_init_single_thread()
            for task in tasks:
                eps, disp = _run_mc_year_task(task)
                all_episodes.extend(eps)
                if disp:
                    sample_dispatch = disp
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=eff_workers,
                initializer=_worker_init_single_thread,
            ) as ex:
                for eps, disp in ex.map(_run_mc_year_task, tasks):
                    all_episodes.extend(eps)
                    if disp:
                        sample_dispatch = disp

        # Sort deterministically by (year_idx, strategy order) so parallel == serial bit-identically
        spec_order = {s.strategy_id: i for i, s in enumerate(specs)}
        all_episodes.sort(key=lambda e: (e.year_idx, spec_order.get(e.strategy_id, 999)))

        # Aggregate per-strategy P10/P50/P90/CVaR-5% scorecards & financial overlays
        scorecards: List[Dict[str, Any]] = []
        overlays: Dict[str, Dict[str, Any]] = {}

        for spec in specs:
            eps_s = [e for e in all_episodes if e.strategy_id == spec.strategy_id]
            net_arr = [e.ann_net_profit_k_mw_yr for e in eps_s]
            stats_net = compute_distribution_stats(net_arr)
            fade_arr = [e.rainflow_fade_pct_yr for e in eps_s]

            sc_row = {
                "strategy_id": spec.strategy_id,
                "strategy_label": spec.label,
                "asset_type": asset_type,
                "location_name": location.name,
                "n_years": len(eps_s),
                "net_mean_k_mw_yr": stats_net["mean"],
                "net_std_k_mw_yr": stats_net["std"],
                "net_p10_k_mw_yr": stats_net["p10"],
                "net_p50_k_mw_yr": stats_net["p50"],
                "net_p90_k_mw_yr": stats_net["p90"],
                "net_var5_k_mw_yr": stats_net["var_5"],
                "net_cvar5_k_mw_yr": stats_net["cvar_5"],
                "capture_ratio_mean_pct": float(np.mean([e.capture_ratio_pct for e in eps_s])),
                "wh_mean_k_mw_yr": float(np.mean([e.ann_wholesale_k_mw_yr for e in eps_s])),
                "bm_mean_k_mw_yr": float(np.mean([e.ann_bm_k_mw_yr for e in eps_s])),
                "eac_mean_k_mw_yr": float(np.mean([e.ann_eac_k_mw_yr for e in eps_s])),
                "imb_mean_k_mw_yr": float(np.mean([e.ann_imbalance_k_mw_yr for e in eps_s])),
                "levies_mean_k_mw_yr": float(np.mean([e.ann_levies_k_mw_yr for e in eps_s])),
                "deg_mean_k_mw_yr": float(np.mean([e.ann_deg_k_mw_yr for e in eps_s])),
                "efc_per_day_mean": float(np.mean([e.efc_per_day for e in eps_s])),
                "rainflow_fade_mean_pct_yr": float(np.mean(fade_arr)),
                "rainflow_fade_p90_pct_yr": float(np.percentile(fade_arr, 90)),
                "median_solve_ms": float(np.median([e.median_solve_ms for e in eps_s])),
                "total_physics_violations": int(sum(e.physics_violations for e in eps_s)),
            }

            if asset_type == "bess":
                ov = evaluate_bess_financials(
                    [x * 1000.0 for x in net_arr],
                    bess_cfg=asset_cfg,
                    location=location,
                    fin_cfg=bess_fin_cfg,
                    annual_rainflow_fade_pct_yr=fade_arr,
                )
                sc_row["ebitda_p50_k_mw_yr"] = ov["ebitda_gbp_per_mw_yr_stats"]["p50"] / 1000.0
                sc_row["irr_real_p50_pct"] = 100.0 * ov["irr_real_stats"]["p50"]
                overlays[spec.strategy_id] = ov
            elif asset_type == "electrolyser":
                ov = evaluate_electrolyser_financials(
                    annual_h2_prod_kg=[e.ann_h2_prod_kg for e in eps_s],
                    annual_lchs_compliant_h2_kg=[e.ann_lchs_compliant_h2_kg for e in eps_s],
                    annual_power_and_levy_cost_gbp=[e.ann_power_and_levy_cost_gbp for e in eps_s],
                    annual_wear_and_start_cost_gbp=[e.ann_wear_and_start_cost_gbp for e in eps_s],
                    elec_cfg=asset_cfg,
                    fin_cfg=elec_fin_cfg,
                )
                sc_row["lcoh_p50_gbp_per_kg"] = ov["lcoh_gbp_per_kg_stats"]["p50"]
                sc_row["lchs_compliance_pct"] = ov["lchs_compliance_pct_mean"]
                sc_row["irr_real_p50_pct"] = 100.0 * ov["irr_real_stats"]["p50"]
                overlays[spec.strategy_id] = ov
            elif asset_type == "h2mn_flow":
                ov = evaluate_ldes_financials(
                    [x * 1000.0 for x in net_arr],
                    flow_cfg=asset_cfg,
                    fin_cfg=ldes_fin_cfg,
                )
                sc_row["ldes_settled_p50_k_mw_yr"] = ov["ldes_settled_rev_stats"]["p50"] / 1000.0
                sc_row["ldes_irr_25yr_p50_pct"] = 100.0 * ov["ldes_irr_25yr_stats"]["p50"]
                sc_row["merchant_irr_25yr_p50_pct"] = 100.0 * ov["merchant_irr_25yr_stats"]["p50"]
                overlays[spec.strategy_id] = ov

            scorecards.append(sc_row)

        rid = run_id or f"mc_{asset_type}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        res = MonteCarloRunResult(
            run_id=rid,
            asset_type=asset_type,
            location_name=location.name,
            n_years=n_years,
            days_per_year=days_per_year,
            max_workers=eff_workers,
            elapsed_s=time.perf_counter() - t0,
            episodes=all_episodes,
            strategy_scorecards=scorecards,
            financial_overlays=overlays,
            sample_dispatch=sample_dispatch,
        )

        saved_dir: Optional[Path] = None
        if save_results:
            saved_dir = save_mc_results(res, output_root=self.output_root)
        return res, saved_dir


# =============================================================================
# 6. MODULAR `src/gbflex/benchmark/` INSTALLER (--install-modules)
# =============================================================================

_STAGE5_MODULAR_FILES: Dict[str, str] = {
    "src/gbflex/benchmark/financial_overlays.py": '''\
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
''',
    "src/gbflex/benchmark/scorecard.py": '''\
"""Monte Carlo P10/P50/P90/CVaR-5% scorecard & Parquet/JSON persistence."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import (
    EpisodeSummary,
    MonteCarloRunResult,
    compute_distribution_stats,
    format_mc_scorecard_table,
    load_mc_results,
    save_mc_results,
)

__all__ = [
    "EpisodeSummary",
    "MonteCarloRunResult",
    "compute_distribution_stats",
    "format_mc_scorecard_table",
    "load_mc_results",
    "save_mc_results",
]
''',
    "src/gbflex/benchmark/crn_runner.py": '''\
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
''',
    "scripts/run_mc_benchmark.py": '''\
"""CLI entrypoint for 8-core Windows-safe CRN Monte Carlo sweeps & financial valuation."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--demo")
    main()
''',
    "tests/test_stage5_mc_valuation.py": '''\
"""Offline-safe Stage 5 pytest suite (8-core CRN MC, CM/Triad/LCOH/LDES IRR, Parquet)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage5_mc_and_valuation import (
    test_bess_financial_overlay_cm_triad_and_voltage_rules,
    test_block_bootstrap_mc_sweep_with_pypsa_reference,
    test_crn_mc_runner_bit_identical_reproducibility,
    test_distribution_stats_and_cvar_monotonicity,
    test_electrolyser_lcoh_and_bics_levy_cliff_overlay,
    test_h2mn_ldes_25yr_irr_and_asymmetric_cap_floor,
    test_irr_and_npv_exact_financial_math,
    test_multi_asset_mc_sweeps_electrolyser_and_h2mn,
    test_scorecard_parquet_and_json_persistence_roundtrip,
    test_windows_safe_parallel_matches_serial_bit_identically,
)
''',
}


def install_stage5_modules(root_dir: Path, overwrite: bool = True) -> None:
    """Install Stage 5 benchmark & valuation shims, CLI script, and pytest suite."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 5 benchmark & valuation modules into: {root_dir}")
    for rel_path, content in _STAGE5_MODULAR_FILES.items():
        target = root_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not overwrite:
            print(f"  [SKIP]  {rel_path}")
            continue
        target.write_text(content, encoding="utf-8")
        print(f"  [WRITE] {rel_path}")

    init_file = root_dir / "src/gbflex/__init__.py"
    if init_file.exists():
        txt = init_file.read_text(encoding="utf-8")
        if "CRNMonteCarloRunner" not in txt:
            addition = (
                "\nfrom gbflex.benchmark.crn_runner import CRNMonteCarloRunner, StrategySpec\n"
                "from gbflex.benchmark.financial_overlays import (\n"
                "    BESSFinancialConfig, ElectrolyserFinancialConfig, LDESFinancialConfig,\n"
                "    compute_irr, compute_npv, evaluate_bess_financials,\n"
                "    evaluate_electrolyser_financials, evaluate_ldes_financials,\n"
                ")\n"
                "from gbflex.benchmark.scorecard import (\n"
                "    compute_distribution_stats, format_mc_scorecard_table, load_mc_results, save_mc_results,\n"
                ")\n"
                "__all__ = list(__all__) + [\n"
                "    'BESSFinancialConfig', 'CRNMonteCarloRunner', 'ElectrolyserFinancialConfig',\n"
                "    'LDESFinancialConfig', 'StrategySpec', 'compute_distribution_stats', 'compute_irr',\n"
                "    'compute_npv', 'evaluate_bess_financials', 'evaluate_electrolyser_financials',\n"
                "    'evaluate_ldes_financials', 'format_mc_scorecard_table', 'load_mc_results', 'save_mc_results',\n"
                "]\n"
            )
            init_file.write_text(txt + addition, encoding="utf-8")
            print("  [PATCH] src/gbflex/__init__.py (exported Stage 5 benchmark & valuation API)")
    print("Done. Run `pytest -v` to verify all 54 tests (16 core + 8 S2 + 10 S3 + 10 S4 + 10 S5)!")


# =============================================================================
# 7. COMPREHENSIVE OFFLINE VERIFICATION SUITE (10 PYTEST-READY TESTS)
# =============================================================================


def test_irr_and_npv_exact_financial_math() -> None:
    """Verify exact closed-form IRR, NPV, CRF, and edge-case NaN handling."""
    # Exact 10% annuity: -1000 + sum_{t=1..10} (1000 * CRF(0.10, 10)) -> IRR == 0.100000
    crf10 = capital_recovery_factor(0.10, 10)
    cfs_10 = [-1000.0] + [1000.0 * crf10] * 10
    assert abs(compute_npv(0.10, cfs_10)) < 1e-8
    assert abs(compute_irr(cfs_10) - 0.10) < 1e-7

    # Exact 0% breakeven: -100 + 10 * 10 -> IRR == 0.0
    assert abs(compute_irr([-100.0] + [10.0] * 10)) < 1e-7

    # Negative IRR: -100 + 80 in Year 1 -> IRR == -20%
    assert abs(compute_irr([-100.0, 80.0]) - (-0.20)) < 1e-7

    # No sign change -> NaN (never crashes)
    assert math.isnan(compute_irr([100.0, 50.0, 50.0]))
    assert math.isnan(compute_irr([-100.0, -20.0]))


def test_distribution_stats_and_cvar_monotonicity() -> None:
    """Verify exact P10/P50/P90/VaR-5%/CVaR-5% ordering and analytical tail average."""
    # 20 values: 10, 20, ..., 200 -> 5th percentile lies between 10 and 20; lowest tail is 10
    vals = [10.0 * i for i in range(1, 21)]
    st = compute_distribution_stats(vals, alpha=0.05)
    assert st["cvar_5"] <= st["var_5"] <= st["p10"] <= st["p50"] <= st["p90"] <= st["max"]
    assert abs(st["p50"] - 105.0) < 1e-9
    assert abs(st["cvar_5"] - 10.0) < 1e-9

    # Heavy left-skewed distribution -> CVaR-5% strictly worse than P10
    rng = np.random.default_rng(105)
    skewed = 100.0 - rng.exponential(scale=30.0, size=200)
    st_sk = compute_distribution_stats(skewed, alpha=0.05)
    assert st_sk["cvar_5"] < st_sk["var_5"] < st_sk["p10"] < st_sk["p50"] < st_sk["p90"]


def test_bess_financial_overlay_cm_triad_and_voltage_rules() -> None:
    """
    Verify GB BESS overlay rules:
      - 4-hour BESS gets strictly higher CM de-rating than 2-hour BESS.
      - Transmission BESS gets £0 EET Triad revenue; distribution BESS gets positive EET.
      - Higher CAPEX lowers Real IRR monotonically.
    """
    bess_2h = BESSConfig(p_max_mw=50.0, e_max_mwh=100.0)
    bess_4h = BESSConfig(p_max_mw=100.0, e_max_mwh=400.0)
    loc_tx = PRESET_LOCATIONS["south_wales_z21"]
    loc_dist = dataclasses.replace(loc_tx, connection_voltage="distribution", duos_import_gbp_per_mwh=8.0)

    merch = [75_000.0, 90_000.0, 105_000.0, 115_000.0]
    ov_tx_2h = evaluate_bess_financials(merch, bess_2h, loc_tx, annual_rainflow_fade_pct_yr=[2.5] * 4)
    ov_dist_2h = evaluate_bess_financials(merch, bess_2h, loc_dist, annual_rainflow_fade_pct_yr=[2.5] * 4)
    ov_tx_4h = evaluate_bess_financials(merch, bess_4h, loc_tx, annual_rainflow_fade_pct_yr=[2.5] * 4)

    assert ov_tx_2h["eet_triad_rev_gbp_per_mw_yr"] == 0.0
    assert ov_dist_2h["eet_triad_rev_gbp_per_mw_yr"] > 9_000.0  # 85% * £12k = £10.2k/MW/yr
    assert ov_tx_4h["cm_derating_factor"] > ov_tx_2h["cm_derating_factor"]
    assert ov_dist_2h["ebitda_gbp_per_mw_yr_stats"]["p50"] > ov_tx_2h["ebitda_gbp_per_mw_yr_stats"]["p50"]
    # Augmentation triggered at floor(20 / 2.5) = Year 8 (< 15 yrs)
    assert ov_tx_2h["augmentation_year"] == 8 and ov_tx_2h["augmentation_cost_gbp_per_mw"] > 0.0

    # Higher CAPEX strictly reduces IRR
    bess_exp = dataclasses.replace(bess_2h, capex_energy_gbp_per_kwh=220.0)
    ov_exp = evaluate_bess_financials(merch, bess_exp, loc_tx, annual_rainflow_fade_pct_yr=[2.5] * 4)
    assert ov_exp["irr_real_stats"]["p50"] < ov_tx_2h["irr_real_stats"]["p50"]


def test_electrolyser_lcoh_and_bics_levy_cliff_overlay() -> None:
    """
    Verify exact LCOH decomposition (sum of components == total LCOH), LCHS v4
    revenue penalty when non-compliant, and ~£3.20/kg BICS/EII levy cliff.
    """
    el_cfg = ElectrolyserConfig()
    # 1,200,000 kg H2/yr consumes ~67,000 MWh/yr (55.8 kWh/kg)
    ann_h2 = [1_200_000.0] * 3
    mwh_yr = 67_000.0
    pwr_exempt = [mwh_yr * (25.0 + 3.20)] * 3    # £28.20/MWh
    pwr_gross = [mwh_yr * (25.0 + 61.00)] * 3    # £86.00/MWh (+£57.80/MWh cliff)
    wear = [mwh_yr * 4.50 + 50_000.0] * 3

    ov_ex = evaluate_electrolyser_financials(ann_h2, ann_h2, pwr_exempt, wear, el_cfg)
    ov_gr = evaluate_electrolyser_financials(ann_h2, ann_h2, pwr_gross, wear, el_cfg)

    bd = ov_ex["lcoh_breakdown_p50_gbp_per_kg"]
    assert abs(sum(bd.values()) - ov_ex["lcoh_gbp_per_kg_stats"]["p50"]) < 1e-6
    # £57.80/MWh * 67,000 / 1,200,000 = £3.227/kg exact LCOH jump!
    lcoh_jump = ov_gr["lcoh_gbp_per_kg_stats"]["p50"] - ov_ex["lcoh_gbp_per_kg_stats"]["p50"]
    assert abs(lcoh_jump - (57.80 * mwh_yr / 1_200_000.0)) < 1e-4
    assert ov_ex["irr_real_stats"]["p50"] > ov_gr["irr_real_stats"]["p50"]

    # Failing LCHS v4 compliance (50% compliant) slashes EBITDA sharply
    ov_half_lchs = evaluate_electrolyser_financials(ann_h2, [600_000.0] * 3, pwr_exempt, wear, el_cfg)
    assert abs(ov_half_lchs["lchs_compliance_pct_mean"] - 50.0) < 1e-6
    assert ov_half_lchs["ebitda_gbp_yr_stats"]["p50"] < ov_ex["ebitda_gbp_yr_stats"]["p50"] - 3_000_000.0


def test_h2mn_ldes_25yr_irr_and_asymmetric_cap_floor() -> None:
    """
    Verify per-year Ofgem LDES Cap-and-Floor settlement across all 3 payoff bands:
      - Raises P10 downside floor & IRR above pure merchant.
      - Shares 30% upside above Soft Cap (£155k -> £155k + 0.30*(R - £155k)).
      - Computes finite 25-year Real IRR and NPV at Ofgem's 4.47% CPIH-real benchmark.
    """
    flow_cfg = H2MnFlowConfig()  # Floor £85k, Soft Cap £155k, 30% share, CAPEX = £750k + £300k = £1,050k/MW
    # 5 volatile merchant years: 2 below floor, 1 in band, 2 above soft cap
    merch_yrs = [40_000.0, 60_000.0, 120_000.0, 220_000.0, 260_000.0]
    ov = evaluate_ldes_financials(merch_yrs, flow_cfg)

    assert abs(ov["capex_gbp_per_mw"] - 1_050_000.0) < 1e-6
    assert ov["regime_share_pct"]["FLOOR_TOPUP"] == 40.0
    assert ov["regime_share_pct"]["MERCHANT_BAND"] == 20.0
    assert ov["regime_share_pct"]["SOFT_CAP_SHARE"] == 40.0

    # Downside protection: LDES P10 settled revenue (£85k) >> Merchant P10 (£48k)
    assert ov["ldes_settled_rev_stats"]["p10"] == 85_000.0
    assert ov["ldes_settled_rev_stats"]["p10"] > ov["merchant_rev_stats"]["p10"] + 30_000.0
    assert ov["ldes_irr_25yr_stats"]["p10"] > ov["merchant_irr_25yr_stats"]["p10"]

    # Upside sharing check on £260k year: 155 + 0.30*(260 - 155) = £186.5k
    assert abs(ov["ldes_settled_rev_stats"]["max"] - 186_500.0) < 1e-6
    assert math.isfinite(ov["sequence_25yr_irr_ldes"]) and ov["sequence_25yr_irr_ldes"] > 0.04


def test_crn_mc_runner_bit_identical_reproducibility() -> None:
    """Verify two CRN Monte Carlo runs with identical seeds yield bit-identical cashflows."""
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    cfg = BESSConfig()
    specs = [
        StrategySpec("oracle_0skip", "Oracle 0%", horizon_steps=24, alpha_bm_acc=1.0, realize_bm_skips=False, node_limit=1500),
        StrategySpec("skip_aware_mpc", "Skip-Aware", horizon_steps=24, alpha_bm_acc=0.53, realize_bm_skips=True, node_limit=1500),
        StrategySpec("heuristic", "Heuristic", horizon_steps=24, alpha_bm_acc=0.0, realize_bm_skips=True),
    ]
    r1, _ = CRNMonteCarloRunner(max_workers=1, base_seed=501).run_sweep(
        "bess", cfg, loc, n_years=3, days_per_year=2, strategy_specs=specs
    )
    r2, _ = CRNMonteCarloRunner(max_workers=1, base_seed=501).run_sweep(
        "bess", cfg, loc, n_years=3, days_per_year=2, strategy_specs=specs
    )
    assert [e.ann_net_profit_k_mw_yr for e in r1.episodes] == [e.ann_net_profit_k_mw_yr for e in r2.episodes]
    assert all(e.physics_violations == 0 for e in r1.episodes)


def test_windows_safe_parallel_matches_serial_bit_identically() -> None:
    """
    Verify Windows-safe `ProcessPoolExecutor(max_workers=2)` produces BIT-IDENTICAL
    per-year episode profits and scorecards as `max_workers=1`!
    """
    loc = PRESET_LOCATIONS["south_wales_z21"]
    cfg = BESSConfig()
    specs = [
        StrategySpec("skip_aware_mpc", "Skip-Aware 24h", horizon_steps=24, alpha_bm_acc=0.53, realize_bm_skips=True, node_limit=1500),
        StrategySpec("heuristic", "Heuristic", horizon_steps=24, alpha_bm_acc=0.0, realize_bm_skips=True),
    ]
    res_serial, _ = CRNMonteCarloRunner(max_workers=1, base_seed=707).run_sweep(
        "bess", cfg, loc, n_years=4, days_per_year=1, strategy_specs=specs
    )
    res_parallel, _ = CRNMonteCarloRunner(max_workers=2, base_seed=707).run_sweep(
        "bess", cfg, loc, n_years=4, days_per_year=1, strategy_specs=specs
    )

    assert res_parallel.max_workers == 2
    assert len(res_parallel.episodes) == len(res_serial.episodes) == 8
    for ep_s, ep_p in zip(res_serial.episodes, res_parallel.episodes):
        assert ep_s.year_idx == ep_p.year_idx and ep_s.strategy_id == ep_p.strategy_id
        assert abs(ep_s.ann_net_profit_k_mw_yr - ep_p.ann_net_profit_k_mw_yr) < 1e-9
        assert abs(ep_s.rainflow_fade_pct_yr - ep_p.rainflow_fade_pct_yr) < 1e-9
        assert ep_p.physics_violations == 0


def test_block_bootstrap_mc_sweep_with_pypsa_reference() -> None:
    """
    Verify CRN Monte Carlo sweep bootstrapping multi-year scenarios directly from a
    Stage 3 PyPSA-GB 2030 reference scenario via Stage 4's `CorrelatedScenarioEngine`.
    """
    loc = PRESET_LOCATIONS["scotland_north_b4"]
    s1, s2 = generate_mock_pypsa_2030_exports(dt.date(2030, 10, 20), n_days=4, boundary="B4", seed=2030)
    ref_sc, _, _ = PyPSAGBBridge(PyPSAGBBridgeConfig(eac_scale_factor=0.75)).build_scenario(
        dt.date(2030, 10, 20), 4, loc, s1, s2
    )
    specs = [
        StrategySpec("skip_aware_mpc", "Skip-Aware 2030", horizon_steps=24, alpha_bm_acc=0.53, node_limit=1500),
        StrategySpec("heuristic", "Heuristic 2030", horizon_steps=24, alpha_bm_acc=0.0),
    ]
    res, _ = CRNMonteCarloRunner(max_workers=1, base_seed=808).run_sweep(
        "bess",
        BESSConfig(),
        loc,
        n_years=3,
        days_per_year=2,
        start_date=dt.date(2030, 10, 24),
        strategy_specs=specs,
        reference_scenario=ref_sc,
        bootstrap_block_days=2,
    )
    assert len(res.episodes) == 6
    assert all(e.physics_violations == 0 for e in res.episodes)
    assert all(abs(e.ann_imbalance_k_mw_yr) < 1e-4 for e in res.episodes)
    assert "skip_aware_mpc" in res.financial_overlays


def test_multi_asset_mc_sweeps_electrolyser_and_h2mn() -> None:
    """Verify multi-year CRN Monte Carlo sweeps + financial overlays for Electrolyser & H2-Mn Flow."""
    loc_b4 = PRESET_LOCATIONS["scotland_north_b4"]
    runner = CRNMonteCarloRunner(max_workers=1, base_seed=909)

    # 1. 20 MW PEM Electrolyser MC sweep (LCHS v4 + LCOH)
    el_res, _ = runner.run_sweep(
        "electrolyser",
        ElectrolyserConfig(),
        loc_b4,
        n_years=3,
        days_per_year=2,
        strategy_specs=[StrategySpec("electrolyser_mpc", "PEM 3-Mode MPC", horizon_steps=24)],
    )
    assert len(el_res.episodes) == 3
    assert all(e.physics_violations == 0 for e in el_res.episodes)
    el_ov = el_res.financial_overlays["electrolyser_mpc"]
    assert abs(el_ov["lchs_compliance_pct_mean"] - 100.0) < 1e-4
    assert 1.0 < el_ov["lcoh_gbp_per_kg_stats"]["p50"] < 15.0

    # 2. 12h H2-Mn Flow Battery MC sweep (Ofgem LDES Cap-and-Floor 25-yr IRR)
    fl_res, _ = runner.run_sweep(
        "h2mn_flow",
        H2MnFlowConfig(),
        loc_b4,
        n_years=3,
        days_per_year=2,
        strategy_specs=[StrategySpec("h2mn_mpc", "H2-Mn Multi-Day MPC", horizon_steps=48, alpha_bm_acc=0.53)],
    )
    assert len(fl_res.episodes) == 3
    assert all(e.physics_violations == 0 for e in fl_res.episodes)
    fl_ov = fl_res.financial_overlays["h2mn_mpc"]
    assert fl_ov["ldes_settled_rev_stats"]["p10"] >= H2MnFlowConfig().ldes_floor_gbp_per_mw_yr - 1e-6


def test_scorecard_parquet_and_json_persistence_roundtrip() -> None:
    """Verify `save_mc_results()` & `load_mc_results()` roundtrip Parquet, JSON, and DuckDB queries."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        loc = PRESET_LOCATIONS["south_wales_z21"]
        specs = [
            StrategySpec("skip_aware_mpc", "Skip-Aware", horizon_steps=24, alpha_bm_acc=0.53, node_limit=1500),
            StrategySpec("heuristic", "Heuristic", horizon_steps=24, alpha_bm_acc=0.0),
        ]
        res, saved_dir = CRNMonteCarloRunner(max_workers=1, base_seed=111, output_root=tmp).run_sweep(
            "bess",
            BESSConfig(),
            loc,
            n_years=2,
            days_per_year=1,
            strategy_specs=specs,
            run_id="test_roundtrip_run",
            save_results=True,
            capture_dispatch=True,
        )
        assert saved_dir is not None and (saved_dir / "summary.json").exists()
        loaded = load_mc_results(saved_dir)
        assert loaded["summary"]["run_id"] == "test_roundtrip_run"
        assert len(loaded["summary"]["strategy_scorecards"]) == 2

        if HAS_PANDAS and HAS_PYARROW:
            assert (saved_dir / "scorecard.parquet").exists()
            assert (saved_dir / "episodes.parquet").exists()
            assert (saved_dir / "dispatch_sample.parquet").exists()
            assert len(loaded["episodes_df"]) == 4
            assert len(loaded["dispatch_sample_df"]) == 48
            if HAS_DUCKDB:
                con = duckdb.connect(":memory:")
                ep_pq = (saved_dir / "episodes.parquet").as_posix()
                cnt = con.execute(f"SELECT COUNT(*) FROM '{ep_pq}'").fetchone()[0]
                con.close()
                assert int(cnt) == 4


def run_all_stage5_tests() -> None:
    """Execute all 10 offline Stage 5 Monte Carlo & valuation verification tests."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. Exact IRR, NPV & Capital Recovery Factor Financial Math", test_irr_and_npv_exact_financial_math),
        ("2. P10/P50/P90/VaR-5%/CVaR-5% Distribution & Tail Monotonicity", test_distribution_stats_and_cvar_monotonicity),
        ("3. BESS Overlay: Capacity Market, Triad EET & Voltage Rules", test_bess_financial_overlay_cm_triad_and_voltage_rules),
        ("4. Electrolyser Overlay: LCOH Breakdown, LCHS & BICS Levy Cliff", test_electrolyser_lcoh_and_bics_levy_cliff_overlay),
        ("5. H2-Mn Flow Overlay: Ofgem LDES Window 2 Asymmetric 25-yr IRR", test_h2mn_ldes_25yr_irr_and_asymmetric_cap_floor),
        ("6. CRN Monte Carlo Runner Bit-Identical Reproducibility", test_crn_mc_runner_bit_identical_reproducibility),
        ("7. Windows-Safe Parallel (2 Workers) == Serial Bit-Identically", test_windows_safe_parallel_matches_serial_bit_identically),
        ("8. Block-Bootstrapped MC Sweep from PyPSA-GB 2030 Reference", test_block_bootstrap_mc_sweep_with_pypsa_reference),
        ("9. Multi-Asset MC Sweeps (PEM Electrolyser & 12h H2-Mn Flow)", test_multi_asset_mc_sweeps_electrolyser_and_h2mn),
        ("10. Parquet, JSON & DuckDB Scorecard Persistence Roundtrip", test_scorecard_parquet_and_json_persistence_roundtrip),
    ]
    print("=" * 88)
    print(
        f"RUNNING STAGE 5 CRN MONTE CARLO & FINANCIAL OVERLAY TESTS "
        f"(Parquet={HAS_PANDAS and HAS_PYARROW}, DuckDB={HAS_DUCKDB})"
    )
    print("=" * 88)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 88)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 5 MONTE CARLO & VALUATION TESTS PASSED!")


# =============================================================================
# 8. MULTI-ASSET 8-CORE CRN MONTE CARLO DEMO & CLI ENTRYPOINT
# =============================================================================


def run_stage5_demo(
    n_years: int = 8,
    days_per_year: int = 7,
    max_workers: Optional[int] = None,
    location_key: str = "scotland_south_b6",
    save_results: bool = True,
) -> None:
    """
    Demonstrate Windows-safe multi-core CRN Monte Carlo sweeps + financial overlays
    across all 3 asset technologies (2h LFP BESS, 20 MW PEM Electrolyser, 12h H2-Mn).
    """
    loc = PRESET_LOCATIONS[location_key]
    runner = CRNMonteCarloRunner(max_workers=max_workers, base_seed=2026)

    print("=" * 95)
    print(
        f"STAGE 5 CRN MONTE CARLO & VALUATION DEMO | {loc.name} | "
        f"{n_years} MC Years x {days_per_year}d | Workers: {runner.max_workers}"
    )
    print("=" * 95)

    # 1. Li-Ion BESS CRN Strategy Ladder + CM/IRR Overlay
    bess_cfg = BESSConfig()
    bess_res, bess_dir = runner.run_sweep(
        "bess",
        bess_cfg,
        loc,
        n_years=n_years,
        days_per_year=days_per_year,
        run_id="stage5_demo_bess",
        save_results=save_results,
    )
    print(f"\n[1/3] 50 MW / 100 MWh LFP BESS ({n_years} CRN yrs in {bess_res.elapsed_s:.1f}s):")
    print(format_mc_scorecard_table(bess_res.strategy_scorecards))
    bess_ov = bess_res.financial_overlays["skip_aware_mpc"]
    print(
        f"  Skip-Aware 48h Financial Overlay | CAPEX: £{bess_ov['capex_gbp_per_mw']/1e3:,.0f}k/MW | "
        f"CM ({100*bess_ov['cm_derating_factor']:.0f}%): +£{bess_ov['cm_rev_gbp_per_mw_yr']/1e3:.1f}k/MW/yr | "
        f"EBITDA P10/P50/P90: £{bess_ov['ebitda_gbp_per_mw_yr_stats']['p10']/1e3:.1f}/"
        f"£{bess_ov['ebitda_gbp_per_mw_yr_stats']['p50']/1e3:.1f}/"
        f"£{bess_ov['ebitda_gbp_per_mw_yr_stats']['p90']/1e3:.1f}k/MW/yr | "
        f"15y Real IRR P50: {100*bess_ov['irr_real_stats']['p50']:.1f}%"
    )
    if bess_dir is not None:
        print(f"  Persisted Parquet/JSON results: {bess_dir}")

    # 2. 20 MW PEM Electrolyser (North Scotland B4: BICS Exempt vs. Gross Levy Cliff)
    loc_b4_ex = PRESET_LOCATIONS["scotland_north_b4"]
    loc_b4_gr = dataclasses.replace(loc_b4_ex, bics_eii_exempt=False)
    el_cfg = ElectrolyserConfig()
    el_ex_res, _ = runner.run_sweep(
        "electrolyser", el_cfg, loc_b4_ex, n_years=n_years, days_per_year=days_per_year,
        run_id="stage5_demo_elec_exempt", save_results=save_results,
    )
    el_gr_res, _ = runner.run_sweep(
        "electrolyser", el_cfg, loc_b4_gr, n_years=n_years, days_per_year=days_per_year,
        run_id="stage5_demo_elec_gross", save_results=save_results,
    )
    ov_ex = el_ex_res.financial_overlays["electrolyser_mpc"]
    ov_gr = el_gr_res.financial_overlays["electrolyser_mpc"]
    print(f"\n[2/3] 20 MW PEM Electrolyser — North Scotland B4 ({n_years} CRN yrs in {el_ex_res.elapsed_s + el_gr_res.elapsed_s:.1f}s):")
    for tag, ov in (("BICS/EII Exempt (£3.20/MWh)", ov_ex), ("Gross Levies   (£61.00/MWh)", ov_gr)):
        bd = ov["lcoh_breakdown_p50_gbp_per_kg"]
        print(
            f"  {tag} | LCOH P10/P50/P90: £{ov['lcoh_gbp_per_kg_stats']['p10']:.2f}/"
            f"£{ov['lcoh_gbp_per_kg_stats']['p50']:.2f}/£{ov['lcoh_gbp_per_kg_stats']['p90']:.2f}/kg "
            f"(CAPEX £{bd['capex_and_stack']:.2f} + FOM £{bd['fixed_om']:.2f} + Pwr/Levy £{bd['power_and_levies']:.2f} + Wear £{bd['wear_and_starts']:.2f}) | "
            f"LCHS: {ov['lchs_compliance_pct_mean']:.1f}% | 15y IRR P50: {100*ov['irr_real_stats']['p50']:.1f}%"
        )

    # 3. 50 MW / 600 MWh (12h) H2-Mn Flow Battery + Ofgem LDES Cap-and-Floor Window 2
    fl_cfg = H2MnFlowConfig()
    fl_res, _ = runner.run_sweep(
        "h2mn_flow", fl_cfg, loc, n_years=n_years, days_per_year=days_per_year,
        run_id="stage5_demo_h2mn_ldes", save_results=save_results,
    )
    fl_ov = fl_res.financial_overlays["h2mn_mpc"]
    print(f"\n[3/3] 50 MW / 600 MWh (12h) H2-Mn Flow + Ofgem LDES ({n_years} CRN yrs in {fl_res.elapsed_s:.1f}s):")
    print(
        f"  CAPEX: £{fl_ov['capex_gbp_per_mw']/1e3:,.0f}k/MW | "
        f"Merchant P10/P50/P90: £{fl_ov['merchant_rev_stats']['p10']/1e3:.1f}/"
        f"£{fl_ov['merchant_rev_stats']['p50']/1e3:.1f}/£{fl_ov['merchant_rev_stats']['p90']/1e3:.1f}k/MW/yr | "
        f"LDES Settled P10/P50/P90: £{fl_ov['ldes_settled_rev_stats']['p10']/1e3:.1f}/"
        f"£{fl_ov['ldes_settled_rev_stats']['p50']/1e3:.1f}/£{fl_ov['ldes_settled_rev_stats']['p90']/1e3:.1f}k/MW/yr"
    )
    print(
        f"  25y Real IRR (Seq) — Merchant: {100*fl_ov['sequence_25yr_irr_merchant']:.1f}% vs. "
        f"LDES Cap-and-Floor: {100*fl_ov['sequence_25yr_irr_ldes']:.1f}% | "
        f"Regimes: {fl_ov['regime_share_pct']}"
    )
    print("=" * 95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 5 Windows-Safe 8-Core CRN Monte Carlo Runner & Financial Overlays."
    )
    parser.add_argument("--test", action="store_true", help="Run all 10 offline Stage 5 verification tests.")
    parser.add_argument("--install-modules", action="store_true", help="Install modular files into src/gbflex/benchmark/, scripts/, tests/.")
    parser.add_argument("--demo", action="store_true", help="Run multi-asset parallel CRN Monte Carlo & valuation demo.")
    parser.add_argument("--years", type=int, default=8, help="Number of Monte Carlo years for --demo (default: 8).")
    parser.add_argument("--days-per-year", type=int, default=7, help="Simulated days per MC year for --demo (default: 7).")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (defaults to min(8, cpu_count)).")
    parser.add_argument("--location", type=str, default="scotland_south_b6", choices=sorted(PRESET_LOCATIONS.keys()))
    parser.add_argument("--no-save", action="store_true", help="Do not write Parquet/JSON files to results/ during --demo.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if not (args.test or args.install_modules or args.demo):
        run_all_stage5_tests()
        return

    if args.install_modules:
        install_stage5_modules(args.root, overwrite=True)

    if args.test:
        run_all_stage5_tests()

    if args.demo:
        run_stage5_demo(
            n_years=args.years,
            days_per_year=args.days_per_year,
            max_workers=args.workers,
            location_key=args.location,
            save_results=(not args.no_save),
        )


if __name__ == "__main__":
    main()