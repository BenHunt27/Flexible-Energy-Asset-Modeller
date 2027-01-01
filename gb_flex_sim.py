"""
GB Grid-Scale Flexibility Simulator (Layer 2 Core Engine)
=========================================================

Self-contained reference implementation of the decoupled Layer 2 Online Causal
Asset & Market Simulator for Great Britain electricity markets (late-2026 rules).

Key Components Implemented:
1. Configuration & GB Regional Profiles (TNUoS zones, B4/B6/EC5 boundaries,
   Storage Behind Constraints [SBC] regimes, P462 toggle, EII/BICS levies).
2. DST-Safe UK Settlement Calendar (46/48/50 SPs) & Causal Market Scenario
   Generator (3-state MS-AR lead-time forecast errors, correlated DA/ID/BM/EAC/CI).
3. Exact ASTM E1049-85 Rainflow Counter & Xu et al. (2018) Piecewise Wear.
4. Multi-Asset Physics Engine (`BaseAsset`):
   - `LiIonBESS` (LFP/NMC, strict charge/discharge exclusion, CREV, GC0166 MDO/MDB)
   - `ElectrolyserAsset` (3-mode OFF/STANDBY/ON, concave yield, H2 tank, LCHS v4)
   - `H2MnFlowBattery` (decoupled P/E, pumping parasitics, Ofgem LDES Cap-and-Floor)
5. Causal GB Market Settlement Kernel (`GBMarketEnv`) & Safe Gymnasium Wrapper
   (`SafeBESSGymEnv`) with exact action masking and closed-form safety projection.
6. Direct Sparse CSC HiGHS Optimization Kernels (`scipy.optimize.milp`):
   - Selective-Binary BESS MILP (binaries ONLY on negative-price steps)
   - 3-Mode PEM/Alkaline Electrolyser MILP
   - Multi-Day H2-Mn Flow Battery MILP
7. Modular Strategy Ladder (`BaseStrategy`): Oracle (0% & 47% skip), SoC-Aware
   Heuristic, Naive 24h MPC, Skip-Aware 48h MPC, Electrolyser & H2-Mn MPC.
8. Common Random Numbers (CRN) Benchmark Harness & Standardized KPI Scorecard.
9. Automated Physics, Negative-Price Trap, DST, and Causality Invariant Tests.

Dependencies:
    Required : numpy, scipy (uses native C++ HiGHS via scipy.optimize.milp)
    Optional : gymnasium (gracefully falls back to a lightweight compatible base)

Run directly:
    python gb_flex_sim.py
"""

from __future__ import annotations

import abc
import dataclasses
import datetime as dt
import math
import time
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import ndtri

# Optional Gymnasium support (zero hard failure if gymnasium is not yet installed)
try:
    import gymnasium as gym
    from gymnasium import spaces

    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False

    class _FallbackEnv:
        """Minimal Gymnasium-compatible base class when gymnasium is absent."""

        metadata: Dict[str, Any] = {}

        def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
            raise NotImplementedError

        def step(self, action: Any):
            raise NotImplementedError

    gym = None  # type: ignore
    spaces = None  # type: ignore


# =============================================================================
# 1. CONFIGURATION SCHEMAS & GB LOCATIONAL PRESETS
# =============================================================================


class BoundaryZone(str, Enum):
    NONE = "NONE"
    B4 = "B4"    # North Scotland (SSEN -> SPT handover)
    B6 = "B6"    # Scotland -> England border
    EC5 = "EC5"  # East Anglia voltage/thermal corridor


class SBCRegime(str, Enum):
    """NESO Oct 2026 Storage Behind Constraints (SBC) consultation regimes."""

    BASELINE = "baseline"   # Case-by-case merit
    OPT_3A = "3A"           # Non-storage first for export bids AND charging
    OPT_3AA = "3AA"         # Non-storage first for export bids; retain storage charging
    OPT_3AA_MAX = "3AA_max" # Targeted storage charging only when non-RRT


@dataclass(frozen=True)
class LocationConfig:
    """Regional GB grid, tariff, and market friction configuration."""

    name: str
    tnuos_gen_zone: int                 # 1-27 (Zones 1-14 pay, 15-27 credit)
    tnuos_dem_zone: int                 # 1-14
    connection_voltage: str = "transmission"  # "transmission" or "distribution"
    active_boundary: BoundaryZone = BoundaryZone.NONE
    sbc_regime: SBCRegime = SBCRegime.BASELINE
    bics_eii_exempt: bool = True        # True -> ~£3.20/MWh net; False -> ~£61/MWh gross
    p462_active: bool = False           # Compresses negative BM subsidy bid floors
    wider_gen_tnuos_gbp_per_mw_yr: float = 0.0  # Positive=cost, negative=credit
    duos_import_gbp_per_mwh: float = 0.0        # Only for distribution-connected
    base_bm_skip_rate: float = 0.47     # Late-2026 empirical GB battery skip rate
    curtailment_prob: float = 0.0       # Probability active export boundary binds
    curtailment_max_mw: float = 500.0   # Local boundary spill cap (from Layer 1)


@dataclass(frozen=True)
class BESSConfig:
    """Lithium-Ion BESS (LFP or NMC) physical, EAC, and Xu degradation config."""

    name: str = "bess_lfp_50mw_2h"
    p_max_mw: float = 50.0
    e_max_mwh: float = 100.0
    eta_c: float = 0.92                 # 0.92 * 0.92 = 84.64% AC-AC RTE
    eta_d: float = 0.92
    eta_self: float = 0.99995           # Per 30-min self-discharge retention
    p_aux_mw: float = 0.25              # ~0.5% of P_max HVAC/PCS standby load
    soc_min_frac: float = 0.05
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    chemistry: str = "LFP"              # "LFP" or "NMC"
    # Xu et al. (2018) cycle stress Phi(delta) = f * delta^beta (EoL at 80% SoH)
    xu_f: float = 2.76407e-4            # LFP: 5,000 cycles at 80% DoD
    xu_beta: float = 1.45
    replacement_cost_gbp_per_mwh: float = 130_000.0  # £130/kWh LFP
    n_xu_segments: int = 5
    calendar_fade_pct_per_yr: float = 1.2
    crev_buffer_gamma: float = 0.20     # 20% operational compliance buffer
    dfr_unit_cap_mw: float = 100.0      # NESO EAC DFR 100 MW unit cap
    capex_power_gbp_per_kw: float = 220.0
    capex_energy_gbp_per_kwh: float = 140.0

    @property
    def e_min_mwh(self) -> float:
        return self.soc_min_frac * self.e_max_mwh

    @property
    def e_high_mwh(self) -> float:
        return self.soc_max_frac * self.e_max_mwh

    @property
    def e_usable_mwh(self) -> float:
        return (self.soc_max_frac - self.soc_min_frac) * self.e_max_mwh


@dataclass(frozen=True)
class ElectrolyserConfig:
    """PEM / Alkaline 3-mode electrolyser with UK LCHS v4 & HAR LCHA config."""

    name: str = "electrolyser_pem_20mw"
    technology: str = "PEM"             # "PEM" or "ALK"
    p_max_mw: float = 20.0
    p_min_frac: float = 0.15            # 15-20% single-stack PEM turn-down floor
    p_standby_frac: float = 0.015       # 1.5% hot-standby parasitic load
    cold_start_cost_gbp: float = 350.0  # Thermal/catalyst cold-start penalty
    # 3-segment concave yield curve inside [P_min, P_max] (kg H2 / MWh)
    # Peaks ~20-40% load (~50 kWh/kg -> 20.0 kg/MWh), tapers to ~55.1 kWh/kg
    seg_widths_frac: Tuple[float, float, float] = (0.25, 0.30, 0.30)  # sums to 1 - p_min_frac
    h2_yield_at_pmin_kg_per_mwh: float = 19.20
    seg_marginal_yields_kg_per_mwh: Tuple[float, float, float] = (20.20, 18.40, 16.50)
    compression_kwh_per_kg: float = 1.4 # 30-50 bar -> 350+ bar mechanical compression
    h2_tank_max_kg: float = 12_000.0
    h2_tank_init_kg: float = 3_000.0
    h2_offtake_target_kg_per_sp: float = 110.0
    lcha_strike_gbp_per_kg: float = 9.49  # HAR1 weighted avg £241/MWh HHV (2022 prices -> £9.49/kg @ 39.39 kWh/kg HHV)
    lcha_strike_basis: str = "HHV"        # "HHV" (official LCHA / LCHS v4 basis) or "LHV"
    lcha_price_base_year: int = 2022      # Real CPI indexation base year (DESNZ HAR1 = 2022 £)
    water_consumables_gbp_per_kg: float = 0.04
    stack_wear_gbp_per_mwh: float = 4.50  # Provision for 60,000h stack life
    lchs_ci_limit_g_per_kwh: float = 43.6 # <= 20 gCO2e/MJ LHV at ~55 kWh/kg
    enforce_lchs_v4: bool = True
    gross_levy_gbp_per_mwh: float = 61.0  # ~€71.55/MWh gross UK TSO final demand
    exempt_levy_gbp_per_mwh: float = 3.20 # ~€3.62/MWh with EII NCC + BICS relief
    can_provide_eac_turndown: bool = True


@dataclass(frozen=True)
class H2MnFlowConfig:
    """Hydrogen-Manganese (H2-Mn) hybrid redox flow battery & Ofgem LDES config."""

    name: str = "h2mn_flow_50mw_12h"
    p_max_mw: float = 50.0
    duration_h: float = 12.0            # Decoupled E_max = duration_h * P_max
    eta_c: float = 0.866                # 0.866^2 = 75.0% electrochemical RTE
    eta_d: float = 0.866
    eta_self: float = 0.99998
    p_standby_mw: float = 0.15          # Baseline pump / controls standby
    kappa_pump: float = 0.025           # Hydraulic pumping parasitic coeff (MW/MW)
    soc_min_frac: float = 0.05
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.40
    stack_wear_gbp_per_mwh: float = 2.0 # Minimal electrolyte fade (£1-3/MWh)
    crev_buffer_gamma: float = 0.20
    capex_power_gbp_per_kw: float = 750.0
    capex_energy_gbp_per_kwh: float = 25.0  # Vendor Series-A target sensitivity
    # Ofgem LDES Cap-and-Floor Window 2 parameters (per MW/yr)
    ldes_floor_gbp_per_mw_yr: float = 85_000.0
    ldes_soft_cap_gbp_per_mw_yr: float = 155_000.0
    ldes_cap_retention_frac: float = 0.30   # Retain 30% upside above Soft Cap
    ldes_min_availability: float = 0.95     # MAT requirement for floor top-up

    @property
    def e_max_mwh(self) -> float:
        return self.p_max_mw * self.duration_h

    @property
    def e_min_mwh(self) -> float:
        return self.soc_min_frac * self.e_max_mwh

    @property
    def e_high_mwh(self) -> float:
        return self.soc_max_frac * self.e_max_mwh

    @property
    def e_usable_mwh(self) -> float:
        return (self.soc_max_frac - self.soc_min_frac) * self.e_max_mwh


# Representative GB Locational & Asset Presets (Section 6.2)
PRESET_LOCATIONS: Dict[str, LocationConfig] = {
    "scotland_north_b4": LocationConfig(
        name="North Scotland (B4)",
        tnuos_gen_zone=2,
        tnuos_dem_zone=1,
        connection_voltage="transmission",
        active_boundary=BoundaryZone.B4,
        sbc_regime=SBCRegime.OPT_3AA,
        bics_eii_exempt=True,
        p462_active=False,
        wider_gen_tnuos_gbp_per_mw_yr=6_750.0,
        base_bm_skip_rate=0.47,
        curtailment_prob=0.42,
        curtailment_max_mw=400.0,
    ),
    "scotland_south_b6": LocationConfig(
        name="South Scotland (B6)",
        tnuos_gen_zone=11,
        tnuos_dem_zone=2,
        connection_voltage="transmission",
        active_boundary=BoundaryZone.B6,
        sbc_regime=SBCRegime.BASELINE,
        bics_eii_exempt=True,
        p462_active=False,
        wider_gen_tnuos_gbp_per_mw_yr=2_100.0,
        base_bm_skip_rate=0.47,
        curtailment_prob=0.34,
        curtailment_max_mw=500.0,
    ),
    "east_anglia_ec5": LocationConfig(
        name="East Anglia (EC5)",
        tnuos_gen_zone=20,
        tnuos_dem_zone=9,
        connection_voltage="transmission",
        active_boundary=BoundaryZone.EC5,
        sbc_regime=SBCRegime.BASELINE,
        bics_eii_exempt=True,
        p462_active=False,
        wider_gen_tnuos_gbp_per_mw_yr=-2_200.0,
        base_bm_skip_rate=0.47,
        curtailment_prob=0.18,
        curtailment_max_mw=250.0,
    ),
    "south_wales_z21": LocationConfig(
        name="South Wales (Zone 21)",
        tnuos_gen_zone=21,
        tnuos_dem_zone=11,
        connection_voltage="transmission",
        active_boundary=BoundaryZone.NONE,
        sbc_regime=SBCRegime.BASELINE,
        bics_eii_exempt=True,
        p462_active=False,
        wider_gen_tnuos_gbp_per_mw_yr=-613.0,  # NESO 2026/27 Table 27 credit
        base_bm_skip_rate=0.47,
        curtailment_prob=0.0,
        curtailment_max_mw=500.0,
    ),
    "southern_nursling": LocationConfig(
        name="Southern England (Nursling)",
        tnuos_gen_zone=26,
        tnuos_dem_zone=14,
        connection_voltage="transmission",
        active_boundary=BoundaryZone.NONE,
        sbc_regime=SBCRegime.BASELINE,
        bics_eii_exempt=True,
        p462_active=False,
        wider_gen_tnuos_gbp_per_mw_yr=-7_880.0,
        base_bm_skip_rate=0.47,
        curtailment_prob=0.0,
        curtailment_max_mw=500.0,
    ),
}

# Canonical blended fallback GB EAC clearing prices (£/MW/h) shared across
# Stage 2 (`stage2_data_pipeline.py`) and Stage 3 (`pypsa_gb_bridge.py`).
DEFAULT_EAC_CLEARING_PRICES: Dict[str, float] = {
    "eac_dcl": 4.20,
    "eac_dch": 3.10,
    "eac_dml": 6.40,
    "eac_dmh": 4.50,
    "eac_drl": 11.50,
    "eac_drh": -7.50,  # Negative clearing price: provider pays NESO
    "eac_qr_pos": 3.80,
    "eac_sr_pos": 3.50,
}

NMC_BESS_PRESET = BESSConfig(
    name="bess_nmc_50mw_2h",
    chemistry="NMC",
    xu_f=5.24e-4,                 # Xu et al. (2018): 1,908 cycles @ 100% DoD
    xu_beta=2.03,
    replacement_cost_gbp_per_mwh=200_000.0,  # £200/kWh NMC
)


# =============================================================================
# 2. DST-SAFE UK SETTLEMENT CALENDAR & CAUSAL SCENARIO GENERATOR
# =============================================================================


def _last_sunday_of_month(year: int, month: int) -> dt.date:
    """Return the last Sunday of a given year/month (UK BST transition rule)."""
    if month == 12:
        last_day = dt.date(year, 12, 31)
    else:
        last_day = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    offset = (last_day.weekday() + 1) % 7  # Sunday -> 0
    return last_day - dt.timedelta(days=offset)


def _uk_utc_offset_hours(ts_utc: dt.datetime) -> int:
    """
    Exact Europe/London UTC offset (+0 GMT or +1 BST) without requiring tzdata.
    UK BST runs from 01:00 UTC on last Sunday of March to 01:00 UTC on last Sunday of October.
    """
    year = ts_utc.year
    bst_start = dt.datetime.combine(
        _last_sunday_of_month(year, 3), dt.time(1, 0), tzinfo=dt.timezone.utc
    )
    bst_end = dt.datetime.combine(
        _last_sunday_of_month(year, 10), dt.time(1, 0), tzinfo=dt.timezone.utc
    )
    return 1 if bst_start <= ts_utc < bst_end else 0


def build_gb_settlement_calendar(
    start_date_local: dt.date, n_days: int
) -> Dict[str, np.ndarray]:
    """
    Generate a strictly monotonic UTC-indexed GB half-hourly settlement calendar
    correctly handling 46-SP spring forward and 50-SP autumn fallback days.

    Returns dict of arrays:
        - timestamp_utc: np.ndarray[datetime64[m]] (strictly monotonic)
        - settlement_date: np.ndarray[object] (dt.date)
        - settlement_period: np.ndarray[int32] (1..46, 1..48, or 1..50)
        - efa_block_id: np.ndarray[int32] (contiguous 4-hour EFA block index, 23:00 GMT anchor)
        - sp_counts: Dict[dt.date, int]
    """
    # Compute UTC start of first local day (00:00 Europe/London)
    probe_utc = dt.datetime.combine(start_date_local, dt.time(0, 0), tzinfo=dt.timezone.utc)
    # Check offset at 00:00 local (for March switch day 00:00 local is still GMT; for Oct switch day 00:00 local is BST)
    start_offset = _uk_utc_offset_hours(probe_utc - dt.timedelta(hours=1))
    cur_utc = probe_utc - dt.timedelta(hours=start_offset)

    end_date_local = start_date_local + dt.timedelta(days=n_days)

    utc_list: List[np.datetime64] = []
    sdate_list: List[dt.date] = []
    sp_list: List[int] = []
    efa_list: List[int] = []
    sp_counter: Dict[dt.date, int] = {}

    while True:
        offset = _uk_utc_offset_hours(cur_utc)
        local_dt = cur_utc + dt.timedelta(hours=offset)
        local_date = local_dt.date()
        if local_date >= end_date_local:
            break
        sp_counter[local_date] = sp_counter.get(local_date, 0) + 1
        sp = sp_counter[local_date]

        # EFA blocks anchor at 23:00 GMT (UTC) in 4-hour blocks:
        # 23:00-03:00, 03:00-07:00, 07:00-11:00, 11:00-15:00, 15:00-19:00, 19:00-23:00
        hours_since_epoch = int((cur_utc - dt.datetime(2020, 1, 1, 23, 0, tzinfo=dt.timezone.utc)).total_seconds() // 3600)
        efa_id = hours_since_epoch // 4

        utc_list.append(np.datetime64(cur_utc.replace(tzinfo=None), "m"))
        sdate_list.append(local_date)
        sp_list.append(sp)
        efa_list.append(efa_id)

        cur_utc += dt.timedelta(minutes=30)

    # Normalize EFA IDs to start at 0
    efa_arr = np.asarray(efa_list, dtype=np.int32)
    if len(efa_arr) > 0:
        efa_arr -= efa_arr[0]

    return {
        "timestamp_utc": np.asarray(utc_list),
        "settlement_date": np.asarray(sdate_list, dtype=object),
        "settlement_period": np.asarray(sp_list, dtype=np.int32),
        "efa_block_id": efa_arr,
        "sp_counts": sp_counter,
    }


@dataclass
class MarketScenario:
    """
    Complete realized + causal-forecast-vintage market scenario for Layer 2.
    All arrays have length T (number of 30-minute Settlement Periods).
    """

    n_steps: int
    timestamp_utc: np.ndarray
    settlement_date: np.ndarray
    settlement_period: np.ndarray
    efa_block_id: np.ndarray

    # Realized market prices (£/MWh or £/MW/h)
    da_price: np.ndarray
    id_price: np.ndarray
    sip_price: np.ndarray               # Single System Imbalance Price (SBP=SSP)
    bm_offer_price: np.ndarray          # In-merit BM Offer price (export/turn-up)
    bm_bid_price: np.ndarray            # In-merit BM Bid price (negative -> paid to charge)

    # EAC availability clearing prices (£/MW/h)
    eac_dcl: np.ndarray
    eac_dch: np.ndarray
    eac_dml: np.ndarray
    eac_dmh: np.ndarray
    eac_drl: np.ndarray
    eac_drh: np.ndarray
    eac_qr_pos: np.ndarray
    eac_sr_pos: np.ndarray

    # Physical / grid / carbon / stochastic realizations
    grid_ci_g_per_kwh: np.ndarray       # National grid carbon intensity (gCO2e/kWh)
    boundary_constrained: np.ndarray    # bool: True if local export boundary binds
    curtailment_cap_mw: np.ndarray      # Available local curtailment MW behind constraint
    freq_energy_draw_pu: np.ndarray     # Net response MWh drawn per MW contracted per SP (+ = discharge draw)
    bm_skip_uniform: np.ndarray         # CRN U(0,1) draws for realized BM skip events
    forecast_noise_matrix: np.ndarray   # Shape (T, max_horizon) pre-generated MS-AR causal errors
    # Audit Fix #1: Pre-computed strictly causal forecast vintages indexed by (tau, lead).
    # Populated by GBScenarioGenerator (using only state <= tau) or external ML forecasters
    # (LightGBM / Chronos-2 / Elexon WINDFOR+NDF) with publish_time <= tau.
    causal_forecasts: Dict[str, np.ndarray] = field(default_factory=dict)
    # Option B+: Realized national NIV direction (True = Short/Offers open, False = Long/Bids open).
    # Behind active B4/B6/EC5 constraints, GBMarketEnv overrides locational direction to Bid-only.
    niv_is_short: Optional[np.ndarray] = None


class CausalMarketView:
    """
    Strict causal information barrier (Section 4, Audit Fix #1).
    At decision time `tau`, exposes ONLY actuals for t <= tau and pre-computed
    causal forecast vintages (published <= tau) for t > tau. Realized future
    arrays at indices > tau are never accessed when oracle=False.
    """

    def __init__(self, scenario: MarketScenario, tau: int, oracle: bool = False):
        self._scenario = scenario
        self.tau = tau
        self.oracle = oracle
        self.n_steps = scenario.n_steps

    def get_history(self, field_name: str, lookback: int = 48) -> np.ndarray:
        """Read realized historical actuals strictly up to and including tau."""
        arr = getattr(self._scenario, field_name)
        start = max(0, self.tau - lookback + 1)
        return arr[start : self.tau + 1].copy()

    def get_forecast_window(self, horizon: int) -> Dict[str, np.ndarray]:
        """
        Return a strictly causal forecast dictionary over [tau, min(T, tau + horizon)).
        If `oracle=True`, returns realized actuals.
        If `oracle=False`, reads strictly from pre-computed causal vintages published
        at time `tau` (or causal persistence from index <= tau if a field is absent),
        guaranteeing zero lookahead leakage from any t > tau realized array.
        """
        t0 = self.tau
        t1 = min(self.n_steps, t0 + horizon)
        h = t1 - t0
        sc = self._scenario

        if self.oracle:
            if sc.niv_is_short is not None:
                p_short_oracle = np.where(
                    sc.boundary_constrained[t0:t1],
                    0.0,
                    sc.niv_is_short[t0:t1].astype(np.float64),
                )
            else:
                p_short_oracle = np.where(sc.boundary_constrained[t0:t1], 0.0, 0.5)
            return {
                "da_price": sc.da_price[t0:t1].copy(),
                "id_price": sc.id_price[t0:t1].copy(),
                "sip_price": sc.sip_price[t0:t1].copy(),
                "bm_offer_price": sc.bm_offer_price[t0:t1].copy(),
                "bm_bid_price": sc.bm_bid_price[t0:t1].copy(),
                "eac_dcl": sc.eac_dcl[t0:t1].copy(),
                "eac_dch": sc.eac_dch[t0:t1].copy(),
                "eac_dml": sc.eac_dml[t0:t1].copy(),
                "eac_dmh": sc.eac_dmh[t0:t1].copy(),
                "eac_drl": sc.eac_drl[t0:t1].copy(),
                "eac_drh": sc.eac_drh[t0:t1].copy(),
                "eac_qr_pos": sc.eac_qr_pos[t0:t1].copy(),
                "eac_sr_pos": sc.eac_sr_pos[t0:t1].copy(),
                "grid_ci_g_per_kwh": sc.grid_ci_g_per_kwh[t0:t1].copy(),
                "boundary_constrained": sc.boundary_constrained[t0:t1].copy(),
                "curtailment_cap_mw": sc.curtailment_cap_mw[t0:t1].copy(),
                "p_short_bm": p_short_oracle,
                "efa_block_id": sc.efa_block_id[t0:t1].copy(),
            }

        def _fetch_causal(key: str, default_dtype: Any = np.float64) -> np.ndarray:
            if key in sc.causal_forecasts:
                mat = sc.causal_forecasts[key]
                max_h = mat.shape[1]
                if h <= max_h:
                    return mat[t0, :h].astype(default_dtype, copy=True)
                pad = np.repeat(mat[t0, -1], h - max_h)
                return np.concatenate([mat[t0], pad]).astype(default_dtype, copy=False)
            # Strict fallback if an external MarketScenario omitted causal_forecasts:
            # persist solely from realized observation at index t0 (NEVER > t0).
            val0 = getattr(sc, key)[t0]
            return np.full(h, val0, dtype=default_dtype)

        fc_con_win = _fetch_causal("boundary_constrained", default_dtype=bool)
        if "p_short_bm" in sc.causal_forecasts:
            p_short_causal = _fetch_causal("p_short_bm")
        else:
            p_short_causal = np.where(fc_con_win, 0.0, 0.5)

        return {
            "da_price": _fetch_causal("da_price"),
            "id_price": _fetch_causal("id_price"),
            "sip_price": _fetch_causal("sip_price"),
            "bm_offer_price": _fetch_causal("bm_offer_price"),
            "bm_bid_price": _fetch_causal("bm_bid_price"),
            "eac_dcl": _fetch_causal("eac_dcl"),
            "eac_dch": _fetch_causal("eac_dch"),
            "eac_dml": _fetch_causal("eac_dml"),
            "eac_dmh": _fetch_causal("eac_dmh"),
            "eac_drl": _fetch_causal("eac_drl"),
            "eac_drh": _fetch_causal("eac_drh"),
            "eac_qr_pos": _fetch_causal("eac_qr_pos"),
            "eac_sr_pos": _fetch_causal("eac_sr_pos"),
            "grid_ci_g_per_kwh": _fetch_causal("grid_ci_g_per_kwh"),
            "boundary_constrained": fc_con_win,
            "curtailment_cap_mw": _fetch_causal("curtailment_cap_mw"),
            "p_short_bm": p_short_causal,
            # EFA block schedule is deterministic UTC calendar metadata known in advance
            "efa_block_id": sc.efa_block_id[t0:t1].copy(),
        }


class GBScenarioGenerator:
    """
    Calibrated 2026 GB multi-market stochastic scenario generator (Section 4.2).
    Combines:
    - Diurnal & weather-regime correlated wind/demand/price/carbon physics
    - Negative-price windy nights & tight evening scarcity spikes (Dunkelflaute)
    - 3-state Markov-Switching AR(1) (MS-AR) lead-time-growing forecast errors
    - Strictly causal pre-computed forecast vintages (zero future-actual leakage)
    - Regional B4/B6/EC5 curtailment & P462 negative bid floor compression
    """

    def __init__(self, location: LocationConfig, seed: int = 2026):
        self.location = location
        self.seed = seed

    def generate(
        self,
        start_date: dt.date = dt.date(2026, 10, 18),
        n_days: int = 14,
        max_forecast_horizon: int = 192,
    ) -> MarketScenario:
        rng = np.random.default_rng(self.seed)
        cal = build_gb_settlement_calendar(start_date, n_days)
        T = len(cal["timestamp_utc"])
        sp = cal["settlement_period"]
        efa = cal["efa_block_id"]

        # 1. Correlated latent wind factor (AR(1) with multi-day persistence for Dunkelflaute)
        wind_phi = 0.965
        wind_latent = np.zeros(T)
        wind_latent[0] = rng.normal(0.0, 0.7)
        for t in range(1, T):
            wind_latent[t] = wind_phi * wind_latent[t - 1] + rng.normal(0.0, 0.24)

        # Inject realistic GB stress regimes: windy negative-price nights & calm evening peaks
        day_idx = np.arange(T) // 48
        hour_of_day = ((sp - 1) * 0.5) % 24.0
        for d in range(n_days):
            if d in (2, 6, 11) or (n_days > 14 and d % 5 == 2):
                # High-wind night regime (00:00 - 06:00)
                mask = (day_idx == d) & (hour_of_day < 6.0)
                wind_latent[mask] += 1.6
            if d in (4, 9) or (n_days > 14 and d % 7 == 4):
                # Tight low-wind Dunkelflaute evening peak (16:30 - 20:00)
                mask = (day_idx == d) & (hour_of_day >= 16.5) & (hour_of_day <= 20.0)
                wind_latent[mask] -= 1.8

        # 2. Diurnal GB demand & Day-Ahead wholesale price shape (~£78/MWh avg daily spread)
        morning_bump = 24.0 * np.exp(-0.5 * ((hour_of_day - 8.5) / 2.0) ** 2)
        evening_peak = 62.0 * np.exp(-0.5 * ((hour_of_day - 18.0) / 1.8) ** 2)
        night_trough = -26.0 * np.exp(-0.5 * ((hour_of_day - 3.0) / 2.2) ** 2)
        base_da = 68.0 + morning_bump + evening_peak + night_trough

        # Student-t heavy-tailed price shock coupled inversely with wind
        t_shocks = rng.standard_t(df=4.5, size=T) * 7.5
        da_price = base_da - 26.0 * wind_latent + t_shocks
        # Ensure realistic windy negative-price events occur on high-wind nights
        high_wind_night = (wind_latent > 1.75) & (hour_of_day < 6.5)
        da_price = np.where(high_wind_night, np.minimum(da_price, -18.0 - 15.0 * (wind_latent - 1.75)), da_price)
        da_price = np.clip(da_price, -120.0, 850.0)

        # Intraday & System Imbalance Price (SBP=SSP) correlated with DA + volatility
        id_price = da_price + rng.normal(0.0, 5.5, size=T)
        scarcity_spike = (wind_latent < -1.6) & (hour_of_day >= 16.5) & (hour_of_day <= 20.0)
        sip_spread = rng.normal(0.0, 18.0, size=T) + np.where(scarcity_spike, rng.uniform(90.0, 260.0, size=T), 0.0)
        sip_price = np.clip(da_price + sip_spread, -180.0, 6000.0)  # £6,000/MWh VoLL cap

        # 3. Locational boundary curtailment (B4/B6/EC5) & BM Bid/Offer stacks
        # Use stationary Gaussian quantile threshold so constraint prediction needs zero future data
        stationary_wind_std = 0.24 / math.sqrt(1.0 - wind_phi ** 2)
        if self.location.active_boundary != BoundaryZone.NONE and self.location.curtailment_prob > 0:
            realized_thresh = float(np.quantile(wind_latent, 1.0 - self.location.curtailment_prob))
            p_q = float(np.clip(1.0 - self.location.curtailment_prob, 1e-4, 1.0 - 1e-4))
            causal_thresh = stationary_wind_std * float(ndtri(p_q))
            boundary_constrained = wind_latent >= realized_thresh
        else:
            causal_thresh = 1e9
            boundary_constrained = np.zeros(T, dtype=bool)

        curtailment_cap_mw = np.where(
            boundary_constrained,
            np.clip(self.location.curtailment_max_mw * (0.5 + 0.5 * rng.random(T)), 20.0, self.location.curtailment_max_mw),
            self.location.curtailment_max_mw,
        )

        # BM Offer price (premium over DA during evening/tight periods)
        bm_offer_price = da_price + rng.uniform(18.0, 48.0, size=T) + np.where(scarcity_spike, 85.0, 0.0)

        # BM Bid price: negative behind Scottish constraints due to CfD/RO subsidy floors
        # P462 toggle compresses negative subsidy bid floors toward ~-£5 to -£15/MWh
        if self.location.p462_active:
            constrained_bid_floor = rng.uniform(-18.0, -2.0, size=T)
            exp_con_bid_floor = -10.0
        else:
            constrained_bid_floor = rng.uniform(-95.0, -26.0, size=T)
            exp_con_bid_floor = -60.5

        unconstrained_bid = da_price - rng.uniform(15.0, 42.0, size=T)
        bm_bid_price = np.where(boundary_constrained, np.minimum(unconstrained_bid, constrained_bid_floor), unconstrained_bid)

        # 4. EAC Clearing Prices (2026 empirical benchmarks from Section 1.2)
        n_blocks = int(efa.max()) + 1
        blk_noise = rng.normal(0.0, 1.0, size=(n_blocks, 8))
        eac_dcl = np.clip(4.50 + 1.40 * blk_noise[efa, 0], 1.2, 18.0)
        eac_dch = np.clip(3.30 + 0.90 * blk_noise[efa, 1], 0.8, 12.0)
        eac_dml = np.clip(7.60 + 2.10 * blk_noise[efa, 2], 2.0, 24.0)
        eac_dmh = np.clip(5.20 + 1.50 * blk_noise[efa, 3], 1.2, 18.0)
        eac_drl = np.clip(18.50 + 4.50 * blk_noise[efa, 4], 6.0, 42.0)
        # DRH clears negative (-£8.57/MW/h avg): providers pay NESO for free charging
        eac_drh = np.clip(-8.57 + 2.80 * blk_noise[efa, 5], -20.0, 2.0)
        eac_qr_pos = np.clip(4.00 + 1.10 * blk_noise[efa, 6], 1.0, 14.0)
        eac_sr_pos = np.clip(3.85 + 1.00 * blk_noise[efa, 7], 1.0, 12.0)

        # 5. Grid Carbon Intensity (gCO2e/kWh) inversely coupled to wind (gates LCHS v4 <= 43.6)
        grid_ci = np.clip(115.0 - 58.0 * wind_latent + rng.normal(0.0, 12.0, size=T), 12.0, 360.0)
        grid_ci = np.where(boundary_constrained, np.minimum(grid_ci, 35.0), grid_ci)

        # 6. Synthetic 30-min integrated EAC frequency energy draw (MWh per MW contracted per SP)
        freq_energy_draw_pu = rng.normal(0.0, 0.006, size=T)

        # 7. Common Random Numbers (CRN) draws for stochastic BM skip realizations & realized NIV sign
        bm_skip_uniform = rng.random(size=T)
        # Realized national NIV direction: low wind / evening peaks tilt Short; high wind / nights tilt Long
        niv_logit = (
            -0.75 * wind_latent
            + np.where((hour_of_day >= 16.5) & (hour_of_day <= 20.5), 0.35, 0.0)
            - np.where(hour_of_day < 6.0, 0.35, 0.0)
        )
        p_short_true = np.clip(1.0 / (1.0 + np.exp(-niv_logit)), 0.10, 0.90)
        niv_is_short = rng.random(size=T) < p_short_true

        # 8. 3-State Markov-Switching AR(1) (MS-AR) causal forecast error matrix
        # States: 0 = Calm (sigma=4.0), 1 = Normal (sigma=9.5), 2 = Weather Front (sigma=21.0)
        trans_mat = np.array([
            [0.92, 0.07, 0.01],
            [0.08, 0.86, 0.06],
            [0.02, 0.14, 0.84],
        ])
        sigmas = np.array([4.0, 9.5, 21.0])
        phis = np.array([0.82, 0.86, 0.90])

        regime = np.zeros(T, dtype=np.int32)
        for t in range(1, T):
            regime[t] = rng.choice(3, p=trans_mat[regime[t - 1]])

        H = max_forecast_horizon
        forecast_noise = np.zeros((T, H), dtype=np.float64)
        for t in range(T):
            st = regime[t]
            e_prev = 0.0
            for h_idx in range(1, H):
                # Error variance grows smoothly with lead time h
                lead_growth = math.sqrt(min(h_idx, 48) / 24.0)
                e_cur = phis[st] * e_prev + rng.normal(0.0, sigmas[st] * 0.38 * lead_growth)
                forecast_noise[t, h_idx] = e_cur
                e_prev = e_cur

        # 9. Audit Fix #1: Build strictly causal pre-computed forecast vintages (T, H).
        # Every entry [tau, h] depends ONLY on state available at publish time `tau`
        # (wind_latent[tau], prices[tau], deterministic calendar hour_of_day, and MS-AR
        # vintage noise) — NEVER reading any realized array at index > tau.
        leads = np.arange(H, dtype=np.float64)
        tau_idx = np.arange(T, dtype=np.int32)[:, None]
        target_idx = np.minimum(T - 1, tau_idx + np.arange(H, dtype=np.int32)[None, :])

        # Deterministic calendar diurnal shape for target timestamps
        hod_mat = hour_of_day[target_idx]
        base_da_mat = base_da[target_idx]

        # Conditional AR(1) expectation of wind strictly from wind_latent[tau]
        wind_decay = np.power(wind_phi, leads)[None, :]
        wind_fc = wind_latent[:, None] * wind_decay

        da_scale = np.where(leads == 0, 0.0, np.where(leads < 12, 0.35, 1.0))[None, :]
        bm_scale = np.where(leads == 0, 0.25, 1.25)[None, :]

        fc_da = base_da_mat - 26.0 * wind_fc + da_scale * forecast_noise
        fc_hw_night = (wind_fc > 1.75) & (hod_mat < 6.5)
        fc_da = np.where(fc_hw_night, np.minimum(fc_da, -18.0 - 15.0 * (wind_fc - 1.75)), fc_da)
        fc_da = np.clip(fc_da, -120.0, 850.0)
        # Step h=0 equals current realized DA observation at tau
        fc_da[:, 0] = da_price

        fc_id = np.clip(fc_da + 0.50 * da_scale * forecast_noise, -120.0, 850.0)
        fc_id[:, 0] = id_price

        fc_scarcity = (wind_fc < -1.6) & (hod_mat >= 16.5) & (hod_mat <= 20.0)
        fc_sip = np.clip(fc_da + np.where(fc_scarcity, 140.0, 0.0) + bm_scale * forecast_noise, -180.0, 6000.0)
        fc_sip[:, 0] = sip_price

        # Causal boundary constraint & curtailment volume projections strictly from wind_fc
        if self.location.active_boundary != BoundaryZone.NONE and self.location.curtailment_prob > 0:
            fc_con = wind_fc >= causal_thresh
        else:
            fc_con = np.zeros((T, H), dtype=bool)
        fc_con[:, 0] = boundary_constrained

        fc_curt_cap = np.where(fc_con, 0.75 * self.location.curtailment_max_mw, self.location.curtailment_max_mw)
        fc_curt_cap[:, 0] = curtailment_cap_mw

        fc_bm_off = fc_da + 33.0 + np.where(fc_scarcity, 85.0, 0.0) + 0.65 * bm_scale * forecast_noise
        fc_bm_off[:, 0] = bm_offer_price

        fc_uncon_bid = fc_da - 28.5 + 0.55 * bm_scale * forecast_noise
        fc_bm_bid = np.where(fc_con, np.minimum(fc_uncon_bid, exp_con_bid_floor), fc_uncon_bid)
        fc_bm_bid[:, 0] = bm_bid_price

        fc_ci = np.clip(115.0 - 58.0 * wind_fc + 0.6 * forecast_noise, 12.0, 360.0)
        fc_ci = np.where(fc_con, np.minimum(fc_ci, 35.0), fc_ci)
        fc_ci[:, 0] = grid_ci

        # Option B+: Strictly causal Short-NIV probability forecast (never reads realized niv_is_short!)
        fc_niv_logit = (
            -0.75 * wind_fc
            + np.where((hod_mat >= 16.5) & (hod_mat <= 20.5), 0.35, 0.0)
            - np.where(hod_mat < 6.0, 0.35, 0.0)
        )
        fc_p_short = np.clip(1.0 / (1.0 + np.exp(-fc_niv_logit)), 0.10, 0.90)
        fc_p_short = np.where(fc_con, 0.0, fc_p_short)

        # Causal EAC forecasts: mean-revert strictly from current tau observation toward 2026 baseline
        eac_w = np.power(0.88, leads / 8.0)[None, :]
        eac_err = np.where(leads < 48, 0.0, 0.03 * forecast_noise)

        def _causal_eac(arr: np.ndarray, mean_val: float, floor_val: Optional[float] = 0.5) -> np.ndarray:
            mat = eac_w * arr[:, None] + (1.0 - eac_w) * mean_val + eac_err
            if floor_val is not None:
                mat = np.maximum(floor_val, mat)
            mat[:, 0] = arr
            return mat

        causal_forecasts = {
            "da_price": fc_da,
            "id_price": fc_id,
            "sip_price": fc_sip,
            "bm_offer_price": fc_bm_off,
            "bm_bid_price": fc_bm_bid,
            "eac_dcl": _causal_eac(eac_dcl, 4.50, 0.5),
            "eac_dch": _causal_eac(eac_dch, 3.30, 0.5),
            "eac_dml": _causal_eac(eac_dml, 7.60, 0.5),
            "eac_dmh": _causal_eac(eac_dmh, 5.20, 0.5),
            "eac_drl": _causal_eac(eac_drl, 18.50, 1.0),
            "eac_drh": _causal_eac(eac_drh, -8.57, None),  # DRH can remain negative
            "eac_qr_pos": _causal_eac(eac_qr_pos, 4.00, 0.5),
            "eac_sr_pos": _causal_eac(eac_sr_pos, 3.85, 0.5),
            "grid_ci_g_per_kwh": fc_ci,
            "boundary_constrained": fc_con,
            "curtailment_cap_mw": fc_curt_cap,
            "p_short_bm": fc_p_short,
        }

        return MarketScenario(
            n_steps=T,
            timestamp_utc=cal["timestamp_utc"],
            settlement_date=cal["settlement_date"],
            settlement_period=cal["settlement_period"],
            efa_block_id=efa,
            da_price=da_price,
            id_price=id_price,
            sip_price=sip_price,
            bm_offer_price=bm_offer_price,
            bm_bid_price=bm_bid_price,
            eac_dcl=eac_dcl,
            eac_dch=eac_dch,
            eac_dml=eac_dml,
            eac_dmh=eac_dmh,
            eac_drl=eac_drl,
            eac_drh=eac_drh,
            eac_qr_pos=eac_qr_pos,
            eac_sr_pos=eac_sr_pos,
            grid_ci_g_per_kwh=grid_ci,
            boundary_constrained=boundary_constrained,
            curtailment_cap_mw=curtailment_cap_mw,
            freq_energy_draw_pu=freq_energy_draw_pu,
            bm_skip_uniform=bm_skip_uniform,
            forecast_noise_matrix=forecast_noise,
            causal_forecasts=causal_forecasts,
            niv_is_short=niv_is_short,
        )


# =============================================================================
# 3. XU ET AL. (2018) PIECEWISE DEGRADATION & EXACT ASTM E1049 RAINFLOW
# =============================================================================


def xu_piecewise_marginal_wear(
    xu_f: float,
    xu_beta: float,
    replacement_cost_gbp_per_mwh: float,
    eta_d: float,
    n_segments: int = 5,
) -> np.ndarray:
    """
    Compute Xu et al. (2018) piecewise-linear marginal discharge wear (£/MWh)
    across J equal Depth-of-Discharge (DoD) segments:
        c_j = (R / eta_d) * J * [Phi(j/J) - Phi((j-1)/J)],  Phi(d) = f * d^beta
    """
    edges = np.linspace(0.0, 1.0, n_segments + 1)
    phi = xu_f * np.power(edges, xu_beta)
    return (replacement_cost_gbp_per_mwh / eta_d) * n_segments * np.diff(phi)


def rainflow_cycle_counts(series: Sequence[float]) -> List[Tuple[float, float]]:
    """
    Exact ASTM E1049-85 4-point Rainflow Cycle Counting in pure Python.
    Returns list of (range_dod, count) where count is 1.0 (full) or 0.5 (half).
    """
    arr = np.asarray(series, dtype=np.float64)
    if len(arr) < 2:
        return []

    # Step 1: Extract turning points (local extrema)
    reversals: List[float] = [float(arr[0])]
    for i in range(1, len(arr) - 1):
        d1 = arr[i] - arr[i - 1]
        d2 = arr[i + 1] - arr[i]
        if (d1 > 0 and d2 <= 0) or (d1 < 0 and d2 >= 0):
            if abs(arr[i] - reversals[-1]) > 1e-9:
                reversals.append(float(arr[i]))
    if abs(arr[-1] - reversals[-1]) > 1e-9:
        reversals.append(float(arr[-1]))

    # Step 2: 4-point stack algorithm
    stack: List[float] = []
    cycles: List[Tuple[float, float]] = []
    for pt in reversals:
        stack.append(pt)
        while len(stack) >= 3:
            x = abs(stack[-1] - stack[-2])
            y = abs(stack[-2] - stack[-3])
            if x < y:
                break
            if len(stack) == 3:
                cycles.append((y, 0.5))
                stack.pop(0)
            else:
                cycles.append((y, 1.0))
                top = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(top)

    # Remaining stack pairs are half cycles
    for i in range(len(stack) - 1):
        cycles.append((abs(stack[i + 1] - stack[i]), 0.5))

    return cycles


def compute_rainflow_fade_pct(
    soc_frac_trace: Sequence[float],
    xu_f: float,
    xu_beta: float,
    calendar_fade_pct_per_yr: float,
    n_steps: int,
    dt_hours: float = 0.5,
) -> Dict[str, float]:
    """
    Ex-post nonlinear rainflow capacity fade (%) and annualized SoH erosion.
    Because Phi(delta) is normalized to 20% capacity loss (100% -> 80% EoL),
    percentage capacity fade is 20.0 * sum(count * Phi(dod)).
    """
    cycles = rainflow_cycle_counts(soc_frac_trace)
    eol_life_used = sum(cnt * xu_f * (dod ** xu_beta) for dod, cnt in cycles if dod > 1e-6)
    cycle_fade_pct = 20.0 * eol_life_used
    years = (n_steps * dt_hours) / 8760.0
    cal_fade_pct = calendar_fade_pct_per_yr * years
    total_fade_pct = cycle_fade_pct + cal_fade_pct
    ann_factor = 1.0 / max(years, 1e-9)
    return {
        "cycle_fade_pct": cycle_fade_pct,
        "calendar_fade_pct": cal_fade_pct,
        "total_fade_pct": total_fade_pct,
        "annualized_fade_pct_yr": total_fade_pct * ann_factor,
        "eol_life_used_frac": eol_life_used,
    }


# =============================================================================
# 4. MULTI-ASSET PHYSICS ENGINE (BaseAsset Hierarchy)
# =============================================================================


@dataclass
class AssetAction:
    """Unified half-hourly control action across BESS, Electrolyser, and H2-Mn."""

    # Wholesale FPN energy bids/offers (MW, non-negative)
    p_ch_wh: float = 0.0
    p_dis_wh: float = 0.0
    # Balancing Mechanism submitted bids (charge/turn-down) & offers (export) (MW)
    p_bid_bm: float = 0.0
    p_off_bm: float = 0.0
    # EAC contracted MW (locked over 4-hour EFA blocks)
    r_dcl: float = 0.0
    r_dch: float = 0.0
    r_dml: float = 0.0
    r_dmh: float = 0.0
    r_drl: float = 0.0
    r_drh: float = 0.0
    r_qr_pos: float = 0.0
    r_sr_pos: float = 0.0
    # Electrolyser discrete mode: 0=OFF, 1=HOT_STANDBY, 2=ON
    elec_mode: int = 0
    elec_power_mw: float = 0.0
    h2_offtake_kg: float = 0.0
    # Audit Fix #4: Optional planned 4-SP (2-hour) forward wholesale PN profile (MW, export positive)
    # passed into GC0166 MDO/MDB protection calculations so single-SP PNs do not over-lock energy.
    forward_pn_mw: Tuple[float, ...] = ()


class BaseAsset(abc.ABC):
    """Common half-hourly (dt = 0.5h) asset physics interface."""

    dt_hours: float = 0.5

    @abc.abstractmethod
    def reset(self) -> Dict[str, Any]:
        """Reset internal asset state and return initial state dictionary."""

    @abc.abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Return current observable physical state."""

    @abc.abstractmethod
    def get_gc0166_declarations(
        self,
        committed_pn_mw: float,
        eac_action: AssetAction,
        forward_pn_mw: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float]:
        """Return (MDO_mwh >= 0, MDB_mwh <= 0) net of CREV & 4-SP PN protection."""

    @abc.abstractmethod
    def step_physics(
        self,
        p_ch_target: float,
        p_dis_target: float,
        eac_action: AssetAction,
        freq_draw_pu: float,
        elec_mode: int = 0,
        h2_offtake_kg: float = 0.0,
        lchs_eligible: bool = True,
    ) -> Dict[str, float]:
        """
        Execute hard physical state transition enforcing energy/mass conservation
        and mutual exclusion. Returns realized metered power, wear, and diagnostics.
        """


class LiIonBESS(BaseAsset):
    """
    Grid-scale Li-ion BESS (LFP / NMC) physics model:
    - Exact energy conservation & strict zero simultaneous charge/discharge
    - Synchronized J-segment Xu et al. (2018) virtual bucket wear tracking (Audit Fix #5)
    - Metered EAC frequency response delivery (Audit Fix #2), adj4 recovery, and
      multi-SP GC0166 MDO/MDB PN protection (Audit Fix #4)
    """

    def __init__(self, cfg: BESSConfig):
        self.cfg = cfg
        self.c_xu = xu_piecewise_marginal_wear(
            cfg.xu_f, cfg.xu_beta, cfg.replacement_cost_gbp_per_mwh, cfg.eta_d, cfg.n_xu_segments
        )
        self.e_mwh: float = 0.0
        self.e_seg_mwh: np.ndarray = np.zeros(cfg.n_xu_segments, dtype=np.float64)
        self.soc_trace: List[float] = []
        self.total_discharged_mwh: float = 0.0
        self.adj4_recovery_queue: List[float] = []
        self.physics_violations: int = 0
        self.reset()

    def _init_segments_shallow_first(self, usable_mwh: float) -> np.ndarray:
        """Allocate usable energy shallow-first (Segment 0 = cheapest wear) to match Xu MILP."""
        seg_cap = self.cfg.e_usable_mwh / self.cfg.n_xu_segments
        segs = np.zeros(self.cfg.n_xu_segments, dtype=np.float64)
        rem = float(np.clip(usable_mwh, 0.0, self.cfg.e_usable_mwh))
        for j in range(self.cfg.n_xu_segments):
            fill = min(rem, seg_cap)
            segs[j] = fill
            rem -= fill
        return segs

    def reset(self) -> Dict[str, Any]:
        self.e_mwh = self.cfg.soc_init_frac * self.cfg.e_max_mwh
        self.e_seg_mwh = self._init_segments_shallow_first(self.e_mwh - self.cfg.e_min_mwh)
        self.soc_trace = [self.e_mwh / self.cfg.e_max_mwh]
        self.total_discharged_mwh = 0.0
        self.adj4_recovery_queue = [0.0, 0.0, 0.0, 0.0]
        self.physics_violations = 0
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "e_mwh": self.e_mwh,
            "soc_frac": self.e_mwh / self.cfg.e_max_mwh,
            "usable_e_mwh": max(0.0, self.e_mwh - self.cfg.e_min_mwh),
            "e_seg_mwh": self.e_seg_mwh.copy(),
            "pending_adj4_mwh": self.adj4_recovery_queue[0] if self.adj4_recovery_queue else 0.0,
        }

    def required_crev_low_mwh(self, a: AssetAction) -> float:
        """Energy required to sustain Low-frequency response + positive reserves (with buffer)."""
        raw = 0.25 * a.r_dcl + 0.50 * a.r_dml + 1.00 * a.r_drl + 0.50 * a.r_qr_pos + 2.00 * a.r_sr_pos
        return ((1.0 + self.cfg.crev_buffer_gamma) / self.cfg.eta_d) * raw

    def required_crev_high_mwh(self, a: AssetAction) -> float:
        """Headroom required to sustain High-frequency absorption (with buffer)."""
        raw = 0.25 * a.r_dch + 0.50 * a.r_dmh + 1.00 * a.r_drh
        return (1.0 + self.cfg.crev_buffer_gamma) * self.cfg.eta_c * raw

    def get_gc0166_declarations(
        self,
        committed_pn_mw: float,
        eac_action: AssetAction,
        forward_pn_mw: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float]:
        """
        Grid Code GC0166 Maximum Delivery Offer (MDO >= 0) & Maximum Delivery Bid (MDB <= 0).
        Audit Fix #4: Integrates the strategy's planned up-to-4-SP (2-hour) forward PN profile
        to compute exact peak drawdown/charge protection rather than multiplying a single-SP PN
        by a flat 2.0 hours.
        """
        if forward_pn_mw is not None and len(forward_pn_mw) > 0:
            pn_seq = [float(x) for x in forward_pn_mw[:4]]
        else:
            pn_seq = [float(committed_pn_mw)]

        cum_e = 0.0
        pn_protect_export_mwh = 0.0
        pn_protect_import_mwh = 0.0
        for pn in pn_seq:
            if pn >= 0.0:
                cum_e -= (pn * self.dt_hours) / self.cfg.eta_d
            else:
                cum_e += (-pn * self.dt_hours) * self.cfg.eta_c
            pn_protect_export_mwh = max(pn_protect_export_mwh, -cum_e)
            pn_protect_import_mwh = max(pn_protect_import_mwh, cum_e)

        crev_lo = self.required_crev_low_mwh(eac_action)
        crev_hi = self.required_crev_high_mwh(eac_action)

        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * self.e_mwh)
        avail_offer_int = max(0.0, e_after_self - self.cfg.e_min_mwh - crev_lo - pn_protect_export_mwh)
        avail_bid_int = max(0.0, self.cfg.e_high_mwh - e_after_self - crev_hi - pn_protect_import_mwh)

        mdo_mwh = avail_offer_int * self.cfg.eta_d
        mdb_mwh = -(avail_bid_int / self.cfg.eta_c)
        return mdo_mwh, mdb_mwh

    def _evolve_xu_segments(self, de_internal_mwh: float) -> float:
        """
        Audit Fix #5: Evolve the J virtual Xu energy buckets shallow-first (Segment 0 first)
        for both charging (refilling cheapest segment first) and discharging (paying c_xu[j]
        on AC energy discharged from segment j), staying 100% consistent with the Xu MILP.
        """
        seg_cap = self.cfg.e_usable_mwh / self.cfg.n_xu_segments
        if de_internal_mwh >= 0.0:
            rem = de_internal_mwh
            for j in range(self.cfg.n_xu_segments):
                space = max(0.0, seg_cap - self.e_seg_mwh[j])
                add = min(rem, space)
                self.e_seg_mwh[j] += add
                rem -= add
                if rem <= 1e-12:
                    break
            return 0.0

        need = -de_internal_mwh
        cost = 0.0
        for j in range(self.cfg.n_xu_segments):
            avail = max(0.0, self.e_seg_mwh[j])
            draw = min(need, avail)
            self.e_seg_mwh[j] -= draw
            cost += (draw * self.cfg.eta_d) * self.c_xu[j]
            need -= draw
            if need <= 1e-12:
                break
        return cost

    def step_physics(
        self,
        p_ch_target: float,
        p_dis_target: float,
        eac_action: AssetAction,
        freq_draw_pu: float,
        elec_mode: int = 0,
        h2_offtake_kg: float = 0.0,
        lchs_eligible: bool = True,
    ) -> Dict[str, float]:
        dt_h = self.dt_hours
        # Strict mutual exclusion: net out any simultaneous charge/discharge attempt
        if p_ch_target > 1e-6 and p_dis_target > 1e-6:
            self.physics_violations += 1
        net_cmd = p_dis_target - p_ch_target
        p_dis = min(max(net_cmd, 0.0), self.cfg.p_max_mw)
        p_ch = min(max(-net_cmd, 0.0), self.cfg.p_max_mw)

        # Directional EAC response energy draw:
        # Low-frequency dips (freq_draw_pu >= 0) draw ONLY from Low services (DCL/DML/DRL);
        # High-frequency surges (freq_draw_pu < 0) absorb ONLY via High services (DCH/DMH/DRH).
        if freq_draw_pu >= 0.0:
            resp_mw = eac_action.r_dcl + eac_action.r_dml + eac_action.r_drl
        else:
            resp_mw = eac_action.r_dch + eac_action.r_dmh + eac_action.r_drh
        freq_mwh_req = resp_mw * freq_draw_pu  # + = discharge from grid frequency dip

        # Apply self-discharge across total energy and virtual Xu buckets consistently
        e_prev = self.e_mwh
        self.e_seg_mwh *= self.cfg.eta_self
        # Also apply self-discharge to the baseline e_min cushion for exact total-energy conservation
        e_after_self = self.cfg.eta_self * e_prev
        # Keep sum(e_seg_mwh) synced with usable energy above e_min_mwh
        usable_after_self = max(0.0, e_after_self - self.cfg.e_min_mwh)
        seg_sum = float(np.sum(self.e_seg_mwh))
        if seg_sum > usable_after_self + 1e-12:
            self._evolve_xu_segments(-(seg_sum - usable_after_self))
        elif usable_after_self > seg_sum + 1e-12:
            self._evolve_xu_segments(usable_after_self - seg_sum)

        # Clamp deliverable frequency response to hard [e_min, e_high] bounds
        if freq_mwh_req >= 0.0:
            max_freq_mwh = max(0.0, (e_after_self - self.cfg.e_min_mwh) * self.cfg.eta_d)
            freq_mwh_real = min(freq_mwh_req, max_freq_mwh)
            de_freq_int = -(freq_mwh_real / self.cfg.eta_d)
        else:
            max_freq_abs = max(0.0, (self.cfg.e_high_mwh - e_after_self) / self.cfg.eta_c)
            freq_mwh_real = -min(-freq_mwh_req, max_freq_abs)
            de_freq_int = -(freq_mwh_real * self.cfg.eta_c)

        xu_deg_gbp = self._evolve_xu_segments(de_freq_int)
        e_base = float(np.clip(e_after_self + de_freq_int, self.cfg.e_min_mwh, self.cfg.e_high_mwh))

        # Clamp discharge & charge to hard physical energy bounds [e_min, e_high]
        max_dis_mw = max(0.0, (e_base - self.cfg.e_min_mwh) * self.cfg.eta_d / dt_h)
        max_ch_mw = max(0.0, (self.cfg.e_high_mwh - e_base) / (self.cfg.eta_c * dt_h))

        p_dis_real = min(p_dis, max_dis_mw, self.cfg.p_max_mw)
        p_ch_real = min(p_ch, max_ch_mw, self.cfg.p_max_mw)

        de_disp_int = self.cfg.eta_c * p_ch_real * dt_h - (1.0 / self.cfg.eta_d) * p_dis_real * dt_h
        xu_deg_gbp += self._evolve_xu_segments(de_disp_int)
        e_next = float(np.clip(e_base + de_disp_int, self.cfg.e_min_mwh, self.cfg.e_high_mwh))

        # Check CREV breach -> schedule 4-SP (adj4) recovery obligation
        crev_lo = self.required_crev_low_mwh(eac_action)
        crev_breach_mwh = max(0.0, (self.cfg.e_min_mwh + crev_lo) - e_next)
        self.adj4_recovery_queue.pop(0)
        self.adj4_recovery_queue.append(crev_breach_mwh)

        self.e_mwh = e_next
        self.soc_trace.append(self.e_mwh / self.cfg.e_max_mwh)
        self.total_discharged_mwh += p_dis_real * dt_h

        # Audit Fix #2: Include actual delivered frequency response power in metered output
        # so subtracting freq_mwh in GBMarketEnv cancels cleanly (zero spurious imbalance).
        p_net_metered = p_dis_real - p_ch_real + (freq_mwh_real / dt_h) - self.cfg.p_aux_mw
        return {
            "p_ch_real": p_ch_real,
            "p_dis_real": p_dis_real,
            "p_net_metered": p_net_metered,
            "e_prev": e_prev,
            "e_next": e_next,
            "freq_mwh": freq_mwh_real,
            "deg_cost_gbp": xu_deg_gbp,
            "crev_breach_mwh": crev_breach_mwh,
        }


class ElectrolyserAsset(BaseAsset):
    """
    3-Mode (OFF / HOT STANDBY / ON) PEM or Alkaline Electrolyser Physics:
    - Non-convex minimum stable load (gas crossover safety floor)
    - Cold-start thermal/catalyst penalty tracking
    - Concave 3-segment H2 production curve + mechanical compression
    - H2 buffer tank mass conservation + UK LCHS v4 30-minute carbon gate
    """

    def __init__(self, cfg: ElectrolyserConfig):
        self.cfg = cfg
        self.mode: int = 0              # 0=OFF, 1=HOT_STANDBY, 2=ON
        self.h2_tank_kg: float = cfg.h2_tank_init_kg
        self.cold_starts: int = 0
        self.total_h2_prod_kg: float = 0.0
        self.lchs_compliant_h2_kg: float = 0.0
        self.total_elec_mwh: float = 0.0
        self.physics_violations: int = 0
        self.reset()

    def reset(self) -> Dict[str, float]:
        self.mode = 1                   # Start warm in hot standby
        self.h2_tank_kg = self.cfg.h2_tank_init_kg
        self.cold_starts = 0
        self.total_h2_prod_kg = 0.0
        self.lchs_compliant_h2_kg = 0.0
        self.total_elec_mwh = 0.0
        self.physics_violations = 0
        return self.get_state()

    def get_state(self) -> Dict[str, float]:
        return {
            "mode": float(self.mode),
            "h2_tank_kg": self.h2_tank_kg,
            "tank_soc_frac": self.h2_tank_kg / self.cfg.h2_tank_max_kg,
            "cold_starts": float(self.cold_starts),
        }

    def get_gc0166_declarations(
        self,
        committed_pn_mw: float,
        eac_action: AssetAction,
        forward_pn_mw: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float]:
        # Demand asset: can offer demand turn-down (MDO) or turn-up (MDB)
        p_import = max(0.0, -committed_pn_mw)
        p_min = self.cfg.p_min_frac * self.cfg.p_max_mw
        mdo = max(0.0, p_import - p_min) * 0.5
        mdb = -max(0.0, self.cfg.p_max_mw - p_import) * 0.5
        return mdo, mdb

    def h2_production_kg(self, p_stack_mw: float) -> float:
        """Evaluate 3-segment concave H2 production curve (kg per 30-min SP)."""
        p_min = self.cfg.p_min_frac * self.cfg.p_max_mw
        if p_stack_mw < p_min - 1e-6:
            return 0.0
        h_rate = p_min * self.cfg.h2_yield_at_pmin_kg_per_mwh
        rem = max(0.0, p_stack_mw - p_min)
        for w_frac, alpha in zip(self.cfg.seg_widths_frac, self.cfg.seg_marginal_yields_kg_per_mwh):
            w_mw = w_frac * self.cfg.p_max_mw
            take = min(rem, w_mw)
            h_rate += take * alpha
            rem -= take
        return h_rate * self.dt_hours

    def step_physics(
        self,
        p_ch_target: float,
        p_dis_target: float,
        eac_action: AssetAction,
        freq_draw_pu: float,
        elec_mode: int = 0,
        h2_offtake_kg: float = 0.0,
        lchs_eligible: bool = True,
    ) -> Dict[str, float]:
        dt_h = self.dt_hours
        p_min = self.cfg.p_min_frac * self.cfg.p_max_mw
        p_sb = self.cfg.p_standby_frac * self.cfg.p_max_mw

        # Enforce LCHS v4 gate if strict compliance required
        mode_real = int(elec_mode)
        if mode_real == 2 and self.cfg.enforce_lchs_v4 and not lchs_eligible:
            mode_real = 1  # Drop to hot standby to avoid failing LCHS audit

        # Cold-start check: OFF (0) -> ON (2) incurs cold-start penalty
        cold_start_triggered = 1 if (self.mode == 0 and mode_real == 2) else 0
        self.cold_starts += cold_start_triggered

        if mode_real == 0:
            p_stack = 0.0
            h2_prod = 0.0
        elif mode_real == 1:
            p_stack = p_sb
            h2_prod = 0.0
        else:
            p_stack = float(np.clip(p_ch_target, p_min, self.cfg.p_max_mw))
            h2_prod = self.h2_production_kg(p_stack)

        # Tank mass balance clamp
        offtake_real = min(max(0.0, h2_offtake_kg), self.h2_tank_kg + h2_prod)
        tank_next = self.h2_tank_kg + h2_prod - offtake_real
        if tank_next > self.cfg.h2_tank_max_kg + 1e-6:
            # Trim production if tank is full
            overflow = tank_next - self.cfg.h2_tank_max_kg
            h2_prod = max(0.0, h2_prod - overflow)
            tank_next = self.cfg.h2_tank_max_kg

        # Compression power (MW)
        p_comp = (self.cfg.compression_kwh_per_kg / 1000.0) * (h2_prod / dt_h)
        p_total_import = p_stack + p_comp

        self.mode = mode_real
        self.h2_tank_kg = tank_next
        self.total_h2_prod_kg += h2_prod
        if lchs_eligible:
            self.lchs_compliant_h2_kg += h2_prod
        self.total_elec_mwh += p_total_import * dt_h

        deg_and_start_gbp = (
            cold_start_triggered * self.cfg.cold_start_cost_gbp
            + p_stack * dt_h * self.cfg.stack_wear_gbp_per_mwh
            + h2_prod * self.cfg.water_consumables_gbp_per_kg
        )

        return {
            "p_ch_real": p_total_import,
            "p_dis_real": 0.0,
            "p_net_metered": -p_total_import,
            "h2_prod_kg": h2_prod,
            "h2_offtake_kg": offtake_real,
            "h2_tank_next_kg": tank_next,
            "cold_start": float(cold_start_triggered),
            "lchs_compliant": float(lchs_eligible),
            "deg_cost_gbp": deg_and_start_gbp,
        }


class H2MnFlowBattery(BaseAsset):
    """
    Hydrogen-Manganese (H2-Mn) Hybrid Redox Flow Battery (Certain Energy / RFC Power):
    - Decoupled P_max (MW) and E_max = D * P_max (MWh)
    - Hydraulic pumping parasitics p_pump = p_sb + kappa_pump * (p_ch + p_dis)
    - Minimal electrolyte capacity fade (£1-3/MWh stack/membrane provision)
    - Ofgem LDES Window 2 Cap-and-Floor annual post-processor (30% cap upside retention)
    """

    def __init__(self, cfg: H2MnFlowConfig):
        self.cfg = cfg
        self.e_mwh: float = 0.0
        self.soc_trace: List[float] = []
        self.total_discharged_mwh: float = 0.0
        self.physics_violations: int = 0
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.e_mwh = self.cfg.soc_init_frac * self.cfg.e_max_mwh
        self.soc_trace = [self.e_mwh / self.cfg.e_max_mwh]
        self.total_discharged_mwh = 0.0
        self.physics_violations = 0
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "e_mwh": self.e_mwh,
            "soc_frac": self.e_mwh / self.cfg.e_max_mwh,
            "usable_e_mwh": max(0.0, self.e_mwh - self.cfg.e_min_mwh),
        }

    def get_gc0166_declarations(
        self,
        committed_pn_mw: float,
        eac_action: AssetAction,
        forward_pn_mw: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float]:
        """Audit Fix #4: Multi-SP forward PN protection for H2-Mn flow storage."""
        if forward_pn_mw is not None and len(forward_pn_mw) > 0:
            pn_seq = [float(x) for x in forward_pn_mw[:4]]
        else:
            pn_seq = [float(committed_pn_mw)]
        cum_e = 0.0
        pn_exp = 0.0
        pn_imp = 0.0
        for pn in pn_seq:
            if pn >= 0.0:
                cum_e -= (pn * self.dt_hours) / self.cfg.eta_d
            else:
                cum_e += (-pn * self.dt_hours) * self.cfg.eta_c
            pn_exp = max(pn_exp, -cum_e)
            pn_imp = max(pn_imp, cum_e)
        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * self.e_mwh)
        mdo = max(0.0, e_after_self - self.cfg.e_min_mwh - pn_exp) * self.cfg.eta_d
        mdb = -max(0.0, self.cfg.e_high_mwh - e_after_self - pn_imp) / self.cfg.eta_c
        return mdo, mdb

    def step_physics(
        self,
        p_ch_target: float,
        p_dis_target: float,
        eac_action: AssetAction,
        freq_draw_pu: float,
        elec_mode: int = 0,
        h2_offtake_kg: float = 0.0,
        lchs_eligible: bool = True,
    ) -> Dict[str, float]:
        dt_h = self.dt_hours
        if p_ch_target > 1e-6 and p_dis_target > 1e-6:
            self.physics_violations += 1
        net_cmd = p_dis_target - p_ch_target
        p_dis = min(max(net_cmd, 0.0), self.cfg.p_max_mw)
        p_ch = min(max(-net_cmd, 0.0), self.cfg.p_max_mw)

        e_prev = self.e_mwh
        e_base = self.cfg.eta_self * e_prev

        max_dis_mw = max(0.0, (e_base - self.cfg.e_min_mwh) * self.cfg.eta_d / dt_h)
        max_ch_mw = max(0.0, (self.cfg.e_high_mwh - e_base) / (self.cfg.eta_c * dt_h))

        p_dis_real = min(p_dis, max_dis_mw, self.cfg.p_max_mw)
        p_ch_real = min(p_ch, max_ch_mw, self.cfg.p_max_mw)

        e_next = float(
            np.clip(
                e_base + self.cfg.eta_c * p_ch_real * dt_h - (1.0 / self.cfg.eta_d) * p_dis_real * dt_h,
                self.cfg.e_min_mwh,
                self.cfg.e_high_mwh,
            )
        )
        p_pump = self.cfg.p_standby_mw + self.cfg.kappa_pump * (p_ch_real + p_dis_real)
        p_net_metered = p_dis_real - p_ch_real - p_pump

        self.e_mwh = e_next
        self.soc_trace.append(self.e_mwh / self.cfg.e_max_mwh)
        self.total_discharged_mwh += p_dis_real * dt_h

        deg_gbp = (p_dis_real + p_ch_real) * dt_h * 0.5 * self.cfg.stack_wear_gbp_per_mwh
        return {
            "p_ch_real": p_ch_real,
            "p_dis_real": p_dis_real,
            "p_pump_mw": p_pump,
            "p_net_metered": p_net_metered,
            "e_prev": e_prev,
            "e_next": e_next,
            "deg_cost_gbp": deg_gbp,
        }

    def apply_ldes_cap_and_floor(
        self, annual_merchant_rev_per_mw: float, realized_availability: float = 0.98
    ) -> Dict[str, float]:
        """
        Clifford Chance / Ofgem July 2026 LDES Cap-and-Floor Window 2 settlement rule:
        - R < F and Avail >= MAT -> topped up to Floor F
        - F <= R <= C           -> keep merchant revenue R
        - R > C                 -> C + 0.30 * (R - C) (30% upside retention)
        """
        F = self.cfg.ldes_floor_gbp_per_mw_yr
        C = self.cfg.ldes_soft_cap_gbp_per_mw_yr
        if annual_merchant_rev_per_mw < F and realized_availability >= self.cfg.ldes_min_availability:
            settled = F
            regime = "FLOOR_TOPUP"
        elif annual_merchant_rev_per_mw <= C:
            settled = annual_merchant_rev_per_mw
            regime = "MERCHANT_BAND"
        else:
            settled = C + self.cfg.ldes_cap_retention_frac * (annual_merchant_rev_per_mw - C)
            regime = "SOFT_CAP_SHARE"
        return {
            "merchant_gbp_per_mw_yr": annual_merchant_rev_per_mw,
            "settled_gbp_per_mw_yr": settled,
            "ldes_adjustment_gbp_per_mw_yr": settled - annual_merchant_rev_per_mw,
            "regime": regime,
        }


# =============================================================================
# 5. LAYER 2 ONLINE CAUSAL GB MARKET SETTLEMENT KERNEL & SAFE GYMNASIUM ENV
# =============================================================================


@dataclass
class StepSettlement:
    """Detailed per-Settlement-Period cashflow and physical audit record."""

    t: int
    wholesale_gbp: float
    bm_gbp: float
    eac_gbp: float
    h2_lcha_gbp: float
    imbalance_gbp: float
    levies_gbp: float
    deg_gbp: float
    net_profit_gbp: float
    bm_skipped: bool
    p_net_metered: float
    soc_or_tank: float


class GBMarketEnv:
    """
    Layer 2 Online Causal GB Market & Settlement Simulator.
    Evaluates any BaseAsset under identical Common Random Numbers (CRN),
    enforcing EAC Day-1 non-splitting, GC0166 MDO/MDB, SBC regimes, stochastic
    BM skips, single System Imbalance Price cashout, and RNP/TNUoS/levies.
    """

    def __init__(
        self,
        asset: BaseAsset,
        location: LocationConfig,
        scenario: MarketScenario,
        realize_bm_skips: bool = True,
    ):
        self.asset = asset
        self.location = location
        self.scenario = scenario
        self.realize_bm_skips = realize_bm_skips
        self.t: int = 0
        self.active_efa_block: int = -1
        self.locked_eac: AssetAction = AssetAction()
        self.records: List[StepSettlement] = []

    def reset(self) -> Dict[str, float]:
        self.t = 0
        self.active_efa_block = -1
        self.locked_eac = AssetAction()
        self.records = []
        return self.asset.reset()

    def get_causal_view(self, oracle: bool = False) -> CausalMarketView:
        return CausalMarketView(self.scenario, tau=self.t, oracle=oracle)

    def _effective_bm_acceptance(self, t: int, is_bid: bool) -> float:
        """Compute realized BM acceptance probability incorporating skip rate & SBC regime."""
        if not self.realize_bm_skips:
            return 1.0
        base_acc = 1.0 - self.location.base_bm_skip_rate
        constrained = bool(self.scenario.boundary_constrained[t])
        if not constrained or self.location.active_boundary == BoundaryZone.NONE:
            return base_acc

        # Behind active B4/B6/EC5 export constraint: export offers blocked; bids subject to SBC regime
        if not is_bid:
            return 0.05  # Rarely offered up behind export constraint
        sbc = self.location.sbc_regime
        if sbc == SBCRegime.OPT_3A:
            return 0.15  # Non-storage dispatched first for both export bids & charging
        if sbc == SBCRegime.OPT_3AA_MAX:
            return 0.45  # Targeted charging only when non-RRT
        if sbc == SBCRegime.OPT_3AA:
            return 0.65  # Retain storage charging behind constraint
        return max(base_acc, 0.55)  # Baseline

    def step(self, action: AssetAction) -> Tuple[Dict[str, float], float, bool, StepSettlement]:
        t = self.t
        sc = self.scenario
        dt_h = self.asset.dt_hours

        # 1. Lock EAC commitments at the start of each 4-hour EFA block & enforce Day-1 non-splitting
        efa_id = int(sc.efa_block_id[t])
        if efa_id != self.active_efa_block:
            self.active_efa_block = efa_id
            resp_sum = (
                action.r_dcl + action.r_dch + action.r_dml + action.r_dmh + action.r_drl + action.r_drh
            )
            resv_sum = action.r_qr_pos + action.r_sr_pos
            if resp_sum > 1e-6 and resv_sum > 1e-6:
                # Day-1 splitting across Response AND Reserve prohibited -> prioritize larger
                if resp_sum >= resv_sum:
                    action = dataclasses.replace(action, r_qr_pos=0.0, r_sr_pos=0.0)
                else:
                    action = dataclasses.replace(
                        action, r_dcl=0.0, r_dch=0.0, r_dml=0.0, r_dmh=0.0, r_drl=0.0, r_drh=0.0
                    )
            self.locked_eac = action
        eac = self.locked_eac

        # 2. GC0166 MDO / MDB declarations & stochastic BM skip realization
        fpn_mw = action.p_dis_wh - action.p_ch_wh
        mdo_mwh, mdb_mwh = self.asset.get_gc0166_declarations(
            fpn_mw, eac, forward_pn_mw=action.forward_pn_mw or None
        )

        # Enforce physical GC0166 MEL/MIL inverter headroom bounds on BM acceptance
        if isinstance(self.asset, (LiIonBESS, H2MnFlowBattery)):
            mel_headroom_mw = max(0.0, self.asset.cfg.p_max_mw - fpn_mw)
            mil_headroom_mw = max(0.0, self.asset.cfg.p_max_mw + fpn_mw)
        else:
            mel_headroom_mw = float("inf")
            mil_headroom_mw = float("inf")

        bm_bid_sub = min(max(0.0, action.p_bid_bm), sc.curtailment_cap_mw[t], abs(mdb_mwh) / dt_h, mil_headroom_mw)
        bm_off_sub = min(max(0.0, action.p_off_bm), mdo_mwh / dt_h, mel_headroom_mw)

        # Option B+: Strictly one-sided locational BM direction per Settlement Period.
        # Behind an active export constraint (B4/B6/EC5) -> Bid-only; otherwise -> realized NIV sign.
        constrained_now = bool(sc.boundary_constrained[t]) and (self.location.active_boundary != BoundaryZone.NONE)
        if constrained_now:
            bid_side_open = True
            offer_side_open = False
        elif sc.niv_is_short is not None:
            offer_side_open = bool(sc.niv_is_short[t])
            bid_side_open = not offer_side_open
        else:
            # Fallback for external scenarios omitting niv_is_short: infer direction from SIP vs DA
            offer_side_open = bool(sc.sip_price[t] >= sc.da_price[t])
            bid_side_open = not offer_side_open

        bm_skipped = False
        bm_bid_acc = 0.0
        bm_off_acc = 0.0
        u_draw = float(sc.bm_skip_uniform[t])

        if bid_side_open and bm_bid_sub > 1e-6:
            p_acc = self._effective_bm_acceptance(t, is_bid=True)
            if u_draw < p_acc:
                bm_bid_acc = bm_bid_sub
            else:
                bm_skipped = True
        if offer_side_open and bm_off_sub > 1e-6:
            p_acc = self._effective_bm_acceptance(t, is_bid=False)
            if u_draw < p_acc:
                bm_off_acc = bm_off_sub
            else:
                bm_skipped = True

        # 3. Physical asset dispatch execution
        # Preserve simultaneous wholesale buy+sell violation check; otherwise net valid FPN + BOA
        # (e.g. turning down a wholesale charge FPN via a BM Offer is a normal GB physical instruction).
        if action.p_ch_wh > 1e-6 and action.p_dis_wh > 1e-6:
            p_ch_target = action.p_ch_wh + bm_bid_acc
            p_dis_target = action.p_dis_wh + bm_off_acc
        else:
            net_target = (action.p_dis_wh + bm_off_acc) - (action.p_ch_wh + bm_bid_acc)
            p_ch_target = max(0.0, -net_target)
            p_dis_target = max(0.0, net_target)

        # LCHS v4 eligibility for electrolysers: grid CI <= 43.6 g/kWh OR Annex B curtailment BOA
        if isinstance(self.asset, ElectrolyserAsset):
            lchs_ok = (sc.grid_ci_g_per_kwh[t] <= self.asset.cfg.lchs_ci_limit_g_per_kwh) or (
                bool(sc.boundary_constrained[t]) and bm_bid_acc > 1e-6
            )
            p_ch_target = action.elec_power_mw if action.elec_mode == 2 else 0.0
            phys = self.asset.step_physics(
                p_ch_target=p_ch_target,
                p_dis_target=0.0,
                eac_action=eac,
                freq_draw_pu=float(sc.freq_energy_draw_pu[t]),
                elec_mode=action.elec_mode,
                h2_offtake_kg=action.h2_offtake_kg,
                lchs_eligible=lchs_ok,
            )
        else:
            phys = self.asset.step_physics(
                p_ch_target=p_ch_target,
                p_dis_target=p_dis_target,
                eac_action=eac,
                freq_draw_pu=float(sc.freq_energy_draw_pu[t]),
            )

        # 4. Financial Settlement (Wholesale, BM, EAC, H2/LCHA, Imbalance, Levies, Wear)
        if isinstance(self.asset, ElectrolyserAsset):
            # Final demand asset: contract planned import (stack + compression) across DA + accepted BM curtailment
            p_min_el = self.asset.cfg.p_min_frac * self.asset.cfg.p_max_mw
            p_sb_el = self.asset.cfg.p_standby_frac * self.asset.cfg.p_max_mw
            if int(action.elec_mode) == 0:
                p_plan_import = 0.0
            elif int(action.elec_mode) == 1:
                p_plan_import = p_sb_el
            else:
                p_stack_plan = float(np.clip(action.elec_power_mw, p_min_el, self.asset.cfg.p_max_mw))
                h2_plan_kg = self.asset.h2_production_kg(p_stack_plan)
                p_comp_plan = (self.asset.cfg.compression_kwh_per_kg / 1000.0) * (h2_plan_kg / dt_h)
                p_plan_import = p_stack_plan + p_comp_plan

            plan_mwh = p_plan_import * dt_h
            bm_mwh = min(plan_mwh, bm_bid_acc * dt_h)
            wh_mwh = plan_mwh - bm_mwh
            wholesale_gbp = -wh_mwh * sc.da_price[t]
            bm_gbp = -bm_mwh * sc.bm_bid_price[t] if bm_mwh > 0.0 else 0.0

            # Settle any deviation between realized metered draw and contracted FPN at single SIP
            # (e.g., LCHS v4 override dropping ON -> HOT_STANDBY or H2 tank overflow trimming)
            net_imb_mwh = (phys["p_net_metered"] - (-p_plan_import)) * dt_h
            imbalance_gbp = net_imb_mwh * sc.sip_price[t] if abs(net_imb_mwh) > 1e-6 else 0.0

            elec_mwh = phys["p_ch_real"] * dt_h
            levy_rate = (
                self.asset.cfg.exempt_levy_gbp_per_mwh
                if self.location.bics_eii_exempt
                else self.asset.cfg.gross_levy_gbp_per_mwh
            )
            levies_gbp = -elec_mwh * levy_rate
            h2_lcha_gbp = phys["h2_prod_kg"] * self.asset.cfg.lcha_strike_gbp_per_kg
        else:
            # Audit Fix #3: For H2-Mn flow storage, contract expected dynamic pumping parasitics
            # inside wholesale FPN procurement so active flow dispatch incurs zero phantom imbalance.
            if isinstance(self.asset, H2MnFlowBattery):
                p_pump_dyn_exp = self.asset.cfg.kappa_pump * (p_ch_target + p_dis_target)
                p_aux_contracted = self.asset.cfg.p_standby_mw + p_pump_dyn_exp
                wholesale_gbp = ((action.p_dis_wh - action.p_ch_wh) - p_pump_dyn_exp) * dt_h * sc.da_price[t]
            else:
                p_aux_contracted = self.asset.cfg.p_aux_mw
                wholesale_gbp = (action.p_dis_wh - action.p_ch_wh) * dt_h * sc.da_price[t]

            bm_gbp = (bm_off_acc * sc.bm_offer_price[t] - bm_bid_acc * sc.bm_bid_price[t]) * dt_h
            h2_lcha_gbp = 0.0

            # Contracted net position (FPN + accepted BOAs - contracted auxiliary/pumping load)
            p_contracted = (action.p_dis_wh - action.p_ch_wh) + (bm_off_acc - bm_bid_acc) - p_aux_contracted
            imb_mwh = (phys["p_net_metered"] - p_contracted) * dt_h
            # Audit Fix #2: freq_mwh is now inside p_net_metered, so subtracting it isolates true dispatch error
            freq_mwh = phys.get("freq_mwh", 0.0)
            net_imb_mwh = imb_mwh - freq_mwh
            # Single System Imbalance Price (SBP = SSP): negative imb_mwh (short) pays SIP
            imbalance_gbp = net_imb_mwh * sc.sip_price[t] if abs(net_imb_mwh) > 1e-6 else 0.0

            # Storage levies: BSUoS & RO/FIT/CfD/CCL exempt; pays AAHEDC (~£0.42/MWh) + DUoS if dist
            imp_mwh = phys["p_ch_real"] * dt_h
            aahedc = 0.42
            duos = self.location.duos_import_gbp_per_mwh if self.location.connection_voltage == "distribution" else 0.0
            # Prorate annual Wider Generation TNUoS (credit if negative!)
            tnuos_step = (
                self.location.wider_gen_tnuos_gbp_per_mw_yr * self.asset.cfg.p_max_mw * (dt_h / 8760.0)
                if self.location.connection_voltage == "transmission"
                else 0.0
            )
            levies_gbp = -(imp_mwh * (aahedc + duos) + tnuos_step)

        # EAC availability settlement (£/MW/h * dt_h)
        eac_gbp = dt_h * (
            eac.r_dcl * sc.eac_dcl[t]
            + eac.r_dch * sc.eac_dch[t]
            + eac.r_dml * sc.eac_dml[t]
            + eac.r_dmh * sc.eac_dmh[t]
            + eac.r_drl * sc.eac_drl[t]
            + eac.r_drh * sc.eac_drh[t]
            + eac.r_qr_pos * sc.eac_qr_pos[t]
            + eac.r_sr_pos * sc.eac_sr_pos[t]
        )

        deg_gbp = -phys["deg_cost_gbp"]
        net_profit = wholesale_gbp + bm_gbp + eac_gbp + h2_lcha_gbp + imbalance_gbp + levies_gbp + deg_gbp

        soc_or_tank = (
            self.asset.h2_tank_kg / self.asset.cfg.h2_tank_max_kg
            if isinstance(self.asset, ElectrolyserAsset)
            else self.asset.e_mwh / self.asset.cfg.e_max_mwh
        )
        rec = StepSettlement(
            t=t,
            wholesale_gbp=wholesale_gbp,
            bm_gbp=bm_gbp,
            eac_gbp=eac_gbp,
            h2_lcha_gbp=h2_lcha_gbp,
            imbalance_gbp=imbalance_gbp,
            levies_gbp=levies_gbp,
            deg_gbp=deg_gbp,
            net_profit_gbp=net_profit,
            bm_skipped=bm_skipped,
            p_net_metered=phys["p_net_metered"],
            soc_or_tank=soc_or_tank,
        )
        self.records.append(rec)

        self.t += 1
        done = self.t >= sc.n_steps
        return self.asset.get_state(), net_profit, done, rec


_GymBase = gym.Env if HAS_GYMNASIUM else _FallbackEnv


class SafeBESSGymEnv(_GymBase):  # type: ignore[misc]
    """
    Safe RL Gymnasium Wrapper for MaskablePPO / SAC on CPU (Section 5.2):
    - Compact 18-dimensional float32 observation vector (SoC, cyclical time,
      forward horizon P10/P50/P90 price summaries, congestion, trailing skip rate).
    - Discrete action space: 9 power tiers (-100%..+100%) x 3 EAC tiers (0%, 25%, 50%) = 27 actions.
    - Hard Safety Layer: `action_masks()` dynamically prunes every action violating
      SoC, CREV, or headroom limits -> guarantees 0 hard physics violations.
    """

    POWER_TIERS = np.array([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    EAC_TIERS = np.array([0.0, 0.25, 0.50])  # Symmetric DCL+DCH fraction of P_max

    def __init__(self, bess_cfg: BESSConfig, location: LocationConfig, scenario: MarketScenario):
        super().__init__()
        self.bess_cfg = bess_cfg
        self.location = location
        self.scenario = scenario
        self.market_env = GBMarketEnv(LiIonBESS(bess_cfg), location, scenario)
        self.n_actions = len(self.POWER_TIERS) * len(self.EAC_TIERS)
        if HAS_GYMNASIUM:
            self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(18,), dtype=np.float32)
            self.action_space = spaces.Discrete(self.n_actions)

    def _decode_action(self, action_idx: int) -> Tuple[float, float]:
        p_idx = action_idx // len(self.EAC_TIERS)
        e_idx = action_idx % len(self.EAC_TIERS)
        return float(self.POWER_TIERS[p_idx]), float(self.EAC_TIERS[e_idx])

    def action_masks(self) -> np.ndarray:
        """
        Exact hard safety mask for MaskablePPO (sb3-contrib).
        Audit Fix #7: Checks inverter headroom and CREV protection against
        `market_env.locked_eac` whenever operating mid-EFA block, preventing
        mid-block inverter over-commitment (> P_max) and restricting mid-block
        choices to the active locked EAC tier.
        """
        mask = np.zeros(self.n_actions, dtype=bool)
        bess = self.market_env.asset
        assert isinstance(bess, LiIonBESS)
        cfg = self.bess_cfg
        dt_h = bess.dt_hours
        e_cur = bess.e_mwh

        t = min(self.market_env.t, self.scenario.n_steps - 1)
        efa_id = int(self.scenario.efa_block_id[t])
        is_new_block = efa_id != self.market_env.active_efa_block
        locked = self.market_env.locked_eac

        if not is_new_block:
            r_low_locked = locked.r_dcl + locked.r_dml + locked.r_drl + locked.r_qr_pos + locked.r_sr_pos
            r_high_locked = locked.r_dch + locked.r_dmh + locked.r_drh
            crev_lo_locked = bess.required_crev_low_mwh(locked)
            crev_hi_locked = bess.required_crev_high_mwh(locked)
            locked_dcl = locked.r_dcl

        for idx in range(self.n_actions):
            p_frac, eac_frac = self._decode_action(idx)
            r_cand = min(eac_frac * cfg.p_max_mw, cfg.dfr_unit_cap_mw)
            p_mw = p_frac * cfg.p_max_mw

            if is_new_block:
                r_low = r_cand
                r_high = r_cand
                crev_lo = ((1.0 + cfg.crev_buffer_gamma) / cfg.eta_d) * (0.25 * r_cand)
                crev_hi = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c * (0.25 * r_cand)
            else:
                # Mid-EFA block: enforce headroom & CREV against locked_eac and match active EAC tier
                if abs(r_cand - locked_dcl) > 1e-6:
                    continue
                r_low = r_low_locked
                r_high = r_high_locked
                crev_lo = crev_lo_locked
                crev_hi = crev_hi_locked

            # Directional inverter headroom check (guarantees |p_mw| + r_active <= P_max)
            if p_mw > 0.0 and (p_mw + r_low > cfg.p_max_mw + 1e-6):
                continue
            if p_mw < 0.0 and ((-p_mw) + r_high > cfg.p_max_mw + 1e-6):
                continue

            if p_mw >= 0.0:
                e_next = cfg.eta_self * e_cur - (p_mw * dt_h) / cfg.eta_d
            else:
                e_next = cfg.eta_self * e_cur + (-p_mw * dt_h) * cfg.eta_c

            if (e_next >= cfg.e_min_mwh + crev_lo - 1e-6) and (e_next <= cfg.e_high_mwh - crev_hi + 1e-6):
                mask[idx] = True

        # Recovery fallback if a frequency excursion temporarily nudged SoC inside CREV buffer:
        # select the headroom-legal action moving e_next closest to the safe CREV interior.
        if not np.any(mask):
            best_idx = 4 * len(self.EAC_TIERS) + 0
            best_dist = float("inf")
            for idx in range(self.n_actions):
                p_frac, eac_frac = self._decode_action(idx)
                r_cand = min(eac_frac * cfg.p_max_mw, cfg.dfr_unit_cap_mw)
                p_mw = p_frac * cfg.p_max_mw
                if not is_new_block:
                    if abs(r_cand - locked_dcl) > 1e-6:
                        continue
                    r_low, r_high = r_low_locked, r_high_locked
                    c_lo, c_hi = crev_lo_locked, crev_hi_locked
                else:
                    r_low = r_high = r_cand
                    c_lo = ((1.0 + cfg.crev_buffer_gamma) / cfg.eta_d) * (0.25 * r_cand)
                    c_hi = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c * (0.25 * r_cand)
                if (p_mw > 0.0 and p_mw + r_low > cfg.p_max_mw + 1e-6) or (
                    p_mw < 0.0 and (-p_mw) + r_high > cfg.p_max_mw + 1e-6
                ):
                    continue
                e_next = cfg.eta_self * e_cur - (p_mw * dt_h) / cfg.eta_d if p_mw >= 0.0 else cfg.eta_self * e_cur + (-p_mw * dt_h) * cfg.eta_c
                dist = max(0.0, (cfg.e_min_mwh + c_lo) - e_next) + max(0.0, e_next - (cfg.e_high_mwh - c_hi))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            mask[best_idx] = True
        return mask

    def _build_obs(self) -> np.ndarray:
        t = min(self.market_env.t, self.scenario.n_steps - 1)
        view = CausalMarketView(self.scenario, tau=t, oracle=False)
        fc = view.get_forecast_window(48)
        da = fc["da_price"]

        def _bucket(arr: np.ndarray, a: int, b: int) -> Tuple[float, float]:
            sl = arr[a : min(b, len(arr))]
            if len(sl) == 0:
                return 0.0, 0.0
            return float(np.mean(sl) / 100.0), float(np.std(sl) / 100.0)

        b1_m, _ = _bucket(da, 0, 2)
        b2_m, b2_s = _bucket(da, 2, 8)
        b3_m, b3_s = _bucket(da, 8, 24)
        b4_m, b4_s = _bucket(da, 24, 48)

        sp = float(self.scenario.settlement_period[t])
        ang_d = 2.0 * math.pi * sp / 48.0
        bess = self.market_env.asset
        assert isinstance(bess, LiIonBESS)
        obs = np.array([
            bess.e_mwh / self.bess_cfg.e_max_mwh,
            math.sin(ang_d),
            math.cos(ang_d),
            da[0] / 100.0,
            b1_m,
            b2_m, b2_s,
            b3_m, b3_s,
            b4_m, b4_s,
            float(np.percentile(da, 10)) / 100.0,
            float(np.percentile(da, 50)) / 100.0,
            float(np.percentile(da, 90)) / 100.0,
            float(fc["eac_dcl"][0]) / 10.0,
            float(fc["eac_dch"][0]) / 10.0,
            float(fc["boundary_constrained"][0]),
            self.location.base_bm_skip_rate,
        ], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        self.market_env.reset()
        return self._build_obs(), {"action_mask": self.action_masks()}

    def step(self, action_idx: int):
        # Closed-form safety projection fallback if an unmasked agent picks an invalid action
        mask = self.action_masks()
        if not mask[action_idx]:
            action_idx = int(np.where(mask)[0][0])  # First guaranteed-safe masked action
        p_frac, eac_frac = self._decode_action(int(action_idx))
        r_eac = min(eac_frac * self.bess_cfg.p_max_mw, self.bess_cfg.dfr_unit_cap_mw)
        p_mw = p_frac * self.bess_cfg.p_max_mw

        act = AssetAction(
            p_ch_wh=max(0.0, -p_mw),
            p_dis_wh=max(0.0, p_mw),
            r_dcl=r_eac,
            r_dch=r_eac,
            forward_pn_mw=(p_mw,),
        )
        _, reward, done, rec = self.market_env.step(act)
        obs = self._build_obs()
        info = {"settlement": rec, "action_mask": self.action_masks() if not done else mask}
        return obs, float(reward), done, False, info


# =============================================================================
# 6. DIRECT SPARSE CSC HIGHS OPTIMIZATION KERNELS (scipy.optimize.milp)
# =============================================================================


def solve_bess_selective_binary_milp(
    cfg: BESSConfig,
    fc: Dict[str, np.ndarray],
    e_init_mwh: float,
    alpha_bm_acc: float = 1.0,
    terminal_value_gbp_per_mwh: float = 45.0,
    dt_hours: float = 0.5,
    enable_eac: bool = True,
    enable_bm: bool = True,
    selective_binary: bool = True,
    full_binary: bool = False,
    time_limit_s: float = 5.0,
    e_init_seg: Optional[np.ndarray] = None,
    mip_rel_gap: float = 2e-3,
    node_limit: Optional[int] = 10_000,
    straddle_dampen_rate: float = 0.25,
    locked_eac_block0: Optional[AssetAction] = None,
) -> Dict[str, Any]:
    """
    Direct Sparse CSC HiGHS Selective-Binary MILP for Li-Ion BESS (Option B+).

    Features:
    - Option B+ Probabilistic BM Modeling: uses continuous causal `p_short_bm`
      weights (alpha_off = alpha * p_short, alpha_bid = alpha * (1 - p_short))
      paired with 2T purely linear GC0166 single-sided physical deliverability
      envelopes (Short-World >= E_min+CREV, Long-World <= E_max-CREV) and smooth
      sqrt(t) future (t >= 1) straddle dampening (leaving t = 0 100% untouched).
    - Places mutual-exclusion binaries u_t in {0, 1} ONLY on negative-price steps
      (unless `full_binary=True` or `selective_binary=False` for pure LP testing).
    - Embeds J-segment Xu et al. (2018) piecewise-linear DoD marginal wear.
    - Supports `locked_eac_block0` for mid-EFA-block re-solves after BM fills.
    """
    t_build_start = time.perf_counter()
    T = len(fc["da_price"])
    J = cfg.n_xu_segments
    P = cfg.p_max_mw
    E_use = cfg.e_usable_mwh
    seg_cap = E_use / J
    c_xu = xu_piecewise_marginal_wear(
        cfg.xu_f, cfg.xu_beta, cfg.replacement_cost_gbp_per_mwh, cfg.eta_d, J
    )
    efa_ids = fc["efa_block_id"]
    unique_blocks, efa_inv = np.unique(efa_ids, return_inverse=True)
    B = len(unique_blocks)

    da = fc["da_price"]
    bm_bid = fc["bm_bid_price"]
    bm_off = fc["bm_offer_price"]
    bm_cap = fc["curtailment_cap_mw"]
    bm_con = fc["boundary_constrained"].astype(bool)
    bm_active = enable_bm and (alpha_bm_acc > 1e-9)

    # Option B+: Mutually exclusive Short/Long BM acceptance probabilities
    if "p_short_bm" in fc:
        p_short = np.clip(np.asarray(fc["p_short_bm"], dtype=np.float64), 0.0, 1.0)
    else:
        p_short = np.full(T, 0.5, dtype=np.float64)
    p_short = np.where(bm_con, 0.0, p_short)
    p_long = 1.0 - p_short
    alpha_off = (alpha_bm_acc * p_short) if bm_active else np.zeros(T, dtype=np.float64)
    alpha_bid = (alpha_bm_acc * p_long) if bm_active else np.zeros(T, dtype=np.float64)

    # Selective-Binary placement strictly on negative wholesale DA timesteps (~5-9 per 96 steps).
    # Positive DA never permits simultaneous wholesale charge/discharge, Option B+ linear GC0166
    # envelopes prevent empty/full tank cheating, and excluding positive-DA/negative-BM-bid steps
    # eliminates the 40-binary u_t=0.5 integrality gap that stalled HiGHS branch-and-bound.
    if full_binary:
        neg_steps = np.arange(T, dtype=np.int32)
    elif selective_binary:
        neg_steps = np.where(da < 0.0)[0].astype(np.int32)
    else:
        neg_steps = np.array([], dtype=np.int32)
    N_bin_neg = len(neg_steps)

    # Variable index layout:
    # Per-step continuous: p_ch_wh (T), p_dis_wh (T), p_bid_bm (T), p_off_bm (T)
    # Per-step-segment: p_ch_seg (T*J), p_dis_seg (T*J), e_seg (T*J)
    # Per-EFA-block EAC: dcl, dch, dml, dmh, drl, drh, qr+, sr+ (8*B)
    # Binaries: z_resp (B) [single binary: 1=Response, 0=Reserve], u_neg (N_bin_neg)
    off_ch_wh = 0
    off_dis_wh = T
    off_bid_bm = 2 * T
    off_off_bm = 3 * T
    off_ch_seg = 4 * T
    off_dis_seg = 4 * T + T * J
    off_e_seg = 4 * T + 2 * T * J
    off_eac = 4 * T + 3 * T * J
    n_eac_vars = 8 * B if enable_eac else 0
    off_z_resp = off_eac + n_eac_vars
    off_u_neg = off_z_resp + (B if enable_eac else 0)
    n_vars = off_u_neg + N_bin_neg

    # Objective coefficients (minimize negative profit)
    c = np.zeros(n_vars, dtype=np.float64)
    c[off_ch_wh : off_ch_wh + T] = dt_hours * da
    c[off_dis_wh : off_dis_wh + T] = -dt_hours * da
    if bm_active:
        c[off_bid_bm : off_bid_bm + T] = dt_hours * alpha_bid * bm_bid
        c[off_off_bm : off_off_bm + T] = -dt_hours * alpha_off * bm_off

    # Xu piecewise marginal wear on discharge segments
    for j in range(J):
        idx = off_dis_seg + np.arange(T) * J + j
        c[idx] = dt_hours * c_xu[j]

    # Terminal SoC salvage value at final step T-1
    if terminal_value_gbp_per_mwh > 0.0:
        for j in range(J):
            c[off_e_seg + (T - 1) * J + j] = -terminal_value_gbp_per_mwh

    # Variable bounds & integrality
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, P, dtype=np.float64)
    if not bm_active:
        ub[off_bid_bm : off_bid_bm + T] = 0.0
        ub[off_off_bm : off_off_bm + T] = 0.0
    else:
        ub[off_bid_bm : off_bid_bm + T] = np.where(alpha_bid > 1e-9, np.minimum(P, bm_cap), 0.0)
        ub[off_off_bm : off_off_bm + T] = np.where((alpha_off > 1e-9) & (~bm_con), P, 0.0)

    # Tighten per-segment charge/discharge bounds to exact single-step segment capacity
    ub[off_ch_seg : off_dis_seg] = min(P, seg_cap / (cfg.eta_c * dt_hours))
    ub[off_dis_seg : off_e_seg] = min(P, seg_cap * cfg.eta_d / dt_hours)
    ub[off_e_seg : off_e_seg + T * J] = seg_cap

    integrality = np.zeros(n_vars, dtype=np.int8)

    # EAC availability revenue summed over timesteps belonging to each EFA block
    if enable_eac:
        eac_keys = ["eac_dcl", "eac_dch", "eac_dml", "eac_dmh", "eac_drl", "eac_drh", "eac_qr_pos", "eac_sr_pos"]
        block_revs = np.zeros((8, B), dtype=np.float64)
        for k_idx, key in enumerate(eac_keys):
            price_arr = fc[key]
            for b in range(B):
                rev_kb = float(np.sum(price_arr[efa_inv == b]) * dt_hours)
                block_revs[k_idx, b] = rev_kb
                c[off_eac + k_idx * B + b] = -rev_kb

        dfr_cap = min(P, cfg.dfr_unit_cap_mw)
        ub[off_eac : off_eac + 6 * B] = dfr_cap
        ub[off_eac + 6 * B : off_eac + 8 * B] = P
        ub[off_z_resp : off_z_resp + B] = 1.0
        integrality[off_z_resp : off_z_resp + B] = 1

        # Exact mathematical pruning (preserves optimal solution identically):
        for k_idx in range(8):
            for b in range(B):
                if block_revs[k_idx, b] <= 0.0:
                    ub[off_eac + k_idx * B + b] = 0.0
        if dfr_cap >= P - 1e-9:
            for b in range(B):
                qr_dom = max(block_revs[0, b], block_revs[2, b]) >= block_revs[6, b]
                sr_dom = max(block_revs[0, b], block_revs[2, b], block_revs[4, b]) >= block_revs[7, b]
                if qr_dom and sr_dom:
                    lb[off_z_resp + b] = 1.0
                    ub[off_z_resp + b] = 1.0
                    integrality[off_z_resp + b] = 0

        # Lock block-0 EAC variables when re-solving mid-EFA block after a BM fill
        if locked_eac_block0 is not None and B > 0:
            lk_vals = [
                min(max(0.0, locked_eac_block0.r_dcl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dch), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dml), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dmh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_qr_pos), P),
                min(max(0.0, locked_eac_block0.r_sr_pos), P),
            ]
            for k_idx, val in enumerate(lk_vals):
                lb[off_eac + k_idx * B + 0] = val
                ub[off_eac + k_idx * B + 0] = val
            z0 = 0.0 if (lk_vals[6] + lk_vals[7]) > 1e-6 else 1.0
            lb[off_z_resp + 0] = z0
            ub[off_z_resp + 0] = z0
            integrality[off_z_resp + 0] = 0

    if N_bin_neg > 0:
        ub[off_u_neg : off_u_neg + N_bin_neg] = 1.0
        integrality[off_u_neg : off_u_neg + N_bin_neg] = 1

    # Audit Fix #5: Synchronize initial Xu virtual buckets shallow-first (Segment 0 first)
    if e_init_seg is not None and len(e_init_seg) == J:
        e_init_seg_arr = np.clip(np.asarray(e_init_seg, dtype=np.float64), 0.0, seg_cap)
    else:
        e_init_use = float(np.clip(e_init_mwh - cfg.e_min_mwh, 0.0, E_use))
        e_init_seg_arr = np.zeros(J, dtype=np.float64)
        rem_e = e_init_use
        for j in range(J):
            fill = min(rem_e, seg_cap)
            e_init_seg_arr[j] = fill
            rem_e -= fill
    e_init_use_total = float(np.sum(e_init_seg_arr))

    # Assemble sparse constraint matrix via COO lists
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    con_lb: List[float] = []
    con_ub: List[float] = []
    r = 0

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal r
        for col_idx, val in entries:
            rows.append(r)
            cols.append(col_idx)
            vals.append(val)
        con_lb.append(lo)
        con_ub.append(hi)
        r += 1

    # (A) Power headroom constraints per timestep
    for t in range(T):
        b = int(efa_inv[t])
        exp_entries = [(off_dis_wh + t, 1.0), (off_off_bm + t, 1.0)]
        imp_entries = [(off_ch_wh + t, 1.0), (off_bid_bm + t, 1.0)]
        if enable_eac:
            for k_idx in (0, 2, 4, 6, 7):
                exp_entries.append((off_eac + k_idx * B + b, 1.0))
            for k_idx in (1, 3, 5):
                imp_entries.append((off_eac + k_idx * B + b, 1.0))
        add_row(exp_entries, -np.inf, P)
        add_row(imp_entries, -np.inf, P)

    # (B) Segment flow conservation: sum_j p_ch_seg = p_ch_wh + alpha_bid[t] * p_bid_bm
    for t in range(T):
        ch_ent = [(off_ch_wh + t, -1.0)]
        if bm_active and alpha_bid[t] > 1e-9:
            ch_ent.append((off_bid_bm + t, -float(alpha_bid[t])))
        dis_ent = [(off_dis_wh + t, -1.0)]
        if bm_active and alpha_off[t] > 1e-9:
            dis_ent.append((off_off_bm + t, -float(alpha_off[t])))
        for j in range(J):
            ch_ent.append((off_ch_seg + t * J + j, 1.0))
            dis_ent.append((off_dis_seg + t * J + j, 1.0))
        add_row(ch_ent, 0.0, 0.0)
        add_row(dis_ent, 0.0, 0.0)

    # (C) Segment SoC evolution (expected / mean trajectory)
    inv_eta_d = 1.0 / cfg.eta_d
    for t in range(T):
        for j in range(J):
            ent = [
                (off_e_seg + t * J + j, 1.0),
                (off_ch_seg + t * J + j, -cfg.eta_c * dt_hours),
                (off_dis_seg + t * J + j, inv_eta_d * dt_hours),
            ]
            if t == 0:
                rhs = cfg.eta_self * e_init_seg_arr[j]
            else:
                ent.append((off_e_seg + (t - 1) * J + j, -cfg.eta_self))
                rhs = 0.0
            add_row(ent, rhs, rhs)

    # (D) EAC Day-1 non-splitting & CREV energy protection envelopes
    lo_mult = (1.0 + cfg.crev_buffer_gamma) / cfg.eta_d
    hi_mult = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c
    if enable_eac:
        dfr_cap = min(P, cfg.dfr_unit_cap_mw)
        for b in range(B):
            add_row(
                [(off_eac + 0 * B + b, 1.0), (off_eac + 2 * B + b, 1.0), (off_eac + 4 * B + b, 1.0), (off_z_resp + b, -dfr_cap)],
                -np.inf, 0.0,
            )
            add_row(
                [(off_eac + 1 * B + b, 1.0), (off_eac + 3 * B + b, 1.0), (off_eac + 5 * B + b, 1.0), (off_z_resp + b, -dfr_cap)],
                -np.inf, 0.0,
            )
            add_row(
                [(off_eac + 6 * B + b, 1.0), (off_eac + 7 * B + b, 1.0), (off_z_resp + b, P)],
                -np.inf, P,
            )

        for t in range(T):
            b = int(efa_inv[t])
            lo_ent = [(off_e_seg + t * J + j, 1.0) for j in range(J)]
            lo_ent.extend([
                (off_eac + 0 * B + b, -lo_mult * 0.25),
                (off_eac + 2 * B + b, -lo_mult * 0.50),
                (off_eac + 4 * B + b, -lo_mult * 1.00),
                (off_eac + 6 * B + b, -lo_mult * 0.50),
                (off_eac + 7 * B + b, -lo_mult * 2.00),
            ])
            add_row(lo_ent, 0.0, np.inf)

            hi_ent = [(off_e_seg + t * J + j, 1.0) for j in range(J)]
            hi_ent.extend([
                (off_eac + 1 * B + b, hi_mult * 0.25),
                (off_eac + 3 * B + b, hi_mult * 0.50),
                (off_eac + 5 * B + b, hi_mult * 1.00),
            ])
            add_row(hi_ent, -np.inf, E_use)

    # (E) Option B+: Linear GC0166 single-sided physical deliverability envelopes & future straddle dampening
    if bm_active:
        for t in range(T):
            b = int(efa_inv[t])
            # Short-World (GC0166 MDO) envelope: stored energy alone must cover p_dis_wh + p_off_bm + CREV_low
            sh_ent: List[Tuple[int, float]] = [
                (off_dis_wh + t, -inv_eta_d * dt_hours),
                (off_off_bm + t, -inv_eta_d * dt_hours),
            ]
            if enable_eac:
                sh_ent.extend([
                    (off_eac + 0 * B + b, -lo_mult * 0.25),
                    (off_eac + 2 * B + b, -lo_mult * 0.50),
                    (off_eac + 4 * B + b, -lo_mult * 1.00),
                    (off_eac + 6 * B + b, -lo_mult * 0.50),
                    (off_eac + 7 * B + b, -lo_mult * 2.00),
                ])
            if t == 0:
                add_row(sh_ent, -cfg.eta_self * e_init_use_total, np.inf)
            else:
                for j in range(J):
                    sh_ent.append((off_e_seg + (t - 1) * J + j, cfg.eta_self))
                add_row(sh_ent, 0.0, np.inf)

            # Long-World (GC0166 MDB) envelope: available tank headroom alone must absorb p_ch_wh + p_bid_bm + CREV_high
            lg_ent: List[Tuple[int, float]] = [
                (off_ch_wh + t, cfg.eta_c * dt_hours),
                (off_bid_bm + t, cfg.eta_c * dt_hours),
            ]
            if enable_eac:
                lg_ent.extend([
                    (off_eac + 1 * B + b, hi_mult * 0.25),
                    (off_eac + 3 * B + b, hi_mult * 0.50),
                    (off_eac + 5 * B + b, hi_mult * 1.00),
                ])
            if t == 0:
                add_row(lg_ent, -np.inf, E_use - cfg.eta_self * e_init_use_total)
            else:
                for j in range(J):
                    lg_ent.append((off_e_seg + (t - 1) * J + j, cfg.eta_self))
                add_row(lg_ent, -np.inf, E_use)

            # Future straddle dampening (t >= 1 ONLY; t = 0 untouched at 100% capacity)
            # Caps combined two-sided BM straddling while never restricting single-sided bids/offers (> P).
            if t >= 1 and straddle_dampen_rate > 0.0 and alpha_bid[t] > 1e-9 and alpha_off[t] > 1e-9:
                straddle_cap = P * (1.0 + 1.0 / (1.0 + straddle_dampen_rate * math.sqrt(float(t))))
                add_row([(off_bid_bm + t, 1.0), (off_off_bm + t, 1.0)], -np.inf, straddle_cap)

    # (F) Selective-Binary negative-price mutual exclusion
    for k, t_neg in enumerate(neg_steps):
        t_i = int(t_neg)
        u_col = off_u_neg + k
        add_row([(off_ch_wh + t_i, 1.0), (off_bid_bm + t_i, 1.0), (u_col, -P)], -np.inf, 0.0)
        add_row([(off_dis_wh + t_i, 1.0), (off_off_bm + t_i, 1.0), (u_col, P)], -np.inf, P)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    build_ms = (time.perf_counter() - t_build_start) * 1000.0

    t_solve_start = time.perf_counter()
    milp_opts: Dict[str, Any] = {"mip_rel_gap": mip_rel_gap, "time_limit": time_limit_s}
    if node_limit is not None:
        milp_opts["node_limit"] = int(node_limit)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, con_lb, con_ub),
        options=milp_opts,
    )
    solve_ms = (time.perf_counter() - t_solve_start) * 1000.0

    # Accept both proven optimal (status=0) and valid feasible incumbent at limit (status=1)
    has_solution = (res.status in (0, 1)) and (res.x is not None)
    # Graceful fallback if a real-time frequency excursion made locked_eac_block0 CREV infeasible
    if not has_solution and locked_eac_block0 is not None:
        return solve_bess_selective_binary_milp(
            cfg=cfg,
            fc=fc,
            e_init_mwh=e_init_mwh,
            alpha_bm_acc=alpha_bm_acc,
            terminal_value_gbp_per_mwh=terminal_value_gbp_per_mwh,
            dt_hours=dt_hours,
            enable_eac=enable_eac,
            enable_bm=enable_bm,
            selective_binary=selective_binary,
            full_binary=full_binary,
            time_limit_s=time_limit_s,
            e_init_seg=e_init_seg,
            mip_rel_gap=mip_rel_gap,
            node_limit=node_limit,
            straddle_dampen_rate=straddle_dampen_rate,
            locked_eac_block0=None,
        )
    if not has_solution:
        return {
            "success": False,
            "optimal": False,
            "status": int(res.status),
            "build_ms": build_ms,
            "solve_ms": solve_ms,
            "n_vars": n_vars,
            "n_binaries": int(np.sum(integrality)),
            "action0": AssetAction(),
        }

    x = res.x
    obj_val = float(-res.fun) if res.fun is not None else float(-np.dot(c, x))
    p_ch_wh = x[off_ch_wh : off_ch_wh + T]
    p_dis_wh = x[off_dis_wh : off_dis_wh + T]
    p_bid_bm_v = x[off_bid_bm : off_bid_bm + T]
    p_off_bm_v = x[off_off_bm : off_off_bm + T]
    e_seg_mat = x[off_e_seg : off_e_seg + T * J].reshape(T, J)
    e_plan = cfg.e_min_mwh + np.sum(e_seg_mat, axis=1)

    b0 = int(efa_inv[0])
    act0 = AssetAction(
        p_ch_wh=float(max(0.0, p_ch_wh[0])),
        p_dis_wh=float(max(0.0, p_dis_wh[0])),
        p_bid_bm=float(max(0.0, p_bid_bm_v[0])),
        p_off_bm=float(max(0.0, p_off_bm_v[0])),
        r_dcl=float(max(0.0, x[off_eac + 0 * B + b0])) if enable_eac else 0.0,
        r_dch=float(max(0.0, x[off_eac + 1 * B + b0])) if enable_eac else 0.0,
        r_dml=float(max(0.0, x[off_eac + 2 * B + b0])) if enable_eac else 0.0,
        r_dmh=float(max(0.0, x[off_eac + 3 * B + b0])) if enable_eac else 0.0,
        r_drl=float(max(0.0, x[off_eac + 4 * B + b0])) if enable_eac else 0.0,
        r_drh=float(max(0.0, x[off_eac + 5 * B + b0])) if enable_eac else 0.0,
        r_qr_pos=float(max(0.0, x[off_eac + 6 * B + b0])) if enable_eac else 0.0,
        r_sr_pos=float(max(0.0, x[off_eac + 7 * B + b0])) if enable_eac else 0.0,
    )

    return {
        "success": True,
        "optimal": (res.status == 0),
        "status": int(res.status),
        "objective_gbp": obj_val,
        "build_ms": build_ms,
        "solve_ms": solve_ms,
        "n_vars": n_vars,
        "n_binaries": int(np.sum(integrality)),
        "p_ch_wh": p_ch_wh,
        "p_dis_wh": p_dis_wh,
        "p_bid_bm": p_bid_bm_v,
        "p_off_bm": p_off_bm_v,
        "e_plan": e_plan,
        "action0": act0,
    }


def solve_electrolyser_3mode_milp(
    cfg: ElectrolyserConfig,
    location: LocationConfig,
    fc: Dict[str, np.ndarray],
    prev_mode: int,
    h2_tank_init_kg: float,
    dt_hours: float = 0.5,
    time_limit_s: float = 5.0,
    alpha_bm_acc: float = 0.55,
    mip_rel_gap: float = 2e-3,
    node_limit: Optional[int] = 10_000,
) -> Dict[str, Any]:
    """
    Direct Sparse CSC HiGHS 3-Mode PEM/Alkaline Electrolyser MILP (Section 3.2):
    - Mutually exclusive discrete modes: z_off + z_sb + z_on = 1
    - Linear cold-start tracker: y_cold[t] >= z_on[t] - z_on[t-1] - z_sb[t-1]
    - 3-segment concave H2 production curve + compression + H2 buffer tank
    - Audit Fix #6: Explicit `p_bid_bm` decision variable for LCHS v4 Annex B
      Curtailment Avoidance so operating behind active constraints when national
      grid CI > 43.6 g/kWh actively submits a qualifying BM curtailment bid.
    """
    t0 = time.perf_counter()
    T = len(fc["da_price"])
    K = 3
    p_min = cfg.p_min_frac * cfg.p_max_mw
    p_sb = cfg.p_standby_frac * cfg.p_max_mw
    seg_w = [w * cfg.p_max_mw for w in cfg.seg_widths_frac]
    levy = cfg.exempt_levy_gbp_per_mwh if location.bics_eii_exempt else cfg.gross_levy_gbp_per_mwh

    ci_ok = fc["grid_ci_g_per_kwh"] <= cfg.lchs_ci_limit_g_per_kwh
    constrained = fc["boundary_constrained"].astype(bool)
    bm_cap = fc["curtailment_cap_mw"]
    bm_bid = fc["bm_bid_price"]

    # Variable layout (10*T variables, 3*T binaries):
    # z_off (T), z_sb (T), z_on (T), y_cold (T), p_seg (3*T), m_tank (T), h_offtake (T), p_bid_bm (T)
    o_zoff = 0
    o_zsb = T
    o_zon = 2 * T
    o_ycold = 3 * T
    o_pseg = 4 * T
    o_tank = 7 * T
    o_offt = 8 * T
    o_bid = 9 * T
    n_vars = 10 * T

    c = np.zeros(n_vars, dtype=np.float64)
    da = fc["da_price"]
    comp_mwh_per_kg = cfg.compression_kwh_per_kg / 1000.0
    net_h2_rev_per_kg = cfg.lcha_strike_gbp_per_kg - cfg.water_consumables_gbp_per_kg

    for t in range(T):
        elec_cost = da[t] + levy
        # Hot standby electricity cost
        c[o_zsb + t] = p_sb * dt_hours * elec_cost
        # Base ON power (p_min) + base H2 production + compression
        h_min_kg = p_min * cfg.h2_yield_at_pmin_kg_per_mwh * dt_hours
        c[o_zon + t] = (
            p_min * dt_hours * (elec_cost + cfg.stack_wear_gbp_per_mwh)
            + h_min_kg * comp_mwh_per_kg * elec_cost
            - h_min_kg * net_h2_rev_per_kg
        )
        # Cold-start cost
        c[o_ycold + t] = cfg.cold_start_cost_gbp
        # 3 concave production segments
        for k in range(K):
            h_per_mw = cfg.seg_marginal_yields_kg_per_mwh[k] * dt_hours
            c[o_pseg + t * K + k] = (
                dt_hours * (elec_cost + cfg.stack_wear_gbp_per_mwh)
                + h_per_mw * comp_mwh_per_kg * elec_cost
                - h_per_mw * net_h2_rev_per_kg
            )
        # Incremental electricity cost savings from replacing DA import with an accepted BM curtailment bid
        c[o_bid + t] = dt_hours * alpha_bm_acc * (bm_bid[t] - da[t])
    # Terminal H2 inventory salvage value (prevent emptying tank at horizon end)
    c[o_tank + T - 1] = -0.35 * net_h2_rev_per_kg

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    if cfg.enforce_lchs_v4:
        ub[o_zon : o_zon + T] = (ci_ok | constrained).astype(np.float64)
    for t in range(T):
        for k in range(K):
            ub[o_pseg + t * K + k] = seg_w[k]
        ub[o_bid + t] = min(cfg.p_max_mw, float(bm_cap[t])) if constrained[t] else 0.0
    ub[o_tank : o_tank + T] = cfg.h2_tank_max_kg
    ub[o_offt : o_offt + T] = cfg.h2_offtake_target_kg_per_sp

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[o_zoff : o_zon + T] = 1  # 3*T binaries

    rows, cols, vals, clb, cub = [], [], [], [], []
    r = 0

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal r
        for ci, v in entries:
            rows.append(r)
            cols.append(ci)
            vals.append(v)
        clb.append(lo)
        cub.append(hi)
        r += 1

    for t in range(T):
        # 3-mode mutual exclusion
        add_row([(o_zoff + t, 1.0), (o_zsb + t, 1.0), (o_zon + t, 1.0)], 1.0, 1.0)
        # Cold-start tracker: y_cold[t] - z_on[t] + z_on[t-1] + z_sb[t-1] >= 0
        if t == 0:
            was_warm = 1.0 if prev_mode in (1, 2) else 0.0
            add_row([(o_ycold + t, 1.0), (o_zon + t, -1.0)], -was_warm, np.inf)
        else:
            add_row(
                [(o_ycold + t, 1.0), (o_zon + t, -1.0), (o_zon + t - 1, 1.0), (o_zsb + t - 1, 1.0)],
                0.0, np.inf,
            )
        # Segment bounds tied to z_on
        for k in range(K):
            add_row([(o_pseg + t * K + k, 1.0), (o_zon + t, -seg_w[k])], -np.inf, 0.0)
        # BM curtailment bid cannot exceed operating stack power
        bid_cap_ent = [(o_bid + t, 1.0), (o_zon + t, -p_min)]
        for k in range(K):
            bid_cap_ent.append((o_pseg + t * K + k, -1.0))
        add_row(bid_cap_ent, -np.inf, 0.0)
        # Audit Fix #6: When national grid CI > 43.6 g/kWh behind a constraint, Annex B requires
        # an active curtailment BOA covering ON stack power (p_bid_bm == p_stack).
        if cfg.enforce_lchs_v4 and (not ci_ok[t]) and constrained[t]:
            add_row(bid_cap_ent, 0.0, 0.0)
        # H2 tank mass balance: m[t] - m[t-1] - h_prod[t] + h_offtake[t] = 0
        h_min_kg = p_min * cfg.h2_yield_at_pmin_kg_per_mwh * dt_hours
        ent = [(o_tank + t, 1.0), (o_zon + t, -h_min_kg), (o_offt + t, 1.0)]
        for k in range(K):
            ent.append((o_pseg + t * K + k, -cfg.seg_marginal_yields_kg_per_mwh[k] * dt_hours))
        if t == 0:
            add_row(ent, h2_tank_init_kg, h2_tank_init_kg)
        else:
            ent.append((o_tank + t - 1, -1.0))
            add_row(ent, 0.0, 0.0)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    milp_opts: Dict[str, Any] = {"mip_rel_gap": mip_rel_gap, "time_limit": time_limit_s}
    if node_limit is not None:
        milp_opts["node_limit"] = int(node_limit)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options=milp_opts,
    )
    solve_ms = (time.perf_counter() - t1) * 1000.0

    has_solution = (res.status in (0, 1)) and (res.x is not None)
    if not has_solution:
        return {"success": False, "optimal": False, "build_ms": build_ms, "solve_ms": solve_ms, "action0": AssetAction(elec_mode=1)}

    x = res.x
    obj_val = float(-res.fun) if res.fun is not None else float(-np.dot(c, x))
    mode_plan = np.zeros(T, dtype=np.int32)
    p_plan = np.zeros(T, dtype=np.float64)
    bid_plan = np.zeros(T, dtype=np.float64)
    for t in range(T):
        if x[o_zon + t] > 0.5:
            mode_plan[t] = 2
            p_plan[t] = p_min + sum(x[o_pseg + t * K + k] for k in range(K))
            bid_plan[t] = float(max(0.0, x[o_bid + t]))
        elif x[o_zsb + t] > 0.5:
            mode_plan[t] = 1
            p_plan[t] = p_sb
    offtake_plan = np.maximum(0.0, x[o_offt : o_offt + T])
    tank_plan = x[o_tank : o_tank + T]

    return {
        "success": True,
        "optimal": (res.status == 0),
        "objective_gbp": obj_val,
        "build_ms": build_ms,
        "solve_ms": solve_ms,
        "n_vars": n_vars,
        "n_binaries": int(np.sum(integrality)),
        "mode_plan": mode_plan,
        "p_plan": p_plan,
        "bid_plan": bid_plan,
        "offtake_plan": offtake_plan,
        "tank_plan": tank_plan,
        "action0": AssetAction(
            elec_mode=int(mode_plan[0]),
            elec_power_mw=float(p_plan[0]),
            p_bid_bm=float(bid_plan[0]),
            h2_offtake_kg=float(offtake_plan[0]),
        ),
    }


def solve_h2mn_flow_milp(
    cfg: H2MnFlowConfig,
    fc: Dict[str, np.ndarray],
    e_init_mwh: float,
    alpha_bm_acc: float = 0.53,
    terminal_value_gbp_per_mwh: float = 50.0,
    dt_hours: float = 0.5,
    time_limit_s: float = 5.0,
    mip_rel_gap: float = 2e-3,
    node_limit: Optional[int] = 10_000,
    straddle_dampen_rate: float = 0.25,
) -> Dict[str, Any]:
    """
    Multi-Day Selective-Binary MILP for H2-Mn Flow Battery (Section 3.3, Option B+):
    Includes pumping parasitics kappa_pump*(p_ch + p_dis), minimal stack wear,
    Option B+ probabilistic BM deliverability envelopes + future straddle dampening,
    and Selective-Binary negative-price mutual exclusion.
    """
    t0 = time.perf_counter()
    T = len(fc["da_price"])
    P = cfg.p_max_mw
    E_use = cfg.e_usable_mwh
    da = fc["da_price"]
    bm_bid = fc["bm_bid_price"]
    bm_off = fc["bm_offer_price"]
    bm_cap = fc["curtailment_cap_mw"]
    bm_con = fc["boundary_constrained"].astype(bool)
    bm_active = alpha_bm_acc > 1e-9

    # Option B+: Mutually exclusive Short/Long BM acceptance probabilities
    if "p_short_bm" in fc:
        p_short = np.clip(np.asarray(fc["p_short_bm"], dtype=np.float64), 0.0, 1.0)
    else:
        p_short = np.full(T, 0.5, dtype=np.float64)
    p_short = np.where(bm_con, 0.0, p_short)
    p_long = 1.0 - p_short
    alpha_off = (alpha_bm_acc * p_short) if bm_active else np.zeros(T, dtype=np.float64)
    alpha_bid = (alpha_bm_acc * p_long) if bm_active else np.zeros(T, dtype=np.float64)

    # Selective-Binary placement strictly on negative wholesale DA timesteps
    neg_steps = np.where(da < 0.0)[0].astype(np.int32)
    N_neg = len(neg_steps)

    # Variables: p_ch_wh (T), p_dis_wh (T), p_bid_bm (T), p_off_bm (T), e (T), u_neg (N_neg)
    o_ch, o_dis, o_bid, o_off, o_e, o_u = 0, T, 2 * T, 3 * T, 4 * T, 5 * T
    n_vars = 5 * T + N_neg

    c = np.zeros(n_vars, dtype=np.float64)
    # Include pumping parasitic energy cost at DA price + stack wear
    c[o_ch : o_ch + T] = dt_hours * (da * (1.0 + cfg.kappa_pump) + 0.5 * cfg.stack_wear_gbp_per_mwh)
    c[o_dis : o_dis + T] = dt_hours * (-da * (1.0 - cfg.kappa_pump) + 0.5 * cfg.stack_wear_gbp_per_mwh)
    c[o_bid : o_bid + T] = dt_hours * alpha_bid * (bm_bid + da * cfg.kappa_pump + 0.5 * cfg.stack_wear_gbp_per_mwh)
    c[o_off : o_off + T] = dt_hours * alpha_off * (-bm_off + da * cfg.kappa_pump + 0.5 * cfg.stack_wear_gbp_per_mwh)
    c[o_e + T - 1] = -terminal_value_gbp_per_mwh

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, P, dtype=np.float64)
    if bm_active:
        ub[o_bid : o_bid + T] = np.where(alpha_bid > 1e-9, np.minimum(P, bm_cap), 0.0)
        ub[o_off : o_off + T] = np.where((alpha_off > 1e-9) & (~bm_con), P, 0.0)
    else:
        ub[o_bid : o_bid + T] = 0.0
        ub[o_off : o_off + T] = 0.0
    ub[o_e : o_e + T] = E_use
    if N_neg > 0:
        ub[o_u : o_u + N_neg] = 1.0

    integrality = np.zeros(n_vars, dtype=np.int8)
    if N_neg > 0:
        integrality[o_u : o_u + N_neg] = 1

    rows, cols, vals, clb, cub = [], [], [], [], []
    r = 0

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal r
        for ci, v in entries:
            rows.append(r)
            cols.append(ci)
            vals.append(v)
        clb.append(lo)
        cub.append(hi)
        r += 1

    e0 = float(np.clip(e_init_mwh - cfg.e_min_mwh, 0.0, E_use))
    inv_d = 1.0 / cfg.eta_d
    for t in range(T):
        add_row([(o_ch + t, 1.0), (o_bid + t, 1.0)], -np.inf, P)
        add_row([(o_dis + t, 1.0), (o_off + t, 1.0)], -np.inf, P)
        ent = [
            (o_e + t, 1.0),
            (o_ch + t, -cfg.eta_c * dt_hours),
            (o_bid + t, -cfg.eta_c * dt_hours * float(alpha_bid[t])),
            (o_dis + t, inv_d * dt_hours),
            (o_off + t, inv_d * dt_hours * float(alpha_off[t])),
        ]
        if t == 0:
            add_row(ent, cfg.eta_self * e0, cfg.eta_self * e0)
        else:
            ent.append((o_e + t - 1, -cfg.eta_self))
            add_row(ent, 0.0, 0.0)

        # Option B+: Linear GC0166 single-sided physical deliverability envelopes & future straddle dampening
        if bm_active:
            sh_ent: List[Tuple[int, float]] = [
                (o_dis + t, -inv_d * dt_hours),
                (o_off + t, -inv_d * dt_hours),
            ]
            lg_ent: List[Tuple[int, float]] = [
                (o_ch + t, cfg.eta_c * dt_hours),
                (o_bid + t, cfg.eta_c * dt_hours),
            ]
            if t == 0:
                add_row(sh_ent, -cfg.eta_self * e0, np.inf)
                add_row(lg_ent, -np.inf, E_use - cfg.eta_self * e0)
            else:
                sh_ent.append((o_e + t - 1, cfg.eta_self))
                lg_ent.append((o_e + t - 1, cfg.eta_self))
                add_row(sh_ent, 0.0, np.inf)
                add_row(lg_ent, -np.inf, E_use)

            if t >= 1 and straddle_dampen_rate > 0.0 and alpha_bid[t] > 1e-9 and alpha_off[t] > 1e-9:
                straddle_cap = P * (1.0 + 1.0 / (1.0 + straddle_dampen_rate * math.sqrt(float(t))))
                add_row([(o_bid + t, 1.0), (o_off + t, 1.0)], -np.inf, straddle_cap)

    for k, tn in enumerate(neg_steps):
        ti = int(tn)
        add_row([(o_ch + ti, 1.0), (o_bid + ti, 1.0), (o_u + k, -P)], -np.inf, 0.0)
        add_row([(o_dis + ti, 1.0), (o_off + ti, 1.0), (o_u + k, P)], -np.inf, P)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    build_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    milp_opts: Dict[str, Any] = {"mip_rel_gap": mip_rel_gap, "time_limit": time_limit_s}
    if node_limit is not None:
        milp_opts["node_limit"] = int(node_limit)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options=milp_opts,
    )
    solve_ms = (time.perf_counter() - t1) * 1000.0
    has_solution = (res.status in (0, 1)) and (res.x is not None)
    if not has_solution:
        return {"success": False, "optimal": False, "build_ms": build_ms, "solve_ms": solve_ms, "action0": AssetAction()}

    x = res.x
    obj_val = float(-res.fun) if res.fun is not None else float(-np.dot(c, x))
    p_ch_wh = x[o_ch : o_ch + T]
    p_dis_wh = x[o_dis : o_dis + T]
    p_bid_bm_v = x[o_bid : o_bid + T]
    p_off_bm_v = x[o_off : o_off + T]
    e_plan = cfg.e_min_mwh + x[o_e : o_e + T]
    fwd_pn = tuple(
        float(max(0.0, p_dis_wh[k]) - max(0.0, p_ch_wh[k]))
        for k in range(min(4, T))
    )
    return {
        "success": True,
        "optimal": (res.status == 0),
        "objective_gbp": obj_val,
        "build_ms": build_ms,
        "solve_ms": solve_ms,
        "n_vars": n_vars,
        "n_binaries": int(np.sum(integrality)),
        "p_ch_wh": p_ch_wh,
        "p_dis_wh": p_dis_wh,
        "p_bid_bm": p_bid_bm_v,
        "p_off_bm": p_off_bm_v,
        "e_plan": e_plan,
        "action0": AssetAction(
            p_ch_wh=float(max(0.0, p_ch_wh[0])),
            p_dis_wh=float(max(0.0, p_dis_wh[0])),
            p_bid_bm=float(max(0.0, p_bid_bm_v[0])),
            p_off_bm=float(max(0.0, p_off_bm_v[0])),
            forward_pn_mw=fwd_pn,
        ),
    }


# =============================================================================
# 7. MODULAR STRATEGY LADDER (BaseStrategy Plugins)
# =============================================================================


class BaseStrategy(abc.ABC):
    """Strict strategy interface cleanly separated from GBMarketEnv."""

    name: str = "BaseStrategy"
    uses_oracle: bool = False

    def reset(self) -> None:
        pass

    @abc.abstractmethod
    def act(self, state: Dict[str, float], view: CausalMarketView) -> AssetAction:
        """Select a half-hourly AssetAction strictly from state & causal view."""


class SoCAwareHeuristicStrategy(BaseStrategy):
    """
    Rule-based P25/P75 quantile arbitrage + guaranteed symmetric EAC availability.
    Tracks SoC & CREV strictly to achieve zero imbalance cashout penalties.
    """

    def __init__(self, cfg: BESSConfig, eac_share: float = 0.35):
        self.cfg = cfg
        self.eac_share = eac_share
        self.name = "1. SoC-Aware Rule-Based Heuristic"
        self.uses_oracle = False

    def act(self, state: Dict[str, float], view: CausalMarketView) -> AssetAction:
        fc = view.get_forecast_window(48)
        da = fc["da_price"]
        p25, p75 = float(np.percentile(da, 25)), float(np.percentile(da, 75))
        p_now = float(da[0])

        r_eac = min(self.eac_share * self.cfg.p_max_mw, self.cfg.dfr_unit_cap_mw)
        p_avail = max(0.0, self.cfg.p_max_mw - r_eac)

        crev_lo = ((1.0 + self.cfg.crev_buffer_gamma) / self.cfg.eta_d) * (0.25 * r_eac)
        crev_hi = (1.0 + self.cfg.crev_buffer_gamma) * self.cfg.eta_c * (0.25 * r_eac)

        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * state["e_mwh"])
        max_dis = max(0.0, (e_after_self - self.cfg.e_min_mwh - crev_lo) * self.cfg.eta_d / 0.5)
        max_ch = max(0.0, (self.cfg.e_high_mwh - crev_hi - e_after_self) / (self.cfg.eta_c * 0.5))

        p_ch, p_dis = 0.0, 0.0
        if p_now <= p25 or p_now < 0.0:
            p_ch = min(p_avail, max_ch)
        elif p_now >= p75 and (p75 - p25) > 25.0:
            p_dis = min(p_avail, max_dis)

        return AssetAction(
            p_ch_wh=p_ch,
            p_dis_wh=p_dis,
            r_dcl=r_eac,
            r_dch=r_eac,
            forward_pn_mw=(p_dis - p_ch,),
        )


class RollingMPCBESSStrategy(BaseStrategy):
    """
    Configurable Rolling-Horizon Selective-Binary MILP MPC for Li-ion BESS (Option B+).
    Covers the entire optimization ladder:
    - Oracle MILP (0% skip ceiling or 47% realized skips)
    - Naive 24h MPC (no terminal value, assumes 100% BM acceptance)
    - Skip-Aware 48h MPC (Option B+ probabilistic BM + future straddle dampening)
    Mitigations built in:
    - Automatically triggers re-optimization on every 4-hour EFA block transition.
    - Immediately invalidates cache & re-solves whenever real SoC diverges from
      planned mean SoC by > `soc_drift_reopt_mwh` (e.g., right after any BM fill),
      locking active block-0 EAC commitments during mid-block re-solves.
    """

    def __init__(
        self,
        name: str,
        cfg: BESSConfig,
        horizon_steps: int = 96,
        alpha_bm_acc: float = 0.53,
        terminal_val_gbp_per_mwh: float = 45.0,
        uses_oracle: bool = False,
        reopt_every_steps: int = 4,
        mip_rel_gap: float = 2e-3,
        node_limit: Optional[int] = 10_000,
        straddle_dampen_rate: float = 0.25,
        soc_drift_reopt_mwh: float = 5.0,
    ):
        self.name = name
        self.cfg = cfg
        self.horizon_steps = horizon_steps
        self.alpha_bm_acc = alpha_bm_acc
        self.terminal_val = terminal_val_gbp_per_mwh
        self.uses_oracle = uses_oracle
        self.reopt_every_steps = reopt_every_steps
        self.mip_rel_gap = mip_rel_gap
        self.node_limit = node_limit
        self.straddle_dampen_rate = straddle_dampen_rate
        self.soc_drift_reopt_mwh = soc_drift_reopt_mwh
        self._plan_cache: Optional[Dict[str, Any]] = None
        self._plan_age: int = 0
        self._last_efa_block_id: Optional[int] = None
        self._active_efa_eac: Optional[AssetAction] = None
        self.solve_times_ms: List[float] = []

    def reset(self) -> None:
        self._plan_cache = None
        self._plan_age = 0
        self._last_efa_block_id = None
        self._active_efa_eac = None
        self.solve_times_ms = []

    def act(self, state: Dict[str, Any], view: CausalMarketView) -> AssetAction:
        # Audit Fix #7: Always re-optimize at every 4-hour EFA block boundary
        efa_now = int(view.get_forecast_window(1)["efa_block_id"][0])
        efa_changed = (self._last_efa_block_id is None) or (efa_now != self._last_efa_block_id)

        # Option B+ Mitigation: Mandatory re-solve whenever a BM fill (or freq draw)
        # pushes realized SoC away from the planned mean trajectory.
        soc_drifted = False
        if (
            not efa_changed
            and self._plan_cache is not None
            and 0 < self._plan_age <= len(self._plan_cache["e_plan"])
        ):
            expected_e = float(self._plan_cache["e_plan"][self._plan_age - 1])
            soc_drifted = abs(float(state["e_mwh"]) - expected_e) > self.soc_drift_reopt_mwh

        need_solve = (
            efa_changed
            or soc_drifted
            or self._plan_cache is None
            or self._plan_age >= self.reopt_every_steps
            or (self._plan_age >= len(self._plan_cache["p_ch_wh"]))
        )
        if need_solve:
            fc = view.get_forecast_window(self.horizon_steps)
            locked_blk0 = None if efa_changed else self._active_efa_eac
            sol = solve_bess_selective_binary_milp(
                cfg=self.cfg,
                fc=fc,
                e_init_mwh=state["e_mwh"],
                alpha_bm_acc=self.alpha_bm_acc,
                terminal_value_gbp_per_mwh=self.terminal_val,
                enable_eac=True,
                enable_bm=True,
                selective_binary=True,
                e_init_seg=state.get("e_seg_mwh"),
                mip_rel_gap=self.mip_rel_gap,
                node_limit=self.node_limit,
                straddle_dampen_rate=self.straddle_dampen_rate,
                locked_eac_block0=locked_blk0,
            )
            self.solve_times_ms.append(sol["solve_ms"])
            if sol["success"]:
                self._plan_cache = sol
                self._plan_age = 0
                if efa_changed or self._active_efa_eac is None:
                    self._active_efa_eac = sol["action0"]
                self._last_efa_block_id = efa_now
            else:
                return AssetAction()

        idx = self._plan_age
        self._plan_age += 1
        base = self._active_efa_eac if self._active_efa_eac is not None else self._plan_cache["action0"]
        # Re-clamp cached wholesale/BM dispatch to post-self-discharge SoC and EAC headroom
        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * state["e_mwh"])
        p_ch_wh = float(max(0.0, self._plan_cache["p_ch_wh"][idx]))
        p_dis_wh = float(max(0.0, self._plan_cache["p_dis_wh"][idx]))
        p_bid_bm = float(max(0.0, self._plan_cache["p_bid_bm"][idx]))
        p_off_bm = float(max(0.0, self._plan_cache["p_off_bm"][idx]))

        r_low = base.r_dcl + base.r_dml + base.r_drl + base.r_qr_pos + base.r_sr_pos
        r_high = base.r_dch + base.r_dmh + base.r_drh
        max_dis = min(
            max(0.0, self.cfg.p_max_mw - r_low),
            max(0.0, (e_after_self - self.cfg.e_min_mwh) * self.cfg.eta_d / 0.5),
        )
        max_ch = min(
            max(0.0, self.cfg.p_max_mw - r_high),
            max(0.0, (self.cfg.e_high_mwh - e_after_self) / (self.cfg.eta_c * 0.5)),
        )
        p_dis_wh = min(p_dis_wh, max_dis)
        p_ch_wh = min(p_ch_wh, max_ch)

        # Audit Fix #4: Supply exact planned 4-SP forward PN profile for GC0166 MDO/MDB
        end_pn = min(len(self._plan_cache["p_dis_wh"]), idx + 4)
        fwd_pn = tuple(
            (p_dis_wh - p_ch_wh)
            if k == idx
            else float(max(0.0, self._plan_cache["p_dis_wh"][k]) - max(0.0, self._plan_cache["p_ch_wh"][k]))
            for k in range(idx, end_pn)
        )

        return AssetAction(
            p_ch_wh=p_ch_wh,
            p_dis_wh=p_dis_wh,
            p_bid_bm=p_bid_bm,
            p_off_bm=p_off_bm,
            r_dcl=base.r_dcl,
            r_dch=base.r_dch,
            r_dml=base.r_dml,
            r_dmh=base.r_dmh,
            r_drl=base.r_drl,
            r_drh=base.r_drh,
            r_qr_pos=base.r_qr_pos,
            r_sr_pos=base.r_sr_pos,
            forward_pn_mw=fwd_pn,
        )


class ElectrolyserMPCStrategy(BaseStrategy):
    """3-Mode PEM/Alkaline Electrolyser Rolling 48h MILP Controller."""

    def __init__(
        self,
        cfg: ElectrolyserConfig,
        location: LocationConfig,
        horizon_steps: int = 96,
        reopt_every_steps: int = 4,
    ):
        self.cfg = cfg
        self.location = location
        self.horizon_steps = horizon_steps
        self.reopt_every_steps = reopt_every_steps
        self.name = f"Electrolyser 3-Mode 48h MPC ({'BICS Exempt' if location.bics_eii_exempt else 'Gross Levies'})"
        self._plan_cache: Optional[Dict[str, Any]] = None
        self._plan_age: int = 0
        self.solve_times_ms: List[float] = []

    def reset(self) -> None:
        self._plan_cache = None
        self._plan_age = 0
        self.solve_times_ms = []

    def act(self, state: Dict[str, float], view: CausalMarketView) -> AssetAction:
        state_drifted = False
        if (
            self._plan_cache is not None
            and 0 < self._plan_age <= len(self._plan_cache["mode_plan"])
        ):
            prev_i = self._plan_age - 1
            mode_mismatch = int(state["mode"]) != int(self._plan_cache["mode_plan"][prev_i])
            tank_drift = abs(float(state["h2_tank_kg"]) - float(self._plan_cache["tank_plan"][prev_i])) > 50.0
            state_drifted = mode_mismatch or tank_drift

        need_solve = (
            state_drifted
            or self._plan_cache is None
            or self._plan_age >= self.reopt_every_steps
            or (self._plan_age >= len(self._plan_cache["mode_plan"]))
        )
        if need_solve:
            fc = view.get_forecast_window(self.horizon_steps)
            sol = solve_electrolyser_3mode_milp(
                cfg=self.cfg,
                location=self.location,
                fc=fc,
                prev_mode=int(state["mode"]),
                h2_tank_init_kg=state["h2_tank_kg"],
            )
            self.solve_times_ms.append(sol["solve_ms"])
            if sol["success"]:
                self._plan_cache = sol
                self._plan_age = 0
            else:
                return AssetAction(elec_mode=1)

        idx = self._plan_age
        self._plan_age += 1
        return AssetAction(
            elec_mode=int(self._plan_cache["mode_plan"][idx]),
            elec_power_mw=float(self._plan_cache["p_plan"][idx]),
            p_bid_bm=float(self._plan_cache["bid_plan"][idx]),
            h2_offtake_kg=float(self._plan_cache["offtake_plan"][idx]),
        )


class H2MnFlowMPCStrategy(BaseStrategy):
    """Multi-Day (7-Day / 336 SP) Rolling MPC for H2-Mn Long Duration Flow Storage (Option B+)."""

    def __init__(
        self,
        cfg: H2MnFlowConfig,
        horizon_steps: int = 192,
        alpha_bm_acc: float = 0.53,
        reopt_every_steps: int = 4,
        straddle_dampen_rate: float = 0.25,
        soc_drift_reopt_mwh: float = 12.0,
    ):
        self.cfg = cfg
        self.horizon_steps = horizon_steps
        self.alpha_bm_acc = alpha_bm_acc
        self.reopt_every_steps = reopt_every_steps
        self.straddle_dampen_rate = straddle_dampen_rate
        self.soc_drift_reopt_mwh = soc_drift_reopt_mwh
        self.name = f"H2-Mn Flow {horizon_steps // 2}h MPC"
        self._plan_cache: Optional[Dict[str, Any]] = None
        self._plan_age: int = 0
        self.solve_times_ms: List[float] = []

    def reset(self) -> None:
        self._plan_cache = None
        self._plan_age = 0
        self.solve_times_ms = []

    def act(self, state: Dict[str, float], view: CausalMarketView) -> AssetAction:
        soc_drifted = False
        if self._plan_cache is not None and 0 < self._plan_age <= len(self._plan_cache["e_plan"]):
            expected_e = float(self._plan_cache["e_plan"][self._plan_age - 1])
            soc_drifted = abs(float(state["e_mwh"]) - expected_e) > self.soc_drift_reopt_mwh

        need_solve = (
            soc_drifted
            or self._plan_cache is None
            or self._plan_age >= self.reopt_every_steps
            or (self._plan_age >= len(self._plan_cache["p_ch_wh"]))
        )
        if need_solve:
            fc = view.get_forecast_window(self.horizon_steps)
            sol = solve_h2mn_flow_milp(
                cfg=self.cfg,
                fc=fc,
                e_init_mwh=state["e_mwh"],
                alpha_bm_acc=self.alpha_bm_acc,
                straddle_dampen_rate=self.straddle_dampen_rate,
            )
            self.solve_times_ms.append(sol["solve_ms"])
            if sol["success"]:
                self._plan_cache = sol
                self._plan_age = 0
            else:
                return AssetAction()

        idx = self._plan_age
        self._plan_age += 1
        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * state["e_mwh"])
        p_ch_wh = float(max(0.0, self._plan_cache["p_ch_wh"][idx]))
        p_dis_wh = float(max(0.0, self._plan_cache["p_dis_wh"][idx]))
        p_bid_bm = float(max(0.0, self._plan_cache["p_bid_bm"][idx]))
        p_off_bm = float(max(0.0, self._plan_cache["p_off_bm"][idx]))

        max_dis = min(self.cfg.p_max_mw, max(0.0, (e_after_self - self.cfg.e_min_mwh) * self.cfg.eta_d / 0.5))
        max_ch = min(self.cfg.p_max_mw, max(0.0, (self.cfg.e_high_mwh - e_after_self) / (self.cfg.eta_c * 0.5)))
        p_dis_wh = min(p_dis_wh, max_dis)
        p_ch_wh = min(p_ch_wh, max_ch)

        end_pn = min(len(self._plan_cache["p_dis_wh"]), idx + 4)
        fwd_pn = tuple(
            (p_dis_wh - p_ch_wh)
            if k == idx
            else float(max(0.0, self._plan_cache["p_dis_wh"][k]) - max(0.0, self._plan_cache["p_ch_wh"][k]))
            for k in range(idx, end_pn)
        )
        return AssetAction(
            p_ch_wh=p_ch_wh,
            p_dis_wh=p_dis_wh,
            p_bid_bm=p_bid_bm,
            p_off_bm=p_off_bm,
            forward_pn_mw=fwd_pn,
        )


# =============================================================================
# 8. CRN MONTE CARLO BENCHMARK HARNESS & STANDARDIZED KPI SCORECARD
# =============================================================================


@dataclass
class StrategyKPI:
    """Standardized Strategy Benchmarking KPI Scorecard (Section 5.4)."""

    strategy_name: str
    ann_net_profit_k_mw_yr: float
    capture_ratio_pct: float
    ann_wholesale_k_mw_yr: float
    ann_bm_k_mw_yr: float
    ann_eac_k_mw_yr: float
    ann_imbalance_k_mw_yr: float
    ann_levies_k_mw_yr: float
    ann_deg_k_mw_yr: float
    efc_per_day: float
    rainflow_fade_pct_yr: float
    median_solve_ms: float
    physics_violations: int


def run_crn_episode(
    asset: BaseAsset,
    location: LocationConfig,
    scenario: MarketScenario,
    strategy: BaseStrategy,
    realize_bm_skips: bool = True,
) -> Tuple[List[StepSettlement], BaseAsset]:
    """Execute one full causal simulation episode under Common Random Numbers."""
    env = GBMarketEnv(asset, location, scenario, realize_bm_skips=realize_bm_skips)
    state = env.reset()
    strategy.reset()
    done = False
    while not done:
        view = env.get_causal_view(oracle=strategy.uses_oracle)
        action = strategy.act(state, view)
        state, _, done, _ = env.step(action)
    return env.records, asset


def compute_bess_kpi(
    strategy_name: str,
    records: List[StepSettlement],
    asset: LiIonBESS,
    oracle_net_k_mw_yr: float,
    solve_times_ms: Sequence[float],
) -> StrategyKPI:
    """Aggregate half-hourly settlements & exact ex-post rainflow fade into KPIs."""
    n = len(records)
    years = (n * asset.dt_hours) / 8760.0
    days = (n * asset.dt_hours) / 24.0
    scale = 1.0 / (asset.cfg.p_max_mw * 1000.0 * years)  # -> £k/MW/yr

    wh = sum(r.wholesale_gbp for r in records) * scale
    bm = sum(r.bm_gbp for r in records) * scale
    eac = sum(r.eac_gbp for r in records) * scale
    imb = sum(r.imbalance_gbp for r in records) * scale
    lev = sum(r.levies_gbp for r in records) * scale
    deg = sum(r.deg_gbp for r in records) * scale
    net = sum(r.net_profit_gbp for r in records) * scale

    efc_day = (asset.total_discharged_mwh / asset.cfg.e_max_mwh) / max(days, 1e-9)
    rf = compute_rainflow_fade_pct(
        asset.soc_trace,
        asset.cfg.xu_f,
        asset.cfg.xu_beta,
        asset.cfg.calendar_fade_pct_per_yr,
        n_steps=n,
    )
    cap_pct = (100.0 * net / oracle_net_k_mw_yr) if abs(oracle_net_k_mw_yr) > 1e-6 else 0.0
    med_ms = float(np.median(solve_times_ms)) if len(solve_times_ms) > 0 else 0.0

    return StrategyKPI(
        strategy_name=strategy_name,
        ann_net_profit_k_mw_yr=net,
        capture_ratio_pct=cap_pct,
        ann_wholesale_k_mw_yr=wh,
        ann_bm_k_mw_yr=bm,
        ann_eac_k_mw_yr=eac,
        ann_imbalance_k_mw_yr=imb,
        ann_levies_k_mw_yr=lev,
        ann_deg_k_mw_yr=deg,
        efc_per_day=efc_day,
        rainflow_fade_pct_yr=rf["annualized_fade_pct_yr"],
        median_solve_ms=med_ms,
        physics_violations=asset.physics_violations,
    )


def format_kpi_table(kpis: Sequence[StrategyKPI]) -> str:
    """Format the Standardized Strategy Scorecard as a crisp console table."""
    hdr = (
        f"{'Strategy':<38} | {'Net £k':>7} | {'Cap%':>6} | {'WH':>6} | {'BM':>6} | "
        f"{'EAC':>6} | {'Imb':>6} | {'Wear':>6} | {'EFC/d':>5} | {'RF%/y':>5} | {'ms':>5} | {'Viol':>4}"
    )
    sep = "-" * len(hdr)
    lines = [sep, hdr, sep]
    for k in kpis:
        lines.append(
            f"{k.strategy_name:<38} | {k.ann_net_profit_k_mw_yr:7.1f} | {k.capture_ratio_pct:5.1f}% | "
            f"{k.ann_wholesale_k_mw_yr:6.1f} | {k.ann_bm_k_mw_yr:6.1f} | {k.ann_eac_k_mw_yr:6.1f} | "
            f"{k.ann_imbalance_k_mw_yr:6.1f} | {k.ann_deg_k_mw_yr:6.1f} | {k.efc_per_day:5.2f} | "
            f"{k.rainflow_fade_pct_yr:5.2f} | {k.median_solve_ms:5.1f} | {k.physics_violations:4d}"
        )
    lines.append(sep)
    return "\n".join(lines)


# =============================================================================
# 9. MANDATORY PHYSICS, NEGATIVE-PRICE, DST & CAUSALITY INVARIANT SUITE
# =============================================================================


def run_invariant_tests() -> bool:
    """
    Execute the 6 mandatory engineering invariants (Section 6.2) verifying all 7 audit fixes:
    1. Xu et al. (2018) NMC/LFP wear calibration & virtual bucket synchronization (Audit #5).
    2. Negative-price simultaneous charge/discharge LP trap elimination (-£50 & -£200/MWh).
    3. Energy/H2 mass conservation & zero spurious freq/H2-Mn pumping imbalance (Audits #2 & #3).
    4. Full-horizon strict information causality under t > tau scramble (Audit #1).
    5. Exact UK DST 46/48/50 SP hygiene & multi-SP GC0166 PN protection (Audit #4).
    6. Safe RL mid-EFA-block action masking (Audit #7) & Electrolyser Annex B high-CI bid (Audit #6).
    """
    print("=" * 95)
    print("RUNNING MANDATORY PHYSICS, CAUSALITY, DST & SAFE-RL INVARIANT TESTS")
    print("=" * 95)
    all_ok = True

    # --- Test 1: Xu et al. (2018) NMC & LFP Piecewise Wear + Virtual Bucket Sync (Audit #5) ---
    c_nmc = xu_piecewise_marginal_wear(5.24e-4, 2.03, 200_000.0, 0.92, 5)
    c_lfp = xu_piecewise_marginal_wear(2.76407e-4, 1.45, 130_000.0, 0.92, 5)
    bess_xu = LiIonBESS(BESSConfig(eta_self=1.0, soc_init_frac=0.55))
    # Shallow 10 MWh internal discharge (9.2 MWh AC -> 18.4 MW for 0.5h) from 55 -> 45 MWh
    xu_out = bess_xu.step_physics(p_ch_target=0.0, p_dis_target=18.4, eac_action=AssetAction(), freq_draw_pu=0.0)
    expected_shallow_cost = 9.2 * c_lfp[0]  # ~£174.16 (Segment 0), not £380.78!
    ok1 = (
        (abs(c_nmc[0] - 21.71) < 0.05)
        and (abs(c_nmc[4] - 207.48) < 0.05)
        and (abs(c_lfp[0] - 18.93) < 0.05)
        and (abs(c_lfp[4] - 53.98) < 0.05)
        and (abs(xu_out["deg_cost_gbp"] - expected_shallow_cost) < 0.05)
    )
    print(
        f"[{'PASS' if ok1 else 'FAIL'}] 1. Xu Wear & Bucket Sync | NMC: £{c_nmc[0]:.2f}->£{c_nmc[4]:.2f} | "
        f"LFP: £{c_lfp[0]:.2f}->£{c_lfp[4]:.2f} | Shallow 55->45 MWh: £{xu_out['deg_cost_gbp']:.2f}"
    )
    all_ok &= ok1

    # --- Test 2: Negative-Price Simultaneous Charge/Discharge LP Trap ---
    trap_cfg = BESSConfig(
        p_max_mw=100.0,
        e_max_mwh=200.0,
        eta_c=0.92,
        eta_d=0.92,
        eta_self=1.0,
        soc_min_frac=0.0,
        soc_max_frac=1.0,
        soc_init_frac=0.0,
        xu_f=0.0,  # Zero wear isolates the pure negative-price loophole
    )
    fc_trap_50 = {
        "da_price": np.array([-50.0, -50.0, -50.0, -50.0, 40.0, 120.0, 120.0, 60.0]),
        "bm_bid_price": np.zeros(8),
        "bm_offer_price": np.zeros(8),
        "curtailment_cap_mw": np.full(8, 100.0),
        "boundary_constrained": np.zeros(8, dtype=bool),
        "efa_block_id": np.zeros(8, dtype=np.int32),
    }
    fc_trap_200 = dict(
        fc_trap_50,
        da_price=np.array([-200.0, -200.0, -200.0, -200.0, 40.0, 120.0, 120.0, 60.0]),
    )
    lp_sol = solve_bess_selective_binary_milp(
        trap_cfg, fc_trap_50, e_init_mwh=0.0, dt_hours=1.0,
        enable_eac=False, enable_bm=False, selective_binary=False, terminal_value_gbp_per_mwh=0.0,
    )
    milp_50 = solve_bess_selective_binary_milp(
        trap_cfg, fc_trap_50, e_init_mwh=0.0, dt_hours=1.0,
        enable_eac=False, enable_bm=False, selective_binary=True, terminal_value_gbp_per_mwh=0.0,
    )
    milp_200 = solve_bess_selective_binary_milp(
        trap_cfg, fc_trap_200, e_init_mwh=0.0, dt_hours=1.0,
        enable_eac=False, enable_bm=False, selective_binary=True, terminal_value_gbp_per_mwh=0.0,
    )
    lp_simul = float(np.max(np.minimum(lp_sol["p_ch_wh"], lp_sol["p_dis_wh"])))
    m50_simul = float(np.max(np.minimum(milp_50["p_ch_wh"], milp_50["p_dis_wh"])))
    m200_simul = float(np.max(np.minimum(milp_200["p_ch_wh"], milp_200["p_dis_wh"])))
    phantom_gbp = lp_sol["objective_gbp"] - milp_50["objective_gbp"]
    ok2 = (
        lp_sol["success"]
        and milp_50["success"]
        and milp_200["success"]
        and (phantom_gbp > 500.0)
        and (lp_simul > 10.0)
        and (m50_simul < 1e-6)
        and (m200_simul < 1e-6)
    )
    print(
        f"[{'PASS' if ok2 else 'FAIL'}] 2. Neg-Price LP Trap | LP phantom=+£{phantom_gbp:,.0f} "
        f"(simul={lp_simul:.1f} MW) | MILP simul(-£50/-£200)={m50_simul:.1e}/{m200_simul:.1e} MW"
    )
    all_ok &= ok2

    # --- Test 3: Energy/Mass Conservation + Zero Spurious Freq & H2-Mn Pumping Imbalance (Audits #2 & #3) ---
    bess = LiIonBESS(BESSConfig())
    e0 = bess.e_mwh
    out = bess.step_physics(p_ch_target=40.0, p_dis_target=0.0, eac_action=AssetAction(), freq_draw_pu=0.0)
    expected_e = bess.cfg.eta_self * e0 + bess.cfg.eta_c * out["p_ch_real"] * 0.5
    e_err = abs(bess.e_mwh - expected_e)

    elec = ElectrolyserAsset(ElectrolyserConfig())
    m0 = elec.h2_tank_kg
    e_out = elec.step_physics(p_ch_target=15.0, p_dis_target=0.0, eac_action=AssetAction(), freq_draw_pu=0.0, elec_mode=2, h2_offtake_kg=80.0, lchs_eligible=True)
    m_err = abs(elec.h2_tank_kg - (m0 + e_out["h2_prod_kg"] - e_out["h2_offtake_kg"]))

    # Audit #2: Non-zero frequency drawdown with exact dispatch must yield 0.0 imbalance cashout
    loc_chk = PRESET_LOCATIONS["scotland_south_b6"]
    sc_chk = GBScenarioGenerator(loc_chk, seed=77).generate(n_days=2)
    sc_chk.freq_energy_draw_pu[0] = 0.05  # Large low-frequency discharge draw
    env_freq = GBMarketEnv(LiIonBESS(BESSConfig()), loc_chk, sc_chk, realize_bm_skips=False)
    env_freq.reset()
    _, _, _, rec_freq = env_freq.step(AssetAction(p_dis_wh=10.0, r_dcl=20.0, r_dch=20.0))

    # Audit #3: Active 50 MW H2-Mn flow dispatch must yield 0.0 phantom pumping imbalance
    env_h2mn = GBMarketEnv(H2MnFlowBattery(H2MnFlowConfig()), loc_chk, sc_chk, realize_bm_skips=False)
    env_h2mn.reset()
    _, _, _, rec_h2mn = env_h2mn.step(AssetAction(p_dis_wh=50.0))

    ok3 = (
        (e_err < 1e-6)
        and (m_err < 1e-6)
        and (abs(rec_freq.imbalance_gbp) < 1e-6)
        and (abs(rec_h2mn.imbalance_gbp) < 1e-6)
    )
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. Conservation & Imbalance | BESS err={e_err:.2e} | H2 err={m_err:.2e} | "
        f"Freq Imb=£{rec_freq.imbalance_gbp:.4f} | H2-Mn Pump Imb=£{rec_h2mn.imbalance_gbp:.4f}"
    )
    all_ok &= ok3

    # --- Test 4: Strict Full-Horizon Information Causality (Audit #1) ---
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc_a = GBScenarioGenerator(loc, seed=77).generate(n_days=4)
    rng_scram = np.random.default_rng(999)
    tau = 20
    n_fut = sc_a.n_steps - tau - 1
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        eac_dcl=sc_a.eac_dcl.copy(),
        grid_ci_g_per_kwh=sc_a.grid_ci_g_per_kwh.copy(),
        boundary_constrained=sc_a.boundary_constrained.copy(),
        curtailment_cap_mw=sc_a.curtailment_cap_mw.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng_scram.uniform(-500.0, 5000.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng_scram.uniform(-500.0, 500.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng_scram.uniform(-500.0, 5000.0, size=n_fut)
    sc_b.eac_dcl[tau + 1 :] = rng_scram.uniform(0.0, 200.0, size=n_fut)
    sc_b.grid_ci_g_per_kwh[tau + 1 :] = rng_scram.uniform(0.0, 500.0, size=n_fut)
    sc_b.boundary_constrained[tau + 1 :] = ~sc_b.boundary_constrained[tau + 1 :]
    sc_b.curtailment_cap_mw[tau + 1 :] = rng_scram.uniform(0.0, 1000.0, size=n_fut)
    if sc_b.niv_is_short is not None:
        sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]  # Even tau's realized NIV is unknown at Gate Closure!

    view_a = CausalMarketView(sc_a, tau=tau, oracle=False)
    view_b = CausalMarketView(sc_b, tau=tau, oracle=False)
    hist_ok = bool(np.array_equal(view_a.get_history("da_price", 24), view_b.get_history("da_price", 24)))
    fc_a48 = view_a.get_forecast_window(48)
    fc_b48 = view_b.get_forecast_window(48)
    fc_ok = all(bool(np.array_equal(fc_a48[k], fc_b48[k])) for k in fc_a48)
    dummy_state = LiIonBESS(BESSConfig()).get_state()
    heur = SoCAwareHeuristicStrategy(BESSConfig())
    act_a = heur.act(dummy_state, view_a)
    act_b = heur.act(dummy_state, view_b)
    ok4 = hist_ok and fc_ok and (act_a == act_b)
    print(f"[{'PASS' if ok4 else 'FAIL'}] 4. Full-Horizon Causality | 48-step forecast & strategy actions bit-identical under t>tau scramble")
    all_ok &= ok4

    # --- Test 5: Exact UK DST (46/48/50 SPs) + Multi-SP GC0166 PN Protection (Audit #4) ---
    cal_mar = build_gb_settlement_calendar(dt.date(2026, 3, 28), n_days=3)  # Sun 29 Mar 2026 -> 46 SPs
    cal_oct = build_gb_settlement_calendar(dt.date(2026, 10, 24), n_days=3) # Sun 25 Oct 2026 -> 50 SPs
    mar_counts = [cal_mar["sp_counts"][dt.date(2026, 3, d)] for d in (28, 29, 30)]
    oct_counts = [cal_oct["sp_counts"][dt.date(2026, 10, d)] for d in (24, 25, 26)]
    mono_mar = bool(np.all(np.diff(cal_mar["timestamp_utc"].astype(np.int64)) == 30))
    mono_oct = bool(np.all(np.diff(cal_oct["timestamp_utc"].astype(np.int64)) == 30))
    # Audit #4: 1-SP 20 MW export at 50% SoC + 15 MW DCL leaves MDO > 25 MWh (vs 0 MWh for 4-SP sustained)
    bess_gc = LiIonBESS(BESSConfig(soc_init_frac=0.50))
    mdo_1sp, _ = bess_gc.get_gc0166_declarations(20.0, AssetAction(r_dcl=15.0), forward_pn_mw=(20.0, 0.0, 0.0, 0.0))
    mdo_4sp, _ = bess_gc.get_gc0166_declarations(20.0, AssetAction(r_dcl=15.0), forward_pn_mw=(20.0, 20.0, 20.0, 20.0))
    ok5 = (
        (mar_counts == [48, 46, 48])
        and (oct_counts == [48, 50, 48])
        and mono_mar
        and mono_oct
        and (mdo_1sp > 25.0)
        and (mdo_4sp < 1e-6)
    )
    print(
        f"[{'PASS' if ok5 else 'FAIL'}] 5. DST & GC0166 Multi-SP | Mar={mar_counts} | Oct={oct_counts} | "
        f"MDO(1-SP)={mdo_1sp:.1f} MWh vs MDO(4-SP)={mdo_4sp:.1f} MWh"
    )
    all_ok &= ok5

    # --- Test 6: Safe RL Mid-EFA-Block Masking (Audit #7) + Electrolyser Annex B High-CI (Audit #6) ---
    safe_env = SafeBESSGymEnv(BESSConfig(), loc, sc_a)
    obs, info = safe_env.reset()
    rng_rl = np.random.default_rng(123)
    done = False
    headroom_breaches = 0
    while not done:
        valid = np.where(info["action_mask"])[0]
        act_idx = int(rng_rl.choice(valid))
        p_frac, _ = safe_env._decode_action(act_idx)
        p_mw = p_frac * safe_env.bess_cfg.p_max_mw
        # Check headroom against locked_eac when mid-EFA block
        cur_t = min(safe_env.market_env.t, sc_a.n_steps - 1)
        if int(sc_a.efa_block_id[cur_t]) == safe_env.market_env.active_efa_block:
            lk = safe_env.market_env.locked_eac
            if abs(p_mw) + lk.r_dcl > safe_env.bess_cfg.p_max_mw + 1e-6:
                headroom_breaches += 1
        obs, _, done, _, info = safe_env.step(act_idx)
    bess_rl = safe_env.market_env.asset
    assert isinstance(bess_rl, LiIonBESS)
    soc_arr = np.asarray(bess_rl.soc_trace)
    in_bounds = bool(np.all((soc_arr >= bess_rl.cfg.soc_min_frac - 1e-6) & (soc_arr <= bess_rl.cfg.soc_max_frac + 1e-6)))

    # Audit #6: Electrolyser behind constraint with high national CI (120 > 43.6) must submit BM bid
    fc_annex_b = {
        "da_price": np.full(8, 30.0),
        "bm_bid_price": np.full(8, -40.0),
        "curtailment_cap_mw": np.full(8, 100.0),
        "grid_ci_g_per_kwh": np.full(8, 120.0),  # Above 43.6 g/kWh LCHS grid limit
        "boundary_constrained": np.array([True, True, True, True, False, False, False, False]),
    }
    el_sol_b = solve_electrolyser_3mode_milp(
        ElectrolyserConfig(), PRESET_LOCATIONS["scotland_north_b4"], fc_annex_b, prev_mode=1, h2_tank_init_kg=2000.0
    )
    annex_b_ok = el_sol_b["success"] and (el_sol_b["action0"].elec_mode == 2) and (el_sol_b["action0"].p_bid_bm > 1.0)

    ok6 = (bess_rl.physics_violations == 0) and in_bounds and (headroom_breaches == 0) and annex_b_ok
    print(
        f"[{'PASS' if ok6 else 'FAIL'}] 6. Safe RL & Annex B | 0 physics/SoC/mid-EFA breaches | "
        f"High-CI Annex B bid={el_sol_b['action0'].p_bid_bm:.1f} MW"
    )
    all_ok &= ok6

    print("=" * 95)
    return bool(all_ok)


# =============================================================================
# 10. RUNNABLE END-TO-END DEMONSTRATION & BENCHMARK SUITE
# =============================================================================


def main() -> None:
    # 1. Run mandatory invariant suite first
    all_passed = run_invariant_tests()
    if not all_passed:
        raise RuntimeError("One or more physics/causality invariants failed!")

    # 2. 14-Day CRN Strategy Ladder Benchmark on 50 MW / 100 MWh 2-Hour LFP BESS
    print("\n" + "=" * 95)
    print("BENCHMARK 1: 14-DAY CRN GB BESS STRATEGY LADDER (50 MW / 100 MWh LFP, 47% BM SKIP RATE)")
    print("=" * 95)
    bess_cfg = BESSConfig()
    loc_b6 = PRESET_LOCATIONS["scotland_south_b6"]
    scenario_14d = GBScenarioGenerator(loc_b6, seed=2026).generate(
        start_date=dt.date(2026, 10, 18), n_days=14
    )

    ladder = [
        (
            RollingMPCBESSStrategy("0. Oracle MILP (0% Skip Ceiling)", bess_cfg, horizon_steps=96, alpha_bm_acc=1.0, terminal_val_gbp_per_mwh=45.0, uses_oracle=True),
            False,  # realize_bm_skips=False -> theoretical ceiling
        ),
        (
            RollingMPCBESSStrategy("0b. Oracle MILP (47% Realized Skips)", bess_cfg, horizon_steps=96, alpha_bm_acc=1.0, terminal_val_gbp_per_mwh=45.0, uses_oracle=True),
            True,
        ),
        (
            RollingMPCBESSStrategy("4. Skip-Aware 48h MPC (53% Acc)", bess_cfg, horizon_steps=96, alpha_bm_acc=0.53, terminal_val_gbp_per_mwh=45.0, uses_oracle=False),
            True,
        ),
        (
            RollingMPCBESSStrategy("3. 48h MPC (Naive BM, Noisy)", bess_cfg, horizon_steps=96, alpha_bm_acc=1.0, terminal_val_gbp_per_mwh=45.0, uses_oracle=False),
            True,
        ),
        (
            RollingMPCBESSStrategy("2. Naive 24h MPC (No Term Val, Noisy)", bess_cfg, horizon_steps=48, alpha_bm_acc=1.0, terminal_val_gbp_per_mwh=0.0, uses_oracle=False),
            True,
        ),
        (
            SoCAwareHeuristicStrategy(bess_cfg, eac_share=0.35),
            True,
        ),
    ]

    raw_results = []
    for idx_s, (strat, realize_skips) in enumerate(ladder, start=1):
        t_s = time.perf_counter()
        asset_inst = LiIonBESS(bess_cfg)
        recs, finished_asset = run_crn_episode(
            asset_inst, loc_b6, scenario_14d, strat, realize_bm_skips=realize_skips
        )
        assert isinstance(finished_asset, LiIonBESS)
        times = getattr(strat, "solve_times_ms", [])
        elapsed_s = time.perf_counter() - t_s
        med_str = f", median {float(np.median(times)):.1f} ms" if times else ""
        print(f"  [{idx_s}/{len(ladder)}] {strat.name:<38} done in {elapsed_s:4.1f}s ({len(times)} solves{med_str})", flush=True)
        raw_results.append((strat.name, recs, finished_asset, times))

    # Compute Oracle 0% skip ceiling as 100% capture denominator
    oracle_years = (len(raw_results[0][1]) * 0.5) / 8760.0
    oracle_net_k = sum(r.net_profit_gbp for r in raw_results[0][1]) / (bess_cfg.p_max_mw * 1000.0 * oracle_years)

    kpis = [
        compute_bess_kpi(name, recs, ast, oracle_net_k, times)
        for name, recs, ast, times in raw_results
    ]
    print(format_kpi_table(kpis))

    # 3. Multi-Technology Showcase: 20 MW PEM Electrolyser (LCHS v4 + EII/BICS Levy Sensitivity)
    print("\n" + "=" * 95)
    print("BENCHMARK 2: 20 MW PEM ELECTROLYSER 3-MODE MILP (LCHS v4 GATE & EII/BICS LEVY TOGGLE)")
    print("=" * 95)
    elec_cfg = ElectrolyserConfig()
    sc_7d = GBScenarioGenerator(PRESET_LOCATIONS["scotland_north_b4"], seed=2026).generate(n_days=7)
    for bics_flag in (True, False):
        loc_el = dataclasses.replace(PRESET_LOCATIONS["scotland_north_b4"], bics_eii_exempt=bics_flag)
        el_asset = ElectrolyserAsset(elec_cfg)
        el_strat = ElectrolyserMPCStrategy(elec_cfg, loc_el, horizon_steps=96)
        el_recs, el_done = run_crn_episode(el_asset, loc_el, sc_7d, el_strat)
        assert isinstance(el_done, ElectrolyserAsset)
        net_gbp = sum(r.net_profit_gbp for r in el_recs)
        h2_kg = el_done.total_h2_prod_kg
        lchs_pct = 100.0 * el_done.lchs_compliant_h2_kg / max(h2_kg, 1e-9)
        med_ms = float(np.median(el_strat.solve_times_ms))
        print(
            f"  BICS/EII Exempt={str(bics_flag):<5} | 7d Net Margin: £{net_gbp:>10,.0f} | "
            f"H2 Produced: {h2_kg:>7,.0f} kg | LCHS v4 Compliance: {lchs_pct:5.1f}% | "
            f"Cold Starts: {el_done.cold_starts} | Median MILP: {med_ms:4.1f} ms"
        )

    # 4. Multi-Technology Showcase: 50 MW / 600 MWh (12h) H2-Mn Flow Battery + Ofgem LDES Cap-and-Floor
    print("\n" + "=" * 95)
    print("BENCHMARK 3: 50 MW / 600 MWh (12h) H2-Mn FLOW BATTERY & OFGEM LDES CAP-AND-FLOOR")
    print("=" * 95)
    flow_cfg = H2MnFlowConfig()
    flow_asset = H2MnFlowBattery(flow_cfg)
    flow_strat = H2MnFlowMPCStrategy(flow_cfg, horizon_steps=192, alpha_bm_acc=0.53)
    flow_recs, flow_done = run_crn_episode(flow_asset, loc_b6, scenario_14d, flow_strat)
    assert isinstance(flow_done, H2MnFlowBattery)
    yrs_14d = (len(flow_recs) * 0.5) / 8760.0
    ann_merch_per_mw = sum(r.net_profit_gbp for r in flow_recs) / (flow_cfg.p_max_mw * yrs_14d)
    cf_res = flow_done.apply_ldes_cap_and_floor(ann_merch_per_mw, realized_availability=0.98)
    print(
        f"  Annualized Merchant: £{cf_res['merchant_gbp_per_mw_yr']/1000:6.1f}k/MW/yr | "
        f"LDES Settled ({cf_res['regime']}): £{cf_res['settled_gbp_per_mw_yr']/1000:6.1f}k/MW/yr | "
        f"Median 4-Day MILP: {float(np.median(flow_strat.solve_times_ms)):4.1f} ms"
    )
    print("=" * 95)


if __name__ == "__main__":
    main()