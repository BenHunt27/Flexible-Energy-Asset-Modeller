"""
Stage 3: Decoupled PyPSA-GB (Layer 1) -> Flexibility Simulator (Layer 2) Bridge
===============================================================================

Connects offline PyPSA-GB v2.3.0 Stage 1 (copperplate wholesale market & carrier
dispatch) and Stage 2 (17-zone / 32-bus boundary flows, thermal limits, wind
curtailment, and redispatch prices) CSV/Parquet/NetCDF exports directly into
`gb_flex_sim.py` (`MarketScenario` + `HistoricalGBMarketEnv`) without introducing
any `pypsa` or `xarray` dependency into your Python 3.13 virtual environment.

Key Capabilities:
1. Strict DST-Safe Resampling (Hourly UTC -> 46/48/50-SP 30-Min UTC Spine):
   Uses UTC hour-floor matching (`datetime64[h]`) with automatic native 30-min
   preservation so UK spring-forward (46 SP) and autumn-fallback (50 SP) days
   never suffer duplicate, shifted, or dropped timestamps.
2. Stage 1 & Stage 2 Schema-Flexible Readers (CSV, Parquet, or In-Memory Records):
   - Stage 1: National copperplate `da_price`, optional `id_price`, `sip_price`,
     explicit `grid_ci_g_per_kwh`, or hourly carrier generation mix (CCGT, OCGT,
     coal, biomass, interconnectors, wind, solar, nuclear, hydro) converted into
     analytical GB operational carbon intensity for UK LCHS v4 gating.
   - Stage 2: Long-format (`boundary`, `flow_mw`, `limit_mw`, `curtailment_mw`)
     or wide-format (`B6_flow_mw`, `B6_limit_mw`, `B6_curtailment_mw`) boundary
     tables, directional or absolute thermal binding checks (`flow >= 0.95*limit`),
     explicit shadow-price binding flags, redispatch Bid/Offer stacks, and NIV.
3. Policy & Scenario-Year Overlays (2030 / 2035 Counterfactuals):
   - P462 toggle: Pre-P462 negative CfD/RO curtailment floors vs. Post-P462
     compressed floors behind B4 / B6 / EC5.
   - Future-year EAC saturation scaling (e.g., 0.70x 2030 DFR cannibalization)
     or explicit NESO EAC CSV overlay while preserving negative DRH clearing sign.
4. Parquet Lake Caching & JSON Scenario Audit Sidecar:
   Saves UTC-indexed Parquet under `data/lake/pypsa_gb_<scenario_name>/` that
   reloads 1-to-1 through `GBDataLakeBuilder.load_scenario_parquet()` and DuckDB.
5. 10 Offline-Safe Verification Tests & 2030 Multi-Asset Backtest Demo:
   Covers DST 46/48/50 SP resampling, native 30-min preservation, directional
   constraints, P462 toggling, carrier-to-LCHS carbon math, EAC scaling, CSV/
   Parquet roundtrips, zero-lookahead scramble invariance, error handling, and
   end-to-end 2030 BESS + PEM Electrolyser + H2-Mn Flow backtests.

CLI Usage:
    # 1. Wire modular files into src/gbflex/, scripts/, tests/ and run all 10 tests:
    python pypsa_gb_bridge.py --install-modules --test

    # 2. Run a 7-day 2030 North Scotland (B4) multi-asset demo (BESS + PEM + H2-Mn):
    python pypsa_gb_bridge.py --demo

    # 3. Convert real offline PyPSA-GB exports on your PC into a Parquet scenario:
    python pypsa_gb_bridge.py --export-dir "C:\\ModellingProjects\\PyPSA-GB\\resources\\market" ^
        --scenario-name pypsa_2030_ht --location scotland_south_b6 --start 2030-01-01 --days 14
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Optional columnar dependencies (graceful degradation for lightweight CI)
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

from gb_flex_sim import (
    BESSConfig,
    BoundaryZone,
    ElectrolyserAsset,
    ElectrolyserConfig,
    ElectrolyserMPCStrategy,
    H2MnFlowBattery,
    H2MnFlowConfig,
    H2MnFlowMPCStrategy,
    LiIonBESS,
    LocationConfig,
    MarketScenario,
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SoCAwareHeuristicStrategy,
    build_gb_settlement_calendar,
    compute_bess_kpi,
    format_kpi_table,
)
from stage2_data_pipeline import (
    GBDataLakeBuilder,
    HistoricalCausalView,
    NESODataClient,
    _ffill_bfill_1d,
    run_historical_crn_episode,
)


# =============================================================================
# 1. CONFIGURATION & GB OPERATIONAL CARRIER EMISSION FACTORS
# =============================================================================

# Standard GB direct/operational emission factors (gCO2e / kWh) for deriving
# grid carbon intensity from PyPSA-GB Stage 1/2 carrier dispatch outputs.
DEFAULT_CARRIER_EF_G_PER_KWH: Dict[str, float] = {
    "ccgt": 394.0,
    "natural_gas": 394.0,
    "gas": 394.0,
    "ocgt": 550.0,
    "coal": 937.0,
    "oil": 935.0,
    "diesel": 800.0,
    "chp": 300.0,
    "biomass": 120.0,
    "interconnector": 150.0,
    "imports": 150.0,
    "wind": 0.0,
    "onwind": 0.0,
    "offwind": 0.0,
    "onshore_wind": 0.0,
    "offshore_wind": 0.0,
    "solar": 0.0,
    "pv": 0.0,
    "nuclear": 0.0,
    "hydro": 0.0,
    "large_hydro": 0.0,
    "small_hydro": 0.0,
    "pumped_hydro": 0.0,
    "phs": 0.0,
    "battery": 0.0,
    "bess": 0.0,
    "storage": 0.0,
    "ldes": 0.0,
    "hydrogen": 0.0,
    "h2_turbine": 0.0,
}

# Column aliases accepted when reading PyPSA-GB Stage 1 / Stage 2 CSV or Parquet exports
_TS_ALIASES: Tuple[str, ...] = (
    "timestamp_utc",
    "snapshot",
    "snapshots",
    "datetime",
    "DATETIME",
    "timestamp",
    "Timestamp",
    "time",
    "date_time",
)
_DA_PRICE_ALIASES: Tuple[str, ...] = (
    "da_price",
    "marginal_price",
    "copperplate_price",
    "wholesale_price",
    "price_gbp_mwh",
    "price",
    "Price",
    "bus0_marginal_price",
)


@dataclass(frozen=True)
class PyPSAGBBridgeConfig:
    """
    Configuration controlling how offline PyPSA-GB Stage 1 & Stage 2 outputs are
    mapped into a Layer 2 `MarketScenario`.
    """

    scenario_name: str = "pypsa_gb_2030"
    binding_threshold: float = 0.95             # Flow >= 95% of thermal limit -> constrained
    use_abs_flow: bool = False                  # False = directional export flow; True = |flow|
    default_bm_offer_spread_gbp: float = 28.0   # Fallback Offer spread over DA when Stage 2 omits prices
    default_bm_bid_spread_gbp: float = 25.0     # Fallback unconstrained Bid discount below DA
    pre_p462_bid_floor_gbp: float = -55.0       # Constrained wind subsidy bid floor (pre-P462)
    post_p462_bid_floor_gbp: float = -10.0      # Compressed bid floor under BSC P462
    apply_p462_override_to_explicit_bids: bool = True  # Lift deeply negative explicit bids when p462_active=True
    eac_scale_factor: float = 1.0               # Future-year EAC saturation multiplier (e.g. 0.70 for 2030)
    default_grid_ci_g_per_kwh: float = 85.0     # Fallback if neither explicit CI nor carrier mix exists
    constrained_ci_cap_g_per_kwh: float = 35.0  # Low-carbon cap when fallback CI is used behind wind constraint
    max_gap_warning_sps: int = 4                # Warn if > 2 hours (4 SPs) are forward-filled
    seed: int = 2026

    def __post_init__(self) -> None:
        if not (0.0 < self.binding_threshold <= 1.0):
            raise ValueError(f"binding_threshold must lie in (0, 1], got {self.binding_threshold}.")
        if self.eac_scale_factor < 0.0:
            raise ValueError(f"eac_scale_factor must be >= 0.0, got {self.eac_scale_factor}.")
        if self.pre_p462_bid_floor_gbp > self.post_p462_bid_floor_gbp:
            raise ValueError(
                "pre_p462_bid_floor_gbp should be <= post_p462_bid_floor_gbp "
                f"(got {self.pre_p462_bid_floor_gbp} > {self.post_p462_bid_floor_gbp})."
            )


# =============================================================================
# 2. TIMESTAMP NORMALIZATION, CARRIER CARBON INTENSITY & TABLE READERS
# =============================================================================


def _to_dt64m(value: Any) -> np.datetime64:
    """
    Convert any timestamp representation (ISO string, Python datetime, pandas Timestamp,
    or numpy datetime64) cleanly into UTC minute-precision `np.datetime64`.
    """
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[m]")
    if HAS_PANDAS and isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return np.datetime64(value.to_pydatetime(), "m")
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return np.datetime64(value, "m")
    raw = str(value).strip()
    if not raw:
        raise ValueError("Empty timestamp string encountered in PyPSA-GB input.")
    s = raw.replace("Z", "+00:00").replace(" ", "T")
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return np.datetime64(parsed, "m")


def _parse_optional_float(val: Any) -> float:
    """Parse optional numeric cell into float or NaN."""
    if val is None or val == "":
        return float("nan")
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _parse_optional_bool(val: Any) -> Optional[bool]:
    """Parse optional boolean flag from CSV/DataFrame cell."""
    if val is None or val == "":
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.number)):
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return bool(val != 0)
    s = str(val).strip().lower()
    if s in ("true", "t", "1", "yes", "y"):
        return True
    if s in ("false", "f", "0", "no", "n"):
        return False
    return None


def _pick_first_present(row: Dict[str, Any], candidates: Sequence[str]) -> Any:
    """Return the first non-empty field value matching any candidate alias."""
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def compute_carrier_carbon_intensity(
    carrier_dispatch_mw: Dict[str, float],
    emission_factors: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute operational GB grid carbon intensity (gCO2e/kWh) from a single timestep's
    PyPSA-GB carrier generation dictionary `{carrier_name: generation_mw}`.

    Ignores negative charging/export flows (only positive generation injects carbon)
    and returns NaN if total positive generation is zero.
    """
    ef_map = emission_factors or DEFAULT_CARRIER_EF_G_PER_KWH
    total_gen_mw = 0.0
    total_emissions_g_per_h = 0.0  # MW * (g/kWh) scaled identically in numerator & denominator

    for raw_name, mw in carrier_dispatch_mw.items():
        if mw is None or not math.isfinite(mw) or mw <= 0.0:
            continue
        key = str(raw_name).strip().lower()
        for prefix in ("gen_", "dispatch_", "p_", "mw_"):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        for suffix in ("_mw", "_gen", "_generation"):
            if key.endswith(suffix):
                key = key[: -len(suffix)]
        if key in ef_map:
            total_gen_mw += float(mw)
            total_emissions_g_per_h += float(mw) * float(ef_map[key])

    if total_gen_mw <= 1e-9:
        return float("nan")
    return total_emissions_g_per_h / total_gen_mw


def _read_tabular_file(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Read either a `.csv` (pure stdlib) or `.parquet` (pandas+pyarrow) table into
    a list of row dictionaries.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PyPSA-GB export file not found: {p.resolve()}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"CSV file has no header row: {p.resolve()}")
            return list(reader)
    if suffix in (".parquet", ".pq"):
        if not (HAS_PANDAS and HAS_PYARROW):
            raise ImportError(
                f"Reading Parquet file '{p.name}' requires 'pandas' and 'pyarrow'. "
                "Install with: pip install pandas pyarrow"
            )
        df = pd.read_parquet(p)
        if df.index.name and df.index.name not in df.columns:
            df = df.reset_index()
        return df.to_dict(orient="records")
    raise ValueError(f"Unsupported PyPSA-GB file extension '{suffix}' for {p.name}; use .csv or .parquet.")


def _align_timestamped_map_to_spine(
    ts_map: Dict[np.datetime64, float],
    spine_utc_m: np.ndarray,
    allow_hourly_fallback: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Align a UTC-timestamped series onto the 30-min DST-safe settlement spine.

    Resolution Priority (preserves native 30-min granularity while seamlessly
    expanding hourly PyPSA-GB outputs across 46/48/50-SP clock-change days):
      1. Exact minute match (`spine_utc_m[t]`)
      2. If absent and `allow_hourly_fallback=True`, exact UTC hour-floor match
         (`spine_utc_m[t].astype('datetime64[h]').astype('datetime64[m]')`)

    Returns:
        (aligned_array_with_nans, n_matched_slots)
    """
    T = len(spine_utc_m)
    out = np.full(T, np.nan, dtype=np.float64)
    if not ts_map or T == 0:
        return out, 0

    spine_utc_h = spine_utc_m.astype("datetime64[h]").astype("datetime64[m]")
    matched = 0
    for i in range(T):
        ts_m = spine_utc_m[i]
        val = ts_map.get(ts_m)
        if val is None and allow_hourly_fallback:
            val = ts_map.get(spine_utc_h[i])
        if val is not None and math.isfinite(val):
            out[i] = float(val)
            matched += 1
    return out, matched


def _align_bool_map_to_spine(
    ts_map: Dict[np.datetime64, bool],
    spine_utc_m: np.ndarray,
    allow_hourly_fallback: bool = True,
) -> Tuple[np.ndarray, int]:
    """Align a UTC-timestamped boolean map onto the 30-min spine (exact minute -> hour floor)."""
    T = len(spine_utc_m)
    out = np.zeros(T, dtype=bool)
    if not ts_map or T == 0:
        return out, 0

    spine_utc_h = spine_utc_m.astype("datetime64[h]").astype("datetime64[m]")
    matched = 0
    for i in range(T):
        val = ts_map.get(spine_utc_m[i])
        if val is None and allow_hourly_fallback:
            val = ts_map.get(spine_utc_h[i])
        if val is not None:
            out[i] = bool(val)
            matched += 1
    return out, matched


# =============================================================================
# 3. PYPSA-GB BRIDGE ENGINE
# =============================================================================


class PyPSAGBBridge:
    """
    Offline Layer 1 -> Layer 2 bridge converting PyPSA-GB Stage 1 (copperplate)
    and Stage 2 (constrained zonal/nodal redispatch) exports into DST-safe
    `MarketScenario` objects and Parquet lake partitions for `gb_flex_sim.py`.
    """

    def __init__(
        self,
        config: Optional[PyPSAGBBridgeConfig] = None,
        lake_dir: Union[str, Path] = Path("data/lake"),
        carrier_emission_factors: Optional[Dict[str, float]] = None,
    ):
        self.cfg = config or PyPSAGBBridgeConfig()
        self.lake_dir = Path(lake_dir)
        self.emission_factors = dict(DEFAULT_CARRIER_EF_G_PER_KWH)
        if carrier_emission_factors:
            self.emission_factors.update({k.lower(): float(v) for k, v in carrier_emission_factors.items()})

    def parse_stage1_records(
        self, records: Sequence[Dict[str, Any]]
    ) -> Tuple[Dict[str, Dict[np.datetime64, float]], Dict[str, int]]:
        """
        Parse Stage 1 copperplate market rows into UTC-keyed maps for:
          - `da_price` (required)
          - `id_price`, `sip_price`, `grid_ci_g_per_kwh` (optional; derives CI from carrier mix if absent)
        Deduplicates repeated timestamps deterministically (keeping last finite value).
        """
        da_map: Dict[np.datetime64, float] = {}
        id_map: Dict[np.datetime64, float] = {}
        sip_map: Dict[np.datetime64, float] = {}
        ci_map: Dict[np.datetime64, float] = {}
        seen_ts: set[np.datetime64] = set()
        dup_count = 0
        derived_ci_count = 0

        for row in records:
            ts_raw = _pick_first_present(row, _TS_ALIASES)
            if ts_raw is None:
                continue
            ts = _to_dt64m(ts_raw)
            if ts in seen_ts:
                dup_count += 1
            seen_ts.add(ts)

            da_val = _parse_optional_float(_pick_first_present(row, _DA_PRICE_ALIASES))
            if math.isfinite(da_val):
                da_map[ts] = da_val

            id_val = _parse_optional_float(_pick_first_present(row, ("id_price", "intraday_price", "mid_price")))
            if math.isfinite(id_val):
                id_map[ts] = id_val

            sip_val = _parse_optional_float(_pick_first_present(row, ("sip_price", "imbalance_price", "ssp")))
            if math.isfinite(sip_val):
                sip_map[ts] = sip_val

            ci_val = _parse_optional_float(
                _pick_first_present(row, ("grid_ci_g_per_kwh", "carbon_intensity", "grid_ci", "ci_g_per_kwh"))
            )
            if math.isfinite(ci_val):
                ci_map[ts] = max(0.0, ci_val)
            else:
                # Attempt analytical carrier-mix emission derivation from any carrier columns present
                carrier_vals: Dict[str, float] = {}
                for k, v in row.items():
                    if k in _TS_ALIASES or k in _DA_PRICE_ALIASES:
                        continue
                    f_v = _parse_optional_float(v)
                    if math.isfinite(f_v):
                        carrier_vals[k] = f_v
                derived = compute_carrier_carbon_intensity(carrier_vals, self.emission_factors)
                if math.isfinite(derived):
                    ci_map[ts] = derived
                    derived_ci_count += 1

        if not da_map:
            raise ValueError(
                "PyPSA-GB Stage 1 table contains no valid Day-Ahead price column. "
                f"Expected one of {_DA_PRICE_ALIASES} paired with a timestamp column in {_TS_ALIASES}."
            )

        return (
            {"da_price": da_map, "id_price": id_map, "sip_price": sip_map, "grid_ci": ci_map},
            {"stage1_rows": len(records), "stage1_duplicates": dup_count, "derived_ci_rows": derived_ci_count},
        )

    def parse_stage2_records(
        self,
        records: Sequence[Dict[str, Any]],
        boundary_name: str,
    ) -> Tuple[Dict[str, Dict[np.datetime64, Any]], Dict[str, int]]:
        """
        Parse Stage 2 constrained-network / redispatch rows for `boundary_name` (e.g. 'B4', 'B6', 'EC5').

        Supports BOTH:
          - Long schema: columns `timestamp_utc`, `boundary`, `flow_mw`, `limit_mw`, `curtailment_mw`, ...
          - Wide schema: columns `timestamp_utc`, `B6_flow_mw`, `B6_limit_mw`, `B6_curtailment_mw`, ...
          - Optional explicit `boundary_constrained`, `bm_bid_price`, `bm_offer_price`,
            `niv_mw` / `net_redispatch_mw` / (`turn_up_mw`, `turn_down_mw`), and `sip_price`.
        """
        bnd_u = boundary_name.upper().strip()
        bnd_l = bnd_u.lower()
        con_map: Dict[np.datetime64, bool] = {}
        curt_map: Dict[np.datetime64, float] = {}
        bid_map: Dict[np.datetime64, float] = {}
        off_map: Dict[np.datetime64, float] = {}
        niv_map: Dict[np.datetime64, float] = {}
        sip_map: Dict[np.datetime64, float] = {}
        matched_rows = 0

        for row in records:
            ts_raw = _pick_first_present(row, _TS_ALIASES)
            if ts_raw is None:
                continue
            ts = _to_dt64m(ts_raw)

            # Long-schema boundary filter (skip unrelated boundaries cleanly)
            row_bnd = row.get("boundary") or row.get("Boundary") or row.get("corridor")
            if row_bnd not in (None, ""):
                if bnd_u != "NONE" and str(row_bnd).upper().strip() != bnd_u:
                    continue

            matched_rows += 1

            # 1. Boundary constraint status (explicit flag OR flow >= binding_threshold * limit)
            if bnd_u != "NONE":
                exp_flag = _parse_optional_bool(
                    _pick_first_present(
                        row,
                        (
                            f"{bnd_u}_constrained",
                            f"{bnd_l}_constrained",
                            "boundary_constrained",
                            "constrained",
                            "is_constrained",
                        ),
                    )
                )
                flow_v = _parse_optional_float(
                    _pick_first_present(row, (f"{bnd_u}_flow_mw", f"{bnd_l}_flow_mw", "flow_mw", "Flow", "flow"))
                )
                lim_v = _parse_optional_float(
                    _pick_first_present(row, (f"{bnd_u}_limit_mw", f"{bnd_l}_limit_mw", "limit_mw", "Limit", "limit"))
                )
                if exp_flag is not None:
                    con_map[ts] = exp_flag
                elif math.isfinite(flow_v) and math.isfinite(lim_v) and lim_v > 0.0:
                    eff_flow = abs(flow_v) if self.cfg.use_abs_flow else flow_v
                    con_map[ts] = bool(eff_flow >= self.cfg.binding_threshold * lim_v)

                curt_v = _parse_optional_float(
                    _pick_first_present(
                        row,
                        (
                            f"{bnd_u}_curtailment_mw",
                            f"{bnd_l}_curtailment_mw",
                            "curtailment_mw",
                            "wind_curtailment_mw",
                            "curtailment_cap_mw",
                        ),
                    )
                )
                if math.isfinite(curt_v):
                    curt_map[ts] = max(0.0, curt_v)

            # 2. Marginal BM redispatch Bid & Offer prices
            bid_v = _parse_optional_float(
                _pick_first_present(
                    row,
                    (
                        f"{bnd_u}_bm_bid_price",
                        f"{bnd_l}_bm_bid_price",
                        "bm_bid_price",
                        "redispatch_bid_price",
                        "curtailment_bid_price",
                    ),
                )
            )
            if math.isfinite(bid_v):
                bid_map[ts] = bid_v

            off_v = _parse_optional_float(
                _pick_first_present(
                    row,
                    (
                        f"{bnd_u}_bm_offer_price",
                        f"{bnd_l}_bm_offer_price",
                        "bm_offer_price",
                        "redispatch_offer_price",
                        "replacement_offer_price",
                    ),
                )
            )
            if math.isfinite(off_v):
                off_map[ts] = off_v

            # 3. Net Imbalance Volume / Net Redispatch Direction (>0 Short/Offer, <=0 Long/Bid)
            niv_v = _parse_optional_float(
                _pick_first_present(row, ("niv_mw", "net_imbalance_volume", "net_redispatch_mw"))
            )
            if math.isfinite(niv_v):
                niv_map[ts] = niv_v
            else:
                up_v = _parse_optional_float(_pick_first_present(row, ("turn_up_mw", "redispatch_up_mw", "offer_volume_mw")))
                dn_v = _parse_optional_float(_pick_first_present(row, ("turn_down_mw", "redispatch_down_mw", "bid_volume_mw")))
                if math.isfinite(up_v) or math.isfinite(dn_v):
                    niv_map[ts] = (up_v if math.isfinite(up_v) else 0.0) - (dn_v if math.isfinite(dn_v) else 0.0)

            sip_v = _parse_optional_float(_pick_first_present(row, ("sip_price", "imbalance_price")))
            if math.isfinite(sip_v):
                sip_map[ts] = sip_v

        return (
            {
                "boundary_constrained": con_map,
                "curtailment_cap_mw": curt_map,
                "bm_bid_price": bid_map,
                "bm_offer_price": off_map,
                "niv_mw": niv_map,
                "sip_price": sip_map,
            },
            {"stage2_matched_rows": matched_rows},
        )

    def build_scenario(
        self,
        start_date: dt.date,
        n_days: int,
        location: LocationConfig,
        stage1_records: Sequence[Dict[str, Any]],
        stage2_records: Optional[Sequence[Dict[str, Any]]] = None,
        eac_map: Optional[Dict[np.datetime64, Dict[str, float]]] = None,
        freq_energy_draw_pu: Optional[np.ndarray] = None,
        causal_forecasts: Optional[Dict[str, np.ndarray]] = None,
        save_to_lake: bool = False,
    ) -> Tuple[MarketScenario, Dict[str, Any], Optional[Path]]:
        """
        Assemble a DST-safe Layer 2 `MarketScenario` from PyPSA-GB Stage 1 + Stage 2
        records, applying `location` policy flags (`active_boundary`, `p462_active`)
        and optional future-year EAC saturation scaling.
        """
        cal = build_gb_settlement_calendar(start_date, n_days)
        ts_utc = cal["timestamp_utc"]
        sdate = cal["settlement_date"]
        sp = cal["settlement_period"]
        efa = cal["efa_block_id"]
        T = len(ts_utc)

        # 1. Stage 1 Copperplate Wholesale & Carbon Intensity alignment
        s1_maps, s1_stats = self.parse_stage1_records(stage1_records)
        da_raw, _ = _align_timestamped_map_to_spine(s1_maps["da_price"], ts_utc)
        da_arr, miss_da = _ffill_bfill_1d(da_raw, default_fill=65.0)

        id_raw, n_id = _align_timestamped_map_to_spine(s1_maps["id_price"], ts_utc)
        if n_id > 0:
            id_arr, miss_id = _ffill_bfill_1d(id_raw, default_fill=float(np.nanmedian(da_arr)))
        else:
            id_arr = da_arr.copy()
            miss_id = 0

        ci_raw, n_ci = _align_timestamped_map_to_spine(s1_maps["grid_ci"], ts_utc)
        has_explicit_ci = n_ci > 0
        if has_explicit_ci:
            ci_arr, miss_ci = _ffill_bfill_1d(ci_raw, default_fill=self.cfg.default_grid_ci_g_per_kwh)
        else:
            ci_arr = np.full(T, self.cfg.default_grid_ci_g_per_kwh, dtype=np.float64)
            miss_ci = T

        # 2. Stage 2 Boundary Constraints, Curtailment Caps, BM Stacks & NIV
        bnd_name = location.active_boundary.value
        if stage2_records:
            s2_maps, s2_stats = self.parse_stage2_records(stage2_records, boundary_name=bnd_name)
        else:
            s2_maps = {
                "boundary_constrained": {},
                "curtailment_cap_mw": {},
                "bm_bid_price": {},
                "bm_offer_price": {},
                "niv_mw": {},
                "sip_price": {},
            }
            s2_stats = {"stage2_matched_rows": 0}

        if location.active_boundary != BoundaryZone.NONE:
            con_arr, n_con_matched = _align_bool_map_to_spine(s2_maps["boundary_constrained"], ts_utc)
        else:
            con_arr = np.zeros(T, dtype=bool)
            n_con_matched = 0

        curt_raw, n_curt = _align_timestamped_map_to_spine(s2_maps["curtailment_cap_mw"], ts_utc)
        if n_curt > 0:
            cap_arr = np.where(np.isfinite(curt_raw), curt_raw, location.curtailment_max_mw)
        else:
            cap_arr = np.full(T, location.curtailment_max_mw, dtype=np.float64)

        # If CI was fallback-only (no explicit CI or carrier mix), reflect low-CI curtailed wind hours
        if not has_explicit_ci and np.any(con_arr):
            ci_arr = np.where(con_arr, np.minimum(ci_arr, self.cfg.constrained_ci_cap_g_per_kwh), ci_arr)

        # BM Offer prices (explicit Stage 2 -> fallback DA + spread)
        off_raw, n_off = _align_timestamped_map_to_spine(s2_maps["bm_offer_price"], ts_utc)
        bm_off_arr = np.where(np.isfinite(off_raw), off_raw, da_arr + self.cfg.default_bm_offer_spread_gbp)

        # BM Bid prices with BSC P462 negative subsidy floor sensitivity
        bid_raw, n_bid = _align_timestamped_map_to_spine(s2_maps["bm_bid_price"], ts_utc)
        has_exp_bid = np.isfinite(bid_raw)
        fallback_bid = da_arr - self.cfg.default_bm_bid_spread_gbp
        bm_bid_arr = np.where(has_exp_bid, bid_raw, fallback_bid)

        if location.active_boundary != BoundaryZone.NONE and np.any(con_arr):
            if location.p462_active:
                # Post-P462: wind stops bidding deep CfD/RO negative floors -> compressed toward -£10/MWh
                p462_floor = self.cfg.post_p462_bid_floor_gbp
                if self.cfg.apply_p462_override_to_explicit_bids:
                    con_bid = np.where(
                        has_exp_bid,
                        np.maximum(bm_bid_arr, p462_floor),
                        np.minimum(fallback_bid, p462_floor),
                    )
                else:
                    con_bid = np.where(has_exp_bid, bm_bid_arr, np.minimum(fallback_bid, p462_floor))
            else:
                # Pre-P462: wind bids negative subsidy floor behind active B4/B6/EC5 constraints
                pre_floor = self.cfg.pre_p462_bid_floor_gbp
                con_bid = np.where(has_exp_bid, bm_bid_arr, np.minimum(fallback_bid, pre_floor))
            bm_bid_arr = np.where(con_arr, con_bid, bm_bid_arr)

        # Realized national NIV direction (>0 Short / Offers open; <=0 Long / Bids open)
        niv_raw, n_niv = _align_timestamped_map_to_spine(s2_maps["niv_mw"], ts_utc)
        # System Imbalance Price (Stage 2 SIP -> Stage 1 SIP -> PAR1 marginal balancing action)
        sip_s2, _ = _align_timestamped_map_to_spine(s2_maps["sip_price"], ts_utc)
        sip_s1, _ = _align_timestamped_map_to_spine(s1_maps["sip_price"], ts_utc)
        sip_combined = np.where(np.isfinite(sip_s2), sip_s2, sip_s1)

        if n_niv > 0:
            niv_is_short = np.where(
                np.isfinite(niv_raw),
                niv_raw > 0.0,
                np.where(np.isfinite(sip_combined), sip_combined >= da_arr, False),
            )
        elif np.any(np.isfinite(sip_combined)):
            niv_is_short = np.where(np.isfinite(sip_combined), sip_combined >= da_arr, False)
        else:
            # Deterministic diurnal fallback when neither NIV nor SIP is exported
            hod = ((sp - 1) * 0.5) % 24.0
            niv_is_short = (da_arr >= float(np.median(da_arr))) & (~con_arr) & (hod >= 7.0)

        # Fill missing SIP using GB single-price PAR1 logic (Short -> Offer, Long -> Bid)
        par1_sip = np.where(niv_is_short, bm_off_arr, bm_bid_arr)
        sip_arr = np.where(np.isfinite(sip_combined), sip_combined, par1_sip)

        # 3. EAC Clearing Prices (optional external overlay + future-year saturation scaling)
        # Use calibrated blended GB averages when no EAC map is supplied (not constant £18.50 24/7!)
        blended_eac_defaults: Dict[str, float] = {
            "eac_dcl": 4.20,
            "eac_dch": 3.10,
            "eac_dml": 6.40,
            "eac_dmh": 4.50,
            "eac_drl": 11.50,
            "eac_drh": -7.50,  # Negative clearing price: provider pays NESO
            "eac_qr_pos": 3.80,
            "eac_sr_pos": 3.50,
        }
        eac_arrays: Dict[str, np.ndarray] = {}
        scale = float(self.cfg.eac_scale_factor)
        for col, base_val in blended_eac_defaults.items():
            if eac_map:
                col_map = {k: v[col] for k, v in eac_map.items() if col in v}
                raw_col, n_col = _align_timestamped_map_to_spine(col_map, ts_utc)
                if n_col > 0:
                    filled, _ = _ffill_bfill_1d(raw_col, default_fill=base_val)
                else:
                    filled = np.full(T, base_val, dtype=np.float64)
            else:
                filled = np.full(T, base_val, dtype=np.float64)
            # Scaling preserves negative DRH sign (e.g. -7.50 * 0.70 = -5.25)
            eac_arrays[col] = filled * scale

        if freq_energy_draw_pu is not None and len(freq_energy_draw_pu) == T:
            freq_arr = np.asarray(freq_energy_draw_pu, dtype=np.float64).copy()
        else:
            freq_arr = np.zeros(T, dtype=np.float64)

        rng = np.random.default_rng(self.cfg.seed)
        scenario = MarketScenario(
            n_steps=T,
            timestamp_utc=ts_utc,
            settlement_date=sdate,
            settlement_period=sp,
            efa_block_id=efa,
            da_price=da_arr,
            id_price=id_arr,
            sip_price=sip_arr,
            bm_offer_price=bm_off_arr,
            bm_bid_price=bm_bid_arr,
            eac_dcl=eac_arrays["eac_dcl"],
            eac_dch=eac_arrays["eac_dch"],
            eac_dml=eac_arrays["eac_dml"],
            eac_dmh=eac_arrays["eac_dmh"],
            eac_drl=eac_arrays["eac_drl"],
            eac_drh=eac_arrays["eac_drh"],
            eac_qr_pos=eac_arrays["eac_qr_pos"],
            eac_sr_pos=eac_arrays["eac_sr_pos"],
            grid_ci_g_per_kwh=ci_arr,
            boundary_constrained=con_arr.astype(bool),
            curtailment_cap_mw=cap_arr,
            freq_energy_draw_pu=freq_arr,
            bm_skip_uniform=rng.random(size=T),
            forecast_noise_matrix=np.zeros((T, 96), dtype=np.float64),
            causal_forecasts=causal_forecasts or {},
            niv_is_short=niv_is_short.astype(bool),
        )

        audit: Dict[str, Any] = {
            "scenario_name": self.cfg.scenario_name,
            "location": location.name,
            "boundary": bnd_name,
            "p462_active": bool(location.p462_active),
            "n_steps": T,
            "missing_da_filled": miss_da,
            "missing_id_filled": miss_id,
            "missing_ci_filled": miss_ci,
            "stage1_rows": s1_stats["stage1_rows"],
            "stage1_duplicates": s1_stats["stage1_duplicates"],
            "derived_ci_rows": s1_stats["derived_ci_rows"],
            "stage2_matched_rows": s2_stats["stage2_matched_rows"],
            "stage2_con_matched_sps": n_con_matched,
            "explicit_bm_bid_sps": n_bid,
            "explicit_bm_off_sps": n_off,
            "explicit_niv_sps": n_niv,
            "constrained_share_pct": round(100.0 * float(np.mean(con_arr)), 2),
            "neg_da_share_pct": round(100.0 * float(np.mean(da_arr < 0.0)), 2),
            "lchs_ci_pass_share_pct": round(100.0 * float(np.mean(ci_arr <= 43.6)), 2),
            "short_niv_share_pct": round(100.0 * float(np.mean(niv_is_short)), 2),
            "da_mean_gbp": round(float(np.mean(da_arr)), 2),
            "da_min_gbp": round(float(np.min(da_arr)), 2),
            "da_max_gbp": round(float(np.max(da_arr)), 2),
            "eac_scale_factor": scale,
        }

        pq_path: Optional[Path] = None
        if save_to_lake:
            pq_path = self.save_bridge_scenario(scenario, audit, start_date, n_days, location)
        return scenario, audit, pq_path

    def save_bridge_scenario(
        self,
        scenario: MarketScenario,
        audit: Dict[str, Any],
        start_date: dt.date,
        n_days: int,
        location: LocationConfig,
    ) -> Path:
        """Persist bridged PyPSA-GB scenario Parquet + JSON metadata sidecar under `data/lake/`."""
        end_d = start_date + dt.timedelta(days=n_days - 1)
        safe_loc = "".join(ch if ch.isalnum() else "_" for ch in location.name.lower()).strip("_")
        out_dir = self.lake_dir / self.cfg.scenario_name
        out_dir.mkdir(parents=True, exist_ok=True)
        pq_path = out_dir / f"{safe_loc}_{start_date.isoformat()}_to_{end_d.isoformat()}.parquet"
        GBDataLakeBuilder.save_scenario_parquet(scenario, pq_path)

        meta_path = pq_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return pq_path

    def load_export_files(
        self,
        stage1_path: Union[str, Path],
        start_date: dt.date,
        n_days: int,
        location: LocationConfig,
        stage2_path: Optional[Union[str, Path]] = None,
        eac_csv_path: Optional[Union[str, Path]] = None,
        save_to_lake: bool = True,
    ) -> Tuple[MarketScenario, Dict[str, Any], Optional[Path]]:
        """Load explicit Stage 1 (+ optional Stage 2 & EAC) CSV/Parquet export files."""
        s1_recs = _read_tabular_file(stage1_path)
        s2_recs = _read_tabular_file(stage2_path) if stage2_path is not None else None
        eac_map = NESODataClient.load_eac_prices_csv(eac_csv_path) if eac_csv_path is not None else None
        return self.build_scenario(
            start_date=start_date,
            n_days=n_days,
            location=location,
            stage1_records=s1_recs,
            stage2_records=s2_recs,
            eac_map=eac_map,
            save_to_lake=save_to_lake,
        )

    def load_export_dir(
        self,
        export_dir: Union[str, Path],
        start_date: dt.date,
        n_days: int,
        location: LocationConfig,
        eac_csv_path: Optional[Union[str, Path]] = None,
        save_to_lake: bool = True,
    ) -> Tuple[MarketScenario, Dict[str, Any], Optional[Path]]:
        """
        Auto-discover Stage 1 and Stage 2 CSV/Parquet files inside an offline PyPSA-GB
        export folder (e.g. `C:\\ModellingProjects\\PyPSA-GB\\resources\\market\\`).
        """
        d = Path(export_dir)
        if not d.exists() or not d.is_dir():
            raise FileNotFoundError(f"PyPSA-GB export directory not found: {d.resolve()}")

        def _find_first(patterns: Sequence[str]) -> Optional[Path]:
            for pat in patterns:
                matches = sorted(d.glob(pat))
                if matches:
                    return matches[0]
            return None

        stage1_file = _find_first((
            "stage1*.parquet",
            "stage1*.csv",
            "*copperplate*.parquet",
            "*copperplate*.csv",
            "*marginal_price*.parquet",
            "*marginal_price*.csv",
            "da_prices*.csv",
        ))
        if stage1_file is None:
            raise FileNotFoundError(
                f"Could not locate a Stage 1 market file in {d.resolve()}. "
                "Expected e.g. 'stage1_market.parquet' or 'stage1_market.csv'."
            )

        stage2_file = _find_first((
            "stage2*.parquet",
            "stage2*.csv",
            "*redispatch*.parquet",
            "*redispatch*.csv",
            "*boundary*.parquet",
            "*boundary*.csv",
        ))
        return self.load_export_files(
            stage1_path=stage1_file,
            stage2_path=stage2_file,
            start_date=start_date,
            n_days=n_days,
            location=location,
            eac_csv_path=eac_csv_path,
            save_to_lake=save_to_lake,
        )

    @staticmethod
    def get_pypsa_conda_export_snippet() -> str:
        """
        Return a clean copy-paste snippet to run inside the separate `pypsa-gb`
        Conda environment (`C:\\ModellingProjects\\PyPSA-GB`) to export Stage 1 &
        Stage 2 solved `.nc` networks into CSV/Parquet files for this bridge.
        """
        return (
            "# Run inside your `pypsa-gb` Conda environment (NOT inside the Python 3.13 .venv):\n"
            "import pathlib, pandas as pd, pypsa\n\n"
            "out_dir = pathlib.Path(r'C:\\ModellingProjects\\PyPSA-GB\\resources\\market')\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n\n"
            "n_s1 = pypsa.Network('results/stage1_solved.nc')\n"
            "gen_by_carrier = n_s1.generators_t.p.T.groupby(n_s1.generators.carrier).sum().T\n"
            "s1 = pd.DataFrame({'timestamp_utc': n_s1.snapshots, 'da_price': n_s1.buses_t.marginal_price.mean(axis=1).values})\n"
            "s1 = pd.concat([s1.reset_index(drop=True), gen_by_carrier.reset_index(drop=True)], axis=1)\n"
            "s1.to_parquet(out_dir / 'stage1_market.parquet', index=False)\n\n"
            "n_s2 = pypsa.Network('results/stage2_solved.nc')\n"
            "# Example: aggregate boundary lines/links for B6 & compute curtailed wind vs Stage 1\n"
            "# s2.to_parquet(out_dir / 'stage2_network.parquet', index=False)\n"
        )


# =============================================================================
# 4. REALISTIC 2030 SYNTHETIC PYPSA-GB EXPORT GENERATOR (FOR DEMOS & TESTS)
# =============================================================================


def generate_mock_pypsa_2030_exports(
    start_date: dt.date = dt.date(2030, 10, 20),
    n_days: int = 7,
    boundary: str = "B4",
    seed: int = 2030,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate realistic hourly Stage 1 + Stage 2 PyPSA-GB 2030 Clean Power export
    tables (high offshore wind, frequent negative-price hours, B4/B6 thermal
    binding, and Dunkelflaute evening gas spikes) for offline testing & demos.
    """
    rng = np.random.default_rng(seed)
    cal = build_gb_settlement_calendar(start_date, n_days)
    # Extract unique UTC hours cleanly across DST boundaries (23/24/25 hours/day)
    hours_utc = np.unique(cal["timestamp_utc"].astype("datetime64[h]"))
    H = len(hours_utc)

    # AR(1) 2030 wind profile (higher capacity factor & volatility)
    wind_pu = np.zeros(H, dtype=np.float64)
    wind_pu[0] = 0.55
    for i in range(1, H):
        wind_pu[i] = float(np.clip(0.94 * wind_pu[i - 1] + 0.06 * 0.50 + rng.normal(0.0, 0.11), 0.05, 0.98))

    # Inject a 36-hour windy surge (days 1-2) and a 24-hour calm Dunkelflaute (day 5)
    if H >= 72:
        wind_pu[18:54] = np.clip(wind_pu[18:54] + 0.35, 0.05, 0.98)
    if H >= 144:
        wind_pu[108:132] = np.clip(wind_pu[108:132] - 0.38, 0.05, 0.98)

    stage1_rows: List[Dict[str, Any]] = []
    stage2_rows: List[Dict[str, Any]] = []

    limit_mw = 4200.0 if boundary.upper() == "B4" else 6500.0
    for i, ts_h in enumerate(hours_utc):
        dt_h = dt.datetime.fromtimestamp(
            int(ts_h.astype("datetime64[s]").astype(np.int64)), tz=dt.timezone.utc
        )
        hr = dt_h.hour
        demand_gw = 34.0 + 9.0 * math.exp(-0.5 * ((hr - 18.0) / 2.2) ** 2) - 6.0 * math.exp(-0.5 * ((hr - 3.5) / 2.5) ** 2)
        wind_gw = 42.0 * wind_pu[i]
        solar_gw = max(0.0, 8.0 * math.sin(math.pi * (hr - 6.0) / 12.0)) if 6 <= hr <= 18 else 0.0
        nuclear_gw = 4.8
        net_load = demand_gw - (wind_gw + solar_gw + nuclear_gw)

        ccgt_gw = max(0.0, min(net_load, 18.0))
        ocgt_gw = max(0.0, net_load - ccgt_gw)
        biomass_gw = 1.5 if net_load > 2.0 else 0.0

        # Copperplate Stage 1 marginal price
        if net_load <= -2.0:
            da_p = float(np.clip(-25.0 + 4.0 * net_load + rng.normal(0.0, 5.0), -95.0, -5.0))
        elif ocgt_gw > 0.1:
            da_p = float(np.clip(175.0 + 25.0 * ocgt_gw + rng.normal(0.0, 12.0), 140.0, 550.0))
        elif ccgt_gw > 0.1:
            da_p = float(np.clip(62.0 + 3.2 * ccgt_gw + rng.normal(0.0, 6.0), 35.0, 165.0))
        else:
            da_p = float(np.clip(18.0 + rng.normal(0.0, 5.0), 0.0, 40.0))

        ts_iso = dt_h.strftime("%Y-%m-%dT%H:%M:%SZ")
        stage1_rows.append({
            "timestamp_utc": ts_iso,
            "da_price": round(da_p, 2),
            "offshore_wind": round(wind_gw * 700.0, 1),
            "onshore_wind": round(wind_gw * 300.0, 1),
            "solar": round(solar_gw * 1000.0, 1),
            "nuclear": round(nuclear_gw * 1000.0, 1),
            "ccgt": round(ccgt_gw * 1000.0, 1),
            "ocgt": round(ocgt_gw * 1000.0, 1),
            "biomass": round(biomass_gw * 1000.0, 1),
        })

        # Stage 2 boundary transfer & curtailment behind B4/B6
        flow_mw = float(np.clip(limit_mw * (0.35 + 0.85 * wind_pu[i]), 300.0, limit_mw))
        is_con = flow_mw >= 0.95 * limit_mw
        curt_mw = max(0.0, (wind_pu[i] - 0.70) * 1800.0) if is_con else 0.0
        # Calibrated GB PAR1 BM Offer premiums over DA (prevents artificial same-step FPN flipping)
        bm_off = da_p + float(rng.uniform(14.0, 26.0)) + (14.0 if ocgt_gw > 0.1 else 0.0)
        bm_bid = float(rng.uniform(-75.0, -35.0)) if is_con else (da_p - float(rng.uniform(16.0, 28.0)))
        niv_mw = float((net_load - 3.0) * 40.0 + rng.normal(0.0, 180.0))

        stage2_rows.append({
            "timestamp_utc": ts_iso,
            "boundary": boundary.upper(),
            "flow_mw": round(flow_mw, 1),
            "limit_mw": limit_mw,
            "curtailment_mw": round(max(curt_mw, 250.0 if is_con else 500.0), 1),
            "bm_bid_price": round(bm_bid, 2),
            "bm_offer_price": round(bm_off, 2),
            "niv_mw": round(niv_mw, 1),
        })

    return stage1_rows, stage2_rows


# =============================================================================
# 5. MODULAR `src/gbflex/` INSTALLER (--install-modules)
# =============================================================================

_STAGE3_MODULAR_FILES: Dict[str, str] = {
    "src/gbflex/data/pypsa_gb_bridge.py": '''\
"""Decoupled Layer 1 PyPSA-GB -> Layer 2 MarketScenario bridge."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pypsa_gb_bridge import (
    DEFAULT_CARRIER_EF_G_PER_KWH,
    PyPSAGBBridge,
    PyPSAGBBridgeConfig,
    compute_carrier_carbon_intensity,
    generate_mock_pypsa_2030_exports,
)

__all__ = [
    "DEFAULT_CARRIER_EF_G_PER_KWH",
    "PyPSAGBBridge",
    "PyPSAGBBridgeConfig",
    "compute_carrier_carbon_intensity",
    "generate_mock_pypsa_2030_exports",
]
''',
    "scripts/run_pypsa_bridge.py": '''\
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
''',
    "tests/test_pypsa_bridge.py": '''\
"""Offline-safe Stage 3 pytest suite for the PyPSA-GB Layer 1 -> Layer 2 bridge."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pypsa_gb_bridge import (
    test_pypsa_carrier_mix_to_lchs_carbon_intensity,
    test_pypsa_directory_loader_csv_and_parquet_roundtrip,
    test_pypsa_eac_saturation_scaling_and_negative_drh,
    test_pypsa_hourly_to_30min_dst_46_48_50_sp_alignment,
    test_pypsa_multi_asset_2030_end_to_end_backtest,
    test_pypsa_native_30min_resolution_preserved,
    test_pypsa_p462_policy_toggle_and_curtailment_bid_floor,
    test_pypsa_schema_validation_and_gap_handling,
    test_pypsa_stage2_boundary_constraints_and_directional_flow,
    test_pypsa_zero_lookahead_causality_scramble,
)
''',
}


def install_stage3_modules(root_dir: Path, overwrite: bool = True) -> None:
    """Install Stage 3 PyPSA-GB bridge shims, CLI script, and pytest module."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 3 PyPSA-GB bridge files into: {root_dir}")
    for rel_path, content in _STAGE3_MODULAR_FILES.items():
        target = root_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not overwrite:
            print(f"  [SKIP]  {rel_path}")
            continue
        target.write_text(content, encoding="utf-8")
        print(f"  [WRITE] {rel_path}")

    # Idempotently expose PyPSAGBBridge in src/gbflex/__init__.py if present
    init_file = root_dir / "src/gbflex/__init__.py"
    if init_file.exists():
        txt = init_file.read_text(encoding="utf-8")
        if "PyPSAGBBridge" not in txt:
            addition = (
                "\nfrom gbflex.data.pypsa_gb_bridge import (\n"
                "    PyPSAGBBridge,\n"
                "    PyPSAGBBridgeConfig,\n"
                "    compute_carrier_carbon_intensity,\n"
                ")\n"
                "__all__ = list(__all__) + ['PyPSAGBBridge', 'PyPSAGBBridgeConfig', 'compute_carrier_carbon_intensity']\n"
            )
            init_file.write_text(txt + addition, encoding="utf-8")
            print("  [PATCH] src/gbflex/__init__.py (exported PyPSAGBBridge)")
    print("Done. Run `pytest -v` to verify all core + Stage 2 + Stage 3 tests!")


# =============================================================================
# 6. COMPREHENSIVE OFFLINE VERIFICATION SUITE (10 PYTEST-READY TESTS)
# =============================================================================


def test_pypsa_hourly_to_30min_dst_46_48_50_sp_alignment() -> None:
    """
    Verify exact hourly UTC -> 30-min UTC resampling across BOTH 2030 UK DST
    switch days (March 31 = 46 SP / 23h; October 27 = 50 SP / 25h) with zero
    missingness, zero duplicate timestamps, and exact 2x hourly price mapping.
    """
    bridge = PyPSAGBBridge(PyPSAGBBridgeConfig(scenario_name="dst_test"))
    loc = PRESET_LOCATIONS["scotland_south_b6"]

    for start_d, expected_sps, expected_hours in (
        (dt.date(2030, 3, 31), 46, 23),
        (dt.date(2030, 10, 27), 50, 25),
    ):
        cal = build_gb_settlement_calendar(start_d, n_days=1)
        hours = np.unique(cal["timestamp_utc"].astype("datetime64[h]"))
        assert len(cal["timestamp_utc"]) == expected_sps
        assert len(hours) == expected_hours

        s1 = []
        s2 = []
        for idx_h, ts_h in enumerate(hours):
            iso = dt.datetime.fromtimestamp(
                int(ts_h.astype("datetime64[s]").astype(np.int64)), tz=dt.timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            s1.append({"timestamp_utc": iso, "da_price": 40.0 + idx_h * 2.0})
            s2.append({
                "timestamp_utc": iso,
                "boundary": "B6",
                "flow_mw": 6000.0 if (idx_h % 2 == 0) else 3000.0,
                "limit_mw": 6000.0,
                "curtailment_mw": 350.0,
                "niv_mw": 100.0 if (idx_h % 2 == 1) else -100.0,
            })

        sc, audit, _ = bridge.build_scenario(start_d, 1, loc, s1, s2)
        assert sc.n_steps == expected_sps
        assert audit["missing_da_filled"] == 0
        # Every consecutive pair (2*h, 2*h+1) must match hour h exactly!
        for h_i in range(expected_hours):
            assert abs(sc.da_price[2 * h_i] - (40.0 + h_i * 2.0)) < 1e-9
            assert abs(sc.da_price[2 * h_i + 1] - (40.0 + h_i * 2.0)) < 1e-9
            assert bool(sc.boundary_constrained[2 * h_i]) is (h_i % 2 == 0)
            assert bool(sc.boundary_constrained[2 * h_i + 1]) is (h_i % 2 == 0)
            assert sc.niv_is_short is not None
            assert bool(sc.niv_is_short[2 * h_i]) is (h_i % 2 == 1)


def test_pypsa_native_30min_resolution_preserved() -> None:
    """Verify native 30-min PyPSA-GB exports keep distinct :00 and :30 prices intact."""
    bridge = PyPSAGBBridge()
    start_d = dt.date(2030, 1, 15)  # GMT day (00:00Z = SP 1)
    cal = build_gb_settlement_calendar(start_d, n_days=1)
    s1 = []
    for i, ts in enumerate(cal["timestamp_utc"]):
        iso = dt.datetime.fromtimestamp(
            int(ts.astype("datetime64[s]").astype(np.int64)), tz=dt.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Give :00 slots even prices and :30 slots +17.5 higher
        s1.append({"timestamp_utc": iso, "da_price": 50.0 + (17.5 if i % 2 == 1 else 0.0)})

    sc, audit, _ = bridge.build_scenario(start_d, 1, PRESET_LOCATIONS["south_wales_z21"], s1)
    assert audit["missing_da_filled"] == 0
    assert abs(sc.da_price[0] - 50.0) < 1e-9
    assert abs(sc.da_price[1] - 67.5) < 1e-9
    assert np.allclose(sc.da_price[0::2], 50.0)
    assert np.allclose(sc.da_price[1::2], 67.5)


def test_pypsa_stage2_boundary_constraints_and_directional_flow() -> None:
    """
    Verify:
    - Long-format multi-boundary filtering (ignores unrelated boundaries like EC5 when querying B6).
    - Wide-format (`B6_flow_mw`, `B6_limit_mw`) parsing.
    - Directional export (`use_abs_flow=False`) ignores reverse (-6000 MW) imports, whereas
      bidirectional (`use_abs_flow=True`) flags both +6000 MW and -6000 MW as binding.
    - Explicit shadow-price `boundary_constrained` flag overrides flow ratio cleanly.
    """
    start_d = dt.date(2030, 1, 10)
    loc_b6 = PRESET_LOCATIONS["scotland_south_b6"]
    s1 = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 40.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "da_price": 45.0},
        {"timestamp_utc": "2030-01-10T02:00:00Z", "da_price": 50.0},
        {"timestamp_utc": "2030-01-10T03:00:00Z", "da_price": 55.0},
    ]
    s2_long = [
        # Hour 0: B6 exporting at 96% -> constrained; EC5 unconstrained
        {"timestamp_utc": "2030-01-10T00:00:00Z", "boundary": "B6", "flow_mw": 5760.0, "limit_mw": 6000.0, "curtailment_mw": 410.0},
        {"timestamp_utc": "2030-01-10T00:00:00Z", "boundary": "EC5", "flow_mw": 100.0, "limit_mw": 3300.0, "curtailment_mw": 50.0},
        # Hour 1: B6 reverse flow (-5900 MW) -> NOT export constrained when use_abs_flow=False
        {"timestamp_utc": "2030-01-10T01:00:00Z", "boundary": "B6", "flow_mw": -5900.0, "limit_mw": 6000.0, "curtailment_mw": 300.0},
        # Hour 2: B6 below threshold (90%) -> unconstrained
        {"timestamp_utc": "2030-01-10T02:00:00Z", "boundary": "B6", "flow_mw": 5400.0, "limit_mw": 6000.0, "curtailment_mw": 300.0},
        # Hour 3: Explicit boolean flag True despite low flow (e.g. voltage constraint!)
        {"timestamp_utc": "2030-01-10T03:00:00Z", "boundary": "B6", "flow_mw": 2000.0, "limit_mw": 6000.0, "boundary_constrained": True, "curtailment_mw": 180.0},
    ]

    br_dir = PyPSAGBBridge(PyPSAGBBridgeConfig(binding_threshold=0.95, use_abs_flow=False))
    sc_dir, _, _ = br_dir.build_scenario(start_d, 1, loc_b6, s1, s2_long)
    assert bool(sc_dir.boundary_constrained[0]) is True   # Hour 0 (96% export)
    assert bool(sc_dir.boundary_constrained[2]) is False  # Hour 1 (-98% reverse)
    assert bool(sc_dir.boundary_constrained[4]) is False  # Hour 2 (90%)
    assert bool(sc_dir.boundary_constrained[6]) is True   # Hour 3 (explicit voltage flag)
    assert abs(sc_dir.curtailment_cap_mw[0] - 410.0) < 1e-9
    assert abs(sc_dir.curtailment_cap_mw[6] - 180.0) < 1e-9

    br_abs = PyPSAGBBridge(PyPSAGBBridgeConfig(binding_threshold=0.95, use_abs_flow=True))
    sc_abs, _, _ = br_abs.build_scenario(start_d, 1, loc_b6, s1, s2_long)
    assert bool(sc_abs.boundary_constrained[2]) is True   # Hour 1 reverse now binds

    # Wide-format verification
    s2_wide = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "B6_flow_mw": 5900.0, "B6_limit_mw": 6000.0, "B6_curtailment_mw": 275.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "B6_flow_mw": 2000.0, "B6_limit_mw": 6000.0, "B6_curtailment_mw": 500.0},
    ]
    sc_wide, _, _ = br_dir.build_scenario(start_d, 1, loc_b6, s1, s2_wide)
    assert bool(sc_wide.boundary_constrained[0]) is True and bool(sc_wide.boundary_constrained[2]) is False
    assert abs(sc_wide.curtailment_cap_mw[0] - 275.0) < 1e-9


def test_pypsa_p462_policy_toggle_and_curtailment_bid_floor() -> None:
    """
    Verify BSC P462 toggle compresses negative curtailment BM bid floors behind
    constrained Scottish boundaries on BOTH proxy and explicit PyPSA-GB stacks,
    while leaving unconstrained hours completely untouched.
    """
    start_d = dt.date(2030, 1, 10)
    loc_pre = dataclasses.replace(PRESET_LOCATIONS["scotland_north_b4"], p462_active=False)
    loc_post = dataclasses.replace(PRESET_LOCATIONS["scotland_north_b4"], p462_active=True)

    s1 = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 30.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "da_price": 60.0},
    ]
    # Explicit pre-P462 CfD bid floor (-£72/MWh) at Hour 0 (constrained), +£35 at Hour 1 (unconstrained)
    s2_explicit = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "boundary": "B4", "flow_mw": 4100.0, "limit_mw": 4200.0, "bm_bid_price": -72.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "boundary": "B4", "flow_mw": 1500.0, "limit_mw": 4200.0, "bm_bid_price": 35.0},
    ]
    bridge = PyPSAGBBridge(PyPSAGBBridgeConfig(pre_p462_bid_floor_gbp=-55.0, post_p462_bid_floor_gbp=-10.0))
    sc_pre, _, _ = bridge.build_scenario(start_d, 1, loc_pre, s1, s2_explicit)
    sc_post, _, _ = bridge.build_scenario(start_d, 1, loc_post, s1, s2_explicit)

    assert abs(sc_pre.bm_bid_price[0] - (-72.0)) < 1e-9
    assert abs(sc_post.bm_bid_price[0] - (-10.0)) < 1e-9
    assert abs(sc_pre.bm_bid_price[2] - 35.0) < 1e-9 and abs(sc_post.bm_bid_price[2] - 35.0) < 1e-9

    # Proxy bid stack (no explicit bm_bid_price column)
    s2_proxy = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "boundary": "B4", "flow_mw": 4100.0, "limit_mw": 4200.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "boundary": "B4", "flow_mw": 1500.0, "limit_mw": 4200.0},
    ]
    sc_p_pre, _, _ = bridge.build_scenario(start_d, 1, loc_pre, s1, s2_proxy)
    sc_p_post, _, _ = bridge.build_scenario(start_d, 1, loc_post, s1, s2_proxy)
    assert abs(sc_p_pre.bm_bid_price[0] - (-55.0)) < 1e-9
    assert abs(sc_p_post.bm_bid_price[0] - (-10.0)) < 1e-9


def test_pypsa_carrier_mix_to_lchs_carbon_intensity() -> None:
    """
    Verify exact operational carbon intensity derivation from PyPSA-GB Stage 1
    carrier dispatch columns and confirm UK LCHS v4 (<= 43.6 g/kWh) gating.
    """
    # Hour 0: 9,000 MW wind (0) + 1,000 MW CCGT (394) -> 39.4 gCO2e/kWh (PASSES LCHS <= 43.6)
    # Hour 1: 5,000 MW wind (0) + 4,000 MW CCGT (394) + 1,000 MW OCGT (550) -> 212.6 g/kWh (FAILS LCHS)
    # Charging battery (-500 MW) must be ignored in generation denominator!
    ci_0 = compute_carrier_carbon_intensity({"offshore_wind": 9000.0, "ccgt": 1000.0, "battery": -500.0})
    ci_1 = compute_carrier_carbon_intensity({"onwind": 5000.0, "ccgt": 4000.0, "ocgt": 1000.0})
    assert abs(ci_0 - 39.4) < 1e-9
    assert abs(ci_1 - 212.6) < 1e-9

    start_d = dt.date(2030, 1, 10)
    s1 = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 20.0, "offshore_wind": 9000.0, "ccgt": 1000.0},
        {"timestamp_utc": "2030-01-10T01:00:00Z", "da_price": 120.0, "onwind": 5000.0, "ccgt": 4000.0, "ocgt": 1000.0},
    ]
    bridge = PyPSAGBBridge()
    sc, audit, _ = bridge.build_scenario(start_d, 1, PRESET_LOCATIONS["south_wales_z21"], s1)
    assert audit["derived_ci_rows"] == 2
    assert abs(sc.grid_ci_g_per_kwh[0] - 39.4) < 1e-9 and sc.grid_ci_g_per_kwh[0] <= 43.6
    assert abs(sc.grid_ci_g_per_kwh[2] - 212.6) < 1e-9 and sc.grid_ci_g_per_kwh[2] > 43.6


def test_pypsa_eac_saturation_scaling_and_negative_drh() -> None:
    """
    Verify future-year EAC saturation scaling (e.g. 0.70x for 2030 battery fleet growth)
    scales both default and external CSV EAC prices accurately while keeping DRH negative.
    """
    start_d = dt.date(2030, 1, 10)
    s1 = [{"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 50.0}]
    ts0 = np.datetime64("2030-01-10T00:00", "m")
    eac_map = {ts0: {"eac_dcl": 10.0, "eac_drh": -8.0}}

    br_100 = PyPSAGBBridge(PyPSAGBBridgeConfig(eac_scale_factor=1.0))
    br_070 = PyPSAGBBridge(PyPSAGBBridgeConfig(eac_scale_factor=0.70))
    sc_100, _, _ = br_100.build_scenario(start_d, 1, PRESET_LOCATIONS["south_wales_z21"], s1, eac_map=eac_map)
    sc_070, _, _ = br_070.build_scenario(start_d, 1, PRESET_LOCATIONS["south_wales_z21"], s1, eac_map=eac_map)

    assert abs(sc_100.eac_dcl[0] - 10.0) < 1e-9 and abs(sc_070.eac_dcl[0] - 7.0) < 1e-9
    assert abs(sc_100.eac_drh[0] - (-8.0)) < 1e-9 and abs(sc_070.eac_drh[0] - (-5.6)) < 1e-9


def test_pypsa_directory_loader_csv_and_parquet_roundtrip() -> None:
    """
    Verify `PyPSAGBBridge.load_export_dir()` auto-discovers Stage 1 & Stage 2 CSVs,
    writes compressed Parquet + `.meta.json` audit sidecar to `data/lake/`, and
    reloads identically via `GBDataLakeBuilder.load_scenario_parquet()`.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        export_dir = tmp / "PyPSA-GB" / "resources" / "market"
        export_dir.mkdir(parents=True)

        s1_rows, s2_rows = generate_mock_pypsa_2030_exports(
            start_date=dt.date(2030, 1, 10), n_days=2, boundary="B6", seed=42
        )
        # Write CSV exports
        with (export_dir / "stage1_market.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(s1_rows[0].keys()))
            w.writeheader()
            w.writerows(s1_rows)
        with (export_dir / "stage2_boundary.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(s2_rows[0].keys()))
            w.writeheader()
            w.writerows(s2_rows)

        bridge = PyPSAGBBridge(
            config=PyPSAGBBridgeConfig(scenario_name="pypsa_2030_test", eac_scale_factor=0.75),
            lake_dir=tmp / "lake",
        )
        save_pq = HAS_PANDAS and HAS_PYARROW
        sc, audit, pq_path = bridge.load_export_dir(
            export_dir=export_dir,
            start_date=dt.date(2030, 1, 10),
            n_days=2,
            location=PRESET_LOCATIONS["scotland_south_b6"],
            save_to_lake=save_pq,
        )
        assert sc.n_steps == 96
        assert audit["missing_da_filled"] == 0
        assert audit["stage2_matched_rows"] == 48

        if save_pq:
            assert pq_path is not None and pq_path.exists()
            meta_file = pq_path.with_suffix(".meta.json")
            assert meta_file.exists()
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            assert meta["scenario_name"] == "pypsa_2030_test" and meta["n_steps"] == 96

            reloaded = GBDataLakeBuilder.load_scenario_parquet(pq_path)
            assert reloaded.n_steps == sc.n_steps
            assert np.allclose(reloaded.da_price, sc.da_price)
            assert np.allclose(reloaded.grid_ci_g_per_kwh, sc.grid_ci_g_per_kwh)
            assert np.array_equal(reloaded.boundary_constrained, sc.boundary_constrained)
            assert np.array_equal(reloaded.niv_is_short, sc.niv_is_short)


def test_pypsa_zero_lookahead_causality_scramble() -> None:
    """
    Verify running `HistoricalCausalView` + `RollingMPCBESSStrategy` on a bridged
    2030 PyPSA-GB scenario produces bit-identical forecasts and actions when ALL
    future realized arrays (`t > tau`) AND `niv_is_short[tau:]` are scrambled.
    """
    start_d = dt.date(2030, 10, 20)
    s1, s2 = generate_mock_pypsa_2030_exports(start_d, n_days=3, boundary="B4", seed=101)
    bridge = PyPSAGBBridge(PyPSAGBBridgeConfig(scenario_name="causal_2030"))
    sc_a, _, _ = bridge.build_scenario(start_d, 3, PRESET_LOCATIONS["scotland_north_b4"], s1, s2)

    tau = 54
    n_fut = sc_a.n_steps - tau - 1
    rng = np.random.default_rng(999)
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        sip_price=sc_a.sip_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        grid_ci_g_per_kwh=sc_a.grid_ci_g_per_kwh.copy(),
        boundary_constrained=sc_a.boundary_constrained.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-400.0, 2500.0, size=n_fut)
    sc_b.sip_price[tau + 1 :] = rng.uniform(-400.0, 2500.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(0.0, 2500.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng.uniform(-400.0, 200.0, size=n_fut)
    sc_b.grid_ci_g_per_kwh[tau + 1 :] = rng.uniform(0.0, 500.0, size=n_fut)
    sc_b.boundary_constrained[tau + 1 :] = ~sc_b.boundary_constrained[tau + 1 :]
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    va = HistoricalCausalView(sc_a, tau=tau, oracle=False)
    vb = HistoricalCausalView(sc_b, tau=tau, oracle=False)
    fca, fcb = va.get_forecast_window(48), vb.get_forecast_window(48)
    for k in fca:
        assert np.array_equal(fca[k], fcb[k]), f"PyPSA bridge causality leak in {k!r}!"

    cfg = BESSConfig()
    st = LiIonBESS(cfg).get_state()
    m1 = RollingMPCBESSStrategy("MPC-1", cfg, horizon_steps=48, uses_oracle=False)
    m2 = RollingMPCBESSStrategy("MPC-2", cfg, horizon_steps=48, uses_oracle=False)
    assert m1.act(st, va) == m2.act(st, vb)


def test_pypsa_multi_asset_2030_end_to_end_backtest() -> None:
    """
    Verify ALL THREE asset classes (Li-Ion BESS, 20 MW PEM Electrolyser, and 12h
    H2-Mn Flow Battery + Ofgem LDES Cap-and-Floor) execute cleanly on a bridged
    2030 North Scotland B4 PyPSA-GB scenario with 0 violations and 100% LCHS v4.
    """
    start_d = dt.date(2030, 10, 24)  # Crosses 50-SP autumn DST switch on Sun 27 Oct 2030!
    s1, s2 = generate_mock_pypsa_2030_exports(start_d, n_days=4, boundary="B4", seed=2030)
    loc_b4 = PRESET_LOCATIONS["scotland_north_b4"]
    bridge = PyPSAGBBridge(PyPSAGBBridgeConfig(scenario_name="pypsa_2030_b4", eac_scale_factor=0.75))
    sc, audit, _ = bridge.build_scenario(start_d, 4, loc_b4, s1, s2)
    assert sc.n_steps == 48 + 48 + 48 + 50  # 194 SPs including 50-SP Oct 27 DST day!
    assert audit["missing_da_filled"] == 0

    # 1. Li-Ion BESS (Skip-Aware 48h MPC)
    bess_cfg = BESSConfig()
    bess_strat = RollingMPCBESSStrategy("BESS-2030", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53)
    bess_recs, bess_done = run_historical_crn_episode(LiIonBESS(bess_cfg), loc_b4, sc, bess_strat)
    assert isinstance(bess_done, LiIonBESS)
    assert bess_done.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in bess_recs) < 1e-4
    assert sum(r.net_profit_gbp for r in bess_recs) > 0.0

    # 2. 20 MW PEM Electrolyser (LCHS v4 + Annex B behind B4)
    el_cfg = ElectrolyserConfig()
    el_strat = ElectrolyserMPCStrategy(el_cfg, loc_b4, horizon_steps=48)
    el_recs, el_done = run_historical_crn_episode(ElectrolyserAsset(el_cfg), loc_b4, sc, el_strat)
    assert isinstance(el_done, ElectrolyserAsset)
    assert el_done.physics_violations == 0
    assert el_done.total_h2_prod_kg > 0.0
    assert abs(el_done.lchs_compliant_h2_kg - el_done.total_h2_prod_kg) < 1e-6

    # 3. 50 MW / 600 MWh H2-Mn Flow Battery + Ofgem LDES Cap-and-Floor
    fl_cfg = H2MnFlowConfig()
    fl_strat = H2MnFlowMPCStrategy(fl_cfg, horizon_steps=96, alpha_bm_acc=0.53)
    fl_recs, fl_done = run_historical_crn_episode(H2MnFlowBattery(fl_cfg), loc_b4, sc, fl_strat)
    assert isinstance(fl_done, H2MnFlowBattery)
    assert fl_done.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in fl_recs) < 1.0
    yrs = (len(fl_recs) * 0.5) / 8760.0
    ann_rev = sum(r.net_profit_gbp for r in fl_recs) / (fl_cfg.p_max_mw * yrs)
    cf = fl_done.apply_ldes_cap_and_floor(ann_rev, realized_availability=0.98)
    assert cf["settled_gbp_per_mw_yr"] >= fl_cfg.ldes_floor_gbp_per_mw_yr - 1e-6


def test_pypsa_schema_validation_and_gap_handling() -> None:
    """
    Verify fail-fast validation on bad thresholds/missing columns, deterministic
    deduplication of repeated timestamps, and accurate gap-fill audit counting.
    """
    # Invalid binding threshold rejected
    try:
        PyPSAGBBridgeConfig(binding_threshold=1.5)
        raise AssertionError("Expected ValueError for binding_threshold > 1.0")
    except ValueError:
        pass

    # Missing DA price column rejected
    bridge = PyPSAGBBridge()
    try:
        bridge.parse_stage1_records([{"timestamp_utc": "2030-01-10T00:00:00Z", "unknown_col": 10.0}])
        raise AssertionError("Expected ValueError when DA price column is absent")
    except ValueError:
        pass

    # Duplicate timestamp deduplication (keeps last finite value) & missing gap audit
    start_d = dt.date(2030, 1, 10)
    s1_dups = [
        {"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 10.0},
        {"timestamp_utc": "2030-01-10T00:00:00Z", "da_price": 42.0},  # duplicate -> wins
        # Hour 01:00 missing -> 2 SPs forward-filled from 42.0
        {"timestamp_utc": "2030-01-10T02:00:00Z", "da_price": 88.0},
    ]
    sc, audit, _ = bridge.build_scenario(start_d, 1, PRESET_LOCATIONS["south_wales_z21"], s1_dups)
    assert audit["stage1_duplicates"] == 1
    assert abs(sc.da_price[0] - 42.0) < 1e-9
    assert abs(sc.da_price[2] - 42.0) < 1e-9  # Forward-filled Hour 01:00
    assert abs(sc.da_price[4] - 88.0) < 1e-9
    assert audit["missing_da_filled"] == 48 - 4  # Only Hours 00:00 and 02:00 supplied (4 SPs matched)


def run_all_stage3_tests() -> None:
    """Execute all 10 offline Stage 3 PyPSA-GB bridge verification tests."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. Hourly -> 30-Min Exact DST Alignment (2030 Mar 46-SP & Oct 50-SP)", test_pypsa_hourly_to_30min_dst_46_48_50_sp_alignment),
        ("2. Native 30-Min PyPSA-GB Resolution Preservation", test_pypsa_native_30min_resolution_preserved),
        ("3. Stage 2 Long/Wide Boundary Constraints & Directional Export Flow", test_pypsa_stage2_boundary_constraints_and_directional_flow),
        ("4. BSC P462 Policy Toggle & Curtailment Bid Floor Compression", test_pypsa_p462_policy_toggle_and_curtailment_bid_floor),
        ("5. Stage 1 Carrier Dispatch -> Analytical LCHS v4 Carbon Intensity", test_pypsa_carrier_mix_to_lchs_carbon_intensity),
        ("6. Future-Year EAC Saturation Scaling & Negative DRH Preservation", test_pypsa_eac_saturation_scaling_and_negative_drh),
        ("7. Export Directory Auto-Discovery & Parquet/JSON Lake Roundtrip", test_pypsa_directory_loader_csv_and_parquet_roundtrip),
        ("8. Zero-Lookahead Causality Scramble Invariant on 2030 PyPSA Data", test_pypsa_zero_lookahead_causality_scramble),
        ("9. End-to-End 2030 Multi-Asset Backtest (BESS + PEM + H2-Mn LDES)", test_pypsa_multi_asset_2030_end_to_end_backtest),
        ("10. Schema Validation, Duplicate Deduplication & Gap-Fill Audits", test_pypsa_schema_validation_and_gap_handling),
    ]
    print("=" * 86)
    print("RUNNING STAGE 3 PYPSA-GB BRIDGE VERIFICATION TESTS (OFFLINE-SAFE)")
    print("=" * 86)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 86)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 3 PYPSA-GB BRIDGE TESTS PASSED!")


# =============================================================================
# 7. 2030 PYPSA-GB MULTI-ASSET BACKTEST DEMO & CLI ENTRYPOINT
# =============================================================================


def run_2030_pypsa_demo(
    start_date: dt.date = dt.date(2030, 10, 21),
    n_days: int = 7,
    location_key: str = "scotland_north_b4",
    export_dir: Optional[str] = None,
    scenario_name: str = "pypsa_2030_clean_power",
    eac_scale: float = 0.75,
    p462_active: bool = False,
) -> None:
    """
    Demonstrate Layer 1 PyPSA-GB -> Layer 2 Multi-Asset benchmarking (BESS Strategy
    Ladder, 20 MW PEM Electrolyser, and 12h H2-Mn Flow + Ofgem LDES Cap-and-Floor).
    """
    loc = dataclasses.replace(PRESET_LOCATIONS[location_key], p462_active=p462_active)
    bridge = PyPSAGBBridge(
        PyPSAGBBridgeConfig(scenario_name=scenario_name, eac_scale_factor=eac_scale)
    )
    t0 = time.perf_counter()
    if export_dir:
        sc, audit, pq_path = bridge.load_export_dir(
            export_dir=export_dir,
            start_date=start_date,
            n_days=n_days,
            location=loc,
            save_to_lake=(HAS_PANDAS and HAS_PYARROW),
        )
    else:
        bnd = loc.active_boundary.value if loc.active_boundary != BoundaryZone.NONE else "B6"
        s1, s2 = generate_mock_pypsa_2030_exports(start_date, n_days, boundary=bnd, seed=2030)
        sc, audit, pq_path = bridge.build_scenario(
            start_date, n_days, loc, s1, s2, save_to_lake=(HAS_PANDAS and HAS_PYARROW)
        )

    print("=" * 95)
    print(
        f"PYPSA-GB 2030 BRIDGE | {loc.name} | {n_days}d ({sc.n_steps} SPs, incl. DST) in "
        f"{time.perf_counter() - t0:.2f}s | P462={loc.p462_active} | EAC Scale={eac_scale:.2f}x"
    )
    print(
        f"  DA: £{audit['da_min_gbp']:.1f}..£{audit['da_max_gbp']:.1f}/MWh (mean £{audit['da_mean_gbp']:.1f}) | "
        f"Neg DA: {audit['neg_da_share_pct']:.1f}% | Constrained: {audit['constrained_share_pct']:.1f}% | "
        f"LCHS CI<=43.6: {audit['lchs_ci_pass_share_pct']:.1f}%"
    )
    if pq_path is not None:
        print(f"  Cached Lake Parquet: {pq_path}")
    print("=" * 95)

    # 1. BESS Strategy Ladder
    bess_cfg = BESSConfig()
    ladder = [
        (RollingMPCBESSStrategy("0. Oracle MILP (0% Skip Ceiling)", bess_cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), False),
        (RollingMPCBESSStrategy("0b. Oracle MILP (47% Realized Skips)", bess_cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), True),
        (RollingMPCBESSStrategy("4. Skip-Aware 48h MPC (PyPSA 2030)", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), True),
        (SoCAwareHeuristicStrategy(bess_cfg, eac_share=0.35), True),
    ]
    res = []
    for strat, sk in ladder:
        recs, ast = run_historical_crn_episode(LiIonBESS(bess_cfg), loc, sc, strat, realize_bm_skips=sk)
        assert isinstance(ast, LiIonBESS)
        res.append((strat.name, recs, ast, getattr(strat, "solve_times_ms", [])))
    yrs = (len(res[0][1]) * 0.5) / 8760.0
    oracle_k = sum(r.net_profit_gbp for r in res[0][1]) / (bess_cfg.p_max_mw * 1000.0 * yrs)
    print(format_kpi_table([compute_bess_kpi(n, r, a, oracle_k, tm) for n, r, a, tm in res]))

    # 2. 20 MW PEM Electrolyser
    el_cfg = ElectrolyserConfig()
    el_strat = ElectrolyserMPCStrategy(el_cfg, loc, horizon_steps=48)
    el_recs, el_done = run_historical_crn_episode(ElectrolyserAsset(el_cfg), loc, sc, el_strat)
    assert isinstance(el_done, ElectrolyserAsset)
    el_lchs = 100.0 * el_done.lchs_compliant_h2_kg / max(el_done.total_h2_prod_kg, 1e-9)
    print(
        f"  20 MW PEM Electrolyser  | {n_days}d Margin: £{sum(r.net_profit_gbp for r in el_recs):>9,.0f} | "
        f"H2: {el_done.total_h2_prod_kg:>6,.0f} kg | LCHS v4: {el_lchs:5.1f}% | Cold Starts: {el_done.cold_starts}"
    )

    # 3. 50 MW / 600 MWh (12h) H2-Mn Flow + Ofgem LDES Cap-and-Floor
    fl_cfg = H2MnFlowConfig()
    fl_strat = H2MnFlowMPCStrategy(fl_cfg, horizon_steps=96, alpha_bm_acc=0.53)
    fl_recs, fl_done = run_historical_crn_episode(H2MnFlowBattery(fl_cfg), loc, sc, fl_strat)
    assert isinstance(fl_done, H2MnFlowBattery)
    ann_fl = sum(r.net_profit_gbp for r in fl_recs) / (fl_cfg.p_max_mw * yrs)
    cf = fl_done.apply_ldes_cap_and_floor(ann_fl, realized_availability=0.98)
    print(
        f"  50 MW / 12h H2-Mn Flow  | Merchant: £{cf['merchant_gbp_per_mw_yr']/1000:5.1f}k/MW/yr | "
        f"LDES Settled ({cf['regime']}): £{cf['settled_gbp_per_mw_yr']/1000:5.1f}k/MW/yr"
    )
    print("=" * 95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3 Decoupled PyPSA-GB (Layer 1) -> Flexibility Simulator (Layer 2) Bridge."
    )
    parser.add_argument("--test", action="store_true", help="Run all 10 offline Stage 3 verification tests.")
    parser.add_argument("--install-modules", action="store_true", help="Install modular shims into src/gbflex/, scripts/, and tests/.")
    parser.add_argument("--demo", action="store_true", help="Run a 7-day 2030 North Scotland B4 multi-asset demo.")
    parser.add_argument("--export-dir", type=str, default=None, help="Path to offline PyPSA-GB exported CSV/Parquet directory.")
    parser.add_argument("--scenario-name", type=str, default="pypsa_2030_clean_power", help="Lake folder name for cached Parquet.")
    parser.add_argument("--start", type=str, default="2030-10-21", help="Start date YYYY-MM-DD (default: 2030-10-21, crosses DST).")
    parser.add_argument("--days", type=int, default=7, help="Number of days to bridge & backtest (default: 7).")
    parser.add_argument("--location", type=str, default="scotland_north_b4", choices=sorted(PRESET_LOCATIONS.keys()))
    parser.add_argument("--eac-scale", type=float, default=0.75, help="Future-year EAC saturation scale factor (default: 0.75).")
    parser.add_argument("--p462", action="store_true", help="Enable BSC P462 negative bid floor compression.")
    parser.add_argument("--print-conda-snippet", action="store_true", help="Print the export snippet for your pypsa-gb Conda env.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if args.print_conda_snippet:
        print(PyPSAGBBridge.get_pypsa_conda_export_snippet())
        return

    if not (args.test or args.install_modules or args.demo or args.export_dir):
        run_all_stage3_tests()
        return

    if args.install_modules:
        install_stage3_modules(args.root, overwrite=True)

    if args.test:
        run_all_stage3_tests()

    if args.demo or args.export_dir:
        run_2030_pypsa_demo(
            start_date=dt.date.fromisoformat(args.start),
            n_days=args.days,
            location_key=args.location,
            export_dir=args.export_dir,
            scenario_name=args.scenario_name,
            eac_scale=args.eac_scale,
            p462_active=args.p462,
        )
2

if __name__ == "__main__":
    main()