"""
GB Flexibility Simulator — Pydantic v2 Config Schemas & Local Project Bootstrapper
================================================================================

This single-file module serves two roles in `FlexibilitySimulator`:
1. Runtime Config Loader & Validator:
   Parses declarative YAML files in `configs/assets/` and `configs/locations/`,
   enforces strict physical and GB regulatory bounds via Pydantic v2, and converts
   them directly into the frozen dataclasses used by `gb_flex_sim.py`.
2. Local Project Scaffolder (`--init`):
   Creates the full local folder structure on your PC and writes all 9 YAML
   config files (4 assets + 5 GB locations), `pyproject.toml`, `.gitignore`, and
   `.github/workflows/ci.yml` without overwriting existing files by default.

Usage:
    # 1. Install dependencies in your active Python 3.13 venv:
    pip install pydantic pyyaml

    # 2. Generate the local folder structure + all config files on your PC:
    python config.py --init

    # 3. Validate all YAML configs against Pydantic v2 rules:
    python config.py --validate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Literal, Tuple, Union

# Graceful imports so `--init` can still scaffold files even before pip installing extras
try:
    import yaml

    HAS_YAML = True
except ImportError:
    yaml = None  # type: ignore[assignment]
    HAS_YAML = False

try:
    from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False
    BaseModel = object  # type: ignore[assignment,misc]

# Optional link to existing gb_flex_sim.py dataclasses (works before & after src/ refactor)
try:
    from gb_flex_sim import (
        BESSConfig,
        BoundaryZone,
        ElectrolyserConfig,
        H2MnFlowConfig,
        LocationConfig,
        SBCRegime,
    )

    HAS_SIM_DATACLASSES = True
except ImportError:
    HAS_SIM_DATACLASSES = False


# =============================================================================
# 1. PYDANTIC V2 VALIDATION SCHEMAS (1-to-1 WITH gb_flex_sim.py DATACLASSES)
# =============================================================================

if HAS_PYDANTIC:

    class LocationConfigSchema(BaseModel):
        """Strict Pydantic v2 schema for GB regional tariff & constraint YAML files."""

        model_config = ConfigDict(frozen=True, extra="forbid")

        name: str = Field(..., min_length=1)
        tnuos_gen_zone: int = Field(..., ge=1, le=27, description="GB TNUoS Generation Zone (1-27)")
        tnuos_dem_zone: int = Field(..., ge=1, le=14, description="GB TNUoS Demand Zone (1-14)")
        connection_voltage: Literal["transmission", "distribution"] = "transmission"
        active_boundary: Literal["NONE", "B4", "B6", "EC5"] = "NONE"
        sbc_regime: Literal["baseline", "3A", "3AA", "3AA_max"] = "baseline"
        bics_eii_exempt: bool = True
        p462_active: bool = False
        wider_gen_tnuos_gbp_per_mw_yr: float = 0.0
        duos_import_gbp_per_mwh: float = Field(default=0.0, ge=0.0)
        base_bm_skip_rate: float = Field(default=0.47, ge=0.0, le=1.0)
        curtailment_prob: float = Field(default=0.0, ge=0.0, le=1.0)
        curtailment_max_mw: float = Field(default=500.0, gt=0.0)

        @model_validator(mode="after")
        def _check_boundary_consistency(self) -> "LocationConfigSchema":
            if self.active_boundary == "NONE" and self.curtailment_prob > 0.0:
                raise ValueError("curtailment_prob must be 0.0 when active_boundary is 'NONE'.")
            if self.connection_voltage == "transmission" and self.duos_import_gbp_per_mwh > 0.0:
                raise ValueError("Transmission-connected assets do not pay distribution DUoS.")
            return self

        def to_dataclass(self) -> Any:
            if not HAS_SIM_DATACLASSES:
                return self
            return LocationConfig(
                name=self.name,
                tnuos_gen_zone=self.tnuos_gen_zone,
                tnuos_dem_zone=self.tnuos_dem_zone,
                connection_voltage=self.connection_voltage,
                active_boundary=BoundaryZone(self.active_boundary),
                sbc_regime=SBCRegime(self.sbc_regime),
                bics_eii_exempt=self.bics_eii_exempt,
                p462_active=self.p462_active,
                wider_gen_tnuos_gbp_per_mw_yr=self.wider_gen_tnuos_gbp_per_mw_yr,
                duos_import_gbp_per_mwh=self.duos_import_gbp_per_mwh,
                base_bm_skip_rate=self.base_bm_skip_rate,
                curtailment_prob=self.curtailment_prob,
                curtailment_max_mw=self.curtailment_max_mw,
            )

    class BESSConfigSchema(BaseModel):
        """Strict Pydantic v2 schema for Li-Ion BESS (LFP / NMC) YAML profiles."""

        model_config = ConfigDict(frozen=True, extra="forbid")

        asset_type: Literal["bess"] = "bess"
        name: str = Field(..., min_length=1)
        p_max_mw: float = Field(..., gt=0.0)
        e_max_mwh: float = Field(..., gt=0.0)
        eta_c: float = Field(default=0.92, gt=0.0, le=1.0)
        eta_d: float = Field(default=0.92, gt=0.0, le=1.0)
        eta_self: float = Field(default=0.99995, gt=0.9, le=1.0)
        p_aux_mw: float = Field(default=0.25, ge=0.0)
        soc_min_frac: float = Field(default=0.05, ge=0.0, lt=1.0)
        soc_max_frac: float = Field(default=0.95, gt=0.0, le=1.0)
        soc_init_frac: float = Field(default=0.50, ge=0.0, le=1.0)
        chemistry: Literal["LFP", "NMC"] = "LFP"
        xu_f: float = Field(default=2.76407e-4, ge=0.0)
        xu_beta: float = Field(default=1.45, ge=1.0)
        replacement_cost_gbp_per_mwh: float = Field(default=130_000.0, ge=0.0)
        n_xu_segments: int = Field(default=5, ge=1, le=20)
        calendar_fade_pct_per_yr: float = Field(default=1.2, ge=0.0)
        crev_buffer_gamma: float = Field(default=0.20, ge=0.0, le=1.0)
        dfr_unit_cap_mw: float = Field(default=100.0, gt=0.0, le=100.0)
        capex_power_gbp_per_kw: float = Field(default=220.0, ge=0.0)
        capex_energy_gbp_per_kwh: float = Field(default=140.0, ge=0.0)

        @model_validator(mode="after")
        def _check_soc_bounds(self) -> "BESSConfigSchema":
            if not (self.soc_min_frac < self.soc_max_frac):
                raise ValueError("soc_min_frac must be strictly less than soc_max_frac.")
            if not (self.soc_min_frac <= self.soc_init_frac <= self.soc_max_frac):
                raise ValueError("soc_init_frac must lie within [soc_min_frac, soc_max_frac].")
            return self

        def to_dataclass(self) -> Any:
            if not HAS_SIM_DATACLASSES:
                return self
            data = self.model_dump(exclude={"asset_type"})
            return BESSConfig(**data)

    class ElectrolyserConfigSchema(BaseModel):
        """Strict Pydantic v2 schema for 3-mode PEM / Alkaline Electrolyser YAML profiles."""

        model_config = ConfigDict(frozen=True, extra="forbid")

        asset_type: Literal["electrolyser"] = "electrolyser"
        name: str = Field(..., min_length=1)
        technology: Literal["PEM", "ALK"] = "PEM"
        p_max_mw: float = Field(..., gt=0.0)
        p_min_frac: float = Field(default=0.15, gt=0.0, lt=1.0)
        p_standby_frac: float = Field(default=0.015, ge=0.0, lt=0.2)
        cold_start_cost_gbp: float = Field(default=350.0, ge=0.0)
        seg_widths_frac: Tuple[float, float, float] = (0.25, 0.30, 0.30)
        h2_yield_at_pmin_kg_per_mwh: float = Field(default=19.20, gt=0.0)
        seg_marginal_yields_kg_per_mwh: Tuple[float, float, float] = (20.20, 18.40, 16.50)
        compression_kwh_per_kg: float = Field(default=1.4, ge=0.0)
        h2_tank_max_kg: float = Field(default=12_000.0, gt=0.0)
        h2_tank_init_kg: float = Field(default=3_000.0, ge=0.0)
        h2_offtake_target_kg_per_sp: float = Field(default=110.0, ge=0.0)
        lcha_strike_gbp_per_kg: float = Field(default=9.49, ge=0.0)
        lcha_strike_basis: Literal["HHV", "LHV"] = "HHV"
        lcha_price_base_year: int = Field(default=2022, ge=2010, le=2050)
        water_consumables_gbp_per_kg: float = Field(default=0.04, ge=0.0)
        stack_wear_gbp_per_mwh: float = Field(default=4.50, ge=0.0)
        lchs_ci_limit_g_per_kwh: float = Field(default=43.6, gt=0.0)
        enforce_lchs_v4: bool = True
        gross_levy_gbp_per_mwh: float = Field(default=61.0, ge=0.0)
        exempt_levy_gbp_per_mwh: float = Field(default=3.20, ge=0.0)
        can_provide_eac_turndown: bool = True

        @field_validator("seg_marginal_yields_kg_per_mwh")
        @classmethod
        def _check_concave_yields(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
            if not (v[0] > v[1] > v[2] > 0.0):
                raise ValueError(
                    "seg_marginal_yields_kg_per_mwh must be strictly decreasing for concave MILP physics."
                )
            return v

        @model_validator(mode="after")
        def _check_segments_and_tank(self) -> "ElectrolyserConfigSchema":
            total_frac = self.p_min_frac + sum(self.seg_widths_frac)
            if abs(total_frac - 1.0) > 1e-6:
                raise ValueError(
                    f"p_min_frac + sum(seg_widths_frac) must equal 1.0 (got {total_frac:.6f})."
                )
            if self.h2_tank_init_kg > self.h2_tank_max_kg:
                raise ValueError("h2_tank_init_kg cannot exceed h2_tank_max_kg.")
            if self.p_standby_frac >= self.p_min_frac:
                raise ValueError("p_standby_frac must be strictly below p_min_frac.")
            return self

        def to_dataclass(self) -> Any:
            if not HAS_SIM_DATACLASSES:
                return self
            data = self.model_dump(exclude={"asset_type"})
            return ElectrolyserConfig(**data)

    class H2MnFlowConfigSchema(BaseModel):
        """Strict Pydantic v2 schema for H2-Mn Flow Battery & Ofgem LDES YAML profiles."""

        model_config = ConfigDict(frozen=True, extra="forbid")

        asset_type: Literal["h2mn_flow"] = "h2mn_flow"
        name: str = Field(..., min_length=1)
        p_max_mw: float = Field(..., gt=0.0)
        duration_h: float = Field(default=12.0, gt=0.0)
        eta_c: float = Field(default=0.866, gt=0.0, le=1.0)
        eta_d: float = Field(default=0.866, gt=0.0, le=1.0)
        eta_self: float = Field(default=0.99998, gt=0.9, le=1.0)
        p_standby_mw: float = Field(default=0.15, ge=0.0)
        kappa_pump: float = Field(default=0.025, ge=0.0, lt=0.25)
        soc_min_frac: float = Field(default=0.05, ge=0.0, lt=1.0)
        soc_max_frac: float = Field(default=0.95, gt=0.0, le=1.0)
        soc_init_frac: float = Field(default=0.40, ge=0.0, le=1.0)
        stack_wear_gbp_per_mwh: float = Field(default=2.0, ge=0.0)
        crev_buffer_gamma: float = Field(default=0.20, ge=0.0, le=1.0)
        capex_power_gbp_per_kw: float = Field(default=750.0, ge=0.0)
        capex_energy_gbp_per_kwh: float = Field(default=25.0, ge=0.0)
        ldes_floor_gbp_per_mw_yr: float = Field(default=85_000.0, ge=0.0)
        ldes_soft_cap_gbp_per_mw_yr: float = Field(default=155_000.0, gt=0.0)
        ldes_cap_retention_frac: float = Field(default=0.30, ge=0.0, le=1.0)
        ldes_min_availability: float = Field(default=0.95, gt=0.0, le=1.0)

        @model_validator(mode="after")
        def _check_flow_bounds(self) -> "H2MnFlowConfigSchema":
            if not (self.soc_min_frac < self.soc_max_frac):
                raise ValueError("soc_min_frac must be strictly less than soc_max_frac.")
            if not (self.soc_min_frac <= self.soc_init_frac <= self.soc_max_frac):
                raise ValueError("soc_init_frac must lie within [soc_min_frac, soc_max_frac].")
            if self.ldes_floor_gbp_per_mw_yr >= self.ldes_soft_cap_gbp_per_mw_yr:
                raise ValueError("ldes_floor_gbp_per_mw_yr must be strictly below ldes_soft_cap_gbp_per_mw_yr.")
            return self

        def to_dataclass(self) -> Any:
            if not HAS_SIM_DATACLASSES:
                return self
            data = self.model_dump(exclude={"asset_type"})
            return H2MnFlowConfig(**data)


# =============================================================================
# 2. RUNTIME YAML LOADER FUNCTIONS
# =============================================================================


def _require_yaml_and_pydantic() -> None:
    """Fail fast with an actionable install message if optional deps are missing."""
    missing = []
    if not HAS_PYDANTIC:
        missing.append("pydantic")
    if not HAS_YAML:
        missing.append("pyyaml")
    if missing:
        raise ImportError(
            f"Missing required package(s): {', '.join(missing)}. "
            f"Install with: pip install {' '.join(missing)}"
        )


def _read_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    _require_yaml_and_pydantic()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config YAML not found: {p.resolve()}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(raw).__name__}.")
    return raw


def load_location_config(path: Union[str, Path], as_dataclass: bool = True) -> Any:
    """Load, validate, and return a GB LocationConfig from a YAML file."""
    raw = _read_yaml(path)
    schema = LocationConfigSchema.model_validate(raw)
    return schema.to_dataclass() if as_dataclass else schema


def load_asset_config(path: Union[str, Path], as_dataclass: bool = True) -> Any:
    """
    Load, validate, and return a BESSConfig, ElectrolyserConfig, or H2MnFlowConfig
    from a YAML file based on its `asset_type` discriminator field.
    """
    raw = _read_yaml(path)
    asset_type = raw.get("asset_type")
    schema_map = {
        "bess": BESSConfigSchema,
        "electrolyser": ElectrolyserConfigSchema,
        "h2mn_flow": H2MnFlowConfigSchema,
    }
    if asset_type not in schema_map:
        raise ValueError(
            f"Invalid or missing 'asset_type' in {path}: {asset_type!r}. "
            f"Expected one of {list(schema_map.keys())}."
        )
    schema = schema_map[asset_type].model_validate(raw)
    return schema.to_dataclass() if as_dataclass else schema


# =============================================================================
# 3. COMPLETE DECLARATIVE CONFIG TEMPLATES (9 YAMLs + REPO INFRASTRUCTURE)
# =============================================================================

DEFAULT_PROJECT_FILES: Dict[str, str] = {
    # -------------------------------------------------------------------------
    # A. ASSET YAML PROFILES (configs/assets/)
    # -------------------------------------------------------------------------
    "configs/assets/bess_lfp_50mw_2h.yaml": """\
# 50 MW / 100 MWh (2-Hour) Grid-Scale LFP Battery Energy Storage System
# Calibrated to 2025-2026 GB fleet AC-AC RTE (~84.64%) & Xu et al. (2018) LFP wear
asset_type: "bess"
name: "bess_lfp_50mw_2h"
p_max_mw: 50.0
e_max_mwh: 100.0
eta_c: 0.92
eta_d: 0.92
eta_self: 0.99995
p_aux_mw: 0.25                  # ~0.5% of P_max HVAC / PCS standby load
soc_min_frac: 0.05
soc_max_frac: 0.95
soc_init_frac: 0.50
chemistry: "LFP"
xu_f: 0.000276407               # 5,000 full cycles at 80% DoD to 80% SoH EoL
xu_beta: 1.45
replacement_cost_gbp_per_mwh: 130000.0  # £130/kWh cell augmentation cost
n_xu_segments: 5
calendar_fade_pct_per_yr: 1.2
crev_buffer_gamma: 0.20         # 20% operational compliance buffer on EAC CREV
dfr_unit_cap_mw: 100.0          # NESO EAC DFR single-unit cap (100 MW)
capex_power_gbp_per_kw: 220.0
capex_energy_gbp_per_kwh: 140.0
""",
    "configs/assets/bess_lfp_100mw_4h.yaml": """\
# 100 MW / 400 MWh (4-Hour) Transmission-Scale LFP Battery Energy Storage System
# Mandatory Large Power Station & BMU everywhere in GB (>=100 MW NGET)
asset_type: "bess"
name: "bess_lfp_100mw_4h"
p_max_mw: 100.0
e_max_mwh: 400.0
eta_c: 0.92
eta_d: 0.92
eta_self: 0.99995
p_aux_mw: 0.50                  # ~0.5% of P_max HVAC / PCS standby load
soc_min_frac: 0.05
soc_max_frac: 0.95
soc_init_frac: 0.50
chemistry: "LFP"
xu_f: 0.000276407               # 5,000 full cycles at 80% DoD to 80% SoH EoL
xu_beta: 1.45
replacement_cost_gbp_per_mwh: 130000.0
n_xu_segments: 5
calendar_fade_pct_per_yr: 1.2
crev_buffer_gamma: 0.20
dfr_unit_cap_mw: 100.0
capex_power_gbp_per_kw: 220.0
capex_energy_gbp_per_kwh: 140.0
""",
    "configs/assets/electrolyser_pem_20mw.yaml": """\
# 20 MW Grid-Connected PEM Electrolyser (3-Mode OFF / HOT_STANDBY / ON)
# Calibrated to 2026 BNEF/John Cockerill SEC (~50.4 kWh/kg @ 40%, ~54.4 @ 100%),
# UK LCHS v4 (<=20 gCO2e/MJ LHV -> <=43.6 g/kWh), and HAR1 £9.49/kg HHV LCHA strike (£241/MWh HHV, 2022 £)
asset_type: "electrolyser"
name: "electrolyser_pem_20mw"
technology: "PEM"
p_max_mw: 20.0
p_min_frac: 0.15                # 15% gas-crossover safety turn-down floor (3.0 MW)
p_standby_frac: 0.015           # 1.5% hot-standby load (0.3 MW, 0 H2, fast restart)
cold_start_cost_gbp: 350.0      # Thermal / catalyst penalty for OFF -> ON start
seg_widths_frac: [0.25, 0.30, 0.30]          # Sums with p_min_frac to 1.00
h2_yield_at_pmin_kg_per_mwh: 19.20
seg_marginal_yields_kg_per_mwh: [20.20, 18.40, 16.50]  # Strictly concave
compression_kwh_per_kg: 1.4     # 30-50 bar PEM stack -> 350+ bar storage
h2_tank_max_kg: 12000.0
h2_tank_init_kg: 3000.0
h2_offtake_target_kg_per_sp: 110.0
lcha_strike_gbp_per_kg: 9.49    # HAR1 weighted-average LCHA strike (£241/MWh HHV, 2022 £ -> £9.49/kg @ 39.39 kWh/kg)
lcha_strike_basis: "HHV"        # Official LCHA Heads of Terms / LCHS v4 data annex energy basis
lcha_price_base_year: 2022      # Real CPI indexation base year (DESNZ HAR1 = 2022 £)
water_consumables_gbp_per_kg: 0.04
stack_wear_gbp_per_mwh: 4.50    # Provision for ~60,000 h PEM stack life
lchs_ci_limit_g_per_kwh: 43.6   # UK LCHS v4 30-min carbon intensity ceiling
enforce_lchs_v4: true
gross_levy_gbp_per_mwh: 61.0    # ~€71.55/MWh gross UK TSO final-demand charges
exempt_levy_gbp_per_mwh: 3.20   # ~€3.62/MWh net with 90% EII NCC + BICS relief
can_provide_eac_turndown: true
""",
    "configs/assets/h2mn_flow_50mw_12h.yaml": """\
# 50 MW / 600 MWh (12-Hour) Hydrogen-Manganese (H2-Mn) Hybrid Redox Flow Battery
# Note: >75% system RTE & £25/kWh tank cost are vendor Series-A roadmap targets;
# sweep eta_c/eta_d (0.837-0.883) and capex_energy_gbp_per_kwh (20-50) in MC runs.
asset_type: "h2mn_flow"
name: "h2mn_flow_50mw_12h"
p_max_mw: 50.0
duration_h: 12.0                # Decoupled E_max = 600 MWh (Ofgem LDES >= 8h)
eta_c: 0.866                    # 0.866^2 = 75.0% electrochemical RTE
eta_d: 0.866
eta_self: 0.99998
p_standby_mw: 0.15              # Baseline controls & auxiliary standby
kappa_pump: 0.025               # Hydraulic pumping parasitic coeff (MW per MW)
soc_min_frac: 0.05
soc_max_frac: 0.95
soc_init_frac: 0.40
stack_wear_gbp_per_mwh: 2.0     # Minimal electrolyte capacity fade (£1-3/MWh)
crev_buffer_gamma: 0.20
capex_power_gbp_per_kw: 750.0
capex_energy_gbp_per_kwh: 25.0  # Vendor target (£50/kWh conservative sensitivity)
ldes_floor_gbp_per_mw_yr: 85000.0
ldes_soft_cap_gbp_per_mw_yr: 155000.0
ldes_cap_retention_frac: 0.30   # Ofgem LDES Window 2: keep 30% upside above Soft Cap
ldes_min_availability: 0.95     # 95% Minimum Availability Target (MAT) for Floor
""",
    # -------------------------------------------------------------------------
    # B. GB LOCATION YAML PROFILES (configs/locations/)
    # -------------------------------------------------------------------------
    "configs/locations/scotland_north_b4.yaml": """\
# North Scotland — Behind B4 (SSEN -> SPT) Export Constraint
# High wind curtailment (42%), highest Generation TNUoS cost (+£6,750/MW/yr)
name: "North Scotland (B4)"
tnuos_gen_zone: 2               # Zones 1-14 pay charges; 15-27 receive credits
tnuos_dem_zone: 1
connection_voltage: "transmission"
active_boundary: "B4"
sbc_regime: "3AA"               # baseline | 3A | 3AA | 3AA_max
bics_eii_exempt: true           # Dominant lever for grid-connected electrolysers
p462_active: false              # True compresses negative CfD/RO BM bid floors
wider_gen_tnuos_gbp_per_mw_yr: 6750.0
duos_import_gbp_per_mwh: 0.0
base_bm_skip_rate: 0.47         # Late-2026 empirical GB battery skip rate
curtailment_prob: 0.42
curtailment_max_mw: 400.0
""",
    "configs/locations/scotland_south_b6.yaml": """\
# South Scotland — Behind B6 (Scotland -> England Border) Export Constraint
name: "South Scotland (B6)"
tnuos_gen_zone: 11
tnuos_dem_zone: 2
connection_voltage: "transmission"
active_boundary: "B6"
sbc_regime: "baseline"
bics_eii_exempt: true
p462_active: false
wider_gen_tnuos_gbp_per_mw_yr: 2100.0
duos_import_gbp_per_mwh: 0.0
base_bm_skip_rate: 0.47
curtailment_prob: 0.34
curtailment_max_mw: 500.0
""",
    "configs/locations/east_anglia_ec5.yaml": """\
# East Anglia — Behind EC5 Voltage/Thermal Corridor (3.3 GW pre-reinforcement cap)
name: "East Anglia (EC5)"
tnuos_gen_zone: 20
tnuos_dem_zone: 9
connection_voltage: "transmission"
active_boundary: "EC5"
sbc_regime: "baseline"
bics_eii_exempt: true
p462_active: false
wider_gen_tnuos_gbp_per_mw_yr: -2200.0  # Negative = annual Generation TNUoS credit
duos_import_gbp_per_mwh: 0.0
base_bm_skip_rate: 0.47
curtailment_prob: 0.18
curtailment_max_mw: 250.0
""",
    "configs/locations/south_wales_z21.yaml": """\
# South Wales (Zone 21) — Unconstrained, NESO 2026/27 Table 27 Storage Credit
name: "South Wales (Zone 21)"
tnuos_gen_zone: 21
tnuos_dem_zone: 11
connection_voltage: "transmission"
active_boundary: "NONE"
sbc_regime: "baseline"
bics_eii_exempt: true
p462_active: false
wider_gen_tnuos_gbp_per_mw_yr: -613.0   # 2026/27 Table 27 (8.05% generic storage ALF)
duos_import_gbp_per_mwh: 0.0
base_bm_skip_rate: 0.47
curtailment_prob: 0.0
curtailment_max_mw: 500.0
""",
    "configs/locations/southern_nursling.yaml": """\
# Southern England (Nursling, Zone 26) — Unconstrained, Maximum TNUoS Credit
name: "Southern England (Nursling)"
tnuos_gen_zone: 26
tnuos_dem_zone: 14
connection_voltage: "transmission"
active_boundary: "NONE"
sbc_regime: "baseline"
bics_eii_exempt: true
p462_active: false
wider_gen_tnuos_gbp_per_mw_yr: -7880.0  # Best-zone 2026/27 TNUoS credit (+£788k/100MW)
duos_import_gbp_per_mwh: 0.0
base_bm_skip_rate: 0.47
curtailment_prob: 0.0
curtailment_max_mw: 500.0
""",
    # -------------------------------------------------------------------------
    # C. REPOSITORY INFRASTRUCTURE FILES (pyproject.toml, .gitignore, CI)
    # -------------------------------------------------------------------------
    "pyproject.toml": """\
[build-system]
requires = ["setuptools>=69.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "gb-flex-sim"
version = "0.2.0"
description = "Great Britain Grid-Scale Flexibility Simulator (Layer 2 Online Causal Engine & Open Data Lake)"
readme = "README.md"
requires-python = ">=3.11"
license = "MIT"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.13",
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "requests>=2.31",
    "pandas>=2.2",
    "pyarrow>=16.0",
    "duckdb>=1.0",
    "pytest>=8.0",
]

[project.optional-dependencies]
forecasting = [
    "lightgbm>=4.3",
    "scikit-learn>=1.5",
    "polars>=1.0",
    "statsforecast>=1.7",
    "mlforecast>=0.13",
]
dashboard = [
    "plotly>=5.22",
    "streamlit>=1.36",
]
# Note: On Ryzen 7 5825U (no NVIDIA GPU), install CPU-only PyTorch FIRST:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
rl = [
    "gymnasium>=1.2",
    "stable-baselines3>=2.9.2",
    "sb3-contrib>=2.9",
    "numba>=0.62.0",
]
solvers = [
    "highspy>=1.10",
    "linopy>=0.5",
]
tsfm = [
    "chronos-forecasting>=2.3.2",
]
dfl = [
    "pyepo",
    "pyomo>=6.7",
]
ac = [
    "grid2op>=1.10",
    "lightsim2grid>=1.1.0",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests", "."]
python_files = ["test_*.py"]
addopts = "-v"
""",
    ".gitignore": """\
# Python virtual environments
venv/
.venv/
env/

# Python build & cache artifacts
__pycache__/
*.py[cod]
*.egg-info/
build/
dist/
.pytest_cache/
.mypy_cache/
.ruff_cache/

# IDE & OS clutter
.idea/
.vscode/
.DS_Store
Thumbs.db

# Layer 1 & Layer 2 local market data lakes (regenerable / large)
data/lake/
data/raw/
*.parquet
*.duckdb
*.duckdb.wal
*.nc
*.h5
*.csv

# Simulation & Monte Carlo outputs
results/
outputs/
*.log

# Private commercial configs & secrets (never commit!)
configs/private/
.env
*.pem
*.key
""",
    ".github/workflows/ci.yml": """\
name: Simulator Invariants & Unit Tests

on:
  push:
    branches: [ "main" ]
  pull_request:
    branches: [ "main" ]

jobs:
  pytest:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.13
        uses: actions/setup-python@v5
        with:
          python-version: "3.13"

      - name: Install core dependencies
        run: |
          python -m pip install --upgrade pip
          pip install numpy scipy pydantic pyyaml pytest

      - name: Validate YAML configs
        run: python config.py --validate

      - name: Run full pytest suite (core invariants + Stage 2 open data tests)
        run: pytest -v
""",
}

# Target folder tree to scaffold locally on your PC (matches repo_structure_and_build_roadmap.md)
DEFAULT_PACKAGE_DIRS: Tuple[str, ...] = (
    "configs/assets",
    "configs/locations",
    "src/gbflex/data",
    "src/gbflex/assets",
    "src/gbflex/market",
    "src/gbflex/solvers",
    "src/gbflex/forecasting",
    "src/gbflex/strategies",
    "src/gbflex/benchmark",
    "scripts",
    "app",
    "tests",
    "data/lake",
    "results",
)


# =============================================================================
# 4. LOCAL SCAFFOLDING & AUTOMATED VALIDATION CLI
# =============================================================================


def bootstrap_project(root_dir: Path, overwrite: bool = False, configs_only: bool = False) -> None:
    """
    Create the local project directory tree and write all 9 YAML config files
    plus `pyproject.toml`, `.gitignore`, and `.github/workflows/ci.yml`.
    """
    root_dir = root_dir.resolve()
    print(f"Bootstrapping project in: {root_dir}")

    dirs_to_make = ("configs/assets", "configs/locations") if configs_only else DEFAULT_PACKAGE_DIRS
    for rel_dir in dirs_to_make:
        d_path = root_dir / rel_dir
        d_path.mkdir(parents=True, exist_ok=True)
        # Add __init__.py inside every Python package directory under src/gbflex
        if rel_dir.startswith("src/gbflex"):
            init_file = d_path / "__init__.py"
            if not init_file.exists():
                init_file.write_text('"""GB Flexibility Simulator subpackage."""\n', encoding="utf-8")

    if not configs_only:
        pkg_root_init = root_dir / "src/gbflex/__init__.py"
        if not pkg_root_init.exists():
            pkg_root_init.write_text('"""Great Britain Grid-Scale Flexibility Simulator (Layer 2)."""\n', encoding="utf-8")

    created, skipped = 0, 0
    for rel_path, content in DEFAULT_PROJECT_FILES.items():
        if configs_only and not rel_path.startswith("configs/"):
            continue
        target = root_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not overwrite:
            skipped += 1
            print(f"  [SKIP] Already exists: {rel_path}")
        else:
            target.write_text(content, encoding="utf-8")
            created += 1
            print(f"  [WRITE] {rel_path}")

    print(f"Done: {created} file(s) written, {skipped} skipped.")


def validate_all_configs(root_dir: Path) -> bool:
    """Load and validate every YAML file under `configs/assets/` and `configs/locations/`."""
    _require_yaml_and_pydantic()
    asset_dir = root_dir / "configs/assets"
    loc_dir = root_dir / "configs/locations"

    all_ok = True
    print("=" * 78)
    print("VALIDATING ALL YAML CONFIG PROFILES (Pydantic v2)")
    print("=" * 78)

    for loc_file in sorted(loc_dir.glob("*.yaml")):
        try:
            obj = load_location_config(loc_file, as_dataclass=True)
            print(f"  [PASS] Location: {loc_file.name:<28} -> {obj.name} (Zone {obj.tnuos_gen_zone})")
        except Exception as exc:
            all_ok = False
            print(f"  [FAIL] Location: {loc_file.name} -> {exc}")

    for asset_file in sorted(asset_dir.glob("*.yaml")):
        try:
            obj = load_asset_config(asset_file, as_dataclass=True)
            print(f"  [PASS] Asset:    {asset_file.name:<28} -> {obj.name} ({obj.p_max_mw:.0f} MW)")
        except Exception as exc:
            all_ok = False
            print(f"  [FAIL] Asset:    {asset_file.name} -> {exc}")

    print("=" * 78)
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap and validate GB Flexibility Simulator YAML configs & folder layout."
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="Create local folder tree, all 9 YAML configs, pyproject.toml, .gitignore, and CI workflow.",
    )
    parser.add_argument(
        "--configs-only",
        action="store_true",
        help="Only write configs/assets/*.yaml and configs/locations/*.yaml.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files during --init.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate all YAML files under configs/ using Pydantic v2.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Target repository root directory (defaults to current working directory).",
    )
    args = parser.parse_args()

    # Default behavior if run directly with no flags: init + validate (if deps present)
    do_init = args.init or args.configs_only or (not args.validate)
    do_validate = args.validate or (not args.init and not args.configs_only)

    if do_init:
        bootstrap_project(args.root, overwrite=args.overwrite, configs_only=args.configs_only)

    if do_validate:
        if not (HAS_PYDANTIC and HAS_YAML):
            print(
                "\nNote: Install Pydantic & PyYAML to run schema validation:\n"
                "    pip install pydantic pyyaml\n"
                "    python config.py --validate"
            )
            return
        ok = validate_all_configs(args.root)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()