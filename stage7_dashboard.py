"""
Stage 7: Interactive 5-Panel Streamlit + Plotly Dashboard & What-If Studio
==========================================================================

Implements the Milestone 7 interactive visualization, Stage 5 DuckDB/Parquet run
explorer, and fast 7-day GB policy what-if studio for `FlexibilitySimulator`
(`app/dashboard.py` and `src/gbflex/dashboard/`).

Key Components Implemented:
1. Declarative Config Discovery & Live GB Policy Toggles (`data_loader.py`):
   - Dynamically discovers and validates all YAML profiles under `configs/assets/`
     and `configs/locations/` via `config.py` (gracefully falling back to core
     dataclasses if a directory is empty).
   - `PolicyToggleConfig` applies live late-2026 GB regulatory toggles (`sbc_regime`,
     `p462_active`, `bics_eii_exempt`, `connection_voltage`, `base_bm_skip_rate`,
     `duos_import_gbp_per_mwh`) while preserving GB tariff invariants (e.g., £0 DUoS
     for transmission connections).
2. DuckDB / Pandas Persisted Stage 5 Run Explorer (`data_loader.py`):
   - Scans `results/<run_id>/` for persisted Stage 5 Monte Carlo runs containing
     `summary.json`, `scorecard.parquet`, `episodes.parquet`, and
     `dispatch_sample.parquet`.
   - Uses in-memory **DuckDB SQL** over Parquet for fast analytical filtering and
     aggregations, with automatic graceful fallback to Pandas Parquet or JSON/CSV
     so all tests pass 100% offline in minimal GitHub Actions CI.
3. Fast Interactive 7-Day What-If Comparison Studio (`what_if.py`):
   - Executes CRN-matched Baseline vs. Policy-Toggled 7-day simulations across
     all 3 asset technologies (Li-Ion BESS, 20 MW PEM Electrolyser, 12h H2-Mn
     Flow Battery) and selectable strategies (Heuristic, Skip-Aware MPC, Hybrid
     Bellman SDP, Two-Stage CVaR MPC, Oracle 0%/47% Skip) with strict zero-lookahead
     causality and 0 hard physics violations.
   - Automatically applies Stage 5 financial valuation overlays (BESS CM + Triad
     EET + 15y Real IRR, Electrolyser LCOH breakdown + HAR1 £9.49/kg HHV LCHA
     margin, H2-Mn 25y Ofgem LDES Window 2 Cap-and-Floor IRR).
4. Five Interactive Plotly Panel Builders (`figures.py`):
   - **Panel 1:** Multi-Market Revenue Stack & Strategy Capture Scorecard.
   - **Panel 2:** Synchronized Half-Hourly Dispatch Replay (Prices, Constraints,
     BM Skips, Metered Power, and SoC / H2 Tank Trajectory).
   - **Panel 3:** Monte Carlo Tail Risk Distribution (P10 / P50 / P90 / CVaR-5%)
     & Risk-Return Pareto Frontier.
   - **Panel 4:** Asset-Adaptive Financial Bankability & Live Policy Delta
     (BESS EBITDA/IRR Bridge, Electrolyser LCOH & BICS Cliff, H2-Mn LDES Curve).
   - **Panel 5:** Degradation (ASTM E1049-85 Rainflow Fade & Xu Wear) & Solver
     Latency vs. Capture Diagnostics.
   - Returns genuine `plotly.graph_objects.Figure` instances when `plotly` is
     installed, and a lightweight compatible `PlotSpec` object in minimal CI.
5. Interactive Streamlit UI (`app/dashboard.py`) & 13 Offline Pytest Checks.

CLI Usage:
    # 1. Install app/dashboard.py, src/gbflex/dashboard/, and tests/test_stage7_dashboard.py:
    python stage7_dashboard.py --install-modules --test

    # 2. Run the full 77-test pytest suite (64 prior + 13 Stage 7):
    pytest -v

    # 3. Launch the interactive 5-panel Streamlit dashboard locally:
    pip install streamlit plotly
    streamlit run app/dashboard.py

    # 4. Run a headless 7-day what-if + figure-builder verification demo:
    python stage7_dashboard.py --demo
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import html
import io
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# -----------------------------------------------------------------------------
# Optional Dependencies (Graceful Degradation for Minimal GitHub Actions CI)
# -----------------------------------------------------------------------------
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

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore[assignment]
    make_subplots = None  # type: ignore[assignment]
    HAS_PLOTLY = False

try:
    import streamlit as st

    HAS_STREAMLIT = True
except ImportError:
    st = None  # type: ignore[assignment]
    HAS_STREAMLIT = False

# Core simulator & prior-stage imports
from config import load_asset_config, load_location_config
from gb_flex_sim import (
    BESSConfig,
    BoundaryZone,
    CausalMarketView,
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
    SBCRegime,
    SoCAwareHeuristicStrategy,
    StepSettlement,
    compute_rainflow_fade_pct,
    run_crn_episode,
    xu_piecewise_marginal_wear,
)
from stage5_mc_and_valuation import (
    BESSFinancialConfig,
    CM_T4_COHORT_PRICES,
    CRNMonteCarloRunner,
    ElectrolyserFinancialConfig,
    LDESFinancialConfig,
    StrategySpec,
    compute_distribution_stats,
    evaluate_bess_financials,
    evaluate_electrolyser_financials,
    evaluate_ldes_financials,
    load_mc_results,
)

try:
    from stage6_advanced_strategies import (
        HybridBellmanSDPStrategy,
        TwoStageStochasticCVaRStrategy,
    )

    HAS_STAGE6 = True
except ImportError:
    HybridBellmanSDPStrategy = None  # type: ignore[assignment]
    TwoStageStochasticCVaRStrategy = None  # type: ignore[assignment]
    HAS_STAGE6 = False


# =============================================================================
# 0. COLOR PALETTE & CI-SAFE PLOTLY FIGURE ABSTRACTION
# =============================================================================

PALETTE: Dict[str, str] = {
    "navy": "#1E3A5F",
    "teal": "#0D9488",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "coral": "#EF4444",
    "indigo": "#4F46E5",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "sky": "#0EA5E9",
    "rose": "#E11D48",
    "gold": "#D97706",
    "muted": "#94A3B8",
}

STRATEGY_COLORS: Tuple[str, ...] = (
    PALETTE["indigo"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["purple"],
    PALETTE["sky"],
    PALETTE["coral"],
    PALETTE["emerald"],
)


@dataclass
class PlotSpec:
    """
    Lightweight CI-safe fallback figure container returned when `plotly` is not
    installed. Mirrors the `.data`, `.layout`, and `.to_dict()` inspection API
    of `plotly.graph_objects.Figure` so all 5-panel figure builders are 100%
    unit-testable in minimal GitHub Actions CI.
    """

    data: List[Dict[str, Any]]
    layout: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"data": list(self.data), "layout": dict(self.layout)}


FigureLike = Any  # `plotly.graph_objects.Figure` when Plotly installed, else `PlotSpec`


def _to_figure_dict(fig: FigureLike) -> Dict[str, Any]:
    """Normalize either a real Plotly `go.Figure` or CI fallback `PlotSpec` to dict."""
    if hasattr(fig, "to_dict"):
        return fig.to_dict()
    raise TypeError(f"Unsupported figure object: {type(fig).__name__}")


def _build_plotly_or_spec(
    traces: List[Dict[str, Any]],
    layout: Dict[str, Any],
    subplot_cfg: Optional[Dict[str, Any]] = None,
) -> FigureLike:
    """
    Build a real `plotly.graph_objects.Figure` when `plotly` is installed, or a
    `PlotSpec` when running in minimal headless CI without `plotly`.
    """
    base_layout: Dict[str, Any] = {
        "template": "plotly_white",
        "font": {"family": "Inter, Segoe UI, sans-serif", "size": 12},
        "margin": {"l": 56, "r": 42, "t": 62, "b": 52},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    }
    merged_layout = {**base_layout, **layout}

    if not HAS_PLOTLY:
        if subplot_cfg:
            merged_layout["subplot_config"] = subplot_cfg
        return PlotSpec(data=traces, layout=merged_layout)

    if subplot_cfg is not None:
        fig = make_subplots(
            rows=subplot_cfg["rows"],
            cols=subplot_cfg.get("cols", 1),
            shared_xaxes=subplot_cfg.get("shared_xaxes", False),
            vertical_spacing=subplot_cfg.get("vertical_spacing", 0.08),
            horizontal_spacing=subplot_cfg.get("horizontal_spacing", 0.08),
            row_heights=subplot_cfg.get("row_heights"),
            subplot_titles=subplot_cfg.get("subplot_titles"),
            specs=subplot_cfg.get("specs"),
        )
        for tr in traces:
            tr_copy = dict(tr)
            row = tr_copy.pop("_row", 1)
            col = tr_copy.pop("_col", 1)
            secondary_y = tr_copy.pop("_secondary_y", False)
            trace_type = tr_copy.pop("type", "scatter")
            trace_obj = _make_go_trace(trace_type, tr_copy)
            if subplot_cfg.get("specs") is not None:
                fig.add_trace(trace_obj, row=row, col=col, secondary_y=secondary_y)
            else:
                fig.add_trace(trace_obj, row=row, col=col)
        # Apply optional shapes/annotations/axis overrides
        shapes = merged_layout.pop("shapes", None)
        axis_updates = merged_layout.pop("_axis_updates", [])
        fig.update_layout(**merged_layout)
        if shapes:
            for sh in shapes:
                fig.add_shape(**sh)
        for ax_fn, ax_kwargs in axis_updates:
            if ax_fn == "yaxis":
                fig.update_yaxes(**ax_kwargs)
            elif ax_fn == "xaxis":
                fig.update_xaxes(**ax_kwargs)
        return fig

    go_traces = []
    for tr in traces:
        tr_copy = dict(tr)
        tr_copy.pop("_row", None)
        tr_copy.pop("_col", None)
        tr_copy.pop("_secondary_y", None)
        trace_type = tr_copy.pop("type", "scatter")
        go_traces.append(_make_go_trace(trace_type, tr_copy))
    merged_layout.pop("_axis_updates", None)
    fig = go.Figure(data=go_traces)
    fig.update_layout(**merged_layout)
    return fig


def _make_go_trace(trace_type: str, kwargs: Dict[str, Any]) -> Any:
    """Instantiate the corresponding `plotly.graph_objects` trace class."""
    t_low = trace_type.lower()
    if t_low == "bar":
        return go.Bar(**kwargs)
    if t_low == "box":
        return go.Box(**kwargs)
    if t_low == "violin":
        return go.Violin(**kwargs)
    if t_low == "waterfall":
        return go.Waterfall(**kwargs)
    return go.Scatter(**kwargs)


# =============================================================================
# 1. YAML CONFIG DISCOVERY & LIVE GB POLICY TOGGLES
# =============================================================================


@dataclass(frozen=True)
class PolicyToggleConfig:
    """Live GB late-2026 regulatory & market-friction toggles for What-If analysis."""

    sbc_regime: str = "baseline"             # baseline | 3A | 3AA | 3AA_max
    p462_active: bool = False                # Compresses negative CfD/RO BM bid floors
    bics_eii_exempt: bool = True             # Electrolyser £3.20 vs £61.00/MWh levy cliff
    connection_voltage: str = "transmission" # transmission | distribution
    base_bm_skip_rate: float = 0.47          # Empirical GB battery BM skip rate
    duos_import_gbp_per_mwh: float = 8.50    # Applied ONLY when connection_voltage == "distribution"


def infer_asset_type(asset_cfg: Any) -> str:
    """Return canonical asset type string: `'bess'`, `'electrolyser'`, or `'h2mn_flow'`."""
    if isinstance(asset_cfg, BESSConfig):
        return "bess"
    if isinstance(asset_cfg, ElectrolyserConfig):
        return "electrolyser"
    if isinstance(asset_cfg, H2MnFlowConfig):
        return "h2mn_flow"
    raise TypeError(f"Unsupported asset config type: {type(asset_cfg).__name__}")


def discover_yaml_configs(
    configs_root: Union[str, Path] = Path("configs"),
) -> Dict[str, Dict[str, Any]]:
    """
    Discover and validate all asset and GB location YAML profiles under
    `configs/assets/*.yaml` and `configs/locations/*.yaml` via `config.py`.

    Falls back gracefully to built-in presets if the directory is missing or empty
    so both local dashboards and isolated unit tests always have valid profiles.
    """
    root = Path(configs_root)
    assets: Dict[str, Any] = {}
    locations: Dict[str, LocationConfig] = {}
    asset_paths: Dict[str, Path] = {}
    location_paths: Dict[str, Path] = {}

    asset_dir = root / "assets"
    loc_dir = root / "locations"

    if asset_dir.exists():
        for fp in sorted(asset_dir.glob("*.yaml")):
            try:
                cfg = load_asset_config(fp, as_dataclass=True)
                assets[fp.stem] = cfg
                asset_paths[fp.stem] = fp
            except Exception:
                continue

    if loc_dir.exists():
        for fp in sorted(loc_dir.glob("*.yaml")):
            try:
                loc = load_location_config(fp, as_dataclass=True)
                locations[fp.stem] = loc
                location_paths[fp.stem] = fp
            except Exception:
                continue

    if not assets:
        assets = {
            "bess_lfp_50mw_2h": BESSConfig(),
            "bess_lfp_100mw_4h": BESSConfig(name="bess_lfp_100mw_4h", p_max_mw=100.0, e_max_mwh=400.0, p_aux_mw=0.50),
            "electrolyser_pem_20mw": ElectrolyserConfig(),
            "h2mn_flow_50mw_12h": H2MnFlowConfig(),
        }
    if not locations:
        locations = dict(PRESET_LOCATIONS)

    return {
        "assets": assets,
        "locations": locations,
        "asset_paths": asset_paths,
        "location_paths": location_paths,
    }


def apply_policy_toggles(
    base_location: LocationConfig,
    toggles: PolicyToggleConfig,
) -> LocationConfig:
    """
    Return a new frozen `LocationConfig` with live GB policy toggles applied,
    strictly enforcing GB network-charging invariants (transmission assets never
    pay distribution DUoS; skip rate clamped to [0.0, 1.0]).
    """
    voltage = toggles.connection_voltage.strip().lower()
    if voltage not in ("transmission", "distribution"):
        raise ValueError(f"Invalid connection_voltage={toggles.connection_voltage!r}")

    duos_val = float(max(0.0, toggles.duos_import_gbp_per_mwh)) if voltage == "distribution" else 0.0
    skip_val = float(np.clip(toggles.base_bm_skip_rate, 0.0, 1.0))

    return dataclasses.replace(
        base_location,
        sbc_regime=SBCRegime(toggles.sbc_regime),
        p462_active=bool(toggles.p462_active),
        bics_eii_exempt=bool(toggles.bics_eii_exempt),
        connection_voltage=voltage,
        duos_import_gbp_per_mwh=duos_val,
        base_bm_skip_rate=skip_val,
    )


# =============================================================================
# 2. STAGE 5 PERSISTED RUN DISCOVERY & DUCKDB / PANDAS LOADER
# =============================================================================


@dataclass(frozen=True)
class RunMetadata:
    """Metadata descriptor for a persisted Stage 5 `results/<run_id>/` directory."""

    run_id: str
    run_dir: Path
    asset_type: str
    location_name: str
    n_years: int
    days_per_year: int
    elapsed_s: float
    has_parquet: bool
    has_dispatch_sample: bool


def discover_mc_runs(results_root: Union[str, Path] = Path("results")) -> List[RunMetadata]:
    """
    Scan `results/<run_id>/` for valid Stage 5 Monte Carlo runs containing
    `summary.json`, sorted newest-modified first.
    """
    root = Path(results_root)
    if not root.exists():
        return []

    found: List[Tuple[float, RunMetadata]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        summary_file = child / "summary.json"
        if not summary_file.exists():
            continue
        try:
            meta = json.loads(summary_file.read_text(encoding="utf-8"))
            rm = RunMetadata(
                run_id=str(meta.get("run_id", child.name)),
                run_dir=child,
                asset_type=str(meta.get("asset_type", "bess")),
                location_name=str(meta.get("location_name", "Unknown")),
                n_years=int(meta.get("n_years", 0)),
                days_per_year=int(meta.get("days_per_year", 0)),
                elapsed_s=float(meta.get("elapsed_s", 0.0)),
                has_parquet=(child / "episodes.parquet").exists(),
                has_dispatch_sample=(child / "dispatch_sample.parquet").exists(),
            )
            found.append((summary_file.stat().st_mtime, rm))
        except Exception:
            continue

    found.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in found]


def _read_table_records(
    parquet_path: Path,
    csv_path: Path,
    sql_where: Optional[str] = None,
    order_by: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Read a Stage 5 persisted table into a list of dicts using the fastest
    available engine:
      1. DuckDB SQL directly on Parquet (supports SQL pushdown filtering).
      2. Pandas `read_parquet` when DuckDB is absent.
      3. Standard-library `csv.DictReader` fallback for minimal CI.
    Returns `(rows, engine_used)`.
    """
    if parquet_path.exists() and HAS_DUCKDB:
        con = duckdb.connect(":memory:")
        try:
            pq_posix = parquet_path.as_posix().replace("'", "''")
            q = f"SELECT * FROM read_parquet('{pq_posix}')"
            if sql_where:
                q += f" WHERE {sql_where}"
            if order_by:
                q += f" ORDER BY {order_by}"
            rel = con.execute(q)
            cols = [desc[0] for desc in rel.description]
            raw_rows = rel.fetchall()
            records = [dict(zip(cols, row)) for row in raw_rows]
            return records, "duckdb_parquet"
        finally:
            con.close()

    if parquet_path.exists() and HAS_PANDAS and HAS_PYARROW:
        df = pd.read_parquet(parquet_path)
        return df.to_dict(orient="records"), "pandas_parquet"

    if csv_path.exists():
        rows: List[Dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                parsed: Dict[str, Any] = {}
                for k, v in row.items():
                    if v is None or v == "":
                        parsed[k] = v
                    elif v.lower() in ("true", "false"):
                        parsed[k] = v.lower() == "true"
                    else:
                        try:
                            fv = float(v)
                            parsed[k] = int(fv) if fv.is_integer() and k in ("year_idx", "seed", "n_steps", "physics_violations", "cold_starts", "t", "n_years", "total_physics_violations") else fv
                        except ValueError:
                            parsed[k] = v
                rows.append(parsed)
        return rows, "csv_fallback"

    return [], "none"


def query_run_episodes(
    run_dir: Union[str, Path],
    strategy_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Query persisted episode rows from `results/<run_id>/episodes.parquet` via
    DuckDB SQL (or Pandas/CSV fallback), optionally filtering by `strategy_ids`.
    """
    d = Path(run_dir)
    pq_path = d / "episodes.parquet"
    csv_path = d / "episodes.csv"

    sql_where: Optional[str] = None
    if strategy_ids:
        safe_ids = [s.replace("'", "''") for s in strategy_ids]
        in_clause = ", ".join(f"'{s}'" for s in safe_ids)
        sql_where = f"strategy_id IN ({in_clause})"

    rows, engine = _read_table_records(pq_path, csv_path, sql_where=sql_where, order_by="year_idx, strategy_id")
    if strategy_ids and engine != "duckdb_parquet":
        allowed = set(strategy_ids)
        rows = [r for r in rows if r.get("strategy_id") in allowed]
    return rows, engine


def load_mc_run_for_dashboard(
    run_dir: Union[str, Path],
    strategy_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Load a complete Stage 5 persisted run directory into a dashboard-ready bundle
    using DuckDB SQL over Parquet (with Pandas and JSON/CSV fallbacks).
    """
    d = Path(run_dir)
    summary_file = d / "summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"Stage 5 summary.json not found in {d.resolve()}")

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    scorecard_rows, sc_engine = _read_table_records(d / "scorecard.parquet", d / "scorecard.csv")
    if not scorecard_rows:
        scorecard_rows = list(summary.get("strategy_scorecards", []))
        sc_engine = "summary_json"

    if strategy_ids:
        allowed = set(strategy_ids)
        scorecard_rows = [r for r in scorecard_rows if r.get("strategy_id") in allowed]

    episode_rows, ep_engine = query_run_episodes(d, strategy_ids=strategy_ids)
    dispatch_rows, disp_engine = _read_table_records(
        d / "dispatch_sample.parquet",
        d / "dispatch_sample.csv",
        order_by="t",
    )

    return {
        "run_id": summary.get("run_id", d.name),
        "run_dir": str(d),
        "asset_type": summary.get("asset_type", "bess"),
        "location_name": summary.get("location_name", "Unknown"),
        "n_years": int(summary.get("n_years", 0)),
        "days_per_year": int(summary.get("days_per_year", 0)),
        "elapsed_s": float(summary.get("elapsed_s", 0.0)),
        "summary": summary,
        "scorecards": scorecard_rows,
        "episodes": episode_rows,
        "dispatch_sample": dispatch_rows,
        "financial_overlays": summary.get("financial_overlays", {}),
        "engines": {
            "scorecard": sc_engine,
            "episodes": ep_engine,
            "dispatch": disp_engine,
        },
    }


# =============================================================================
# 3. FAST INTERACTIVE 7-DAY WHAT-IF COMPARISON ENGINE
# =============================================================================


@dataclass(frozen=True)
class WhatIfRequest:
    """User configuration for a fast interactive 7-day what-if comparison."""

    asset_cfg: Any
    location_cfg: LocationConfig
    n_days: int = 7
    start_date: dt.date = dt.date(2026, 10, 18)
    seed: int = 2026
    bess_strategies: Tuple[str, ...] = ("skip_aware_mpc", "hybrid_sdp_mpc", "heuristic")
    reopt_every_steps: int = 8
    fast_mode: bool = True
    eac_price_scale: float = 1.0            # Optional EAC saturation / SoE-drag multiplier (e.g. 0.40)
    eac_unit_cap_mw: Optional[float] = None # Optional per-site EAC market-depth cap override (MW)
    bess_fin_cfg: BESSFinancialConfig = field(default_factory=BESSFinancialConfig)
    elec_fin_cfg: ElectrolyserFinancialConfig = field(default_factory=ElectrolyserFinancialConfig)
    ldes_fin_cfg: LDESFinancialConfig = field(default_factory=LDESFinancialConfig)


@dataclass
class WhatIfResult:
    """Complete output of an interactive what-if run ready for all 5 dashboard panels."""

    label: str
    asset_type: str
    location: LocationConfig
    n_days: int
    n_steps: int
    seed: int
    elapsed_s: float
    scorecards: List[Dict[str, Any]]
    episodes: List[Dict[str, Any]]
    dispatch_by_strategy: Dict[str, List[Dict[str, Any]]]
    financial_overlays: Dict[str, Dict[str, Any]]
    primary_strategy_id: str


CANONICAL_STRATEGY_ORDER: Dict[str, int] = {
    "oracle_0skip": 0,
    "oracle_47skip": 1,
    "hybrid_sdp_mpc": 2,
    "cvar_mpc": 3,
    "skip_aware_mpc": 4,
    "naive_48h_mpc": 5,
    "naive_24h_mpc": 6,
    "safe_rl": 7,
    "heuristic": 8,
    "electrolyser_mpc": 9,
    "h2mn_mpc": 10,
}

EAC_SCENARIO_FIELDS: Tuple[str, ...] = (
    "eac_dcl",
    "eac_dch",
    "eac_dml",
    "eac_dmh",
    "eac_drl",
    "eac_drh",
    "eac_qr_pos",
    "eac_sr_pos",
)


def sort_rows_canonical(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort strategy scorecard or episode dicts into canonical Strategy Ladder order."""
    return sorted(
        list(rows),
        key=lambda r: (
            CANONICAL_STRATEGY_ORDER.get(str(r.get("strategy_id", "")), 99),
            str(r.get("strategy_label", r.get("strategy_id", ""))),
            int(r.get("year_idx", 0)),
        ),
    )


def apply_eac_price_scale(scenario: MarketScenario, eac_price_scale: float) -> MarketScenario:
    """
    Deterministically scale all EAC availability clearing prices (and their
    causal forecast vintages) by `eac_price_scale` to model late-2026 GB EAC
    market saturation and continuous-service SoE-management drag while preserving
    100% strict zero-lookahead causality.
    """
    scale = float(np.clip(eac_price_scale, 0.0, 2.0))
    if abs(scale - 1.0) < 1e-9:
        return scenario

    updates: Dict[str, Any] = {
        fld: getattr(scenario, fld) * scale for fld in EAC_SCENARIO_FIELDS
    }
    if scenario.causal_forecasts:
        new_fc = dict(scenario.causal_forecasts)
        for fld in EAC_SCENARIO_FIELDS:
            if fld in new_fc:
                new_fc[fld] = new_fc[fld] * scale
        updates["causal_forecasts"] = new_fc
    return dataclasses.replace(scenario, **updates)


def _build_bess_what_if_strategy(
    strategy_id: str,
    cfg: BESSConfig,
    location: LocationConfig,
    reopt_every_steps: int = 8,
    seed: int = 2026,
    fast_mode: bool = True,
) -> Tuple[Any, str, bool]:
    """
    Instantiate a BESS strategy for interactive what-if execution.
    Returns `(strategy_obj, display_label, realize_bm_skips)`.
    In `fast_mode=True` (default for interactive UI), solver gaps, node limits,
    EFA-aligned re-optimization cadence, and SoC-drift thresholds are tuned so
    even a full 7-strategy 7-day comparison finishes in seconds on CPU.
    """
    sid = strategy_id.lower().strip()
    alpha_acc = max(0.05, 1.0 - location.base_bm_skip_rate)
    eff_reopt = max(reopt_every_steps, 8) if fast_mode else reopt_every_steps
    eff_gap = 5e-3 if fast_mode else 2e-3
    eff_nodes = 1_000 if fast_mode else 3_000
    eff_drift = 12.0 if fast_mode else 5.0

    if sid == "oracle_0skip":
        return (
            RollingMPCBESSStrategy(
                "0. Oracle MILP (0% Skip)",
                cfg,
                horizon_steps=48,
                alpha_bm_acc=1.0,
                uses_oracle=True,
                reopt_every_steps=eff_reopt,
                mip_rel_gap=eff_gap,
                node_limit=eff_nodes,
                soc_drift_reopt_mwh=eff_drift,
            ),
            "0. Oracle MILP (0% Skip)",
            False,
        )
    if sid == "oracle_47skip":
        return (
            RollingMPCBESSStrategy(
                f"0b. Oracle ({int(round(100 * location.base_bm_skip_rate))}% Skip)",
                cfg,
                horizon_steps=48,
                alpha_bm_acc=1.0,
                uses_oracle=True,
                reopt_every_steps=eff_reopt,
                mip_rel_gap=eff_gap,
                node_limit=eff_nodes,
                soc_drift_reopt_mwh=eff_drift,
            ),
            f"0b. Oracle ({int(round(100 * location.base_bm_skip_rate))}% Skip)",
            True,
        )
    if sid == "skip_aware_mpc":
        lbl = f"4. Skip-Aware MPC ({int(round(100 * alpha_acc))}% Acc)"
        return (
            RollingMPCBESSStrategy(
                lbl,
                cfg,
                horizon_steps=48,
                alpha_bm_acc=alpha_acc,
                uses_oracle=False,
                reopt_every_steps=eff_reopt,
                mip_rel_gap=eff_gap,
                node_limit=eff_nodes,
                soc_drift_reopt_mwh=eff_drift,
            ),
            lbl,
            True,
        )
    if sid == "naive_24h_mpc":
        lbl = "2. Naive 24h MPC"
        return (
            RollingMPCBESSStrategy(
                lbl,
                cfg,
                horizon_steps=48,
                alpha_bm_acc=1.0,
                terminal_val_gbp_per_mwh=0.0,
                uses_oracle=False,
                reopt_every_steps=eff_reopt,
                mip_rel_gap=eff_gap,
                node_limit=eff_nodes,
                soc_drift_reopt_mwh=eff_drift,
            ),
            lbl,
            True,
        )
    if sid in ("hybrid_sdp_mpc", "cvar_mpc"):
        if not HAS_STAGE6 or HybridBellmanSDPStrategy is None or TwoStageStochasticCVaRStrategy is None:
            raise RuntimeError(
                f"Strategy {sid!r} requires Stage 6 (`stage6_advanced_strategies.py`), which is not available."
            )
        if sid == "hybrid_sdp_mpc":
            lbl = "6. Hybrid Bellman SDP MPC"
            return (
                HybridBellmanSDPStrategy(
                    cfg,
                    name=lbl,
                    milp_horizon_steps=16 if fast_mode else 24,
                    sdp_tail_steps=24,
                    alpha_bm_acc=alpha_acc,
                    reopt_every_steps=eff_reopt,
                    soc_drift_reopt_mwh=eff_drift,
                ),
                lbl,
                True,
            )
        lbl = "5. Two-Stage CVaR MPC"
        return (
            TwoStageStochasticCVaRStrategy(
                cfg,
                name=lbl,
                horizon_steps=12 if fast_mode else 16,
                n_scenarios=3 if fast_mode else 4,
                alpha_bm_acc=alpha_acc,
                cvar_beta=0.25,
                reopt_every_steps=8 if fast_mode else 2,
                seed=seed,
            ),
            lbl,
            True,
        )
    if sid == "heuristic":
        return (
            SoCAwareHeuristicStrategy(cfg, eac_share=0.35),
            "1. SoC-Aware Heuristic",
            True,
        )
    raise ValueError(f"Unknown BESS what-if strategy_id={strategy_id!r}")


def _records_to_dispatch_rows(
    recs: Sequence[StepSettlement],
    scenario: MarketScenario,
    strategy_id: str,
) -> List[Dict[str, Any]]:
    """Convert half-hourly `StepSettlement` traces into tidy dispatch dictionaries."""
    rows: List[Dict[str, Any]] = []
    for r in recs:
        rows.append({
            "t": int(r.t),
            "timestamp_utc": str(scenario.timestamp_utc[r.t]),
            "strategy_id": strategy_id,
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
            "h2_lcha_gbp": float(r.h2_lcha_gbp),
            "imbalance_gbp": float(r.imbalance_gbp),
            "levies_gbp": float(r.levies_gbp),
            "deg_gbp": float(r.deg_gbp),
            "net_profit_gbp": float(r.net_profit_gbp),
        })
    return rows


def run_interactive_what_if(
    req: WhatIfRequest,
    label: str = "What-If Scenario",
    scenario_override: Optional[MarketScenario] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> WhatIfResult:
    """
    Execute a fast CRN interactive simulation (default 7 days) for any asset
    type (`bess`, `electrolyser`, `h2mn_flow`), computing standardized KPIs,
    half-hourly dispatch traces, and Stage 5 financial valuation overlays.
    """
    t0 = time.perf_counter()
    asset_type = infer_asset_type(req.asset_cfg)
    active_asset_cfg = req.asset_cfg
    if asset_type == "bess" and req.eac_unit_cap_mw is not None:
        cap_mw = float(np.clip(req.eac_unit_cap_mw, 0.0, active_asset_cfg.p_max_mw))
        active_asset_cfg = dataclasses.replace(active_asset_cfg, dfr_unit_cap_mw=cap_mw)

    scenario = scenario_override or GBScenarioGenerator(req.location_cfg, seed=req.seed).generate(
        start_date=req.start_date, n_days=req.n_days
    )
    scenario = apply_eac_price_scale(scenario, req.eac_price_scale)

    scorecards: List[Dict[str, Any]] = []
    episodes: List[Dict[str, Any]] = []
    dispatch_by_strategy: Dict[str, List[Dict[str, Any]]] = {}
    financial_overlays: Dict[str, Dict[str, Any]] = {}

    if asset_type == "bess":
        strat_ids = sorted(
            list(dict.fromkeys(req.bess_strategies or ("skip_aware_mpc", "heuristic"))),
            key=lambda s: CANONICAL_STRATEGY_ORDER.get(s, 99),
        )
        raw_runs: List[Tuple[str, str, List[StepSettlement], LiIonBESS, List[float]]] = []
        oracle_denom: Optional[float] = None
        total_s = len(strat_ids)

        for idx_s, sid in enumerate(strat_ids, start=1):
            strat, strat_label, realize_skips = _build_bess_what_if_strategy(
                sid,
                active_asset_cfg,
                req.location_cfg,
                reopt_every_steps=req.reopt_every_steps,
                seed=req.seed,
                fast_mode=req.fast_mode,
            )
            if progress_callback is not None:
                progress_callback(idx_s - 1, total_s, f"{label}: solving {strat_label} ({idx_s}/{total_s})...")
            bess = LiIonBESS(active_asset_cfg)
            recs, done_asset = run_crn_episode(
                bess, req.location_cfg, scenario, strat, realize_bm_skips=realize_skips
            )
            assert isinstance(done_asset, LiIonBESS)
            times = list(getattr(strat, "solve_times_ms", []))
            raw_runs.append((sid, strat_label, recs, done_asset, times))
            dispatch_by_strategy[sid] = _records_to_dispatch_rows(recs, scenario, sid)

            years = (len(recs) * done_asset.dt_hours) / 8760.0
            scale_k = 1.0 / (active_asset_cfg.p_max_mw * 1000.0 * years)
            net_k = sum(r.net_profit_gbp for r in recs) * scale_k
            if sid == "oracle_0skip":
                oracle_denom = net_k
            if progress_callback is not None:
                progress_callback(idx_s, total_s, f"{label}: finished {strat_label} ({idx_s}/{total_s})")

        # If Oracle was not explicitly selected, anchor capture % against the top strategy in this run.
        # If the benchmark ceiling is <= 0 (all strategies loss-making), report NaN rather than distorting via 1e-6.
        if oracle_denom is None:
            all_nets = []
            for _, _, recs, ast, _ in raw_runs:
                yrs = (len(recs) * ast.dt_hours) / 8760.0
                all_nets.append(sum(r.net_profit_gbp for r in recs) / (active_asset_cfg.p_max_mw * 1000.0 * yrs))
            oracle_denom = max(all_nets) if all_nets else float("nan")
        valid_oracle_denom = (oracle_denom is not None) and math.isfinite(oracle_denom) and (oracle_denom > 1e-6)

        for sid, strat_label, recs, ast, times in raw_runs:
            n = len(recs)
            years = (n * ast.dt_hours) / 8760.0
            days = (n * ast.dt_hours) / 24.0
            scale_k = 1.0 / (active_asset_cfg.p_max_mw * 1000.0 * years)

            wh_k = sum(r.wholesale_gbp for r in recs) * scale_k
            bm_k = sum(r.bm_gbp for r in recs) * scale_k
            eac_k = sum(r.eac_gbp for r in recs) * scale_k
            imb_k = sum(r.imbalance_gbp for r in recs) * scale_k
            lev_k = sum(r.levies_gbp for r in recs) * scale_k
            deg_k = sum(r.deg_gbp for r in recs) * scale_k
            net_k = sum(r.net_profit_gbp for r in recs) * scale_k
            cap_pct = (100.0 * net_k / oracle_denom) if valid_oracle_denom else float("nan")
            efc_d = (ast.total_discharged_mwh / active_asset_cfg.e_max_mwh) / max(days, 1e-9)
            rf = compute_rainflow_fade_pct(
                ast.soc_trace,
                active_asset_cfg.xu_f,
                active_asset_cfg.xu_beta,
                active_asset_cfg.calendar_fade_pct_per_yr,
                n_steps=n,
            )
            rf_yr = float(rf["annualized_fade_pct_yr"])
            med_ms = float(np.median(times)) if times else 0.0

            ov = evaluate_bess_financials(
                [net_k * 1000.0],
                bess_cfg=active_asset_cfg,
                location=req.location_cfg,
                fin_cfg=req.bess_fin_cfg,
                annual_rainflow_fade_pct_yr=[rf_yr],
            )
            financial_overlays[sid] = ov

            sc_row = {
                "strategy_id": sid,
                "strategy_label": strat_label,
                "asset_type": asset_type,
                "location_name": req.location_cfg.name,
                "n_years": 1,
                "net_mean_k_mw_yr": net_k,
                "net_std_k_mw_yr": 0.0,
                "net_p10_k_mw_yr": net_k,
                "net_p50_k_mw_yr": net_k,
                "net_p90_k_mw_yr": net_k,
                "net_var5_k_mw_yr": net_k,
                "net_cvar5_k_mw_yr": net_k,
                "capture_ratio_mean_pct": cap_pct,
                "wh_mean_k_mw_yr": wh_k,
                "bm_mean_k_mw_yr": bm_k,
                "eac_mean_k_mw_yr": eac_k,
                "h2_lcha_mean_k_mw_yr": 0.0,
                "imb_mean_k_mw_yr": imb_k,
                "levies_mean_k_mw_yr": lev_k,
                "deg_mean_k_mw_yr": deg_k,
                "efc_per_day_mean": efc_d,
                "rainflow_fade_mean_pct_yr": rf_yr,
                "rainflow_fade_p90_pct_yr": rf_yr,
                "median_solve_ms": med_ms,
                "total_physics_violations": int(ast.physics_violations),
                "ebitda_p50_k_mw_yr": ov["ebitda_gbp_per_mw_yr_stats"]["p50"] / 1000.0,
                "irr_real_p50_pct": 100.0 * ov["irr_real_stats"]["p50"],
            }
            scorecards.append(sc_row)
            episodes.append({
                "year_idx": 0,
                "seed": req.seed,
                "strategy_id": sid,
                "strategy_label": strat_label,
                "asset_type": asset_type,
                "location_name": req.location_cfg.name,
                "n_steps": n,
                "ann_net_profit_k_mw_yr": net_k,
                "ann_wholesale_k_mw_yr": wh_k,
                "ann_bm_k_mw_yr": bm_k,
                "ann_eac_k_mw_yr": eac_k,
                "ann_imbalance_k_mw_yr": imb_k,
                "ann_levies_k_mw_yr": lev_k,
                "ann_deg_k_mw_yr": deg_k,
                "capture_ratio_pct": cap_pct,
                "efc_per_day": efc_d,
                "rainflow_fade_pct_yr": rf_yr,
                "median_solve_ms": med_ms,
                "physics_violations": int(ast.physics_violations),
            })

        primary_sid = "skip_aware_mpc" if "skip_aware_mpc" in dispatch_by_strategy else strat_ids[0]

    elif asset_type == "electrolyser":
        sid = "electrolyser_mpc"
        if progress_callback is not None:
            progress_callback(0, 1, f"{label}: solving Electrolyser 3-Mode MPC...")
        strat = ElectrolyserMPCStrategy(
            req.asset_cfg, req.location_cfg, horizon_steps=48, reopt_every_steps=req.reopt_every_steps
        )
        asset = ElectrolyserAsset(req.asset_cfg)
        recs, done_asset = run_crn_episode(asset, req.location_cfg, scenario, strat, realize_bm_skips=True)
        assert isinstance(done_asset, ElectrolyserAsset)
        if progress_callback is not None:
            progress_callback(1, 1, f"{label}: finished Electrolyser 3-Mode MPC")
        dispatch_by_strategy[sid] = _records_to_dispatch_rows(recs, scenario, sid)

        n = len(recs)
        years = (n * done_asset.dt_hours) / 8760.0
        ann_factor = 1.0 / max(years, 1e-9)
        scale_k = 1.0 / (req.asset_cfg.p_max_mw * 1000.0 * years)

        wh_k = sum(r.wholesale_gbp for r in recs) * scale_k
        bm_k = sum(r.bm_gbp for r in recs) * scale_k
        eac_k = sum(r.eac_gbp for r in recs) * scale_k
        h2_k = sum(r.h2_lcha_gbp for r in recs) * scale_k
        imb_k = sum(r.imbalance_gbp for r in recs) * scale_k
        lev_k = sum(r.levies_gbp for r in recs) * scale_k
        deg_k = sum(r.deg_gbp for r in recs) * scale_k
        net_k = sum(r.net_profit_gbp for r in recs) * scale_k
        med_ms = float(np.median(strat.solve_times_ms)) if strat.solve_times_ms else 0.0

        ann_h2 = done_asset.total_h2_prod_kg * ann_factor
        ann_lchs_h2 = done_asset.lchs_compliant_h2_kg * ann_factor
        ann_pwr_lev = -sum(r.wholesale_gbp + r.bm_gbp + r.imbalance_gbp + r.levies_gbp for r in recs) * ann_factor
        ann_wear_st = -sum(r.deg_gbp for r in recs) * ann_factor

        ov = evaluate_electrolyser_financials(
            [ann_h2], [ann_lchs_h2], [ann_pwr_lev], [ann_wear_st], req.asset_cfg, req.elec_fin_cfg
        )
        financial_overlays[sid] = ov
        scorecards.append({
            "strategy_id": sid,
            "strategy_label": strat.name,
            "asset_type": asset_type,
            "location_name": req.location_cfg.name,
            "n_years": 1,
            "net_mean_k_mw_yr": net_k,
            "net_p10_k_mw_yr": net_k,
            "net_p50_k_mw_yr": net_k,
            "net_p90_k_mw_yr": net_k,
            "net_cvar5_k_mw_yr": net_k,
            "capture_ratio_mean_pct": 100.0,
            "wh_mean_k_mw_yr": wh_k,
            "bm_mean_k_mw_yr": bm_k,
            "eac_mean_k_mw_yr": eac_k,
            "h2_lcha_mean_k_mw_yr": h2_k,
            "imb_mean_k_mw_yr": imb_k,
            "levies_mean_k_mw_yr": lev_k,
            "deg_mean_k_mw_yr": deg_k,
            "efc_per_day_mean": 0.0,
            "rainflow_fade_mean_pct_yr": 0.0,
            "median_solve_ms": med_ms,
            "total_physics_violations": int(done_asset.physics_violations),
            "lcoh_p50_gbp_per_kg": ov["lcoh_gbp_per_kg_stats"]["p50"],
            "lcha_strike_gbp_per_kg": float(req.asset_cfg.lcha_strike_gbp_per_kg),
            "lchs_compliance_pct": ov["lchs_compliance_pct_mean"],
            "irr_real_p50_pct": 100.0 * ov["irr_real_stats"]["p50"],
            "cold_starts": int(done_asset.cold_starts),
            "ann_h2_prod_tonnes": ann_h2 / 1000.0,
        })
        episodes.append({
            "year_idx": 0,
            "seed": req.seed,
            "strategy_id": sid,
            "strategy_label": strat.name,
            "asset_type": asset_type,
            "location_name": req.location_cfg.name,
            "n_steps": n,
            "ann_net_profit_k_mw_yr": net_k,
            "ann_wholesale_k_mw_yr": wh_k,
            "ann_bm_k_mw_yr": bm_k,
            "ann_eac_k_mw_yr": eac_k,
            "ann_h2_lcha_k_mw_yr": h2_k,
            "ann_imbalance_k_mw_yr": imb_k,
            "ann_levies_k_mw_yr": lev_k,
            "ann_deg_k_mw_yr": deg_k,
            "capture_ratio_pct": 100.0,
            "efc_per_day": 0.0,
            "rainflow_fade_pct_yr": 0.0,
            "median_solve_ms": med_ms,
            "physics_violations": int(done_asset.physics_violations),
        })
        primary_sid = sid

    else:  # h2mn_flow
        sid = "h2mn_mpc"
        alpha_acc = max(0.05, 1.0 - req.location_cfg.base_bm_skip_rate)
        if progress_callback is not None:
            progress_callback(0, 1, f"{label}: solving H2-Mn Multi-Day MPC...")
        strat = H2MnFlowMPCStrategy(
            req.asset_cfg, horizon_steps=96, alpha_bm_acc=alpha_acc, reopt_every_steps=req.reopt_every_steps
        )
        asset = H2MnFlowBattery(req.asset_cfg)
        recs, done_asset = run_crn_episode(asset, req.location_cfg, scenario, strat, realize_bm_skips=True)
        assert isinstance(done_asset, H2MnFlowBattery)
        if progress_callback is not None:
            progress_callback(1, 1, f"{label}: finished H2-Mn Multi-Day MPC")
        dispatch_by_strategy[sid] = _records_to_dispatch_rows(recs, scenario, sid)

        n = len(recs)
        years = (n * done_asset.dt_hours) / 8760.0
        days = (n * done_asset.dt_hours) / 24.0
        scale_k = 1.0 / (req.asset_cfg.p_max_mw * 1000.0 * years)

        wh_k = sum(r.wholesale_gbp for r in recs) * scale_k
        bm_k = sum(r.bm_gbp for r in recs) * scale_k
        eac_k = sum(r.eac_gbp for r in recs) * scale_k
        imb_k = sum(r.imbalance_gbp for r in recs) * scale_k
        lev_k = sum(r.levies_gbp for r in recs) * scale_k
        deg_k = sum(r.deg_gbp for r in recs) * scale_k
        net_k = sum(r.net_profit_gbp for r in recs) * scale_k
        efc_d = (done_asset.total_discharged_mwh / req.asset_cfg.e_max_mwh) / max(days, 1e-9)
        med_ms = float(np.median(strat.solve_times_ms)) if strat.solve_times_ms else 0.0

        ov = evaluate_ldes_financials([net_k * 1000.0], flow_cfg=req.asset_cfg, fin_cfg=req.ldes_fin_cfg)
        financial_overlays[sid] = ov
        scorecards.append({
            "strategy_id": sid,
            "strategy_label": strat.name,
            "asset_type": asset_type,
            "location_name": req.location_cfg.name,
            "n_years": 1,
            "net_mean_k_mw_yr": net_k,
            "net_p10_k_mw_yr": net_k,
            "net_p50_k_mw_yr": net_k,
            "net_p90_k_mw_yr": net_k,
            "net_cvar5_k_mw_yr": net_k,
            "capture_ratio_mean_pct": 100.0,
            "wh_mean_k_mw_yr": wh_k,
            "bm_mean_k_mw_yr": bm_k,
            "eac_mean_k_mw_yr": eac_k,
            "h2_lcha_mean_k_mw_yr": 0.0,
            "imb_mean_k_mw_yr": imb_k,
            "levies_mean_k_mw_yr": lev_k,
            "deg_mean_k_mw_yr": deg_k,
            "efc_per_day_mean": efc_d,
            "rainflow_fade_mean_pct_yr": 0.0,
            "median_solve_ms": med_ms,
            "total_physics_violations": int(done_asset.physics_violations),
            "ldes_settled_p50_k_mw_yr": ov["ldes_settled_rev_stats"]["p50"] / 1000.0,
            "ldes_irr_25yr_p50_pct": 100.0 * ov["ldes_irr_25yr_stats"]["p50"],
            "merchant_irr_25yr_p50_pct": 100.0 * ov["merchant_irr_25yr_stats"]["p50"],
        })
        episodes.append({
            "year_idx": 0,
            "seed": req.seed,
            "strategy_id": sid,
            "strategy_label": strat.name,
            "asset_type": asset_type,
            "location_name": req.location_cfg.name,
            "n_steps": n,
            "ann_net_profit_k_mw_yr": net_k,
            "ann_wholesale_k_mw_yr": wh_k,
            "ann_bm_k_mw_yr": bm_k,
            "ann_eac_k_mw_yr": eac_k,
            "ann_imbalance_k_mw_yr": imb_k,
            "ann_levies_k_mw_yr": lev_k,
            "ann_deg_k_mw_yr": deg_k,
            "capture_ratio_pct": 100.0,
            "efc_per_day": efc_d,
            "rainflow_fade_pct_yr": 0.0,
            "median_solve_ms": med_ms,
            "physics_violations": int(done_asset.physics_violations),
        })
        primary_sid = sid

    return WhatIfResult(
        label=label,
        asset_type=asset_type,
        location=req.location_cfg,
        n_days=req.n_days,
        n_steps=scenario.n_steps,
        seed=req.seed,
        elapsed_s=time.perf_counter() - t0,
        scorecards=sort_rows_canonical(scorecards),
        episodes=sort_rows_canonical(episodes),
        dispatch_by_strategy=dispatch_by_strategy,
        financial_overlays=financial_overlays,
        primary_strategy_id=primary_sid,
    )


def compare_policy_what_if(
    asset_cfg: Any,
    base_location: LocationConfig,
    policy_toggles: PolicyToggleConfig,
    n_days: int = 7,
    seed: int = 2026,
    bess_strategies: Tuple[str, ...] = ("skip_aware_mpc", "hybrid_sdp_mpc", "heuristic"),
    bess_fin_cfg: Optional[BESSFinancialConfig] = None,
    elec_fin_cfg: Optional[ElectrolyserFinancialConfig] = None,
    ldes_fin_cfg: Optional[LDESFinancialConfig] = None,
    fast_mode: bool = True,
    eac_price_scale: float = 1.0,
    eac_unit_cap_mw: Optional[float] = None,
    baseline_override: Optional[WhatIfResult] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute a paired CRN Baseline vs. Live Policy What-If comparison and compute
    exact deltas for Net Profit (£k/MW/yr), BM Revenue, IRR (percentage points),
    and Electrolyser LCOH (£/kg).

    Reuses `baseline_override` when provided (cutting repeat policy-toggle times
    in half) and skips the duplicate solve when `policy_location == base_location`.
    """
    policy_location = apply_policy_toggles(base_location, policy_toggles)
    base_req = WhatIfRequest(
        asset_cfg=asset_cfg,
        location_cfg=base_location,
        n_days=n_days,
        seed=seed,
        bess_strategies=bess_strategies,
        fast_mode=fast_mode,
        eac_price_scale=eac_price_scale,
        eac_unit_cap_mw=eac_unit_cap_mw,
        bess_fin_cfg=bess_fin_cfg or BESSFinancialConfig(),
        elec_fin_cfg=elec_fin_cfg or ElectrolyserFinancialConfig(),
        ldes_fin_cfg=ldes_fin_cfg or LDESFinancialConfig(),
    )
    pol_req = dataclasses.replace(base_req, location_cfg=policy_location)

    is_same_policy = (policy_location == base_location)
    n_per_pass = len(bess_strategies) if infer_asset_type(asset_cfg) == "bess" else 1
    need_base = baseline_override is None
    need_pol = not is_same_policy
    total_units = max(1, (n_per_pass if need_base else 0) + (n_per_pass if need_pol else 0))

    if baseline_override is not None:
        base_res = baseline_override
    else:
        def _base_cb(done: int, _tot: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(done, total_units, msg)

        base_res = run_interactive_what_if(base_req, label="Baseline Config", progress_callback=_base_cb)

    if is_same_policy:
        pol_res = dataclasses.replace(base_res, label="Policy What-If", elapsed_s=0.0)
        if progress_callback is not None:
            progress_callback(total_units, total_units, "Policy matches Baseline — reused Baseline results instantaneously")
    else:
        offset = n_per_pass if need_base else 0

        def _pol_cb(done: int, _tot: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(offset + done, total_units, msg)

        pol_res = run_interactive_what_if(pol_req, label="Policy What-If", progress_callback=_pol_cb)

    # Compute exact deltas on primary strategy
    b_sc = next(r for r in base_res.scorecards if r["strategy_id"] == base_res.primary_strategy_id)
    p_sc = next(r for r in pol_res.scorecards if r["strategy_id"] == pol_res.primary_strategy_id)

    deltas: Dict[str, float] = {
        "net_profit_delta_k_mw_yr": float(p_sc["net_mean_k_mw_yr"] - b_sc["net_mean_k_mw_yr"]),
        "bm_delta_k_mw_yr": float(p_sc["bm_mean_k_mw_yr"] - b_sc["bm_mean_k_mw_yr"]),
        "levies_delta_k_mw_yr": float(p_sc["levies_mean_k_mw_yr"] - b_sc["levies_mean_k_mw_yr"]),
    }
    if "irr_real_p50_pct" in b_sc and "irr_real_p50_pct" in p_sc:
        deltas["irr_delta_pp"] = float(p_sc["irr_real_p50_pct"] - b_sc["irr_real_p50_pct"])
    if "lcoh_p50_gbp_per_kg" in b_sc and "lcoh_p50_gbp_per_kg" in p_sc:
        deltas["lcoh_delta_gbp_per_kg"] = float(p_sc["lcoh_p50_gbp_per_kg"] - b_sc["lcoh_p50_gbp_per_kg"])
    if "ldes_irr_25yr_p50_pct" in b_sc and "ldes_irr_25yr_p50_pct" in p_sc:
        deltas["ldes_irr_delta_pp"] = float(p_sc["ldes_irr_25yr_p50_pct"] - b_sc["ldes_irr_25yr_p50_pct"])

    return {
        "baseline": base_res,
        "policy": pol_res,
        "toggles": policy_toggles,
        "deltas": deltas,
    }


# =============================================================================
# 4. FIVE INTERACTIVE PLOTLY PANEL FIGURE BUILDERS (CI-SAFE)
# =============================================================================


def build_panel1_revenue_stack_figure(
    scorecards: Sequence[Dict[str, Any]],
    title: str = "Panel 1: Multi-Market Annualized Revenue Stack & Net Profit (£k/MW/yr)",
) -> FigureLike:
    """
    Build Panel 1: Stacked revenue & cost breakdown bar chart across strategies
    with overlaid Net Profit markers and Capture Ratio annotations.
    """
    rows = list(scorecards)
    if not rows:
        return _build_plotly_or_spec(
            traces=[],
            layout={"title": title, "annotations": [{"text": "No scorecard data available", "showarrow": False}]},
        )

    labels = [str(r.get("strategy_label", r.get("strategy_id", "Unknown"))) for r in rows]
    asset_type = str(rows[0].get("asset_type", "bess"))

    components: List[Tuple[str, str, str]] = [
        ("wh_mean_k_mw_yr", "Wholesale Arbitrage / Power", PALETTE["indigo"]),
        ("bm_mean_k_mw_yr", "Balancing Mechanism (BM)", PALETTE["teal"]),
        ("eac_mean_k_mw_yr", "EAC Frequency & Reserve", PALETTE["sky"]),
    ]
    if asset_type == "electrolyser" or any(abs(float(r.get("h2_lcha_mean_k_mw_yr", 0.0))) > 1e-6 for r in rows):
        components.append(("h2_lcha_mean_k_mw_yr", "H2 HAR1 LCHA Revenue", PALETTE["emerald"]))
    components.extend([
        ("imb_mean_k_mw_yr", "Imbalance Cashout", PALETTE["amber"]),
        ("levies_mean_k_mw_yr", "TNUoS & Grid Levies", PALETTE["slate"]),
        ("deg_mean_k_mw_yr", "Cycle Wear / Cold Starts", PALETTE["coral"]),
    ])

    traces: List[Dict[str, Any]] = []
    for key, name, color in components:
        y_vals = [float(r.get(key, 0.0)) for r in rows]
        if any(abs(v) > 1e-5 for v in y_vals) or key in ("wh_mean_k_mw_yr", "bm_mean_k_mw_yr", "eac_mean_k_mw_yr"):
            traces.append({
                "type": "bar",
                "name": name,
                "x": labels,
                "y": y_vals,
                "marker": {"color": color, "opacity": 0.90},
                "hovertemplate": f"<b>%{{x}}</b><br>{name}: £%{{y:.1f}}k/MW/yr<extra></extra>",
            })

    net_vals = [float(r.get("net_mean_k_mw_yr", r.get("net_p50_k_mw_yr", 0.0))) for r in rows]
    cap_txt: List[str] = []
    for v, r in zip(net_vals, rows):
        cap_v = float(r.get("capture_ratio_mean_pct", float("nan")))
        cap_txt.append(f"£{v:.1f}k ({cap_v:.0f}%)" if math.isfinite(cap_v) else f"£{v:.1f}k (N/A)")
    traces.append({
        "type": "scatter",
        "mode": "markers+text",
        "name": "Net Profit (£k/MW/yr)",
        "x": labels,
        "y": net_vals,
        "text": cap_txt,
        "textposition": "top center",
        "marker": {"symbol": "diamond", "size": 12, "color": PALETTE["navy"], "line": {"color": "#FFFFFF", "width": 1.5}},
        "hovertemplate": "<b>%{x}</b><br>Net Profit: £%{y:.1f}k/MW/yr<extra></extra>",
    })

    layout = {
        "title": title,
        "barmode": "relative",
        "yaxis": {"title": "Annualized Cashflow (£k / MW / yr)", "zeroline": True, "zerolinecolor": "#CBD5E1"},
        "xaxis": {"title": "Strategy"},
        "height": 440,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel2_dispatch_replay_figure(
    dispatch_rows: Sequence[Dict[str, Any]],
    asset_type: str = "bess",
    title: str = "Panel 2: Half-Hourly Dispatch Replay, Prices & State-of-Charge",
) -> FigureLike:
    """
    Build Panel 2: 3-row synchronized operational replay:
      Row 1: Wholesale DA, BM Offer & BM Bid Prices (£/MWh) + BM Skip markers + Constraint shading
      Row 2: Net Metered Power (MW) (+ Grid Carbon Intensity vs 43.6 g/kWh for Electrolysers)
      Row 3: SoC / H2 Buffer Tank (%) + Cumulative Net Profit (£k)
    """
    rows = list(dispatch_rows)
    if not rows:
        return _build_plotly_or_spec(
            traces=[],
            layout={"title": title, "annotations": [{"text": "No half-hourly dispatch trace available", "showarrow": False}]},
        )

    x_ts = [str(r.get("timestamp_utc", r.get("t", i))) for i, r in enumerate(rows)]
    da = [float(r.get("da_price", 0.0)) for r in rows]
    bm_off = [float(r.get("bm_offer_price", 0.0)) for r in rows]
    bm_bid = [float(r.get("bm_bid_price", 0.0)) for r in rows]
    p_net = [float(r.get("p_net_metered", 0.0)) for r in rows]
    soc_pct = [100.0 * float(r.get("soc_or_tank", 0.0)) for r in rows]
    ci = [float(r.get("grid_ci_g_per_kwh", 0.0)) for r in rows]
    constrained = [bool(r.get("boundary_constrained", False)) for r in rows]
    skipped = [bool(r.get("bm_skipped", False)) for r in rows]
    cum_profit_k = list(np.cumsum([float(r.get("net_profit_gbp", 0.0)) for r in rows]) / 1000.0)

    traces: List[Dict[str, Any]] = [
        # Row 1: Prices
        {
            "type": "scatter", "mode": "lines", "name": "DA Wholesale (£/MWh)",
            "x": x_ts, "y": da, "line": {"color": PALETTE["navy"], "width": 2.0},
            "_row": 1, "_col": 1, "_secondary_y": False,
        },
        {
            "type": "scatter", "mode": "lines", "name": "BM Offer (£/MWh)",
            "x": x_ts, "y": bm_off, "line": {"color": PALETTE["emerald"], "width": 1.2, "dash": "dot"},
            "_row": 1, "_col": 1, "_secondary_y": False,
        },
        {
            "type": "scatter", "mode": "lines", "name": "BM Bid (£/MWh)",
            "x": x_ts, "y": bm_bid, "line": {"color": PALETTE["coral"], "width": 1.2, "dash": "dot"},
            "_row": 1, "_col": 1, "_secondary_y": False,
        },
    ]

    # Mark BM Skip events explicitly on Row 1
    skip_x = [x_ts[i] for i, sk in enumerate(skipped) if sk]
    skip_y = [da[i] for i, sk in enumerate(skipped) if sk]
    if skip_x:
        traces.append({
            "type": "scatter", "mode": "markers", "name": "Realized BM Skip",
            "x": skip_x, "y": skip_y,
            "marker": {"symbol": "x", "size": 7, "color": PALETTE["amber"]},
            "_row": 1, "_col": 1, "_secondary_y": False,
        })

    # Row 2: Metered Dispatch (Export vs Import)
    p_export = [max(0.0, v) for v in p_net]
    p_import = [min(0.0, v) for v in p_net]
    traces.extend([
        {
            "type": "bar", "name": "Export / Discharge (MW)",
            "x": x_ts, "y": p_export, "marker": {"color": PALETTE["emerald"], "opacity": 0.85},
            "_row": 2, "_col": 1, "_secondary_y": False,
        },
        {
            "type": "bar", "name": "Import / Charge (MW)",
            "x": x_ts, "y": p_import, "marker": {"color": PALETTE["sky"], "opacity": 0.85},
            "_row": 2, "_col": 1, "_secondary_y": False,
        },
    ])
    if asset_type == "electrolyser":
        traces.append({
            "type": "scatter", "mode": "lines", "name": "Grid CI (gCO2e/kWh)",
            "x": x_ts, "y": ci, "line": {"color": PALETTE["coral"], "width": 1.5},
            "_row": 2, "_col": 1, "_secondary_y": True,
        })
        traces.append({
            "type": "scatter", "mode": "lines", "name": "LCHS v4 Limit (43.6 g/kWh)",
            "x": x_ts, "y": [43.6] * len(x_ts), "line": {"color": PALETTE["rose"], "width": 1.2, "dash": "dash"},
            "_row": 2, "_col": 1, "_secondary_y": True,
        })

    # Row 3: SoC / H2 Tank (%) + Cumulative Profit (£k)
    soc_label = "H2 Buffer Tank (%)" if asset_type == "electrolyser" else "Battery SoC (%)"
    traces.extend([
        {
            "type": "scatter", "mode": "lines", "name": soc_label,
            "x": x_ts, "y": soc_pct, "fill": "tozeroy",
            "line": {"color": PALETTE["indigo"], "width": 2.0},
            "fillcolor": "rgba(79, 70, 229, 0.14)",
            "_row": 3, "_col": 1, "_secondary_y": False,
        },
        {
            "type": "scatter", "mode": "lines", "name": "Cumulative Net Profit (£k)",
            "x": x_ts, "y": cum_profit_k,
            "line": {"color": PALETTE["gold"], "width": 2.0, "dash": "solid"},
            "_row": 3, "_col": 1, "_secondary_y": True,
        },
    ])

    # Highlight contiguous export-constraint intervals on Row 1
    shapes: List[Dict[str, Any]] = []
    in_seg = False
    seg_start = 0
    for idx_c, flag in enumerate(constrained):
        if flag and not in_seg:
            in_seg = True
            seg_start = idx_c
        elif not flag and in_seg:
            in_seg = False
            shapes.append({
                "type": "rect", "xref": "x", "yref": "y domain",
                "x0": x_ts[seg_start], "x1": x_ts[idx_c - 1], "y0": 0.0, "y1": 1.0,
                "fillcolor": "rgba(239, 68, 68, 0.10)", "line": {"width": 0}, "layer": "below",
            })
    if in_seg:
        shapes.append({
            "type": "rect", "xref": "x", "yref": "y domain",
            "x0": x_ts[seg_start], "x1": x_ts[-1], "y0": 0.0, "y1": 1.0,
            "fillcolor": "rgba(239, 68, 68, 0.10)", "line": {"width": 0}, "layer": "below",
        })

    max_shapes = 60
    shapes_truncated = max(0, len(shapes) - max_shapes)
    row1_title = "GB Half-Hourly Prices (£/MWh) & Realized BM Skips (Red Shading = Export Constraint)"
    if shapes_truncated > 0:
        row1_title += f" [{shapes_truncated} extra constraint bands omitted]"

    subplot_cfg = {
        "rows": 3,
        "cols": 1,
        "shared_xaxes": True,
        "vertical_spacing": 0.07,
        "row_heights": [0.36, 0.34, 0.30],
        "subplot_titles": (
            row1_title,
            "Metered Asset Dispatch (MW)" + (" & Grid Carbon Intensity" if asset_type == "electrolyser" else ""),
            f"{soc_label} & Cumulative Profit (£k)",
        ),
        "specs": [
            [{"secondary_y": False}],
            [{"secondary_y": asset_type == "electrolyser"}],
            [{"secondary_y": True}],
        ],
    }
    layout = {
        "title": title,
        "barmode": "relative",
        "height": 680,
        "shapes": shapes[:max_shapes],  # Cap shape count for smooth browser rendering
        "meta": {"shapes_truncated": shapes_truncated},
        "_axis_updates": [
            ("yaxis", {"title_text": "£/MWh", "row": 1, "col": 1, "secondary_y": False}),
            ("yaxis", {"title_text": "MW", "row": 2, "col": 1, "secondary_y": False}),
            ("yaxis", {"title_text": "% Full", "range": [0, 102], "row": 3, "col": 1, "secondary_y": False}),
            ("yaxis", {"title_text": "Cum. £k", "row": 3, "col": 1, "secondary_y": True}),
        ],
    }
    if asset_type == "electrolyser":
        layout["_axis_updates"].append(
            ("yaxis", {"title_text": "gCO2e/kWh", "row": 2, "col": 1, "secondary_y": True})
        )
    return _build_plotly_or_spec(traces, layout, subplot_cfg=subplot_cfg)


def build_panel3_tail_risk_distribution_figure(
    episodes: Sequence[Dict[str, Any]],
    scorecards: Sequence[Dict[str, Any]],
    title: str = "Panel 3A: Monte Carlo Annual Profit Distribution (P10 / P50 / P90 / CVaR-5%)",
) -> FigureLike:
    """
    Build Panel 3A: Per-strategy Monte Carlo episode box distribution overlaid
    with explicit P10 and CVaR-5% downside tail-risk markers.
    """
    ep_rows = list(episodes)
    sc_rows = list(scorecards)
    if not ep_rows and not sc_rows:
        return _build_plotly_or_spec(traces=[], layout={"title": title})

    traces: List[Dict[str, Any]] = []
    # Group episode profits by strategy_id preserving scorecard order
    order_ids = [str(r["strategy_id"]) for r in sc_rows] if sc_rows else sorted({str(e["strategy_id"]) for e in ep_rows})
    label_map = {str(r["strategy_id"]): str(r.get("strategy_label", r["strategy_id"])) for r in sc_rows}

    cvar_x, cvar_y, p10_x, p10_y = [], [], [], []
    for idx, sid in enumerate(order_ids):
        lbl = label_map.get(sid, sid)
        vals = [float(e["ann_net_profit_k_mw_yr"]) for e in ep_rows if str(e.get("strategy_id")) == sid]
        if not vals:
            sc_match = next((r for r in sc_rows if str(r.get("strategy_id")) == sid), None)
            if sc_match is not None:
                vals = [float(sc_match.get("net_p50_k_mw_yr", sc_match.get("net_mean_k_mw_yr", 0.0)))]
        if not vals:
            continue

        color = STRATEGY_COLORS[idx % len(STRATEGY_COLORS)]
        traces.append({
            "type": "box",
            "name": lbl,
            "y": vals,
            "boxmean": "sd",
            "boxpoints": "all",
            "jitter": 0.25,
            "pointpos": -1.4,
            "marker": {"color": color, "size": 6, "opacity": 0.8},
            "line": {"color": color},
        })
        st_d = compute_distribution_stats(vals, alpha=0.05)
        p10_x.append(lbl)
        p10_y.append(st_d["p10"])
        cvar_x.append(lbl)
        cvar_y.append(st_d["cvar_5"])

    if p10_x:
        traces.append({
            "type": "scatter", "mode": "markers", "name": "P10 Downside",
            "x": p10_x, "y": p10_y,
            "marker": {"symbol": "triangle-down", "size": 11, "color": PALETTE["amber"]},
        })
        traces.append({
            "type": "scatter", "mode": "markers", "name": "CVaR-5% (Expected Shortfall)",
            "x": cvar_x, "y": cvar_y,
            "marker": {"symbol": "diamond", "size": 11, "color": PALETTE["rose"]},
        })

    max_obs_per_strat = max(
        (len(tr.get("y", [])) for tr in traces if tr.get("type") == "box"),
        default=0,
    )
    eff_title = title
    if max_obs_per_strat <= 1 and "Single Episode" not in eff_title:
        eff_title = f"{title} — Single Episode (Run Stage 5 MC for Distribution)"

    layout = {
        "title": eff_title,
        "yaxis": {"title": "Annualized Net Profit (£k / MW / yr)"},
        "xaxis": {"title": "Strategy"},
        "height": 430,
        "showlegend": True,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel3_risk_return_frontier_figure(
    scorecards: Sequence[Dict[str, Any]],
    title: str = "Panel 3B: Risk-Return Efficiency Frontier (CVaR-5% vs. Mean Profit)",
) -> FigureLike:
    """
    Build Panel 3B: Scatter plot comparing downside CVaR-5% against Mean Net Profit
    across strategies, sized by Capture Ratio.
    """
    rows = list(scorecards)
    if not rows:
        return _build_plotly_or_spec(traces=[], layout={"title": title})

    traces: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        lbl = str(r.get("strategy_label", r.get("strategy_id", "Unknown")))
        cvar5 = float(r.get("net_cvar5_k_mw_yr", r.get("net_p10_k_mw_yr", r.get("net_mean_k_mw_yr", 0.0))))
        mean_v = float(r.get("net_mean_k_mw_yr", 0.0))
        raw_cap = float(r.get("capture_ratio_mean_pct", float("nan")))
        cap_is_fin = math.isfinite(raw_cap)
        marker_sz = min(30.0, max(12.0, max(10.0, raw_cap) * 0.25)) if cap_is_fin else 14.0
        cap_str = f"{raw_cap:.1f}%" if cap_is_fin else "N/A"
        ms = float(r.get("median_solve_ms", 0.0))
        traces.append({
            "type": "scatter",
            "mode": "markers+text",
            "name": lbl,
            "x": [cvar5],
            "y": [mean_v],
            "text": [lbl.split(".")[0] if "." in lbl else lbl],
            "textposition": "top center",
            "marker": {
                "size": marker_sz,
                "color": STRATEGY_COLORS[idx % len(STRATEGY_COLORS)],
                "line": {"color": "#FFFFFF", "width": 1.5},
            },
            "hovertemplate": (
                f"<b>{lbl}</b><br>"
                f"Mean Net: £{mean_v:.1f}k/MW/yr<br>"
                f"CVaR-5%: £{cvar5:.1f}k/MW/yr<br>"
                f"Capture: {cap_str} | Median Solve: {ms:.1f} ms<extra></extra>"
            ),
        })

    is_single_ep = all(int(r.get("n_years", 2)) <= 1 for r in rows)
    eff_title = f"{title} — Single Episode" if (is_single_ep and "Single Episode" not in title) else title
    layout = {
        "title": eff_title,
        "xaxis": {"title": "Downside Tail Risk: CVaR-5% (£k / MW / yr)"},
        "yaxis": {"title": "Expected Annual Net Profit (£k / MW / yr)"},
        "height": 420,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel4_bess_bankability_figure(
    financial_overlays: Dict[str, Dict[str, Any]],
    scorecards: Sequence[Dict[str, Any]],
    title: str = "Panel 4: BESS Commercial Overlay (Merchant + CM + Triad EET -> EBITDA & 15y Real IRR)",
) -> FigureLike:
    """
    Build Panel 4 (BESS mode): Revenue-to-EBITDA grouped stack (including optional
    RTM optimizer fee) alongside 15-Year Pre-Tax Real IRR (%) across strategies.
    """
    sc_rows = list(scorecards)
    if not sc_rows or not financial_overlays:
        return _build_plotly_or_spec(traces=[], layout={"title": title})

    labels, merch_k, cm_k, eet_k, rtm_k, fom_k, irr_pct = [], [], [], [], [], [], []
    for r in sc_rows:
        sid = str(r["strategy_id"])
        ov = financial_overlays.get(sid)
        if not ov:
            continue
        labels.append(str(r.get("strategy_label", sid)))
        merch_k.append(float(r.get("net_p50_k_mw_yr", r.get("net_mean_k_mw_yr", 0.0))))
        cm_k.append(float(ov.get("cm_rev_gbp_per_mw_yr", 0.0)) / 1000.0)
        eet_k.append(float(ov.get("eet_triad_rev_gbp_per_mw_yr", 0.0)) / 1000.0)
        rtm_k.append(-float(ov.get("rtm_fee_gbp_per_mw_yr_p50", 0.0)) / 1000.0)
        fom_k.append(-float(ov.get("fixed_om_gbp_per_mw_yr", 0.0)) / 1000.0)
        raw_irr = float(ov.get("irr_real_stats", {}).get("p50", float("nan")))
        irr_pct.append(100.0 * raw_irr if math.isfinite(raw_irr) else 0.0)

    traces: List[Dict[str, Any]] = [
        {"type": "bar", "name": "Merchant Net (P50)", "x": labels, "y": merch_k, "marker": {"color": PALETTE["indigo"]}, "_row": 1, "_col": 1, "_secondary_y": False},
        {"type": "bar", "name": "Capacity Market (T-4)", "x": labels, "y": cm_k, "marker": {"color": PALETTE["emerald"]}, "_row": 1, "_col": 1, "_secondary_y": False},
        {"type": "bar", "name": "Triad EET (Dist. Only)", "x": labels, "y": eet_k, "marker": {"color": PALETTE["sky"]}, "_row": 1, "_col": 1, "_secondary_y": False},
    ]
    if any(abs(v) > 1e-4 for v in rtm_k):
        traces.append(
            {"type": "bar", "name": "RTM Optimizer Fee", "x": labels, "y": rtm_k, "marker": {"color": PALETTE["amber"]}, "_row": 1, "_col": 1, "_secondary_y": False}
        )
    traces.extend([
        {"type": "bar", "name": "Fixed O&M", "x": labels, "y": fom_k, "marker": {"color": PALETTE["coral"]}, "_row": 1, "_col": 1, "_secondary_y": False},
        {
            "type": "scatter", "mode": "lines+markers+text", "name": "15y Real IRR (%)",
            "x": labels, "y": irr_pct,
            "text": [f"{v:.1f}%" for v in irr_pct],
            "textposition": "top center",
            "line": {"color": PALETTE["gold"], "width": 2.5},
            "marker": {"size": 10, "color": PALETTE["gold"]},
            "_row": 1, "_col": 1, "_secondary_y": True,
        },
    ])
    subplot_cfg = {"rows": 1, "cols": 1, "specs": [[{"secondary_y": True}]]}
    layout = {
        "title": title,
        "barmode": "relative",
        "height": 430,
        "_axis_updates": [
            ("yaxis", {"title_text": "Annual Cashflow (£k / MW / yr)", "row": 1, "col": 1, "secondary_y": False}),
            ("yaxis", {"title_text": "15-Year Pre-Tax Real IRR (%)", "row": 1, "col": 1, "secondary_y": True}),
        ],
    }
    return _build_plotly_or_spec(traces, layout, subplot_cfg=subplot_cfg)


def build_panel4_electrolyser_lcoh_figure(
    overlay_map: Dict[str, Dict[str, Any]],
    lcha_strike_gbp_per_kg: float = 9.49,
    title: Optional[str] = None,
) -> FigureLike:
    if title is None:
        title = f"Panel 4: Electrolyser LCOH Breakdown (£/kg) vs. HAR1 LCHA Strike (£{lcha_strike_gbp_per_kg:.2f}/kg HHV)"
    """
    Build Panel 4 (Electrolyser mode): Stacked LCOH breakdown (£/kg) across
    scenarios (e.g., Baseline BICS Exempt vs. Gross Levy Cliff) with the HAR1
    LCHA strike reference line.
    """
    if not overlay_map:
        return _build_plotly_or_spec(traces=[], layout={"title": title})

    labels = list(overlay_map.keys())
    cap_v, fom_v, pwr_v, wear_v, tot_v = [], [], [], [], []
    for k in labels:
        ov = overlay_map[k]
        bd = ov.get("lcoh_breakdown_p50_gbp_per_kg", {})
        c_k = float(bd.get("capex_and_stack", 0.0))
        f_k = float(bd.get("fixed_om", 0.0))
        p_k = float(bd.get("power_and_levies", 0.0))
        w_k = float(bd.get("wear_and_starts", 0.0))
        cap_v.append(c_k)
        fom_v.append(f_k)
        pwr_v.append(p_k)
        wear_v.append(w_k)
        tot_v.append(c_k + f_k + p_k + w_k)

    traces: List[Dict[str, Any]] = [
        {"type": "bar", "name": "CAPEX & Stack Repl.", "x": labels, "y": cap_v, "marker": {"color": PALETTE["navy"]}},
        {"type": "bar", "name": "Fixed O&M", "x": labels, "y": fom_v, "marker": {"color": PALETTE["slate"]}},
        {"type": "bar", "name": "Electricity + Grid Levies", "x": labels, "y": pwr_v, "marker": {"color": PALETTE["coral"]}},
        {"type": "bar", "name": "Stack Wear & Cold Starts", "x": labels, "y": wear_v, "marker": {"color": PALETTE["amber"]}},
        {
            "type": "scatter", "mode": "lines+text", "name": f"HAR1 LCHA Strike (£{lcha_strike_gbp_per_kg:.2f}/kg)",
            "x": labels, "y": [lcha_strike_gbp_per_kg] * len(labels),
            "text": [f"£{lcha_strike_gbp_per_kg:.2f}/kg" if i == 0 else "" for i in range(len(labels))],
            "textposition": "top right",
            "line": {"color": PALETTE["emerald"], "width": 2.5, "dash": "dash"},
        },
        {
            "type": "scatter", "mode": "markers+text", "name": "Total LCOH (£/kg)",
            "x": labels, "y": tot_v,
            "text": [f"£{v:.2f}/kg" for v in tot_v],
            "textposition": "top center",
            "marker": {"symbol": "diamond", "size": 10, "color": PALETTE["indigo"]},
        },
    ]
    layout = {
        "title": title,
        "barmode": "stack",
        "yaxis": {"title": "Levelized Cost of Hydrogen (£ / kg H2)"},
        "xaxis": {"title": "Scenario / Levy Regime"},
        "height": 430,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel4_h2mn_ldes_payoff_figure(
    flow_cfg: H2MnFlowConfig,
    ldes_overlay: Optional[Dict[str, Any]] = None,
    title: str = "Panel 4: Ofgem LDES Window 2 Cap-and-Floor Payoff & 25-Year Realized Position",
) -> FigureLike:
    """
    Build Panel 4 (H2-Mn Flow Battery mode): Exact piecewise-linear Ofgem LDES
    Window 2 Cap-and-Floor payoff curve (Floor £85k, Soft Cap £155k, 30% upside
    sharing) overlaid with the simulated P10 / P50 / P90 operating points.
    """
    F = flow_cfg.ldes_floor_gbp_per_mw_yr / 1000.0
    C = flow_cfg.ldes_soft_cap_gbp_per_mw_yr / 1000.0
    ret = flow_cfg.ldes_cap_retention_frac

    x_grid = np.linspace(0.0, max(280.0, C * 1.8), 120)
    y_settled = np.where(x_grid < F, F, np.where(x_grid <= C, x_grid, C + ret * (x_grid - C)))

    traces: List[Dict[str, Any]] = [
        {
            "type": "scatter", "mode": "lines", "name": "Pure Merchant (45° Line)",
            "x": x_grid.tolist(), "y": x_grid.tolist(),
            "line": {"color": PALETTE["muted"], "width": 1.8, "dash": "dash"},
        },
        {
            "type": "scatter", "mode": "lines", "name": f"LDES Settled (Floor £{F:.0f}k / Cap £{C:.0f}k)",
            "x": x_grid.tolist(), "y": y_settled.tolist(),
            "line": {"color": PALETTE["teal"], "width": 3.0},
        },
    ]

    if ldes_overlay:
        m_st = ldes_overlay.get("merchant_rev_stats", {})
        l_st = ldes_overlay.get("ldes_settled_rev_stats", {})
        pts_x = [float(m_st.get(k, 0.0)) / 1000.0 for k in ("p10", "p50", "p90")]
        pts_y = [float(l_st.get(k, 0.0)) / 1000.0 for k in ("p10", "p50", "p90")]
        traces.append({
            "type": "scatter", "mode": "markers+text", "name": "Simulated P10 / P50 / P90",
            "x": pts_x, "y": pts_y,
            "text": ["P10", "P50", "P90"],
            "textposition": "top left",
            "marker": {"size": 12, "color": PALETTE["indigo"], "symbol": "circle"},
        })

    layout = {
        "title": title,
        "xaxis": {"title": "Annual Gross Merchant Revenue (£k / MW / yr)"},
        "yaxis": {"title": "Ofgem LDES Settled Revenue (£k / MW / yr)"},
        "height": 430,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel4_policy_delta_figure(
    comparison: Dict[str, Any],
    title: str = "Panel 4B: Live Policy What-If Impact (Baseline vs. Toggled Regime)",
) -> FigureLike:
    """Build grouped bar comparison of Baseline vs. Live Policy What-If metrics."""
    b_res: WhatIfResult = comparison["baseline"]
    p_res: WhatIfResult = comparison["policy"]
    b_sc = next(r for r in b_res.scorecards if r["strategy_id"] == b_res.primary_strategy_id)
    p_sc = next(r for r in p_res.scorecards if r["strategy_id"] == p_res.primary_strategy_id)

    metrics = [
        ("Net Profit (£k/MW/yr)", "net_mean_k_mw_yr"),
        ("Wholesale (£k/MW/yr)", "wh_mean_k_mw_yr"),
        ("BM Revenue (£k/MW/yr)", "bm_mean_k_mw_yr"),
        ("EAC Revenue (£k/MW/yr)", "eac_mean_k_mw_yr"),
        ("Levies/TNUoS (£k/MW/yr)", "levies_mean_k_mw_yr"),
    ]
    x_lbl = [m[0] for m in metrics]
    y_base = [float(b_sc.get(m[1], 0.0)) for m in metrics]
    y_pol = [float(p_sc.get(m[1], 0.0)) for m in metrics]

    traces: List[Dict[str, Any]] = [
        {"type": "bar", "name": "Baseline Config", "x": x_lbl, "y": y_base, "marker": {"color": PALETTE["slate"]}},
        {"type": "bar", "name": "Policy What-If", "x": x_lbl, "y": y_pol, "marker": {"color": PALETTE["teal"]}},
    ]
    layout = {
        "title": title,
        "barmode": "group",
        "yaxis": {"title": "Annualized Cashflow (£k / MW / yr)", "zeroline": True},
        "height": 390,
    }
    return _build_plotly_or_spec(traces, layout)


def build_panel5_degradation_and_latency_figure(
    scorecards: Sequence[Dict[str, Any]],
    bess_cfg: Optional[BESSConfig] = None,
    title: str = "Panel 5: Rainflow Degradation, Cycling & Solver Latency Diagnostics",
) -> FigureLike:
    """
    Build Panel 5: Dual diagnostic side-by-side figure:
      Left : Annualized ASTM E1049-85 Rainflow Fade (%/yr) & Daily EFC per strategy
             (or Xu piecewise marginal wear curve if single non-cycling strategy).
      Right: Solver Median Latency (ms) vs. Capture Ratio (%) Pareto frontier.
    """
    rows = list(scorecards)
    if not rows:
        return _build_plotly_or_spec(traces=[], layout={"title": title})

    labels = [str(r.get("strategy_label", r.get("strategy_id", "Unknown"))) for r in rows]
    rf_fade = [float(r.get("rainflow_fade_mean_pct_yr", 0.0)) for r in rows]
    efc = [float(r.get("efc_per_day_mean", 0.0)) for r in rows]
    solve_ms = [max(0.05, float(r.get("median_solve_ms", 0.0))) for r in rows]
    raw_caps = [float(r.get("capture_ratio_mean_pct", float("nan"))) for r in rows]
    lat_x = [x for x, c in zip(solve_ms, raw_caps) if math.isfinite(c)]
    lat_y = [c for c in raw_caps if math.isfinite(c)]
    lat_txt = [
        (lbl.split(".")[0] if "." in lbl else lbl)
        for lbl, c in zip(labels, raw_caps)
        if math.isfinite(c)
    ]

    traces: List[Dict[str, Any]] = [
        {
            "type": "bar", "name": "Rainflow Fade (%/yr)",
            "x": labels, "y": rf_fade, "marker": {"color": PALETTE["coral"], "opacity": 0.85},
            "_row": 1, "_col": 1, "_secondary_y": False,
        },
        {
            "type": "scatter", "mode": "markers+lines", "name": "Daily Cycles (EFC/day)",
            "x": labels, "y": efc,
            "marker": {"size": 10, "color": PALETTE["indigo"]},
            "line": {"color": PALETTE["indigo"], "width": 2.0},
            "_row": 1, "_col": 1, "_secondary_y": True,
        },
        {
            "type": "scatter", "mode": "markers+text", "name": "Latency vs Capture",
            "x": lat_x, "y": lat_y,
            "text": lat_txt,
            "textposition": "top center",
            "marker": {"size": 13, "color": PALETTE["teal"], "line": {"color": "#FFFFFF", "width": 1.5}},
            "hovertemplate": "<b>%{text}</b><br>Median Solve: %{x:.1f} ms<br>Capture: %{y:.1f}%<extra></extra>",
            "_row": 1, "_col": 2, "_secondary_y": False,
        },
    ]

    subplot_cfg = {
        "rows": 1,
        "cols": 2,
        "horizontal_spacing": 0.14,
        "subplot_titles": (
            "ASTM E1049-85 Rainflow Fade (%/yr) & Daily EFC",
            "Speed-Accuracy Frontier (Median Solve ms vs. Capture %)",
        ),
        "specs": [[{"secondary_y": True}, {"secondary_y": False}]],
    }
    layout = {
        "title": title,
        "height": 420,
        "_axis_updates": [
            ("yaxis", {"title_text": "Annual Capacity Fade (%/yr)", "row": 1, "col": 1, "secondary_y": False}),
            ("yaxis", {"title_text": "EFC / day", "row": 1, "col": 1, "secondary_y": True}),
            ("xaxis", {"title_text": "Median Solve Latency (ms)", "row": 1, "col": 2}),
            ("yaxis", {"title_text": "Capture Ratio (%)", "row": 1, "col": 2}),
        ],
    }
    return _build_plotly_or_spec(traces, layout, subplot_cfg=subplot_cfg)


# =============================================================================
# 4B. SHAREABLE ALL-IN-ONE HTML REPORT & CSV/JSON EXPORTERS
# =============================================================================


def build_scorecard_csv(scorecards: Sequence[Dict[str, Any]]) -> str:
    """Serialize standardized scorecard rows into a clean CSV string."""
    rows = list(scorecards)
    if not rows:
        return ""
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def build_sample_window_warning(n_years: int, n_days: int) -> Optional[str]:
    """
    Return an actionable sample-size warning when annualizing short or single-seed
    runs (`n_years < 5` or `n_days < 30`) so headline IRRs and collapsed P10/P50/P90
    distributions are never mistaken for bankable multi-year valuations.
    """
    if n_years >= 5 and n_days >= 30:
        return None
    ann_mult = 8760.0 / max(float(n_days) * 24.0, 1.0)
    parts: List[str] = []
    if n_days < 30:
        parts.append(f"{n_days}-day window scales cashflows by {ann_mult:.1f}x")
    if n_years < 5:
        parts.append(f"{n_years} episode(s) cannot populate a bankable P10/P50/P90/CVaR-5% tail")
    return (
        "Directional Short-Window Estimate (" + "; ".join(parts) + "). "
        "Run Stage 5 CRNMonteCarloRunner with ≥5 years / ≥30 days for investment-grade IRR & CVaR-5%."
    )


def _format_kpi_cards_for_report(
    primary_sc: Dict[str, Any],
    asset_type: str,
    deltas: Optional[Dict[str, float]] = None,
    short_sample: bool = False,
) -> List[Tuple[str, str, str]]:
    """Build `(label, value, subtext)` cards matching the dashboard KPI ribbon."""
    cards: List[Tuple[str, str, str]] = []
    net_k = float(primary_sc.get("net_p50_k_mw_yr", primary_sc.get("net_mean_k_mw_yr", 0.0)))
    net_sub = (
        f"Policy Δ: {deltas['net_profit_delta_k_mw_yr']:+.1f}k/MW/yr"
        if deltas and "net_profit_delta_k_mw_yr" in deltas
        else "Annualized P50"
    )
    cards.append(("Net Profit (P50)", f"£{net_k:.1f}k / MW / yr", net_sub))

    irr_tag = "Directional (Short Window)" if short_sample else "15-Year Pre-Tax Real"
    if asset_type == "bess":
        cap = float(primary_sc.get("capture_ratio_mean_pct", float("nan")))
        irr_p50 = float(primary_sc.get("irr_real_p50_pct", float("nan")))
        rf = float(primary_sc.get("rainflow_fade_mean_pct_yr", 0.0))
        irr_sub = (
            f"Policy Δ: {deltas['irr_delta_pp']:+.2f} pp"
            if deltas and "irr_delta_pp" in deltas and math.isfinite(float(deltas["irr_delta_pp"]))
            else irr_tag
        )
        cards.append(("Capture Ratio", f"{cap:.1f}%" if math.isfinite(cap) else "N/A", "vs. Benchmark Ceiling"))
        cards.append(("15y Real IRR (P50)", f"{irr_p50:.1f}%" if math.isfinite(irr_p50) else "N/A", irr_sub))
        cards.append(("Rainflow Fade", f"{rf:.2f}% / yr", "ASTM E1049-85 Ex-Post"))
    elif asset_type == "electrolyser":
        lcoh = float(primary_sc.get("lcoh_p50_gbp_per_kg", 0.0))
        lchs = float(primary_sc.get("lchs_compliance_pct", 100.0))
        irr_p50 = float(primary_sc.get("irr_real_p50_pct", float("nan")))
        strike_v = float(primary_sc.get("lcha_strike_gbp_per_kg", 9.49))
        lcoh_sub = (
            f"Policy Δ: {deltas['lcoh_delta_gbp_per_kg']:+.2f}/kg"
            if deltas and "lcoh_delta_gbp_per_kg" in deltas and math.isfinite(float(deltas["lcoh_delta_gbp_per_kg"]))
            else f"vs. £{strike_v:.2f}/kg HAR1 HHV Strike"
        )
        cards.append(("LCOH (P50)", f"£{lcoh:.2f} / kg", lcoh_sub))
        cards.append(("LCHS v4 Compliance", f"{lchs:.1f}%", "≤ 43.6 gCO2e/kWh Gate"))
        cards.append(("15y Real IRR (P50)", f"{irr_p50:.1f}%" if math.isfinite(irr_p50) else "N/A", "Directional (Short Window)" if short_sample else "HAR1 LCHA Valuation"))
    else:  # h2mn_flow
        ldes_k = float(primary_sc.get("ldes_settled_p50_k_mw_yr", net_k))
        irr_l = float(primary_sc.get("ldes_irr_25yr_p50_pct", float("nan")))
        irr_m = float(primary_sc.get("merchant_irr_25yr_p50_pct", float("nan")))
        ldes_sub = (
            f"Policy Δ: {deltas['ldes_irr_delta_pp']:+.2f} pp"
            if deltas and "ldes_irr_delta_pp" in deltas and math.isfinite(float(deltas["ldes_irr_delta_pp"]))
            else ("Directional (Short Window)" if short_sample else "Ofgem Window 2 Cap & Floor")
        )
        cards.append(("LDES Settled (P50)", f"£{ldes_k:.1f}k / MW / yr", "Floor £85k / Soft Cap £155k"))
        cards.append(("25y LDES IRR", f"{irr_l:.1f}%" if math.isfinite(irr_l) else "N/A", ldes_sub))
        cards.append(("25y Merchant IRR", f"{irr_m:.1f}%" if math.isfinite(irr_m) else "N/A", "Unhedged Baseline"))

    viol = int(primary_sc.get("total_physics_violations", 0))
    ms = float(primary_sc.get("median_solve_ms", 0.0))
    cards.append(("Physics & Latency", f"{viol} viol | {ms:.1f} ms", "Hard Constraint Audit"))
    return cards


def build_shareable_html_report(
    title: str,
    subtitle: str,
    asset_type: str,
    scorecards: Sequence[Dict[str, Any]],
    figures: Sequence[Tuple[str, FigureLike]],
    primary_sc: Optional[Dict[str, Any]] = None,
    deltas: Optional[Dict[str, float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    include_plotlyjs: Union[bool, str] = "cdn",
    sample_warning: Optional[str] = None,
) -> str:
    """
    Assemble a single self-contained, print-friendly interactive HTML report
    combining the executive KPI ribbon, metadata badges, all 5 Plotly panels,
    and the full standardized strategy scorecard table.

    Recipients can open the `.html` file directly in any browser (no Python or
    Streamlit required) to explore interactive charts OR click "Print / Save as PDF"
    to print all 5 panels cleanly with proper page breaks.
    """
    esc = html.escape
    generated_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta_items = dict(metadata or {})
    meta_items.setdefault("Generated", generated_utc)
    meta_items.setdefault("Asset Class", asset_type.upper())

    pills_html = "".join(
        f'<span class="pill"><strong>{esc(str(k))}:</strong> {esc(str(v))}</span>'
        for k, v in meta_items.items()
    )

    # KPI Cards
    kpi_html = ""
    active_sc = primary_sc or (scorecards[0] if scorecards else None)
    if active_sc:
        cards = _format_kpi_cards_for_report(
            active_sc, asset_type, deltas=deltas, short_sample=bool(sample_warning)
        )
        kpi_cards_inner = "".join(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{esc(lbl)}</div>'
            f'<div class="kpi-val">{esc(val)}</div>'
            f'<div class="kpi-sub">{esc(sub)}</div>'
            f"</div>"
            for lbl, val, sub in cards
        )
        kpi_html = f'<section class="kpi-grid">{kpi_cards_inner}</section>'

    # Policy Delta Summary Strip (when comparing Baseline vs Policy What-If)
    delta_label_map: Dict[str, Tuple[str, str]] = {
        "net_profit_delta_k_mw_yr": ("Net Profit Δ", "k/MW/yr"),
        "bm_delta_k_mw_yr": ("BM Revenue Δ", "k/MW/yr"),
        "levies_delta_k_mw_yr": ("Levies / TNUoS Δ", "k/MW/yr"),
        "irr_delta_pp": ("15y Real IRR Δ", " pp"),
        "lcoh_delta_gbp_per_kg": ("LCOH Δ", "/kg"),
        "ldes_irr_delta_pp": ("25y LDES IRR Δ", " pp"),
    }
    delta_html = ""
    if deltas:
        has_nonzero_delta = any(
            isinstance(v, (int, float)) and math.isfinite(float(v)) and abs(float(v)) > 1e-6
            for v in deltas.values()
        )
        if has_nonzero_delta:
            delta_pills: List[str] = []
            for k, v in deltas.items():
                if not (isinstance(v, (int, float)) and math.isfinite(float(v))):
                    continue
                lbl, unit = delta_label_map.get(k, (k.replace("_", " ").title(), ""))
                prefix = "£" if unit in ("k/MW/yr", "/kg") else ""
                sign = "+" if float(v) >= 0.0 else "-"
                delta_pills.append(
                    f'<span class="delta-pill"><strong>{esc(lbl)}:</strong> '
                    f"{sign}{prefix}{abs(float(v)):.2f}{esc(unit)}</span>"
                )
            delta_html = (
                '<section class="panel-card compact">'
                "<h2>Live Policy Toggle Deltas (Policy vs. Baseline)</h2>"
                f'<div class="pill-row">{"".join(delta_pills)}</div>'
                "</section>"
            )
        else:
            delta_html = (
                '<section class="panel-card compact">'
                "<h2>Live Policy Toggle Deltas (Policy vs. Baseline)</h2>"
                '<div class="pill-row"><span class="pill">Policy toggles match Baseline YAML configuration (zero policy delta applied).</span></div>'
                "</section>"
            )

    # Render all Plotly figures (embed Plotly.js at most once on the first figure)
    panels_html_parts: List[str] = []
    plotly_js_included = False
    for idx_f, (panel_heading, fig) in enumerate(figures, start=1):
        if HAS_PLOTLY and hasattr(fig, "to_html"):
            js_opt: Union[bool, str] = False if plotly_js_included else include_plotlyjs
            chart_markup = fig.to_html(
                full_html=False,
                include_plotlyjs=js_opt,
                config={"responsive": True, "displaylogo": False},
            )
            if js_opt:
                plotly_js_included = True
        else:
            fd = _to_figure_dict(fig)
            n_tr = len(fd.get("data", []))
            tr_names = ", ".join(str(t.get("name", "Trace")) for t in fd.get("data", []))
            chart_markup = (
                f'<div class="fallback-box">'
                f"<strong>Offline Figure Spec ({n_tr} traces):</strong> {esc(tr_names)}"
                f"</div>"
            )
        panels_html_parts.append(
            f'<section class="panel-card">'
            f'<h2>{esc(panel_heading)}</h2>'
            f'<div class="chart-wrap">{chart_markup}</div>'
            f"</section>"
        )

    # Render full standardized scorecard table
    table_html = ""
    if scorecards:
        cols_order = [
            ("strategy_label", "Strategy"),
            ("net_mean_k_mw_yr", "Net Mean (£k/MW/yr)"),
            ("net_p10_k_mw_yr", "P10 (£k)"),
            ("net_p50_k_mw_yr", "P50 (£k)"),
            ("net_p90_k_mw_yr", "P90 (£k)"),
            ("net_cvar5_k_mw_yr", "CVaR-5% (£k)"),
            ("capture_ratio_mean_pct", "Capture (%)"),
            ("wh_mean_k_mw_yr", "Wholesale (£k)"),
            ("bm_mean_k_mw_yr", "BM (£k)"),
            ("eac_mean_k_mw_yr", "EAC (£k)"),
            ("levies_mean_k_mw_yr", "Levies (£k)"),
            ("deg_mean_k_mw_yr", "Wear (£k)"),
            ("efc_per_day_mean", "EFC/d"),
            ("rainflow_fade_mean_pct_yr", "Fade (%/yr)"),
            ("irr_real_p50_pct", "15y IRR (%)"),
            ("lcoh_p50_gbp_per_kg", "LCOH (£/kg)"),
            ("ldes_irr_25yr_p50_pct", "25y LDES IRR (%)"),
            ("median_solve_ms", "Solve (ms)"),
            ("total_physics_violations", "Viol"),
        ]
        present_cols = [(k, lbl) for k, lbl in cols_order if any(k in r for r in scorecards)]
        th_html = "".join(f"<th>{esc(lbl)}</th>" for _, lbl in present_cols)
        tr_rows: List[str] = []
        for r in scorecards:
            tds: List[str] = []
            for k, _ in present_cols:
                v = r.get(k, "")
                if isinstance(v, float):
                    cell = f"{v:.2f}" if math.isfinite(v) else "N/A"
                else:
                    cell = str(v)
                tds.append(f"<td>{esc(cell)}</td>")
            tr_rows.append(f"<tr>{''.join(tds)}</tr>")
        table_html = (
            '<section class="panel-card">'
            "<h2>Standardized Strategy Scorecard</h2>"
            '<div class="table-wrap"><table>'
            f"<thead><tr>{th_html}</tr></thead>"
            f"<tbody>{''.join(tr_rows)}</tbody>"
            "</table></div>"
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{esc(title)}</title>
  <style>
    :root {{
      --navy: #1E3A5F;
      --slate: #475569;
      --border: #E2E8F0;
      --bg: #F8FAFC;
      --card: #FFFFFF;
      --teal: #0D9488;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: #0F172A;
      line-height: 1.45;
    }}
    .container {{ max-width: 1360px; margin: 0 auto; }}
    header.report-header {{
      background: var(--navy);
      color: #FFFFFF;
      padding: 22px 26px;
      border-radius: 12px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    header.report-header h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
    header.report-header p {{ margin: 0; color: #CBD5E1; font-size: 0.92rem; }}
    .print-btn {{
      background: var(--teal);
      color: #FFFFFF;
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .print-btn:hover {{ background: #0F766E; }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
    .pill, .delta-pill {{
      background: #FFFFFF;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 0.82rem;
      color: var(--slate);
    }}
    .delta-pill {{ background: #F0FDFA; border-color: #99F6E4; color: #115E59; }}
    .warn-banner {{
      background: #FFFBEB;
      border: 1px solid #FCD34D;
      border-left: 4px solid #D97706;
      color: #92400E;
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 16px;
      font-size: 0.88rem;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--slate); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
    .kpi-val {{ font-size: 1.35rem; font-weight: 700; color: var(--navy); margin: 4px 0; }}
    .kpi-sub {{ font-size: 0.8rem; color: var(--teal); }}
    .panel-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      margin-bottom: 18px;
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    .panel-card.compact {{ padding: 14px 20px; }}
    .panel-card h2 {{ margin: 0 0 12px 0; font-size: 1.08rem; color: var(--navy); }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ background: #F1F5F9; color: var(--navy); font-weight: 600; }}
    tr:nth-child(even) {{ background: #F8FAFC; }}
    .fallback-box {{
      padding: 14px;
      border-radius: 8px;
      background: #F1F5F9;
      color: var(--slate);
      font-size: 0.88rem;
    }}
    footer {{ text-align: center; color: var(--slate); font-size: 0.8rem; margin-top: 12px; }}
    @media print {{
      body {{ background: #FFFFFF; padding: 0; }}
      .no-print {{ display: none !important; }}
      .panel-card {{ box-shadow: none; border: 1px solid #CBD5E1; break-inside: avoid; page-break-inside: avoid; }}
      header.report-header {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div>
        <h1>{esc(title)}</h1>
        <p>{esc(subtitle)}</p>
      </div>
      <button class="print-btn no-print" onclick="window.print()">Print / Save All Panels as PDF</button>
    </header>
    <div class="pill-row">{pills_html}</div>
    {f'<div class="warn-banner"><strong>Sample Window Caution:</strong> {esc(sample_warning)}</div>' if sample_warning else ''}
    {kpi_html}
    {delta_html}
    {''.join(panels_html_parts)}
    {table_html}
    <footer>Generated by GB Grid-Scale Flexibility Simulator (gbflex) &middot; {esc(generated_utc)}</footer>
  </div>
</body>
</html>
"""


# =============================================================================
# 5. INTERACTIVE 5-PANEL STREAMLIT DASHBOARD UI
# =============================================================================


def _render_kpi_ribbon(scorecard_row: Dict[str, Any], asset_type: str, overlay: Optional[Dict[str, Any]]) -> None:
    """Render top executive KPI metric cards inside Streamlit."""
    c1, c2, c3, c4, c5 = st.columns(5)
    net_k = float(scorecard_row.get("net_p50_k_mw_yr", scorecard_row.get("net_mean_k_mw_yr", 0.0)))
    cap = float(scorecard_row.get("capture_ratio_mean_pct", 100.0))
    viol = int(scorecard_row.get("total_physics_violations", 0))
    ms = float(scorecard_row.get("median_solve_ms", 0.0))

    c1.metric("Net Profit (P50)", f"£{net_k:.1f}k / MW / yr")
    if asset_type == "bess":
        c2.metric("Capture Ratio", f"{cap:.1f}%" if math.isfinite(cap) else "N/A")
        irr_p50 = float(scorecard_row.get("irr_real_p50_pct", float("nan")))
        c3.metric("15y Real IRR (P50)", f"{irr_p50:.1f}%" if math.isfinite(irr_p50) else "N/A")
        rf = float(scorecard_row.get("rainflow_fade_mean_pct_yr", 0.0))
        c4.metric("Rainflow Fade", f"{rf:.2f}% / yr")
    elif asset_type == "electrolyser":
        lcoh = float(scorecard_row.get("lcoh_p50_gbp_per_kg", 0.0))
        c2.metric("LCOH (P50)", f"£{lcoh:.2f} / kg")
        lchs = float(scorecard_row.get("lchs_compliance_pct", 100.0))
        c3.metric("LCHS v4 Compliance", f"{lchs:.1f}%")
        irr_p50 = float(scorecard_row.get("irr_real_p50_pct", float("nan")))
        c4.metric("15y Real IRR (P50)", f"{irr_p50:.1f}%" if math.isfinite(irr_p50) else "N/A")
    else:  # h2mn_flow
        ldes_k = float(scorecard_row.get("ldes_settled_p50_k_mw_yr", net_k))
        c2.metric("LDES Settled (P50)", f"£{ldes_k:.1f}k / MW / yr")
        irr_l = float(scorecard_row.get("ldes_irr_25yr_p50_pct", float("nan")))
        c3.metric("25y LDES IRR", f"{irr_l:.1f}%" if math.isfinite(irr_l) else "N/A")
        irr_m = float(scorecard_row.get("merchant_irr_25yr_p50_pct", float("nan")))
        c4.metric("25y Merchant IRR", f"{irr_m:.1f}%" if math.isfinite(irr_m) else "N/A")

    c5.metric("Physics Violations / Solve", f"{viol} viol | {ms:.1f} ms")


def render_streamlit_app(
    configs_root: Union[str, Path] = Path("configs"),
    results_root: Union[str, Path] = Path("results"),
) -> None:
    """
    Launch the 5-panel interactive GB Grid-Scale Flexibility Simulator Dashboard.
    Supports both Stage 5 persisted DuckDB/Parquet run exploration and fast live
    7-day GB policy what-if comparisons.
    """
    if not HAS_STREAMLIT:
        raise ImportError(
            "Streamlit is required to launch the interactive UI. Install with:\n"
            "    pip install streamlit plotly"
        )
    if not HAS_PLOTLY:
        st.warning("Plotly is not installed. Run `pip install plotly` for interactive charts.")

    st.set_page_config(
        page_title="GB Grid-Scale Flexibility Simulator (gbflex)",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("⚡ GB Grid-Scale Flexibility Simulator — 5-Panel Analytics & Policy Studio")
    st.caption(
        "Layer 2 Online Causal Asset & Market Engine (Late-2026 GB Rules) | "
        f"DuckDB={HAS_DUCKDB} | Parquet={HAS_PANDAS and HAS_PYARROW} | Stage 6 Strategies={HAS_STAGE6}"
    )

    # Load YAML configs & discover persisted Stage 5 runs
    cfg_bundle = discover_yaml_configs(configs_root)
    assets_map: Dict[str, Any] = cfg_bundle["assets"]
    locs_map: Dict[str, LocationConfig] = cfg_bundle["locations"]
    saved_runs = discover_mc_runs(results_root)

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Data Source Mode")
        mode_opts = ["Interactive 7-Day What-If Studio"]
        if saved_runs:
            mode_opts.insert(0, "Stage 5 Persisted Run Explorer (DuckDB/Parquet)")
        mode = st.radio("Workspace Mode", mode_opts, index=0)

        active_bundle: Optional[Dict[str, Any]] = None
        what_if_cmp: Optional[Dict[str, Any]] = None
        selected_asset_cfg: Any = next(iter(assets_map.values()))

        if mode.startswith("Stage 5"):
            run_labels = [
                f"{r.run_id} ({r.asset_type}, {r.location_name}, {r.n_years}y×{r.days_per_year}d)"
                for r in saved_runs
            ]
            chosen_idx = st.selectbox("Persisted Run (`results/<run_id>/`)", range(len(saved_runs)), format_func=lambda i: run_labels[i])
            chosen_run = saved_runs[chosen_idx]
            active_bundle = load_mc_run_for_dashboard(chosen_run.run_dir)

            all_sids = [str(r["strategy_id"]) for r in active_bundle["scorecards"]]
            picked_sids = st.multiselect("Filter Strategies (DuckDB Pushdown)", all_sids, default=all_sids)
            if picked_sids and set(picked_sids) != set(all_sids):
                active_bundle = load_mc_run_for_dashboard(chosen_run.run_dir, strategy_ids=picked_sids)

            st.info(
                f"Loaded via `{active_bundle['engines']['episodes']}`\n\n"
                f"Run: `{chosen_run.run_id}` | {chosen_run.n_years} MC yrs × {chosen_run.days_per_year}d"
            )
            # Pick matching asset config for Panel 4/5 metadata
            for a_cfg in assets_map.values():
                if infer_asset_type(a_cfg) == active_bundle["asset_type"]:
                    selected_asset_cfg = a_cfg
                    break
        else:
            st.header("2. YAML Asset & GB Region")
            asset_key = st.selectbox("Asset YAML (`configs/assets/`)", sorted(assets_map.keys()))
            loc_key = st.selectbox("GB Location YAML (`configs/locations/`)", sorted(locs_map.keys()))
            selected_asset_cfg = assets_map[asset_key]
            base_loc = locs_map[loc_key]
            a_type = infer_asset_type(selected_asset_cfg)

            n_days = st.slider("Simulation Window (Days)", min_value=2, max_value=14, value=7, step=1)
            crn_seed = int(st.number_input("CRN Random Seed", min_value=1, max_value=99999, value=2026, step=1))
            fast_mode_val = st.toggle(
                "Fast Interactive Solver Mode (Recommended)",
                value=True,
                help="Uses EFA-aligned re-optimization, 0.5% MIP gap, and compact CVaR tree for 4–8x faster runs.",
            )

            st.header("3. Live GB Policy Toggles")
            sbc_val = st.selectbox(
                "NESO SBC Regime (Behind Constraints)",
                ["baseline", "3A", "3AA", "3AA_max"],
                index=["baseline", "3A", "3AA", "3AA_max"].index(base_loc.sbc_regime.value),
            )
            p462_val = st.toggle("BSC P462 Active (Compress Neg. BM Bid Floors)", value=base_loc.p462_active)
            bics_val = st.toggle("BICS / EII Levy Exempt (£3.20 vs £61/MWh)", value=base_loc.bics_eii_exempt)
            volt_val = st.selectbox(
                "Connection Voltage",
                ["transmission", "distribution"],
                index=0 if base_loc.connection_voltage == "transmission" else 1,
            )
            duos_val = st.slider(
                "Distribution DUoS Import (£/MWh)",
                min_value=0.0, max_value=25.0, value=8.5 if volt_val == "distribution" else 0.0, step=0.5,
                disabled=(volt_val == "transmission"),
            )
            skip_val = st.slider(
                "Empirical BM Skip Rate",
                min_value=0.0, max_value=0.80, value=float(base_loc.base_bm_skip_rate), step=0.05,
            )

            # Commercial & Market Realism Calibration (for institutional-grade BESS IRR)
            bess_fin_cfg = BESSFinancialConfig()
            eac_scale_val = 1.0
            eac_cap_val: Optional[float] = None
            effective_asset_cfg = selected_asset_cfg

            if a_type == "bess":
                with st.expander("3B. Commercial & IRR Calibration (2026 GB Realism)", expanded=True):
                    use_realistic_gb = st.checkbox(
                        "Apply 2026 GB Realistic Commercial Defaults",
                        value=True,
                        help=(
                            "Applies saturated GB EAC clearing prices, realistic per-site EAC market depth, "
                            "all-in UK EPC/grid CAPEX, full Fixed O&M (rates/lease/insurance), and an 8% RTM optimizer fee."
                        ),
                    )
                    if use_realistic_gb:
                        def_eac_scale = 0.40
                        def_eac_cap = float(min(25.0, selected_asset_cfg.p_max_mw))
                        def_capex_p = 280.0
                        def_capex_e = 160.0
                        def_fom_k = 18.0
                        def_rtm_pct = 8.0
                        def_cm_price = CM_T4_COHORT_PRICES["2029/30"]  # £27.10/kW/yr (March 2026 T-4)
                    else:
                        def_eac_scale = 1.00
                        def_eac_cap = float(min(selected_asset_cfg.dfr_unit_cap_mw, selected_asset_cfg.p_max_mw))
                        def_capex_p = float(selected_asset_cfg.capex_power_gbp_per_kw)
                        def_capex_e = float(selected_asset_cfg.capex_energy_gbp_per_kwh)
                        def_fom_k = 12.0
                        def_rtm_pct = 0.0
                        def_cm_price = CM_T4_COHORT_PRICES["2027/28"]  # £65.00/kW/yr peak cohort

                    eac_scale_val = st.slider(
                        "EAC Saturation / SoE-Drag Multiplier",
                        min_value=0.10, max_value=1.20, value=def_eac_scale, step=0.05,
                        help="Scales synthetic EAC prices to reflect 2026 market saturation and continuous DRL SoE-management costs.",
                    )
                    eac_cap_val = st.slider(
                        "Per-Site EAC Depth Cap (MW)",
                        min_value=0.0, max_value=float(selected_asset_cfg.p_max_mw), value=def_eac_cap, step=5.0,
                        help="Caps single-site DFR/EAC clearing volume to reflect shallow GB ancillary market depth.",
                    )
                    capex_p_val = st.slider(
                        "All-In Power CAPEX (£/kW)",
                        min_value=150.0, max_value=450.0, value=def_capex_p, step=10.0,
                    )
                    capex_e_val = st.slider(
                        "All-In Energy CAPEX (£/kWh)",
                        min_value=100.0, max_value=260.0, value=def_capex_e, step=5.0,
                    )
                    fom_k_val = st.slider(
                        "Fixed O&M + Rates/Lease (£k/MW/yr)",
                        min_value=8.0, max_value=35.0, value=def_fom_k, step=1.0,
                    )
                    rtm_pct_val = st.slider(
                        "RTM / Optimizer Fee (% Merchant Net)",
                        min_value=0.0, max_value=20.0, value=def_rtm_pct, step=1.0,
                    )
                    cm_price_val = st.slider(
                        "Capacity Market T-4 Clearing Price (£/kW/yr)",
                        min_value=10.0, max_value=75.0, value=float(def_cm_price), step=0.5,
                        help="2029/30 T-4 cleared at £27.10/kW/yr (Mar 2026) vs £60–65/kW/yr in 2027/28–2028/29.",
                    )
                    effective_asset_cfg = dataclasses.replace(
                        selected_asset_cfg,
                        capex_power_gbp_per_kw=capex_p_val,
                        capex_energy_gbp_per_kwh=capex_e_val,
                    )
                    bess_fin_cfg = BESSFinancialConfig(
                        cm_clearing_price_gbp_per_kw_yr=cm_price_val,
                        fixed_om_gbp_per_mw_yr=fom_k_val * 1000.0,
                        rtm_optimizer_fee_pct=rtm_pct_val,
                    )

            bess_strats: Tuple[str, ...] = ("skip_aware_mpc", "heuristic")
            if a_type == "bess":
                st.header("4. BESS Strategy Ladder")
                avail = ["skip_aware_mpc", "heuristic", "oracle_0skip", "oracle_47skip", "naive_24h_mpc"]
                if HAS_STAGE6:
                    avail.insert(1, "hybrid_sdp_mpc")
                    avail.insert(2, "cvar_mpc")
                default_s = ["skip_aware_mpc", "hybrid_sdp_mpc", "heuristic"] if HAS_STAGE6 else ["skip_aware_mpc", "heuristic"]
                picked = st.multiselect("Strategies to Compare (CRN)", avail, default=default_s)
                bess_strats = tuple(picked) if picked else ("skip_aware_mpc", "heuristic")

            toggles = PolicyToggleConfig(
                sbc_regime=sbc_val,
                p462_active=p462_val,
                bics_eii_exempt=bics_val,
                connection_voltage=volt_val,
                base_bm_skip_rate=skip_val,
                duos_import_gbp_per_mwh=duos_val,
            )

            run_clicked = st.button("🚀 Run Policy What-If Comparison", type="primary", use_container_width=True)
            if a_type == "bess":
                base_cache_key: Tuple[Any, ...] = (
                    a_type,
                    asset_key,
                    loc_key,
                    n_days,
                    crn_seed,
                    tuple(sorted(set(bess_strats))),
                    fast_mode_val,
                    eac_scale_val,
                    eac_cap_val,
                    effective_asset_cfg,
                    bess_fin_cfg,
                )
            else:
                base_cache_key = (
                    a_type,
                    asset_key,
                    loc_key,
                    n_days,
                    crn_seed,
                    fast_mode_val,
                    effective_asset_cfg,
                )
            full_cache_key = (base_cache_key, toggles)
            first_load = "stage7_what_if_cmp" not in st.session_state

            if run_clicked or first_load:
                base_cache: Dict[Any, WhatIfResult] = st.session_state.setdefault("stage7_baseline_cache", {})
                cached_base = None if run_clicked and base_cache_key not in base_cache else base_cache.get(base_cache_key)

                prog_bar = st.progress(0.0, text=f"Starting {n_days}-day CRN Policy What-If ({a_type})...")

                def _on_progress(done: int, total: int, msg: str) -> None:
                    frac = float(np.clip(done / max(total, 1), 0.0, 1.0))
                    prog_bar.progress(frac, text=msg)

                what_if_cmp = compare_policy_what_if(
                    asset_cfg=effective_asset_cfg,
                    base_location=base_loc,
                    policy_toggles=toggles,
                    n_days=n_days,
                    seed=crn_seed,
                    bess_strategies=bess_strats,
                    bess_fin_cfg=bess_fin_cfg,
                    fast_mode=fast_mode_val,
                    eac_price_scale=eac_scale_val,
                    eac_unit_cap_mw=eac_cap_val,
                    baseline_override=cached_base,
                    progress_callback=_on_progress,
                )
                prog_bar.empty()
                base_cache[base_cache_key] = what_if_cmp["baseline"]
                st.session_state["stage7_what_if_cmp"] = what_if_cmp
                st.session_state["stage7_cache_key"] = full_cache_key
                st.session_state["stage7_cal_meta"] = {
                    "eac_scale": eac_scale_val,
                    "eac_cap_mw": eac_cap_val,
                    "fixed_om_k": bess_fin_cfg.fixed_om_gbp_per_mw_yr / 1000.0,
                    "rtm_fee_pct": bess_fin_cfg.rtm_optimizer_fee_pct,
                    "cm_price_kw": bess_fin_cfg.resolved_cm_clearing_price(),
                }
            else:
                what_if_cmp = st.session_state["stage7_what_if_cmp"]
                if st.session_state.get("stage7_cache_key") != full_cache_key:
                    st.info("Sidebar settings changed — click **🚀 Run Policy What-If Comparison** to refresh.")

    # -------------------------------------------------------------------------
    # Normalize Active View Data & Top KPI Ribbon
    # -------------------------------------------------------------------------
    if what_if_cmp is not None:
        pol_res: WhatIfResult = what_if_cmp["policy"]
        base_res: WhatIfResult = what_if_cmp["baseline"]
        asset_type = pol_res.asset_type
        scorecards = pol_res.scorecards
        episodes = pol_res.episodes
        overlays = pol_res.financial_overlays
        primary_sid = pol_res.primary_strategy_id
        primary_sc = next(r for r in scorecards if r["strategy_id"] == primary_sid)
        dispatch_rows = pol_res.dispatch_by_strategy.get(primary_sid, [])

        # Show Live Policy Delta Banner
        deltas = what_if_cmp["deltas"]
        d_cols = st.columns(4)
        d_cols[0].metric(
            "Policy vs Baseline: Net Profit Δ",
            f"£{primary_sc['net_mean_k_mw_yr']:.1f}k/MW/yr",
            delta=f"{deltas['net_profit_delta_k_mw_yr']:+.1f}k/MW/yr",
        )
        d_cols[1].metric(
            "BM Revenue Δ",
            f"£{primary_sc['bm_mean_k_mw_yr']:.1f}k/MW/yr",
            delta=f"{deltas['bm_delta_k_mw_yr']:+.1f}k/MW/yr",
        )
        if "lcoh_delta_gbp_per_kg" in deltas:
            d_cols[2].metric(
                "Electrolyser LCOH Δ",
                f"£{primary_sc['lcoh_p50_gbp_per_kg']:.2f}/kg",
                delta=f"{deltas['lcoh_delta_gbp_per_kg']:+.2f}/kg",
                delta_color="inverse",
            )
        elif "irr_delta_pp" in deltas:
            d_cols[2].metric(
                "15y Real IRR Δ",
                f"{primary_sc['irr_real_p50_pct']:.1f}%",
                delta=f"{deltas['irr_delta_pp']:+.2f} pp",
            )
        elif "ldes_irr_delta_pp" in deltas:
            d_cols[2].metric(
                "25y LDES IRR Δ",
                f"{primary_sc['ldes_irr_25yr_p50_pct']:.1f}%",
                delta=f"{deltas['ldes_irr_delta_pp']:+.2f} pp",
            )
        else:
            d_cols[2].metric("Levies / TNUoS Δ", f"£{primary_sc['levies_mean_k_mw_yr']:.1f}k", delta=f"{deltas['levies_delta_k_mw_yr']:+.1f}k")
        d_cols[3].metric("What-If Runtime", f"{pol_res.elapsed_s + base_res.elapsed_s:.2f} s", delta=f"{pol_res.n_steps} SPs")
    else:
        assert active_bundle is not None
        asset_type = active_bundle["asset_type"]
        scorecards = active_bundle["scorecards"]
        episodes = active_bundle["episodes"]
        overlays = active_bundle["financial_overlays"]
        dispatch_rows = active_bundle["dispatch_sample"]
        primary_sc = scorecards[0] if scorecards else {}
        primary_sid = str(primary_sc.get("strategy_id", ""))

    if what_if_cmp is not None:
        sample_warning = build_sample_window_warning(n_years=1, n_days=what_if_cmp["policy"].n_days)
    else:
        assert active_bundle is not None
        sample_warning = build_sample_window_warning(
            n_years=int(active_bundle["n_years"]),
            n_days=int(active_bundle["days_per_year"]),
        )
    if sample_warning:
        st.warning(f"⚠️ {sample_warning}")

    if primary_sc:
        _render_kpi_ribbon(primary_sc, asset_type, overlays.get(primary_sid))

    # -------------------------------------------------------------------------
    # Build All 5 Panel Figures Up-Front (Powers Tabs, Print-All View & Exports)
    # -------------------------------------------------------------------------
    selected_disp_sid = primary_sid
    if what_if_cmp is not None and len(what_if_cmp["policy"].dispatch_by_strategy) > 1:
        disp_options = list(what_if_cmp["policy"].dispatch_by_strategy.keys())
        default_disp_idx = disp_options.index(primary_sid) if primary_sid in disp_options else 0
        selected_disp_sid = st.selectbox(
            "Panel 2 Strategy Trace (Applies to Replay & Exported Report)",
            disp_options,
            index=default_disp_idx,
        )
        dispatch_rows = what_if_cmp["policy"].dispatch_by_strategy[selected_disp_sid]

    fig1 = build_panel1_revenue_stack_figure(scorecards)
    fig2 = build_panel2_dispatch_replay_figure(dispatch_rows, asset_type=asset_type)
    fig3a = build_panel3_tail_risk_distribution_figure(episodes, scorecards)
    fig3b = build_panel3_risk_return_frontier_figure(scorecards)

    if asset_type == "bess":
        fig4 = build_panel4_bess_bankability_figure(overlays, scorecards)
    elif asset_type == "electrolyser":
        ov_map: Dict[str, Dict[str, Any]] = {}
        if what_if_cmp is not None:
            ov_map["Baseline Config"] = what_if_cmp["baseline"].financial_overlays["electrolyser_mpc"]
            ov_map["Policy What-If"] = what_if_cmp["policy"].financial_overlays["electrolyser_mpc"]
        elif overlays:
            ov_map = overlays
        strike = getattr(selected_asset_cfg, "lcha_strike_gbp_per_kg", 9.49)
        fig4 = build_panel4_electrolyser_lcoh_figure(ov_map, lcha_strike_gbp_per_kg=strike)
    else:
        fl_cfg = selected_asset_cfg if isinstance(selected_asset_cfg, H2MnFlowConfig) else H2MnFlowConfig()
        ov_fl = overlays.get(primary_sid) if overlays else None
        fig4 = build_panel4_h2mn_ldes_payoff_figure(fl_cfg, ldes_overlay=ov_fl)

    fig4_delta = build_panel4_policy_delta_figure(what_if_cmp) if what_if_cmp is not None else None
    bess_ref = selected_asset_cfg if isinstance(selected_asset_cfg, BESSConfig) else None
    fig5 = build_panel5_degradation_and_latency_figure(scorecards, bess_cfg=bess_ref)

    # -------------------------------------------------------------------------
    # Share, Export & Print-All-Panels Toolbar
    # -------------------------------------------------------------------------
    with st.container(border=True):
        sh1, sh2, sh3, sh4, sh5 = st.columns([2.2, 1.3, 1.6, 1.1, 1.1])
        with sh1:
            view_mode = st.radio(
                "Display Layout",
                ["Tabbed View", "All Panels (Print / PDF)"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with sh2:
            offline_embed = st.checkbox(
                "Offline HTML",
                value=False,
                help="Embed Plotly.js inside the HTML file (~3.5 MB) for 100% air-gapped sharing.",
            )

        report_figs: List[Tuple[str, FigureLike]] = [
            ("Panel 1: Multi-Market Revenue Stack & Capture Scorecard", fig1),
            ("Panel 2: Half-Hourly Dispatch Replay, Prices & State-of-Charge", fig2),
            ("Panel 3A: Monte Carlo Profit Distribution (P10 / P50 / P90 / CVaR-5%)", fig3a),
            ("Panel 3B: Risk-Return Efficiency Frontier", fig3b),
            ("Panel 4: Financial Bankability & Commercial Overlay", fig4),
        ]
        has_policy_change = (
            what_if_cmp is not None
            and any(abs(float(v)) > 1e-6 for v in what_if_cmp["deltas"].values() if isinstance(v, (int, float)))
        )
        if fig4_delta is not None and has_policy_change:
            report_figs.append(("Panel 4B: Live Policy What-If Delta (Baseline vs. Toggled)", fig4_delta))
        report_figs.append(("Panel 5: Degradation, Cycling & Solver Latency Diagnostics", fig5))

        if what_if_cmp is not None:
            loc_lbl = what_if_cmp["policy"].location.name
            cal_meta = st.session_state.get("stage7_cal_meta", {})
            report_title = f"GB Flexibility Simulator Report — {asset_type.upper()} ({loc_lbl})"
            report_sub = (
                f"{what_if_cmp['policy'].n_days}-Day CRN Policy What-If | "
                f"SBC={what_if_cmp['toggles'].sbc_regime} | P462={what_if_cmp['toggles'].p462_active} | "
                f"BICS Exempt={what_if_cmp['toggles'].bics_eii_exempt} | "
                f"Voltage={what_if_cmp['toggles'].connection_voltage}"
            )
            report_meta: Dict[str, Any] = {
                "Mode": "Interactive Policy What-If",
                "Location": loc_lbl,
                "Window": f"{what_if_cmp['policy'].n_days} days ({what_if_cmp['policy'].n_steps} SPs)",
                "Seed": what_if_cmp["policy"].seed,
            }
            if asset_type == "bess" and cal_meta:
                cap_txt = f"{cal_meta['eac_cap_mw']:.0f} MW" if cal_meta.get("eac_cap_mw") is not None else "Full"
                report_meta["EAC Calibration"] = f"{cal_meta.get('eac_scale', 1.0):.2f}x | Cap {cap_txt}"
                report_meta["Commercial OpEx"] = (
                    f"CM £{cal_meta.get('cm_price_kw', 27.10):.2f}/kW/yr | "
                    f"FOM £{cal_meta.get('fixed_om_k', 12.0):.0f}k/MW/yr | RTM {cal_meta.get('rtm_fee_pct', 0.0):.0f}%"
                )
            export_stem = f"gbflex_whatif_{asset_type}_{what_if_cmp['policy'].seed}"
            export_json = json.dumps(
                {
                    "metadata": report_meta,
                    "toggles": asdict(what_if_cmp["toggles"]),
                    "deltas": what_if_cmp["deltas"],
                    "scorecards": scorecards,
                    "financial_overlays": overlays,
                },
                indent=2,
                default=str,
            )
            report_deltas = what_if_cmp["deltas"]
        else:
            assert active_bundle is not None
            report_title = f"GB Flexibility Simulator Report — {active_bundle['run_id']}"
            report_sub = (
                f"Stage 5 Persisted CRN Monte Carlo | {active_bundle['location_name']} | "
                f"{active_bundle['n_years']} MC Years × {active_bundle['days_per_year']} Days"
            )
            report_meta = {
                "Mode": "Stage 5 Persisted MC Run",
                "Run ID": active_bundle["run_id"],
                "Location": active_bundle["location_name"],
                "Sample": f"{active_bundle['n_years']} yrs × {active_bundle['days_per_year']}d",
            }
            export_stem = f"gbflex_report_{active_bundle['run_id']}"
            export_json = json.dumps(active_bundle["summary"], indent=2, default=str)
            report_deltas = None

        report_html = build_shareable_html_report(
            title=report_title,
            subtitle=report_sub,
            asset_type=asset_type,
            scorecards=scorecards,
            figures=report_figs,
            primary_sc=primary_sc,
            deltas=report_deltas,
            metadata=report_meta,
            include_plotlyjs=True if offline_embed else "cdn",
            sample_warning=sample_warning,
        )
        scorecard_csv = build_scorecard_csv(scorecards)

        with sh3:
            st.download_button(
                "📥 Full 5-Panel Report (.html)",
                data=report_html.encode("utf-8"),
                file_name=f"{export_stem}.html",
                mime="text/html",
                use_container_width=True,
                help="Shareable interactive report with all 5 panels + built-in Print/PDF button.",
            )
        with sh4:
            st.download_button(
                "📄 Scorecard (.csv)",
                data=scorecard_csv.encode("utf-8"),
                file_name=f"{export_stem}_scorecard.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with sh5:
            st.download_button(
                "📦 Summary (.json)",
                data=export_json.encode("utf-8"),
                file_name=f"{export_stem}_summary.json",
                mime="application/json",
                use_container_width=True,
            )

    def _render_panel_1() -> None:
        if HAS_PLOTLY:
            st.plotly_chart(fig1, use_container_width=True)
        if HAS_PANDAS and scorecards:
            st.subheader("Standardized Strategy Scorecard")
            st.dataframe(pd.DataFrame(scorecards), use_container_width=True, hide_index=True)

    def _render_panel_2() -> None:
        if HAS_PLOTLY:
            st.plotly_chart(fig2, use_container_width=True)

    def _render_panel_3() -> None:
        col_a, col_b = st.columns(2)
        with col_a:
            if HAS_PLOTLY:
                st.plotly_chart(fig3a, use_container_width=True)
        with col_b:
            if HAS_PLOTLY:
                st.plotly_chart(fig3b, use_container_width=True)
        if HAS_PANDAS and episodes:
            with st.expander("Explore Per-Episode Records (DuckDB / Parquet)", expanded=False):
                st.dataframe(pd.DataFrame(episodes), use_container_width=True, hide_index=True)

    def _render_panel_4() -> None:
        if HAS_PLOTLY:
            st.plotly_chart(fig4, use_container_width=True)
        if fig4_delta is not None and HAS_PLOTLY:
            st.plotly_chart(fig4_delta, use_container_width=True)

    def _render_panel_5() -> None:
        if HAS_PLOTLY:
            st.plotly_chart(fig5, use_container_width=True)
        if bess_ref is not None:
            c_xu = xu_piecewise_marginal_wear(
                bess_ref.xu_f, bess_ref.xu_beta, bess_ref.replacement_cost_gbp_per_mwh, bess_ref.eta_d, bess_ref.n_xu_segments
            )
            st.caption(
                f"Active {bess_ref.chemistry} Xu et al. (2018) 5-Segment Marginal Wear (£/MWh discharged): "
                + " -> ".join(f"Seg {j+1}: £{v:.2f}" for j, v in enumerate(c_xu))
            )

    # -------------------------------------------------------------------------
    # Render Either Tabbed View OR All-Panels Print/PDF View
    # -------------------------------------------------------------------------
    if view_mode == "All Panels (Print / PDF)":
        st.markdown(
            "<style>@media print { [data-testid='stSidebar'], [data-testid='stHeader'] { display: none !important; } }</style>",
            unsafe_allow_html=True,
        )
        st.info("Print / PDF View active — press **Ctrl+P** (or use **📥 Full 5-Panel Report (.html)** above for best formatting).")
        st.subheader("📊 1. Revenue Stack & Scorecard")
        _render_panel_1()
        st.divider()
        st.subheader("⚡ 2. Dispatch Replay")
        _render_panel_2()
        st.divider()
        st.subheader("📉 3. Tail Risk & Risk-Return Frontier")
        _render_panel_3()
        st.divider()
        st.subheader("💷 4. Financial Bankability & Policy Impact")
        _render_panel_4()
        st.divider()
        st.subheader("🔋 5. Degradation & Solver Latency Diagnostics")
        _render_panel_5()
    else:
        t1, t2, t3, t4, t5 = st.tabs([
            "📊 1. Revenue Stack",
            "⚡ 2. Dispatch Replay",
            "📉 3. Tail Risk & Frontier",
            "💷 4. Bankability & Policy",
            "🔋 5. Degradation & Latency",
        ])
        with t1:
            _render_panel_1()
        with t2:
            _render_panel_2()
        with t3:
            _render_panel_3()
        with t4:
            _render_panel_4()
        with t5:
            _render_panel_5()


# =============================================================================
# 6. MODULAR INSTALLER (`app/dashboard.py`, `src/gbflex/dashboard/`, `tests/`)
# =============================================================================

_STAGE7_MODULAR_FILES: Dict[str, str] = {
    "app/dashboard.py": '''\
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
''',
    "src/gbflex/dashboard/__init__.py": '''\
"""Stage 7 interactive dashboard data loaders, figure builders & what-if studio."""

from gbflex.dashboard.data_loader import (
    PolicyToggleConfig,
    RunMetadata,
    apply_policy_toggles,
    discover_mc_runs,
    discover_yaml_configs,
    load_mc_run_for_dashboard,
    query_run_episodes,
)
from gbflex.dashboard.figures import (
    PlotSpec,
    build_panel1_revenue_stack_figure,
    build_panel2_dispatch_replay_figure,
    build_panel3_risk_return_frontier_figure,
    build_panel3_tail_risk_distribution_figure,
    build_panel4_bess_bankability_figure,
    build_panel4_electrolyser_lcoh_figure,
    build_panel4_h2mn_ldes_payoff_figure,
    build_panel4_policy_delta_figure,
    build_panel5_degradation_and_latency_figure,
    build_sample_window_warning,
    build_scorecard_csv,
    build_shareable_html_report,
)
from gbflex.dashboard.what_if import (
    WhatIfRequest,
    WhatIfResult,
    compare_policy_what_if,
    run_interactive_what_if,
)

__all__ = [
    "PlotSpec",
    "PolicyToggleConfig",
    "RunMetadata",
    "WhatIfRequest",
    "WhatIfResult",
    "apply_policy_toggles",
    "build_panel1_revenue_stack_figure",
    "build_panel2_dispatch_replay_figure",
    "build_panel3_risk_return_frontier_figure",
    "build_panel3_tail_risk_distribution_figure",
    "build_panel4_bess_bankability_figure",
    "build_panel4_electrolyser_lcoh_figure",
    "build_panel4_h2mn_ldes_payoff_figure",
    "build_panel4_policy_delta_figure",
    "build_panel5_degradation_and_latency_figure",
    "build_sample_window_warning",
    "build_scorecard_csv",
    "build_shareable_html_report",
    "compare_policy_what_if",
    "discover_mc_runs",
    "discover_yaml_configs",
    "load_mc_run_for_dashboard",
    "query_run_episodes",
    "run_interactive_what_if",
]
''',
    "src/gbflex/dashboard/data_loader.py": '''\
"""YAML config discovery & DuckDB/Pandas loader for Stage 5 persisted runs."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    PolicyToggleConfig,
    RunMetadata,
    apply_policy_toggles,
    discover_mc_runs,
    discover_yaml_configs,
    infer_asset_type,
    load_mc_run_for_dashboard,
    query_run_episodes,
)

__all__ = [
    "PolicyToggleConfig",
    "RunMetadata",
    "apply_policy_toggles",
    "discover_mc_runs",
    "discover_yaml_configs",
    "infer_asset_type",
    "load_mc_run_for_dashboard",
    "query_run_episodes",
]
''',
    "src/gbflex/dashboard/figures.py": '''\
"""Interactive 5-panel Plotly figure builders (with CI-safe PlotSpec fallback)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    PlotSpec,
    build_panel1_revenue_stack_figure,
    build_panel2_dispatch_replay_figure,
    build_panel3_risk_return_frontier_figure,
    build_panel3_tail_risk_distribution_figure,
    build_panel4_bess_bankability_figure,
    build_panel4_electrolyser_lcoh_figure,
    build_panel4_h2mn_ldes_payoff_figure,
    build_panel4_policy_delta_figure,
    build_panel5_degradation_and_latency_figure,
    build_sample_window_warning,
    build_scorecard_csv,
    build_shareable_html_report,
)

__all__ = [
    "PlotSpec",
    "build_panel1_revenue_stack_figure",
    "build_panel2_dispatch_replay_figure",
    "build_panel3_risk_return_frontier_figure",
    "build_panel3_tail_risk_distribution_figure",
    "build_panel4_bess_bankability_figure",
    "build_panel4_electrolyser_lcoh_figure",
    "build_panel4_h2mn_ldes_payoff_figure",
    "build_panel4_policy_delta_figure",
    "build_panel5_degradation_and_latency_figure",
    "build_sample_window_warning",
    "build_scorecard_csv",
    "build_shareable_html_report",
]
''',
    "src/gbflex/dashboard/what_if.py": '''\
"""Fast interactive 7-day CRN policy what-if simulation studio."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    WhatIfRequest,
    WhatIfResult,
    compare_policy_what_if,
    run_interactive_what_if,
)

__all__ = [
    "WhatIfRequest",
    "WhatIfResult",
    "compare_policy_what_if",
    "run_interactive_what_if",
]
''',
    "tests/test_stage7_dashboard.py": '''\
"""Offline-safe Stage 7 pytest suite (DuckDB/Parquet loaders, 5-panel Plotly builders, What-If)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage7_dashboard import (
    test_apply_policy_toggles_preserves_gb_regulatory_rules,
    test_discover_and_load_persisted_mc_runs_duckdb_and_fallback,
    test_discover_and_load_yaml_configs,
    test_panel1_revenue_stack_figure_builder,
    test_panel2_dispatch_replay_figure_builder,
    test_panel3_tail_risk_and_frontier_figure_builders,
    test_panel4_financial_bankability_figure_builders_all_assets,
    test_audit_remediation_capture_nan_stage6_guard_truncation_and_electrolyser_imbalance,
    test_panel5_degradation_and_latency_figure_builders,
    test_realistic_irr_calibration_cvar_zero_violations_and_directional_eac,
    test_shareable_html_report_and_csv_export,
    test_what_if_runner_bess_policy_toggles_and_causality,
    test_what_if_runner_electrolyser_bics_cliff_and_h2mn_ldes,
)
''',
}


def install_stage7_modules(root_dir: Path, overwrite: bool = True) -> None:
    """Install `app/dashboard.py`, `src/gbflex/dashboard/`, and Stage 7 pytest suite."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 7 dashboard modules into: {root_dir}")
    for rel_path, content in _STAGE7_MODULAR_FILES.items():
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
        if "load_mc_run_for_dashboard" not in txt:
            addition = (
                "\nfrom gbflex.dashboard.data_loader import (\n"
                "    PolicyToggleConfig, apply_policy_toggles, discover_mc_runs,\n"
                "    discover_yaml_configs, load_mc_run_for_dashboard,\n"
                ")\n"
                "from gbflex.dashboard.what_if import (\n"
                "    WhatIfRequest, WhatIfResult, compare_policy_what_if, run_interactive_what_if,\n"
                ")\n"
                "__all__ = list(__all__) + [\n"
                "    'PolicyToggleConfig', 'WhatIfRequest', 'WhatIfResult', 'apply_policy_toggles',\n"
                "    'compare_policy_what_if', 'discover_mc_runs', 'discover_yaml_configs',\n"
                "    'load_mc_run_for_dashboard', 'run_interactive_what_if',\n"
                "]\n"
            )
            init_file.write_text(txt + addition, encoding="utf-8")
            print("  [PATCH] src/gbflex/__init__.py (exported Stage 7 dashboard API)")
    print("Done. Run `pytest -v` to verify all 77 tests, or `streamlit run app/dashboard.py`!")


# =============================================================================
# 7. COMPREHENSIVE OFFLINE VERIFICATION SUITE (10 PYTEST-READY UNIT TESTS)
# =============================================================================


def test_discover_and_load_yaml_configs() -> None:
    """Verify YAML discovery loads configs from `configs/` and falls back safely when empty."""
    # 1. Real repo configs/ (or fallback if run outside root)
    bundle = discover_yaml_configs(Path("configs"))
    assert len(bundle["assets"]) >= 4
    assert len(bundle["locations"]) >= 5
    asset_types = {infer_asset_type(v) for v in bundle["assets"].values()}
    assert {"bess", "electrolyser", "h2mn_flow"}.issubset(asset_types)

    # 2. Empty directory gracefully returns built-in defaults without crashing
    with tempfile.TemporaryDirectory() as tmp_dir:
        empty_b = discover_yaml_configs(Path(tmp_dir))
        assert "bess_lfp_50mw_2h" in empty_b["assets"]
        assert "scotland_south_b6" in empty_b["locations"]


def test_apply_policy_toggles_preserves_gb_regulatory_rules() -> None:
    """Verify live GB policy toggles enforce transmission DUoS == 0 and valid bounds."""
    base = PRESET_LOCATIONS["scotland_north_b4"]

    # Distribution toggle applies positive DUoS + P462 + SBC 3A + custom skip rate
    loc_dist = apply_policy_toggles(
        base,
        PolicyToggleConfig(
            sbc_regime="3A",
            p462_active=True,
            bics_eii_exempt=False,
            connection_voltage="distribution",
            base_bm_skip_rate=0.25,
            duos_import_gbp_per_mwh=9.5,
        ),
    )
    assert loc_dist.sbc_regime == SBCRegime.OPT_3A
    assert loc_dist.p462_active is True
    assert loc_dist.bics_eii_exempt is False
    assert loc_dist.connection_voltage == "distribution"
    assert abs(loc_dist.duos_import_gbp_per_mwh - 9.5) < 1e-9
    assert abs(loc_dist.base_bm_skip_rate - 0.25) < 1e-9

    # Transmission toggle strictly zeroes out DUoS even if slider value > 0
    loc_tx = apply_policy_toggles(
        base,
        PolicyToggleConfig(connection_voltage="transmission", duos_import_gbp_per_mwh=12.0),
    )
    assert loc_tx.connection_voltage == "transmission"
    assert loc_tx.duos_import_gbp_per_mwh == 0.0


def test_discover_and_load_persisted_mc_runs_duckdb_and_fallback() -> None:
    """
    Verify Stage 5 `results/<run_id>/` discovery, DuckDB SQL pushdown filtering
    on `episodes.parquet` (or CSV fallback in minimal CI), and complete bundle loading.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        assert discover_mc_runs(tmp) == []

        loc = PRESET_LOCATIONS["south_wales_z21"]
        specs = [
            StrategySpec("skip_aware_mpc", "4. Skip-Aware", horizon_steps=24, alpha_bm_acc=0.53, node_limit=1500),
            StrategySpec("heuristic", "1. Heuristic", horizon_steps=24, alpha_bm_acc=0.0),
        ]
        _, saved_dir = CRNMonteCarloRunner(max_workers=1, base_seed=702, output_root=tmp).run_sweep(
            "bess", BESSConfig(), loc, n_years=2, days_per_year=1,
            strategy_specs=specs, run_id="stage7_test_mc_run", save_results=True, capture_dispatch=True,
        )
        assert saved_dir is not None

        runs = discover_mc_runs(tmp)
        assert len(runs) == 1
        assert runs[0].run_id == "stage7_test_mc_run"
        assert runs[0].n_years == 2

        bundle = load_mc_run_for_dashboard(saved_dir)
        assert bundle["run_id"] == "stage7_test_mc_run"
        assert len(bundle["scorecards"]) == 2
        assert len(bundle["episodes"]) == 4

        # Filtered DuckDB/fallback query returns strictly the requested strategy
        filt_eps, engine = query_run_episodes(saved_dir, strategy_ids=["heuristic"])
        assert len(filt_eps) == 2
        assert all(r["strategy_id"] == "heuristic" for r in filt_eps)
        if HAS_DUCKDB and HAS_PANDAS and HAS_PYARROW:
            assert engine == "duckdb_parquet"
            assert len(bundle["dispatch_sample"]) == 48


def test_panel1_revenue_stack_figure_builder() -> None:
    """Verify Panel 1 builds valid stacked bar + Net Profit diamond traces & handles empty input."""
    sample_sc = [
        {
            "strategy_id": "skip_aware_mpc", "strategy_label": "4. Skip-Aware MPC", "asset_type": "bess",
            "wh_mean_k_mw_yr": 48.0, "bm_mean_k_mw_yr": 32.0, "eac_mean_k_mw_yr": 22.0,
            "imb_mean_k_mw_yr": 0.0, "levies_mean_k_mw_yr": -2.0, "deg_mean_k_mw_yr": -14.0,
            "net_mean_k_mw_yr": 86.0, "capture_ratio_mean_pct": 78.5,
        },
        {
            "strategy_id": "heuristic", "strategy_label": "1. Heuristic", "asset_type": "bess",
            "wh_mean_k_mw_yr": 25.0, "bm_mean_k_mw_yr": 0.0, "eac_mean_k_mw_yr": 18.0,
            "imb_mean_k_mw_yr": 0.0, "levies_mean_k_mw_yr": -1.5, "deg_mean_k_mw_yr": -8.0,
            "net_mean_k_mw_yr": 33.5, "capture_ratio_mean_pct": 30.6,
        },
    ]
    fig = build_panel1_revenue_stack_figure(sample_sc)
    d = _to_figure_dict(fig)
    assert len(d["data"]) >= 5
    names = [tr.get("name") for tr in d["data"]]
    assert "Net Profit (£k/MW/yr)" in names
    assert "Wholesale Arbitrage / Power" in names

    # Empty input returns graceful empty figure without error
    empty_d = _to_figure_dict(build_panel1_revenue_stack_figure([]))
    assert len(empty_d["data"]) == 0


def test_panel2_dispatch_replay_figure_builder() -> None:
    """Verify Panel 2 builds synchronized 3-row traces including BM skips, constraint shading & LCHS line."""
    rows = [
        {
            "t": i, "timestamp_utc": f"2026-10-18T{i // 2:02d}:{(i % 2) * 30:02d}",
            "da_price": 40.0 + 10.0 * math.sin(i * 0.4),
            "bm_offer_price": 80.0, "bm_bid_price": -30.0 if i < 6 else 20.0,
            "grid_ci_g_per_kwh": 30.0 if i < 6 else 95.0,
            "boundary_constrained": i < 6,
            "p_net_metered": -20.0 if i < 6 else 25.0,
            "soc_or_tank": 0.25 + 0.04 * i,
            "bm_skipped": (i == 3),
            "net_profit_gbp": 120.0 * (i + 1),
        }
        for i in range(12)
    ]
    fig_bess = build_panel2_dispatch_replay_figure(rows, asset_type="bess")
    d_b = _to_figure_dict(fig_bess)
    names_b = [tr.get("name") for tr in d_b["data"]]
    assert "DA Wholesale (£/MWh)" in names_b
    assert "Realized BM Skip" in names_b
    assert "Battery SoC (%)" in names_b

    fig_el = build_panel2_dispatch_replay_figure(rows, asset_type="electrolyser")
    d_e = _to_figure_dict(fig_el)
    names_e = [tr.get("name") for tr in d_e["data"]]
    assert "LCHS v4 Limit (43.6 g/kWh)" in names_e
    assert "H2 Buffer Tank (%)" in names_e


def test_panel3_tail_risk_and_frontier_figure_builders() -> None:
    """Verify Panel 3A (box + P10/CVaR-5%) and Panel 3B (Risk-Return Frontier) builders."""
    scorecards = [
        {"strategy_id": "s1", "strategy_label": "4. Skip-Aware", "net_mean_k_mw_yr": 92.0, "net_cvar5_k_mw_yr": 70.0, "capture_ratio_mean_pct": 80.0, "median_solve_ms": 14.0},
        {"strategy_id": "s2", "strategy_label": "1. Heuristic", "net_mean_k_mw_yr": 44.0, "net_cvar5_k_mw_yr": 32.0, "capture_ratio_mean_pct": 38.0, "median_solve_ms": 0.1},
    ]
    episodes = [
        {"strategy_id": "s1", "ann_net_profit_k_mw_yr": v} for v in (68.0, 88.0, 95.0, 117.0)
    ] + [
        {"strategy_id": "s2", "ann_net_profit_k_mw_yr": v} for v in (30.0, 42.0, 47.0, 57.0)
    ]
    d3a = _to_figure_dict(build_panel3_tail_risk_distribution_figure(episodes, scorecards))
    names3a = [tr.get("name") for tr in d3a["data"]]
    assert "P10 Downside" in names3a
    assert "CVaR-5% (Expected Shortfall)" in names3a

    d3b = _to_figure_dict(build_panel3_risk_return_frontier_figure(scorecards))
    assert len(d3b["data"]) == 2


def test_panel4_financial_bankability_figure_builders_all_assets() -> None:
    """Verify Panel 4 figure builders for all 3 technologies (BESS, Electrolyser LCOH, H2-Mn LDES)."""
    # 1. BESS Bankability
    bess_ov = evaluate_bess_financials([95_000.0, 105_000.0], BESSConfig(), PRESET_LOCATIONS["south_wales_z21"])
    d_bess = _to_figure_dict(
        build_panel4_bess_bankability_figure(
            {"skip_aware_mpc": bess_ov},
            [{"strategy_id": "skip_aware_mpc", "strategy_label": "4. Skip-Aware", "net_p50_k_mw_yr": 100.0}],
        )
    )
    assert any(tr.get("name") == "15y Real IRR (%)" for tr in d_bess["data"])

    # 2. Electrolyser LCOH vs HAR1 Strike
    el_ov = evaluate_electrolyser_financials([1_200_000.0], [1_200_000.0], [1_900_000.0], [320_000.0], ElectrolyserConfig())
    d_el = _to_figure_dict(build_panel4_electrolyser_lcoh_figure({"BICS Exempt": el_ov}, lcha_strike_gbp_per_kg=9.49))
    assert any("HAR1 LCHA Strike" in str(tr.get("name")) for tr in d_el["data"])

    # 3. H2-Mn Ofgem LDES Window 2 Cap-and-Floor Payoff Curve
    fl_cfg = H2MnFlowConfig()
    fl_ov = evaluate_ldes_financials([55_000.0, 120_000.0, 210_000.0], fl_cfg)
    d_fl = _to_figure_dict(build_panel4_h2mn_ldes_payoff_figure(fl_cfg, ldes_overlay=fl_ov))
    assert len(d_fl["data"]) == 3
    assert any("LDES Settled" in str(tr.get("name")) for tr in d_fl["data"])


def test_panel5_degradation_and_latency_figure_builders() -> None:
    """Verify Panel 5 Rainflow fade / EFC / solver latency Pareto builder."""
    sc = [
        {"strategy_id": "s1", "strategy_label": "4. Skip-Aware", "rainflow_fade_mean_pct_yr": 2.4, "efc_per_day_mean": 1.35, "median_solve_ms": 18.0, "capture_ratio_mean_pct": 81.0},
        {"strategy_id": "s2", "strategy_label": "6. Hybrid SDP", "rainflow_fade_mean_pct_yr": 2.2, "efc_per_day_mean": 1.28, "median_solve_ms": 9.5, "capture_ratio_mean_pct": 80.5},
        {"strategy_id": "s3", "strategy_label": "1. Heuristic", "rainflow_fade_mean_pct_yr": 1.1, "efc_per_day_mean": 0.65, "median_solve_ms": 0.1, "capture_ratio_mean_pct": 39.0},
    ]
    d5 = _to_figure_dict(build_panel5_degradation_and_latency_figure(sc, bess_cfg=BESSConfig()))
    names5 = [tr.get("name") for tr in d5["data"]]
    assert "Rainflow Fade (%/yr)" in names5
    assert "Daily Cycles (EFC/day)" in names5
    assert "Latency vs Capture" in names5


def test_what_if_runner_bess_policy_toggles_and_causality() -> None:
    """
    Verify interactive BESS what-if engine:
      - Runs paired Baseline vs. Policy toggles cleanly with 0 physics violations & £0.0 imbalance.
      - Builds Panel 4B Policy Delta figure cleanly.
      - Preserves strict zero-lookahead causality (bit-identical action at tau under future scramble).
    """
    cfg = BESSConfig()
    base_loc = PRESET_LOCATIONS["scotland_south_b6"]
    toggles = PolicyToggleConfig(
        sbc_regime="3AA",
        p462_active=True,
        connection_voltage="distribution",
        base_bm_skip_rate=0.25,
        duos_import_gbp_per_mwh=8.0,
    )
    cmp_res = compare_policy_what_if(
        asset_cfg=cfg,
        base_location=base_loc,
        policy_toggles=toggles,
        n_days=2,
        seed=709,
        bess_strategies=("skip_aware_mpc", "heuristic"),
    )
    pol_res: WhatIfResult = cmp_res["policy"]
    assert pol_res.n_steps == 96
    assert all(r["total_physics_violations"] == 0 for r in pol_res.scorecards)
    assert all(abs(r["imb_mean_k_mw_yr"]) < 1e-4 for r in pol_res.scorecards)
    # Distribution toggle activates positive Triad EET credit in Panel 4 overlay
    assert pol_res.financial_overlays["skip_aware_mpc"]["eet_triad_rev_gbp_per_mw_yr"] > 9_000.0
    assert cmp_res["baseline"].financial_overlays["skip_aware_mpc"]["eet_triad_rev_gbp_per_mw_yr"] == 0.0

    # Verify Baseline caching reuse & identical-policy zero-cost fast path
    same_toggles = PolicyToggleConfig(
        sbc_regime=base_loc.sbc_regime.value,
        p462_active=base_loc.p462_active,
        bics_eii_exempt=base_loc.bics_eii_exempt,
        connection_voltage=base_loc.connection_voltage,
        base_bm_skip_rate=base_loc.base_bm_skip_rate,
        duos_import_gbp_per_mwh=base_loc.duos_import_gbp_per_mwh,
    )
    cmp_reused = compare_policy_what_if(
        asset_cfg=cfg,
        base_location=base_loc,
        policy_toggles=same_toggles,
        n_days=2,
        seed=709,
        bess_strategies=("skip_aware_mpc", "heuristic"),
        baseline_override=cmp_res["baseline"],
    )
    assert cmp_reused["policy"].elapsed_s == 0.0
    assert abs(cmp_reused["deltas"]["net_profit_delta_k_mw_yr"]) < 1e-12

    # Policy Delta figure renders cleanly
    d_delta = _to_figure_dict(build_panel4_policy_delta_figure(cmp_res))
    assert len(d_delta["data"]) == 2

    # Strict zero-lookahead causality verification on what-if strategy at tau=20
    sc_a = GBScenarioGenerator(base_loc, seed=709).generate(n_days=2)
    tau = 20
    n_fut = sc_a.n_steps - tau - 1
    rng = np.random.default_rng(799)
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-150.0, 2000.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(50.0, 2500.0, size=n_fut)
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    st = LiIonBESS(cfg).get_state()
    s1, _, _ = _build_bess_what_if_strategy("skip_aware_mpc", cfg, base_loc, seed=709)
    s2, _, _ = _build_bess_what_if_strategy("skip_aware_mpc", cfg, base_loc, seed=709)
    assert s1.act(st, CausalMarketView(sc_a, tau=tau, oracle=False)) == s2.act(
        st, CausalMarketView(sc_b, tau=tau, oracle=False)
    )


def test_what_if_runner_electrolyser_bics_cliff_and_h2mn_ldes() -> None:
    """
    Verify interactive what-if comparisons for:
      1. 20 MW PEM Electrolyser toggling BICS/EII exemption ON -> OFF (quantifying
         the massive UK final-demand levy cliff in LCOH £/kg).
      2. 12h H2-Mn Flow Battery verifying Ofgem LDES Window 2 Cap-and-Floor floor
         protection and 0 physics violations.
    """
    # 1. Electrolyser BICS/EII Levy Cliff
    loc_b4 = PRESET_LOCATIONS["scotland_north_b4"]
    el_cmp = compare_policy_what_if(
        asset_cfg=ElectrolyserConfig(),
        base_location=loc_b4,
        policy_toggles=PolicyToggleConfig(sbc_regime="3AA", bics_eii_exempt=False),
        n_days=2,
        seed=710,
    )
    assert el_cmp["baseline"].scorecards[0]["total_physics_violations"] == 0
    assert el_cmp["policy"].scorecards[0]["total_physics_violations"] == 0
    # Gross levies (£61/MWh vs £3.20/MWh) must raise LCOH substantially (> £2.00/kg)
    assert el_cmp["deltas"]["lcoh_delta_gbp_per_kg"] > 2.0

    # 2. H2-Mn 12h Flow Battery + Ofgem LDES Window 2
    fl_cfg = H2MnFlowConfig()
    fl_res = run_interactive_what_if(
        WhatIfRequest(asset_cfg=fl_cfg, location_cfg=loc_b4, n_days=2, seed=710),
        label="H2-Mn 2d Check",
    )
    assert fl_res.scorecards[0]["total_physics_violations"] == 0
    assert abs(fl_res.scorecards[0]["imb_mean_k_mw_yr"]) < 1e-4
    assert fl_res.scorecards[0]["ldes_settled_p50_k_mw_yr"] >= fl_cfg.ldes_floor_gbp_per_mw_yr / 1000.0 - 1e-6


def test_shareable_html_report_and_csv_export() -> None:
    """Verify all-in-one HTML report & CSV export work offline with all 5 panels and print CSS."""
    sc = [
        {
            "strategy_id": "skip_aware_mpc",
            "strategy_label": "4. Skip-Aware MPC & Co <Test>",
            "asset_type": "bess",
            "net_mean_k_mw_yr": 91.5,
            "net_p50_k_mw_yr": 91.5,
            "capture_ratio_mean_pct": 81.2,
            "wh_mean_k_mw_yr": 50.0,
            "bm_mean_k_mw_yr": 30.0,
            "eac_mean_k_mw_yr": 22.0,
            "levies_mean_k_mw_yr": -1.5,
            "deg_mean_k_mw_yr": -9.0,
            "efc_per_day_mean": 1.25,
            "rainflow_fade_mean_pct_yr": 2.3,
            "irr_real_p50_pct": 14.2,
            "median_solve_ms": 11.4,
            "total_physics_violations": 0,
        }
    ]
    figs = [
        ("Panel 1: Revenue Stack", build_panel1_revenue_stack_figure(sc)),
        ("Panel 5: Degradation & Latency", build_panel5_degradation_and_latency_figure(sc)),
    ]
    html_out = build_shareable_html_report(
        title="GB Flex Shareable Report <B6>",
        subtitle="7-Day CRN Comparison",
        asset_type="bess",
        scorecards=sc,
        figures=figs,
        primary_sc=sc[0],
        deltas={"net_profit_delta_k_mw_yr": 8.4, "irr_delta_pp": 1.15},
        metadata={"Location": "South Scotland (B6)"},
        include_plotlyjs="cdn",
    )
    assert "<!DOCTYPE html>" in html_out
    assert "@media print" in html_out
    assert "window.print()" in html_out
    assert "Panel 1: Revenue Stack" in html_out
    assert "Panel 5: Degradation &amp; Latency" in html_out
    assert "GB Flex Shareable Report &lt;B6&gt;" in html_out
    assert "£91.5k / MW / yr" in html_out
    assert "+£8.40k/MW/yr" in html_out
    assert "+1.15 pp" in html_out

    csv_out = build_scorecard_csv(sc)
    parsed_rows = list(csv.DictReader(io.StringIO(csv_out)))
    assert len(parsed_rows) == 1
    assert parsed_rows[0]["strategy_id"] == "skip_aware_mpc"
    assert abs(float(parsed_rows[0]["net_mean_k_mw_yr"]) - 91.5) < 1e-9


def test_realistic_irr_calibration_cvar_zero_violations_and_directional_eac() -> None:
    """
    Verify all 4 audit fixes together:
      1. Two-Stage CVaR MPC achieves 0 physics violations even under multi-step caching (`reopt_every_steps=8`).
      2. Directional EAC frequency draw never exceeds inverter rating when charging with `r_high == 0`.
      3. Realistic 2026 GB commercial calibration (EAC saturation + depth cap + RTM fee + all-in CAPEX/FOM)
         monotonically lowers BESS 15y real IRR and renders the RTM Optimizer Fee bar in Panel 4.
      4. Scorecards sort into canonical Strategy Ladder order regardless of input order.
    """
    # 1. Directional EAC frequency response check
    bess_100 = LiIonBESS(BESSConfig(p_max_mw=100.0, e_max_mwh=400.0, p_aux_mw=0.50))
    from gb_flex_sim import AssetAction

    phys = bess_100.step_physics(
        p_ch_target=100.0,
        p_dis_target=0.0,
        eac_action=AssetAction(r_dcl=100.0, r_dch=0.0),
        freq_draw_pu=-0.02,  # High-frequency surge with r_dch == 0 -> must add 0 extra import
    )
    assert abs(phys["freq_mwh"]) < 1e-12
    assert phys["p_net_metered"] >= -100.500001

    # 2. CVaR multi-step caching -> 0 violations + canonical ordering
    loc = PRESET_LOCATIONS["southern_nursling"]
    cfg_4h = BESSConfig(name="bess_lfp_100mw_4h", p_max_mw=100.0, e_max_mwh=400.0, p_aux_mw=0.50)
    strats = ("heuristic", "cvar_mpc", "skip_aware_mpc") if HAS_STAGE6 else ("heuristic", "skip_aware_mpc")
    res_raw = run_interactive_what_if(
        WhatIfRequest(
            asset_cfg=cfg_4h,
            location_cfg=loc,
            n_days=2,
            seed=712,
            bess_strategies=strats,
            reopt_every_steps=8,
            fast_mode=True,
        )
    )
    assert all(r["total_physics_violations"] == 0 for r in res_raw.scorecards)
    # Canonical ladder ordering puts cvar_mpc / skip_aware_mpc strictly before heuristic
    ids_out = [r["strategy_id"] for r in res_raw.scorecards]
    assert ids_out[-1] == "heuristic"

    # 3. Realistic 2026 GB calibration lowers IRR & includes RTM fee bar in Panel 4
    cfg_4h_real = dataclasses.replace(cfg_4h, capex_power_gbp_per_kw=280.0, capex_energy_gbp_per_kwh=160.0)
    fin_real = BESSFinancialConfig(fixed_om_gbp_per_mw_yr=18_000.0, rtm_optimizer_fee_pct=8.0)
    res_real = run_interactive_what_if(
        WhatIfRequest(
            asset_cfg=cfg_4h_real,
            location_cfg=loc,
            n_days=2,
            seed=712,
            bess_strategies=("skip_aware_mpc",),
            fast_mode=True,
            eac_price_scale=0.40,
            eac_unit_cap_mw=25.0,
            bess_fin_cfg=fin_real,
        )
    )
    sc_raw = next(r for r in res_raw.scorecards if r["strategy_id"] == "skip_aware_mpc")
    sc_real = res_real.scorecards[0]
    assert sc_real["eac_mean_k_mw_yr"] < sc_raw["eac_mean_k_mw_yr"]
    assert sc_real["irr_real_p50_pct"] < sc_raw["irr_real_p50_pct"]
    d4 = _to_figure_dict(build_panel4_bess_bankability_figure(res_real.financial_overlays, res_real.scorecards))
    assert any(tr.get("name") == "RTM Optimizer Fee" for tr in d4["data"])


def test_audit_remediation_capture_nan_stage6_guard_truncation_and_electrolyser_imbalance() -> None:
    """
    Regression test covering the repository audit fixes:
      1. Loss-making runs report NaN capture ratio (never 1e-6 clamped explosion) & render cleanly.
      2. Explicit RuntimeError when Stage 6 strategies are requested with HAS_STAGE6=False.
      3. Panel 2 flags truncated constraint shading in layout.meta & subplot title when > 60 bands.
      4. Sample window warning triggers on short/single-episode runs and appears in HTML report.
      5. CM delivery cohort lookup (2029/30 £27.10 vs 2027/28 £65.00), HHV £9.49/kg strike,
         unified EAC fallback defaults, CVaR cached BM netting, and Electrolyser FPN imbalance.
    """
    # 1. Loss-making BESS run -> capture_ratio_mean_pct is NaN (not inverted/exploded)
    cfg = BESSConfig()
    loc_loss = dataclasses.replace(PRESET_LOCATIONS["scotland_north_b4"], wider_gen_tnuos_gbp_per_mw_yr=500_000.0)
    res_loss = run_interactive_what_if(
        WhatIfRequest(
            asset_cfg=cfg,
            location_cfg=loc_loss,
            n_days=2,
            seed=713,
            bess_strategies=("heuristic",),
            eac_price_scale=0.0,
        )
    )
    assert res_loss.scorecards[0]["net_mean_k_mw_yr"] < 0.0
    assert math.isnan(res_loss.scorecards[0]["capture_ratio_mean_pct"])
    d1 = _to_figure_dict(build_panel1_revenue_stack_figure(res_loss.scorecards))
    assert any("N/A" in str(t) for tr in d1["data"] for t in (tr.get("text") or []))
    _to_figure_dict(build_panel3_risk_return_frontier_figure(res_loss.scorecards))
    _to_figure_dict(build_panel5_degradation_and_latency_figure(res_loss.scorecards))

    # 2. Explicit RuntimeError when HAS_STAGE6 is toggled False
    global HAS_STAGE6
    orig_s6 = HAS_STAGE6
    try:
        HAS_STAGE6 = False
        try:
            _build_bess_what_if_strategy("cvar_mpc", cfg, PRESET_LOCATIONS["south_wales_z21"])
            raise AssertionError("Expected RuntimeError when HAS_STAGE6=False")
        except RuntimeError as exc:
            assert "stage6_advanced_strategies.py" in str(exc)
    finally:
        HAS_STAGE6 = orig_s6

    # 3. Panel 2 shape truncation notice (> 60 alternating constraint bands)
    alt_rows = [
        {
            "t": i,
            "timestamp_utc": f"2026-10-{18 + i // 48:02d}T{(i % 48) // 2:02d}:{(i % 2) * 30:02d}",
            "da_price": 50.0,
            "bm_offer_price": 80.0,
            "bm_bid_price": 20.0,
            "grid_ci_g_per_kwh": 40.0,
            "boundary_constrained": (i % 2 == 0),
            "p_net_metered": 0.0,
            "soc_or_tank": 0.5,
            "bm_skipped": False,
            "net_profit_gbp": 0.0,
        }
        for i in range(130)  # 65 distinct constrained single-SP bands -> 5 truncated
    ]
    d2 = _to_figure_dict(build_panel2_dispatch_replay_figure(alt_rows, asset_type="bess"))
    assert d2["layout"]["meta"]["shapes_truncated"] == 5

    # 4. Short-window warning & HTML banner
    warn_7d = build_sample_window_warning(n_years=1, n_days=7)
    assert warn_7d is not None and "52.1x" in warn_7d
    assert build_sample_window_warning(n_years=10, n_days=365) is None
    html_warn = build_shareable_html_report(
        "Warn Check", "7d", "bess", res_loss.scorecards, [], primary_sc=res_loss.scorecards[0], sample_warning=warn_7d
    )
    assert "Sample Window Caution" in html_warn and "52.1x" in html_warn

    # 5. CM cohort prices, HAR1 HHV strike, unified EAC defaults, CVaR BM netting & Electrolyser FPN imbalance
    assert abs(BESSFinancialConfig(cm_delivery_cohort="2029/30").resolved_cm_clearing_price() - 27.10) < 1e-9
    assert abs(BESSFinancialConfig(cm_delivery_cohort="2027/28").resolved_cm_clearing_price() - 65.00) < 1e-9
    assert abs(ElectrolyserConfig().lcha_strike_gbp_per_kg - 9.49) < 1e-9
    assert ElectrolyserConfig().lcha_strike_basis == "HHV"

    from gb_flex_sim import AssetAction, DEFAULT_EAC_CLEARING_PRICES, GBMarketEnv
    from stage2_data_pipeline import GBDataLakeBuilder

    assert GBDataLakeBuilder.DEFAULT_EAC_PRICES == DEFAULT_EAC_CLEARING_PRICES

    # Electrolyser forced from ON -> HOT_STANDBY by LCHS v4 ceiling incurs real SIP imbalance
    loc_el = PRESET_LOCATIONS["south_wales_z21"]
    sc_el = GBScenarioGenerator(loc_el, seed=713).generate(n_days=1)
    sc_el.grid_ci_g_per_kwh[0] = 200.0  # Exceeds 43.6 g/kWh -> forces HOT_STANDBY despite ON FPN
    sc_el.boundary_constrained[0] = False
    sc_el.sip_price[0] = 40.0
    env_el = GBMarketEnv(ElectrolyserAsset(ElectrolyserConfig()), loc_el, sc_el, realize_bm_skips=False)
    env_el.reset()
    _, _, _, rec_el = env_el.step(AssetAction(elec_mode=2, elec_power_mw=15.0))
    assert abs(rec_el.imbalance_gbp) > 100.0

    # CVaR cached step (idx > 0) nets p_off_mean and p_bid_mean so min(p_bid_bm, p_off_bm) == 0
    if HAS_STAGE6 and TwoStageStochasticCVaRStrategy is not None:
        cvar = TwoStageStochasticCVaRStrategy(cfg, horizon_steps=8, n_scenarios=3, reopt_every_steps=4, seed=713)
        cvar._plan_cache = {
            "action0": AssetAction(),
            "p_ch_mean": np.array([0.0, 10.0]),
            "p_dis_mean": np.array([0.0, 15.0]),
            "p_bid_mean": np.array([0.0, 20.0]),
            "p_off_mean": np.array([0.0, 35.0]),
        }
        cvar._plan_age = 1
        sc_c = GBScenarioGenerator(loc_el, seed=713).generate(n_days=1)
        cvar._last_efa_block_id = int(sc_c.efa_block_id[1])
        cvar._active_efa_eac = AssetAction()
        act_cached = cvar.act(LiIonBESS(cfg).get_state(), CausalMarketView(sc_c, tau=1, oracle=False))
        assert min(act_cached.p_bid_bm, act_cached.p_off_bm) == 0.0
        assert abs(act_cached.p_off_bm - 15.0) < 1e-6


def run_all_stage7_tests() -> None:
    """Execute all 13 offline-safe Stage 7 dashboard unit tests."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. YAML Config Discovery (`configs/assets` & `configs/locations`)", test_discover_and_load_yaml_configs),
        ("2. Live GB Policy Toggles & Regulatory Invariants", test_apply_policy_toggles_preserves_gb_regulatory_rules),
        ("3. Stage 5 Run Discovery & DuckDB/Parquet Pushdown Loader", test_discover_and_load_persisted_mc_runs_duckdb_and_fallback),
        ("4. Panel 1 Builder: Multi-Market Revenue Stack & Capture Scorecard", test_panel1_revenue_stack_figure_builder),
        ("5. Panel 2 Builder: Synchronized Half-Hourly Dispatch Replay", test_panel2_dispatch_replay_figure_builder),
        ("6. Panel 3 Builders: Tail Risk (P10/CVaR-5%) & Risk-Return Frontier", test_panel3_tail_risk_and_frontier_figure_builders),
        ("7. Panel 4 Builders: BESS IRR, Electrolyser LCOH & H2-Mn LDES Curve", test_panel4_financial_bankability_figure_builders_all_assets),
        ("8. Panel 5 Builder: Rainflow Degradation & Solver Latency Pareto", test_panel5_degradation_and_latency_figure_builders),
        ("9. Interactive BESS What-If Policy Toggles & Strict Causality", test_what_if_runner_bess_policy_toggles_and_causality),
        ("10. Interactive Electrolyser BICS Levy Cliff & H2-Mn LDES What-If", test_what_if_runner_electrolyser_bics_cliff_and_h2mn_ldes),
        ("11. Shareable All-5-Panel HTML Report & Scorecard CSV Export", test_shareable_html_report_and_csv_export),
        ("12. Realistic IRR Calibration, CVaR 0-Violations & Directional EAC", test_realistic_irr_calibration_cvar_zero_violations_and_directional_eac),
        ("13. Audit Fixes: NaN Capture, Stage 6 Guard, Truncation, CM/HHV & Imb", test_audit_remediation_capture_nan_stage6_guard_truncation_and_electrolyser_imbalance),
    ]
    print("=" * 90)
    print(
        f"RUNNING STAGE 7 DASHBOARD TESTS "
        f"(DuckDB={HAS_DUCKDB}, Parquet={HAS_PANDAS and HAS_PYARROW}, Plotly={HAS_PLOTLY}, Streamlit={HAS_STREAMLIT})"
    )
    print("=" * 90)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 90)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 7 DASHBOARD TESTS PASSED!")


# =============================================================================
# 8. HEADLESS DEMO & CLI / STREAMLIT ENTRYPOINT
# =============================================================================


def run_stage7_headless_demo(n_days: int = 7, location_key: str = "scotland_south_b6") -> None:
    """Run a fast headless 7-day BESS Policy What-If & verify all 5 figure builders."""
    cfgs = discover_yaml_configs(Path("configs"))
    bess_cfg = cfgs["assets"].get("bess_lfp_50mw_2h", BESSConfig())
    loc = cfgs["locations"].get(location_key, PRESET_LOCATIONS[location_key])
    toggles = PolicyToggleConfig(
        sbc_regime="3AA",
        p462_active=True,
        connection_voltage="distribution",
        base_bm_skip_rate=0.30,
        duos_import_gbp_per_mwh=8.0,
    )
    strats = ("skip_aware_mpc", "hybrid_sdp_mpc", "heuristic") if HAS_STAGE6 else ("skip_aware_mpc", "heuristic")

    print("=" * 92)
    print(f"STAGE 7 HEADLESS 7-DAY POLICY WHAT-IF DEMO | {loc.name} | Strategies={strats}")
    print("=" * 92)
    cmp_res = compare_policy_what_if(
        asset_cfg=bess_cfg,
        base_location=loc,
        policy_toggles=toggles,
        n_days=n_days,
        seed=2026,
        bess_strategies=strats,
    )
    pol_res: WhatIfResult = cmp_res["policy"]
    d = cmp_res["deltas"]
    print(
        f"  Completed in {cmp_res['baseline'].elapsed_s + pol_res.elapsed_s:.2f}s | "
        f"Net Profit Δ: {d['net_profit_delta_k_mw_yr']:+.1f}k/MW/yr | "
        f"BM Δ: {d['bm_delta_k_mw_yr']:+.1f}k/MW/yr | "
        f"15y Real IRR Δ: {d.get('irr_delta_pp', 0.0):+.2f} pp"
    )

    # Verify all 5 panel builders instantiate cleanly on live what-if data
    figs = {
        "Panel 1": build_panel1_revenue_stack_figure(pol_res.scorecards),
        "Panel 2": build_panel2_dispatch_replay_figure(pol_res.dispatch_by_strategy[pol_res.primary_strategy_id], "bess"),
        "Panel 3A": build_panel3_tail_risk_distribution_figure(pol_res.episodes, pol_res.scorecards),
        "Panel 3B": build_panel3_risk_return_frontier_figure(pol_res.scorecards),
        "Panel 4A": build_panel4_bess_bankability_figure(pol_res.financial_overlays, pol_res.scorecards),
        "Panel 4B": build_panel4_policy_delta_figure(cmp_res),
        "Panel 5": build_panel5_degradation_and_latency_figure(pol_res.scorecards, bess_cfg=bess_cfg),
    }
    for name, f in figs.items():
        fd = _to_figure_dict(f)
        print(f"  [OK] {name:<9} -> {len(fd['data']):2d} trace(s) ({type(f).__name__})")

    saved = discover_mc_runs(Path("results"))
    print(f"  Persisted Stage 5 runs discovered in `results/`: {len(saved)}")
    print("  To launch interactive UI: `streamlit run app/dashboard.py`")
    print("=" * 92)


def _is_running_in_streamlit() -> bool:
    """Detect whether this script was invoked via `streamlit run stage7_dashboard.py`."""
    if not HAS_STREAMLIT:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 7 Interactive 5-Panel Streamlit + Plotly Dashboard & What-If Studio."
    )
    parser.add_argument("--test", action="store_true", help="Run all 13 offline Stage 7 dashboard unit tests.")
    parser.add_argument(
        "--install-modules",
        action="store_true",
        help="Install app/dashboard.py, src/gbflex/dashboard/, and tests/test_stage7_dashboard.py.",
    )
    parser.add_argument("--demo", action="store_true", help="Run a headless 7-day policy what-if & 5-panel check.")
    parser.add_argument("--days", type=int, default=7, help="Days for --demo (default: 7).")
    parser.add_argument("--location", type=str, default="scotland_south_b6", choices=sorted(PRESET_LOCATIONS.keys()))
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if not (args.test or args.install_modules or args.demo):
        run_all_stage7_tests()
        return

    if args.install_modules:
        install_stage7_modules(args.root, overwrite=True)

    if args.test:
        run_all_stage7_tests()

    if args.demo:
        run_stage7_headless_demo(n_days=args.days, location_key=args.location)


if __name__ == "__main__":
    if _is_running_in_streamlit():
        render_streamlit_app()
    else:
        main()