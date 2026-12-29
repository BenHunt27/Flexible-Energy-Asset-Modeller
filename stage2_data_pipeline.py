"""
Stage 2: Open GB Market Data Clients, Parquet Lake & Zero-Lookahead Backtester
==============================================================================

Implements Layer 1 keyless UK market data ingestion and connects real historical
GB settlement data directly into `gb_flex_sim.py` (`MarketScenario` + `GBMarketEnv`)
with strict DST (46/48/50 SP) hygiene and zero lookahead bias.

Included Components:
1. Statutory 1-Second NESO Frequency Droop Integrator (DC, DM, DR -> 30-min MWh/MW/SP)
2. Keyless `ElexonInsightsClient` (BMRS v1: SIP + realized `netImbalanceVolume`,
   MID intraday index, optional BOALF/BOD BM stacks, WINDFOR forecast vintages)
3. Keyless `CarbonIntensityClient` (30-min national actual/forecast gCO2e/kWh, LCHS v4)
4. Rate-Limited `NESODataClient` (CKAN metadata + CSV/Parquet loaders for EAC,
   Nord Pool DA prices, OTF boundary limits, Stage 5 PSA Skip Rates)
5. `GBDataLakeBuilder`: DST-safe joiner onto `build_gb_settlement_calendar()`,
   Parquet caching under `data/lake/`, and `MarketScenario` assembly
6. `HistoricalCausalView` & `HistoricalGBMarketEnv`: Strictly causal walk-forward
   historical view (zero future leakage even under `t > tau` and `niv_is_short[tau:]`
   scramble tests)
7. Local Package Installer (`--install-modules`): Wires clean modular files into
   `src/gbflex/`, `scripts/ingest_gb_data.py`, and `tests/test_stage2_data.py`

CLI Usage:
    # 1. Run offline Stage 2 verification tests (no internet needed):
    python stage2_data_pipeline.py --test

    # 2. Wire modular Stage 2 files into src/gbflex/, scripts/, and tests/:
    python stage2_data_pipeline.py --install-modules

    # 3. Pull a live 3-day keyless GB window (Elexon + Carbon APIs) & run backtest:
    pip install requests pandas pyarrow duckdb
    python stage2_data_pipeline.py --live-demo --days 3
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Optional HTTP & columnar data-lake libraries (graceful degradation for offline CI)
try:
    import requests

    HAS_REQUESTS = True
except ImportError:
    requests = None  # type: ignore[assignment]
    HAS_REQUESTS = False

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
    AssetAction,
    BESSConfig,
    BoundaryZone,
    CausalMarketView,
    GBMarketEnv,
    LiIonBESS,
    LocationConfig,
    MarketScenario,
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SoCAwareHeuristicStrategy,
    build_gb_settlement_calendar,
    compute_bess_kpi,
    format_kpi_table,
    run_crn_episode,
)


# =============================================================================
# 1. STATUTORY 1-SECOND NESO FREQUENCY DROOP CURVE INTEGRATOR (DC / DM / DR)
# =============================================================================


def evaluate_statutory_droop_pu(
    freq_hz: np.ndarray,
    service: str = "DC",
) -> np.ndarray:
    """
    Evaluate NESO statutory dynamic frequency response delivery fraction d(f) in [-1, +1].

    Sign convention matches `LiIonBESS.step_physics`:
      +d(f) -> Low frequency (f < 49.985 Hz) -> Battery DISCHARGES into grid
      -d(f) -> High frequency (f > 50.015 Hz) -> Battery CHARGES from grid

    Statutory envelopes (around 50.000 Hz, +/-0.015 Hz deadband):
      - DC (Dynamic Containment): 0% <= 0.015 Hz, 5% @ 0.200 Hz, 100% @ 0.500 Hz
      - DM (Dynamic Moderation):  0% <= 0.015 Hz, 5% @ 0.100 Hz, 100% @ 0.200 Hz
      - DR (Dynamic Regulation):  0% <= 0.015 Hz, linear to 100% @ 0.200 Hz
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    df = 50.0 - f  # Positive when grid frequency is low (discharge)
    abs_df = np.abs(df)
    sign_df = np.sign(df)
    svc = service.upper().strip()

    if svc == "DC":
        mag = np.where(
            abs_df <= 0.015,
            0.0,
            np.where(
                abs_df <= 0.200,
                0.05 * (abs_df - 0.015) / (0.200 - 0.015),
                np.where(
                    abs_df < 0.500,
                    0.05 + 0.95 * (abs_df - 0.200) / (0.500 - 0.200),
                    1.0,
                ),
            ),
        )
    elif svc == "DM":
        mag = np.where(
            abs_df <= 0.015,
            0.0,
            np.where(
                abs_df <= 0.100,
                0.05 * (abs_df - 0.015) / (0.100 - 0.015),
                np.where(
                    abs_df < 0.200,
                    0.05 + 0.95 * (abs_df - 0.100) / (0.200 - 0.100),
                    1.0,
                ),
            ),
        )
    elif svc == "DR":
        mag = np.where(
            abs_df <= 0.015,
            0.0,
            np.where(
                abs_df < 0.200,
                (abs_df - 0.015) / (0.200 - 0.015),
                1.0,
            ),
        )
    else:
        raise ValueError(f"Unsupported NESO frequency service {service!r}; choose 'DC', 'DM', or 'DR'.")

    return sign_df * mag


def integrate_frequency_droop_30min(
    sample_timestamps_utc: np.ndarray,
    freq_hz: np.ndarray,
    spine_timestamps_utc: np.ndarray,
    service: str = "DC",
    sample_dt_seconds: float = 1.0,
) -> np.ndarray:
    """
    Integrate 1-second NESO system frequency samples onto the DST-safe 30-min UTC spine.

    Uses `np.searchsorted` on integer UTC seconds so March (46-SP) and October (50-SP)
    clock changes never produce duplicate or dropped bins.

    Returns:
        np.ndarray of length T: integrated net MWh drawn per MW contracted per SP
        (bounded within [-0.5, +0.5] MWh/MW/SP).
    """
    T = len(spine_timestamps_utc)
    if T == 0 or len(freq_hz) == 0:
        return np.zeros(T, dtype=np.float64)

    sample_sec = np.asarray(sample_timestamps_utc, dtype="datetime64[s]").astype(np.int64)
    spine_sec = np.asarray(spine_timestamps_utc, dtype="datetime64[s]").astype(np.int64)

    # Half-open bin boundaries: [spine_sec[t], spine_sec[t] + 1800)
    edges = np.append(spine_sec, spine_sec[-1] + 1800)
    bin_idx = np.searchsorted(edges, sample_sec, side="right") - 1
    valid = (bin_idx >= 0) & (bin_idx < T)

    if not np.any(valid):
        return np.zeros(T, dtype=np.float64)

    droop_pu = evaluate_statutory_droop_pu(freq_hz[valid], service=service)
    mwh_per_sample = droop_pu * (sample_dt_seconds / 3600.0)

    out = np.zeros(T, dtype=np.float64)
    np.add.at(out, bin_idx[valid], mwh_per_sample)
    return np.clip(out, -0.5, 0.5)


# =============================================================================
# 2. HTTP RETRY & POLITE RATE-LIMITING UTILITIES
# =============================================================================


class _RateLimiter:
    """Simple monotonic rate limiter to stay politely inside NESO CKAN limits."""

    def __init__(self, min_interval_s: float):
        self.min_interval_s = float(min_interval_s)
        self._last_ts: Optional[float] = None

    def wait(self) -> None:
        if self.min_interval_s <= 0.0:
            return
        now = time.monotonic()
        if self._last_ts is not None:
            wait_s = self.min_interval_s - (now - self._last_ts)
            if wait_s > 0.0:
                time.sleep(wait_s)
        self._last_ts = time.monotonic()


def _http_get_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout_s: float = 30.0,
    max_retries: int = 3,
    backoff_s: float = 1.5,
    rate_limiter: Optional[_RateLimiter] = None,
) -> Dict[str, Any]:
    """Perform a resilient keyless GET request returning decoded JSON."""
    if not HAS_REQUESTS:
        raise ImportError(
            "The 'requests' package is required for live API calls. "
            "Install with: pip install requests"
        )

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            resp = requests.get(
                url,
                params=params,
                headers={"Accept": "application/json", "User-Agent": "gb-flex-sim/0.2"},
                timeout=timeout_s,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Transient HTTP {resp.status_code} from {url}")
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                return {"data": payload}
            return payload
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(backoff_s * (2 ** attempt))
    raise RuntimeError(f"HTTP GET failed after {max_retries} attempts for {url}: {last_err}") from last_err


# =============================================================================
# 3. KEYLESS ELEXON INSIGHTS API CLIENT (BMRS v1)
# =============================================================================


class ElexonInsightsClient:
    """
    Keyless client for Elexon Insights Solution API (BMRS v1).

    Primary Endpoints:
      - System Prices & Net Imbalance Volume (NIV):
        GET /balancing/settlement/system-prices/{settlementDate}
      - Market Index Data (MID - Intraday/Short-Term Wholesale Proxy):
        GET /balancing/pricing/market-index
      - Accepted Bid-Offer Level Flagged (BOALF) & Bid-Offer Data (BOD):
        GET /datasets/BOALF  and  GET /datasets/BOD
      - Wind Generation Forecast Vintages (WINDFOR, preserves publishTime):
        GET /datasets/WINDFOR
    """

    BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1"

    def __init__(
        self,
        timeout_s: float = 30.0,
        http_get_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.timeout_s = timeout_s
        self._limiter = _RateLimiter(0.15)  # Polite pacing
        self._get_json = http_get_fn or (
            lambda url, params=None: _http_get_json(
                url, params=params, timeout_s=self.timeout_s, rate_limiter=self._limiter
            )
        )

    def fetch_system_prices(
        self, start_date: dt.date, n_days: int
    ) -> List[Dict[str, Any]]:
        """
        Fetch half-hourly System Imbalance Prices (SBP=SSP) and realized Net Imbalance
        Volume (NIV) keyed strictly by `(settlement_date, settlement_period)` (DST-safe).
        """
        records: List[Dict[str, Any]] = []
        for d_off in range(n_days):
            day = start_date + dt.timedelta(days=d_off)
            url = f"{self.BASE_URL}/balancing/settlement/system-prices/{day.isoformat()}"
            payload = self._get_json(url, params={"format": "json"})
            for item in payload.get("data", []):
                sp_raw = item.get("settlementPeriod")
                ssp_raw = item.get("systemSellPrice")
                niv_raw = item.get("netImbalanceVolume")
                if sp_raw is None or ssp_raw is None:
                    continue
                records.append({
                    "settlement_date": day,
                    "settlement_period": int(sp_raw),
                    "sip_price": float(ssp_raw),
                    "net_imbalance_volume": float(niv_raw) if niv_raw is not None else float("nan"),
                })
        return records

    def fetch_market_index(
        self,
        start_date: dt.date,
        n_days: int,
        data_provider: str = "APXMIDP",
        chunk_days: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Fetch half-hourly Market Index Data (MID) in safe 7-day chunks.
        Filters to `data_provider` (default APXMIDP) and aggregates volume-weighted price.
        """
        # Accumulate (weighted_price_sum, vol_sum, simple_sum, count) per (date, sp)
        agg: Dict[Tuple[dt.date, int], List[float]] = {}
        cur = start_date
        end_date = start_date + dt.timedelta(days=n_days)

        while cur < end_date:
            nxt = min(end_date, cur + dt.timedelta(days=chunk_days))
            # Pad +/- 1 hour UTC to guarantee full coverage across BST/GMT boundary days
            t_from = (dt.datetime.combine(cur, dt.time(0, 0)) - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ")
            t_to = (dt.datetime.combine(nxt, dt.time(0, 0)) + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ")
            url = f"{self.BASE_URL}/balancing/pricing/market-index"
            payload = self._get_json(
                url,
                params={
                    "from": t_from,
                    "to": t_to,
                    "dataProviders": data_provider,
                    "format": "json",
                },
            )
            for item in payload.get("data", []):
                prov = str(item.get("dataProvider", data_provider))
                if data_provider and prov != data_provider:
                    continue
                sdate_str = item.get("settlementDate")
                sp_raw = item.get("settlementPeriod")
                price_raw = item.get("price")
                if not sdate_str or sp_raw is None or price_raw is None:
                    continue
                sdate = dt.date.fromisoformat(str(sdate_str)[:10])
                if not (start_date <= sdate < end_date):
                    continue
                key = (sdate, int(sp_raw))
                vol = max(0.0, float(item.get("volume") or 0.0))
                pr = float(price_raw)
                bucket = agg.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                bucket[0] += pr * vol
                bucket[1] += vol
                bucket[2] += pr
                bucket[3] += 1.0
            cur = nxt

        records: List[Dict[str, Any]] = []
        for (sdate, sp), (w_sum, v_sum, s_sum, cnt) in sorted(agg.items()):
            price = (w_sum / v_sum) if v_sum > 1e-9 else (s_sum / max(cnt, 1.0))
            records.append({
                "settlement_date": sdate,
                "settlement_period": sp,
                "id_price": float(price),
                "mid_volume_mwh": float(v_sum),
            })
        return records

    def fetch_bm_indicative_prices(
        self, start_date: dt.date, n_days: int
    ) -> List[Dict[str, Any]]:
        """
        Fetch half-hourly indicative BM Bid & Offer prices from Elexon `BOALF` + `BOD`
        (joining accepted volume direction to submitted Bid-Offer pair prices).
        Returns median Offer and Bid prices per `(settlement_date, settlement_period)`.
        """
        records: List[Dict[str, Any]] = []
        for d_off in range(n_days):
            day = start_date + dt.timedelta(days=d_off)
            t_from = dt.datetime.combine(day, dt.time(0, 0)).strftime("%Y-%m-%dT%H:%MZ")
            t_to = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0, 0)).strftime("%Y-%m-%dT%H:%MZ")

            boalf = self._get_json(
                f"{self.BASE_URL}/datasets/BOALF",
                params={"from": t_from, "to": t_to, "format": "json"},
            ).get("data", [])
            bod = self._get_json(
                f"{self.BASE_URL}/datasets/BOD",
                params={"from": t_from, "to": t_to, "format": "json"},
            ).get("data", [])

            # Map (bmUnit, settlementPeriod) -> list of (pairId, offerPrice, bidPrice)
            bod_map: Dict[Tuple[str, int], List[Tuple[int, Optional[float], Optional[float]]]] = {}
            for row in bod:
                bmu = str(row.get("bmUnit") or row.get("nationalGridBmUnit") or "")
                sp_v = row.get("settlementPeriod")
                pid = row.get("pairId")
                if not bmu or sp_v is None or pid is None:
                    continue
                bod_map.setdefault((bmu, int(sp_v)), []).append(
                    (
                        int(pid),
                        float(row["offer"]) if row.get("offer") is not None else None,
                        float(row["bid"]) if row.get("bid") is not None else None,
                    )
                )

            sp_offers: Dict[int, List[float]] = {}
            sp_bids: Dict[int, List[float]] = {}
            for acc in boalf:
                bmu = str(acc.get("bmUnit") or acc.get("nationalGridBmUnit") or "")
                sp_from = acc.get("settlementPeriodFrom") or acc.get("settlementPeriod")
                lvl_from = acc.get("levelFrom")
                lvl_to = acc.get("levelTo")
                if not bmu or sp_from is None or lvl_from is None or lvl_to is None:
                    continue
                sp_i = int(sp_from)
                delta_mw = float(lvl_to) - float(lvl_from)
                pairs = bod_map.get((bmu, sp_i), [])
                if not pairs:
                    continue
                if delta_mw > 0.0:
                    # Offer (turn-up / export): take positive pairId=1 (or lowest positive pair)
                    pos = sorted((p[0], p[1]) for p in pairs if p[0] > 0 and p[1] is not None)
                    if pos and -1000.0 <= pos[0][1] <= 5000.0:
                        sp_offers.setdefault(sp_i, []).append(float(pos[0][1]))
                elif delta_mw < 0.0:
                    # Bid (turn-down / charge): take negative pairId=-1 (or highest negative pair)
                    neg = sorted(((p[0], p[2]) for p in pairs if p[0] < 0 and p[2] is not None), reverse=True)
                    if neg and -1000.0 <= neg[0][1] <= 5000.0:
                        sp_bids.setdefault(sp_i, []).append(float(neg[0][1]))

            all_sps = sorted(set(sp_offers.keys()) | set(sp_bids.keys()))
            for sp_i in all_sps:
                records.append({
                    "settlement_date": day,
                    "settlement_period": sp_i,
                    "bm_offer_price": float(np.median(sp_offers[sp_i])) if sp_i in sp_offers else float("nan"),
                    "bm_bid_price": float(np.median(sp_bids[sp_i])) if sp_i in sp_bids else float("nan"),
                })
        return records

    def fetch_wind_forecast_vintages(
        self, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> List[Dict[str, Any]]:
        """
        Fetch causal Elexon `WINDFOR` wind forecast vintages preserving `publishTime`
        so downstream Milestone 4 ML forecasters filter strictly `publishTime <= tau`.
        """
        url = f"{self.BASE_URL}/datasets/WINDFOR"
        payload = self._get_json(
            url,
            params={
                "publishDateTimeFrom": start_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "publishDateTimeTo": end_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "format": "json",
            },
        )
        out: List[Dict[str, Any]] = []
        for row in payload.get("data", []):
            if row.get("publishTime") and row.get("startTime") and row.get("generation") is not None:
                out.append({
                    "publish_time_utc": str(row["publishTime"]),
                    "target_time_utc": str(row["startTime"]),
                    "wind_forecast_mw": float(row["generation"]),
                })
        return out


# =============================================================================
# 4. KEYLESS UK CARBON INTENSITY API CLIENT (LCHS v4 30-MIN GATE)
# =============================================================================


class CarbonIntensityClient:
    """
    Keyless client for NESO's official GB Carbon Intensity API
    (`https://api.carbonintensity.org.uk/intensity/{from}/{to}`).
    Automatically chunks requests into 14-day windows to respect API limits.
    """

    BASE_URL = "https://api.carbonintensity.org.uk/intensity"

    def __init__(
        self,
        timeout_s: float = 20.0,
        http_get_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.timeout_s = timeout_s
        self._limiter = _RateLimiter(0.20)
        self._get_json = http_get_fn or (
            lambda url, params=None: _http_get_json(
                url, params=params, timeout_s=self.timeout_s, rate_limiter=self._limiter
            )
        )

    def fetch_intensity(
        self, start_utc: dt.datetime, end_utc: dt.datetime, chunk_days: int = 14
    ) -> List[Dict[str, Any]]:
        """Fetch 30-min GB grid carbon intensity (gCO2e/kWh) keyed by UTC start timestamp."""
        records: List[Dict[str, Any]] = []
        cur = start_utc
        while cur < end_utc:
            nxt = min(end_utc, cur + dt.timedelta(days=chunk_days))
            # Carbon Intensity API uses exclusive-to / inclusive-from formatting
            url = f"{self.BASE_URL}/{cur.strftime('%Y-%m-%dT%H:%MZ')}/{nxt.strftime('%Y-%m-%dT%H:%MZ')}"
            payload = self._get_json(url)
            for item in payload.get("data", []):
                ts_from = item.get("from")
                inten = item.get("intensity", {})
                ci_val = inten.get("actual")
                if ci_val is None:
                    ci_val = inten.get("forecast")
                if ts_from is None or ci_val is None:
                    continue
                ts_dt = _parse_utc_iso_to_dt64m(str(ts_from))
                records.append({
                    "timestamp_utc": ts_dt,
                    "grid_ci_g_per_kwh": float(ci_val),
                    "grid_ci_forecast": float(inten.get("forecast") if inten.get("forecast") is not None else ci_val),
                })
            cur = nxt
        return records


# =============================================================================
# 5. RATE-LIMITED NESO DATA PORTAL CLIENT & LOCAL CSV/PARQUET PARSERS
# =============================================================================


class NESODataClient:
    """
    Polite keyless NESO Data Portal CKAN client & local CSV parser.
    Respects NESO API limits: <=1 req/s for CKAN metadata, <=2 req/min for datastore_search.
    """

    CKAN_BASE = "https://api.neso.energy/api/3/action"
    # Official NESO Data Portal CKAN resource for "NESO Response-Reserve Results Summary"
    EAC_RESULTS_SUMMARY_RESOURCE_ID = "596f29ac-0387-4ba4-a6d3-95c243140707"

    # Maps both NESO live CKAN auctionProduct codes (DCL..DRH, PQR, PSR) and common aliases
    EAC_PRODUCT_MAP: Dict[str, str] = {
        "DCL": "eac_dcl",
        "DYNAMIC CONTAINMENT LF": "eac_dcl",
        "DCH": "eac_dch",
        "DYNAMIC CONTAINMENT HF": "eac_dch",
        "DML": "eac_dml",
        "DYNAMIC MODERATION LF": "eac_dml",
        "DMH": "eac_dmh",
        "DYNAMIC MODERATION HF": "eac_dmh",
        "DRL": "eac_drl",
        "DYNAMIC REGULATION LF": "eac_drl",
        "DRH": "eac_drh",
        "DYNAMIC REGULATION HF": "eac_drh",
        "PQR": "eac_qr_pos",
        "QR+": "eac_qr_pos",
        "QRP": "eac_qr_pos",
        "QRL": "eac_qr_pos",
        "POSITIVE QUICK RESERVE": "eac_qr_pos",
        "PSR": "eac_sr_pos",
        "SR+": "eac_sr_pos",
        "SRP": "eac_sr_pos",
        "POSITIVE SLOW RESERVE": "eac_sr_pos",
    }

    def __init__(
        self,
        timeout_s: float = 30.0,
        http_get_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.timeout_s = timeout_s
        self._ckan_limiter = _RateLimiter(1.05)       # <= 1 req/sec
        self._datastore_limiter = _RateLimiter(30.5)  # <= 2 req/min
        self._http_get_fn = http_get_fn

    def search_datasets(self, query: str, rows: int = 10) -> List[Dict[str, Any]]:
        """Discover NESO CKAN dataset IDs & CSV resource download URLs."""
        url = f"{self.CKAN_BASE}/package_search"
        fn = self._http_get_fn or (
            lambda u, params=None: _http_get_json(
                u, params=params, timeout_s=self.timeout_s, rate_limiter=self._ckan_limiter
            )
        )
        payload = fn(url, params={"q": query, "rows": rows})
        return list(payload.get("result", {}).get("results", []))

    def resolve_eac_results_resource_id(self) -> str:
        """
        Look up the current 'NESO Response-Reserve Results Summary' CKAN resource ID
        from `package_show?id=eac-auction-results`, falling back to the known UUID.
        """
        url = f"{self.CKAN_BASE}/package_show"
        fn = self._http_get_fn or (
            lambda u, params=None: _http_get_json(
                u, params=params, timeout_s=self.timeout_s, rate_limiter=self._ckan_limiter
            )
        )
        try:
            payload = fn(url, params={"id": "eac-auction-results"})
            for res in payload.get("result", {}).get("resources", []):
                name = str(res.get("name", "")).lower()
                if "results summary" in name and "daily" not in name and "mock" not in name and res.get("id"):
                    return str(res["id"])
        except Exception:
            pass
        return self.EAC_RESULTS_SUMMARY_RESOURCE_ID

    @classmethod
    def _expand_eac_row_into_map(
        cls,
        out: Dict[np.datetime64, Dict[str, float]],
        prod_raw: str,
        price_val: float,
        ts_start: np.datetime64,
        ts_end: Optional[np.datetime64] = None,
    ) -> None:
        """Expand a single EAC result row across every 30-min slot in [ts_start, ts_end)."""
        col = cls.EAC_PRODUCT_MAP.get(prod_raw.upper().strip())
        if not col:
            return
        if ts_end is not None and ts_end > ts_start:
            # Cap expansion at 48 half-hours (24h) as safety guard against malformed timestamps
            cur = ts_start
            steps = 0
            while cur < ts_end and steps < 48:
                out.setdefault(cur, {})[col] = float(price_val)
                cur = cur + np.timedelta64(30, "m")
                steps += 1
        else:
            out.setdefault(ts_start, {})[col] = float(price_val)

    def fetch_eac_prices(
        self,
        start_utc: dt.datetime,
        end_utc: dt.datetime,
        resource_id: Optional[str] = None,
    ) -> Dict[np.datetime64, Dict[str, float]]:
        """
        Fetch live keyless NESO EAC clearing prices (DCL/DCH/DML/DMH/DRL/DRH/PQR/PSR)
        via CKAN `datastore_search_sql` in a single date-filtered SQL request.

        Pads `start_utc` backward by 4 hours so the opening 23:00Z-03:00Z EFA block
        is always captured and expanded across every 30-minute UTC slot.
        """
        rid = resource_id or self.EAC_RESULTS_SUMMARY_RESOURCE_ID
        # Pad 4 hours back so an EFA block starting at 23:00Z covers 00:00Z-03:00Z
        q_start = (start_utc - dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
        q_end = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        sql = (
            f'SELECT "auctionProduct", "deliveryStart", "deliveryEnd", "clearingPrice" '
            f'FROM "{rid}" '
            f"WHERE \"deliveryStart\" >= '{q_start}' AND \"deliveryStart\" < '{q_end}' "
            f'ORDER BY "deliveryStart" ASC LIMIT 20000'
        )
        url = f"{self.CKAN_BASE}/datastore_search_sql"
        fn = self._http_get_fn or (
            lambda u, params=None: _http_get_json(
                u, params=params, timeout_s=self.timeout_s, rate_limiter=self._datastore_limiter
            )
        )
        try:
            payload = fn(url, params={"sql": sql})
            records = list(payload.get("result", {}).get("records", []))
        except Exception:
            if resource_id is not None:
                raise
            # Retry once with dynamically resolved resource ID if NESO rotated UUIDs
            alt_rid = self.resolve_eac_results_resource_id()
            if alt_rid == rid:
                raise
            alt_sql = sql.replace(f'"{rid}"', f'"{alt_rid}"')
            payload = fn(url, params={"sql": alt_sql})
            records = list(payload.get("result", {}).get("records", []))

        out: Dict[np.datetime64, Dict[str, float]] = {}
        for row in records:
            ts_raw = row.get("deliveryStart") or row.get("DeliveryStart")
            pr_raw = row.get("clearingPrice")
            prod_raw = row.get("auctionProduct")
            if not ts_raw or pr_raw is None or not prod_raw:
                continue
            ts_start = _parse_utc_iso_to_dt64m(str(ts_raw))
            ts_end_raw = row.get("deliveryEnd") or row.get("DeliveryEnd")
            ts_end = _parse_utc_iso_to_dt64m(str(ts_end_raw)) if ts_end_raw else None
            self._expand_eac_row_into_map(out, str(prod_raw), float(pr_raw), ts_start, ts_end)
        return out

    @staticmethod
    def load_da_prices_csv(csv_path: Union[str, Path]) -> Dict[np.datetime64, float]:
        """
        Parse a local Nord Pool / NESO Day-Ahead hourly or half-hourly CSV into a
        UTC timestamp -> £/MWh mapping (supports common column aliases).
        """
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"Day-Ahead CSV not found: {p.resolve()}")
        out: Dict[np.datetime64, float] = {}
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts_raw = row.get("timestamp_utc") or row.get("DATETIME") or row.get("deliveryStart") or row.get("Timestamp")
                pr_raw = row.get("da_price") or row.get("price_gbp_mwh") or row.get("Price") or row.get("price")
                if not ts_raw or pr_raw in (None, ""):
                    continue
                ts64 = _parse_utc_iso_to_dt64m(ts_raw)
                out[ts64] = float(pr_raw)
        return out

    @staticmethod
    def load_eac_prices_csv(csv_path: Union[str, Path]) -> Dict[np.datetime64, Dict[str, float]]:
        """
        Parse a local NESO EAC clearing price CSV onto UTC 30-min/EFA timestamps.
        Accepts wide format (`timestamp_utc`, `eac_dcl`, ..., `eac_sr_pos`) or
        long NESO format (`deliveryStart`, optional `deliveryEnd`, `auctionProduct`, `clearingPrice`).
        """
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"EAC CSV not found: {p.resolve()}")

        out: Dict[np.datetime64, Dict[str, float]] = {}
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = set(reader.fieldnames or [])
            is_long = "auctionProduct" in fields or "service" in fields
            for row in reader:
                ts_raw = row.get("timestamp_utc") or row.get("deliveryStart") or row.get("DeliveryStart")
                if not ts_raw:
                    continue
                ts64 = _parse_utc_iso_to_dt64m(ts_raw)
                if is_long:
                    prod = str(row.get("auctionProduct") or row.get("service") or "")
                    pr_raw = row.get("clearingPrice") or row.get("price")
                    if prod and pr_raw not in (None, ""):
                        end_raw = row.get("deliveryEnd") or row.get("DeliveryEnd")
                        ts_end = _parse_utc_iso_to_dt64m(end_raw) if end_raw else None
                        NESODataClient._expand_eac_row_into_map(out, prod, float(pr_raw), ts64, ts_end)
                else:
                    slot = out.setdefault(ts64, {})
                    for col in set(NESODataClient.EAC_PRODUCT_MAP.values()):
                        if col in row and row[col] not in (None, ""):
                            slot[col] = float(row[col])
        return out

    @staticmethod
    def load_otf_constraints_csv(
        csv_path: Union[str, Path],
        boundary_name: str = "B6",
        binding_threshold: float = 0.95,
    ) -> Dict[np.datetime64, Tuple[bool, float]]:
        """
        Parse NESO OTF Weekly Network Congestion / Boundary Limits CSV into
        `timestamp_utc -> (boundary_constrained, curtailment_cap_mw)`.
        """
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"OTF constraints CSV not found: {p.resolve()}")
        out: Dict[np.datetime64, Tuple[bool, float]] = {}
        target = boundary_name.upper().strip()
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                bnd = str(row.get("boundary") or row.get("Boundary") or target).upper().strip()
                if bnd != target:
                    continue
                ts_raw = row.get("timestamp_utc") or row.get("DATETIME") or row.get("Timestamp")
                if not ts_raw:
                    continue
                ts64 = _parse_utc_iso_to_dt64m(ts_raw)
                flow = float(row.get("flow_mw") or row.get("Flow") or 0.0)
                limit = float(row.get("limit_mw") or row.get("Limit") or 1e9)
                curt = float(row.get("curtailment_mw") or row.get("curtailment_cap_mw") or 400.0)
                is_con = (limit > 0.0) and (flow >= binding_threshold * limit)
                out[ts64] = (is_con, max(0.0, curt))
        return out

    @staticmethod
    def load_skip_rate_csv(csv_path: Union[str, Path]) -> float:
        """Compute empirical mean battery skip rate from a NESO Stage 5 PSA CSV."""
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"Skip rate CSV not found: {p.resolve()}")
        vals: List[float] = []
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw = row.get("skip_rate") or row.get("SkipRate") or row.get("battery_skip_rate")
                if raw in (None, ""):
                    continue
                v = float(raw)
                if v > 1.0:
                    v /= 100.0  # Convert percentage (e.g. 47.0 -> 0.47)
                vals.append(float(np.clip(v, 0.0, 1.0)))
        if not vals:
            raise ValueError(f"No valid skip_rate rows found in {p}")
        return float(np.mean(vals))


# =============================================================================
# 6. DST-SAFE DATA LAKE BUILDER & PARQUET STORAGE
# =============================================================================


def _parse_utc_iso_to_dt64m(raw: str) -> np.datetime64:
    """Parse ISO-8601 UTC timestamp string cleanly into minute-precision np.datetime64."""
    s = raw.strip().replace("Z", "+00:00").replace(" ", "T")
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return np.datetime64(parsed, "m")


def _ffill_bfill_1d(arr: np.ndarray, default_fill: float = 0.0) -> Tuple[np.ndarray, int]:
    """Pure-NumPy forward-fill then back-fill for 1D float arrays; returns (filled, n_missing)."""
    out = np.asarray(arr, dtype=np.float64).copy()
    nan_mask = ~np.isfinite(out)
    n_miss = int(np.sum(nan_mask))
    if n_miss == 0:
        return out, 0
    if n_miss == len(out):
        out[:] = default_fill
        return out, n_miss
    # Forward fill
    valid_idx = np.where(~nan_mask)[0]
    first_valid = int(valid_idx[0])
    out[:first_valid] = out[first_valid]
    for i in range(first_valid + 1, len(out)):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out, n_miss


class GBDataLakeBuilder:
    """
    Assembles raw Elexon, Carbon Intensity, and NESO inputs onto the exact DST-safe
    GB settlement spine (`46/48/50` SPs), caches tidy Parquet files under `data/lake/`,
    and converts them cleanly into `MarketScenario` objects for `gb_flex_sim.py`.
    """

    # Fallback 2026 empirical EAC averages used only when local NESO EAC CSV is not supplied
    DEFAULT_EAC_PRICES: Dict[str, float] = {
        "eac_dcl": 4.50,
        "eac_dch": 3.30,
        "eac_dml": 7.60,
        "eac_dmh": 5.20,
        "eac_drl": 18.50,
        "eac_drh": -8.57,
        "eac_qr_pos": 4.00,
        "eac_sr_pos": 3.85,
    }

    def __init__(
        self,
        lake_dir: Union[str, Path] = Path("data/lake"),
        elexon_client: Optional[ElexonInsightsClient] = None,
        carbon_client: Optional[CarbonIntensityClient] = None,
        neso_client: Optional[NESODataClient] = None,
    ):
        self.lake_dir = Path(lake_dir)
        self.elexon = elexon_client or ElexonInsightsClient()
        self.carbon = carbon_client or CarbonIntensityClient()
        self.neso = neso_client or NESODataClient()

    def build_scenario_from_records(
        self,
        start_date: dt.date,
        n_days: int,
        sip_records: Sequence[Dict[str, Any]],
        mid_records: Sequence[Dict[str, Any]],
        carbon_records: Sequence[Dict[str, Any]],
        bm_records: Optional[Sequence[Dict[str, Any]]] = None,
        da_map: Optional[Dict[np.datetime64, float]] = None,
        eac_map: Optional[Dict[np.datetime64, Dict[str, float]]] = None,
        otf_map: Optional[Dict[np.datetime64, Tuple[bool, float]]] = None,
        freq_energy_draw_pu: Optional[np.ndarray] = None,
        location: Optional[LocationConfig] = None,
        seed: int = 2026,
        causal_forecasts: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[MarketScenario, Dict[str, int]]:
        """
        Deterministic DST-safe alignment kernel (works 100% offline with pure NumPy).

        Join keys:
          - Elexon (`sip_records`, `mid_records`, `bm_records`): `(settlement_date, settlement_period)`
          - NESO & Carbon (`carbon_records`, `da_map`, `eac_map`, `otf_map`): `timestamp_utc`
        """
        cal = build_gb_settlement_calendar(start_date, n_days)
        ts_utc = cal["timestamp_utc"]
        sdate = cal["settlement_date"]
        sp = cal["settlement_period"]
        efa = cal["efa_block_id"]
        T = len(ts_utc)

        # Build fast O(1) lookup indices
        sp_lookup: Dict[Tuple[dt.date, int], int] = {
            (sdate[i], int(sp[i])): i for i in range(T)
        }
        utc_lookup: Dict[np.datetime64, int] = {ts_utc[i]: i for i in range(T)}

        sip_arr = np.full(T, np.nan, dtype=np.float64)
        niv_arr = np.full(T, np.nan, dtype=np.float64)
        for rec in sip_records:
            idx = sp_lookup.get((rec["settlement_date"], int(rec["settlement_period"])))
            if idx is not None:
                sip_arr[idx] = float(rec["sip_price"])
                if rec.get("net_imbalance_volume") is not None:
                    niv_arr[idx] = float(rec["net_imbalance_volume"])

        id_arr = np.full(T, np.nan, dtype=np.float64)
        for rec in mid_records:
            idx = sp_lookup.get((rec["settlement_date"], int(rec["settlement_period"])))
            if idx is not None:
                id_arr[idx] = float(rec["id_price"])

        ci_arr = np.full(T, np.nan, dtype=np.float64)
        for rec in carbon_records:
            idx = utc_lookup.get(rec["timestamp_utc"])
            if idx is not None:
                ci_arr[idx] = float(rec["grid_ci_g_per_kwh"])

        # Day-Ahead hourly/half-hourly mapping (ffill handles hourly -> 2x 30-min cleanly)
        da_arr = np.full(T, np.nan, dtype=np.float64)
        if da_map:
            for ts_k, val in da_map.items():
                idx = utc_lookup.get(ts_k)
                if idx is not None:
                    da_arr[idx] = float(val)
            da_arr, miss_da = _ffill_bfill_1d(da_arr, default_fill=np.nan)
        else:
            miss_da = T

        # Fill short API gaps and track exact missingness audit counts
        sip_arr, miss_sip = _ffill_bfill_1d(sip_arr, default_fill=65.0)
        id_arr, miss_id = _ffill_bfill_1d(id_arr, default_fill=float(np.nanmedian(sip_arr)))
        if miss_da == T:
            # No external Nord Pool DA CSV provided -> use Elexon MID as Day-Ahead proxy
            da_arr = id_arr.copy()
            miss_da = miss_id
        else:
            da_arr, _ = _ffill_bfill_1d(da_arr, default_fill=float(np.nanmedian(id_arr)))
        ci_arr, miss_ci = _ffill_bfill_1d(ci_arr, default_fill=120.0)

        # Realized national NIV sign: NIV > 0 -> Short (Offers open); NIV <= 0 -> Long (Bids open)
        niv_finite = np.isfinite(niv_arr)
        miss_niv = int(T - np.sum(niv_finite))
        niv_is_short = np.where(niv_finite, niv_arr > 0.0, sip_arr >= da_arr)

        # BM Offer & Bid stacks (real BOALF/BOD when provided, else calibrated SIP/DA proxy)
        bm_off_arr = np.full(T, np.nan, dtype=np.float64)
        bm_bid_arr = np.full(T, np.nan, dtype=np.float64)
        if bm_records:
            for rec in bm_records:
                idx = sp_lookup.get((rec["settlement_date"], int(rec["settlement_period"])))
                if idx is not None:
                    if rec.get("bm_offer_price") is not None and np.isfinite(rec["bm_offer_price"]):
                        bm_off_arr[idx] = float(rec["bm_offer_price"])
                    if rec.get("bm_bid_price") is not None and np.isfinite(rec["bm_bid_price"]):
                        bm_bid_arr[idx] = float(rec["bm_bid_price"])

        proxy_off = np.maximum(da_arr + 25.0, sip_arr)
        proxy_bid = np.minimum(da_arr - 25.0, sip_arr)
        bm_off_arr = np.where(np.isfinite(bm_off_arr), bm_off_arr, proxy_off)
        bm_bid_arr = np.where(np.isfinite(bm_bid_arr), bm_bid_arr, proxy_bid)

        # EAC clearing prices (expanded from live NESO CKAN / CSV, forward-filled across short gaps)
        eac_arrays: Dict[str, np.ndarray] = {}
        eac_missing_counts: Dict[str, int] = {}
        for col, default_v in self.DEFAULT_EAC_PRICES.items():
            arr = np.full(T, np.nan, dtype=np.float64)
            if eac_map:
                for ts_k, slot in eac_map.items():
                    idx = utc_lookup.get(ts_k)
                    if idx is not None and col in slot:
                        arr[idx] = float(slot[col])
            arr, n_miss_col = _ffill_bfill_1d(arr, default_fill=default_v)
            eac_arrays[col] = arr
            eac_missing_counts[col] = n_miss_col

        # Boundary constraints & curtailment volume caps
        con_arr = np.zeros(T, dtype=bool)
        default_cap = location.curtailment_max_mw if location is not None else 500.0
        cap_arr = np.full(T, default_cap, dtype=np.float64)
        if otf_map:
            for ts_k, (is_con, curt_mw) in otf_map.items():
                idx = utc_lookup.get(ts_k)
                if idx is not None:
                    con_arr[idx] = bool(is_con)
                    cap_arr[idx] = float(curt_mw)
            # Apply P462/negative bid floor behind constrained periods if BM stack was proxy
            if location is not None and location.active_boundary != BoundaryZone.NONE:
                floor_val = -10.0 if location.p462_active else -55.0
                bm_bid_arr = np.where(con_arr, np.minimum(bm_bid_arr, floor_val), bm_bid_arr)

        if freq_energy_draw_pu is not None and len(freq_energy_draw_pu) == T:
            freq_arr = np.asarray(freq_energy_draw_pu, dtype=np.float64).copy()
        else:
            freq_arr = np.zeros(T, dtype=np.float64)

        rng = np.random.default_rng(seed)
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
            boundary_constrained=con_arr,
            curtailment_cap_mw=cap_arr,
            freq_energy_draw_pu=freq_arr,
            bm_skip_uniform=rng.random(size=T),
            forecast_noise_matrix=np.zeros((T, 96), dtype=np.float64),
            causal_forecasts=causal_forecasts or {},
            niv_is_short=niv_is_short.astype(bool),
        )
        audit: Dict[str, Any] = {
            "n_steps": T,
            "missing_sip": miss_sip,
            "missing_niv": miss_niv,
            "missing_mid": miss_id,
            "missing_da": miss_da,
            "missing_ci": miss_ci,
            "missing_eac_dcl": eac_missing_counts["eac_dcl"],
        }
        return scenario, audit

    def ingest_live_window(
        self,
        start_date: dt.date,
        n_days: int,
        location: Optional[LocationConfig] = None,
        da_csv_path: Optional[Union[str, Path]] = None,
        eac_csv_path: Optional[Union[str, Path]] = None,
        otf_csv_path: Optional[Union[str, Path]] = None,
        include_bm_stacks: bool = False,
        fetch_live_eac: bool = True,
        save_parquet: bool = True,
        seed: int = 2026,
    ) -> Tuple[MarketScenario, Dict[str, Any], Optional[Path]]:
        """
        Pull live keyless Elexon (`SIP`, `NIV`, `MID`, optional `BOALF`/`BOD`),
        UK Carbon Intensity (padded +/-1h for zero boundary drops), and live NESO
        EAC clearing prices (`datastore_search_sql`), merge optional local CSVs,
        save to Parquet, and return `(MarketScenario, audit_counts, parquet_path)`.
        """
        cal = build_gb_settlement_calendar(start_date, n_days)
        ts_start = dt.datetime.fromtimestamp(
            int(cal["timestamp_utc"][0].astype("datetime64[s]").astype(np.int64)),
            tz=dt.timezone.utc,
        ).replace(tzinfo=None)
        ts_end = dt.datetime.fromtimestamp(
            int(cal["timestamp_utc"][-1].astype("datetime64[s]").astype(np.int64)),
            tz=dt.timezone.utc,
        ).replace(tzinfo=None) + dt.timedelta(minutes=30)

        sip_recs = self.elexon.fetch_system_prices(start_date, n_days)
        mid_recs = self.elexon.fetch_market_index(start_date, n_days)
        # Pad Carbon Intensity request by +/- 1 hour to eliminate edge/boundary half-hour misses
        ci_recs = self.carbon.fetch_intensity(
            ts_start - dt.timedelta(hours=1), ts_end + dt.timedelta(hours=1)
        )
        bm_recs = self.elexon.fetch_bm_indicative_prices(start_date, n_days) if include_bm_stacks else None

        da_map = self.neso.load_da_prices_csv(da_csv_path) if da_csv_path else None
        eac_source = "fallback"
        eac_map: Optional[Dict[np.datetime64, Dict[str, float]]] = None
        if eac_csv_path:
            eac_map = self.neso.load_eac_prices_csv(eac_csv_path)
            eac_source = "local_csv"
        elif fetch_live_eac:
            try:
                live_eac = self.neso.fetch_eac_prices(ts_start, ts_end)
                if live_eac:
                    eac_map = live_eac
                    eac_source = "neso_live"
            except Exception as exc:
                print(f"  [WARN] Live NESO EAC fetch failed ({exc}); using empirical fallback EAC prices.")

        bnd = location.active_boundary.value if location is not None else "B6"
        otf_map = self.neso.load_otf_constraints_csv(otf_csv_path, boundary_name=bnd) if otf_csv_path else None

        sc, audit = self.build_scenario_from_records(
            start_date=start_date,
            n_days=n_days,
            sip_records=sip_recs,
            mid_records=mid_recs,
            carbon_records=ci_recs,
            bm_records=bm_recs,
            da_map=da_map,
            eac_map=eac_map,
            otf_map=otf_map,
            location=location,
            seed=seed,
        )
        audit["eac_source"] = eac_source

        pq_path: Optional[Path] = None
        if save_parquet and HAS_PANDAS and HAS_PYARROW:
            end_d = start_date + dt.timedelta(days=n_days - 1)
            pq_path = self.lake_dir / f"gb_market_{start_date.isoformat()}_to_{end_d.isoformat()}.parquet"
            self.save_scenario_parquet(sc, pq_path)
        return sc, audit, pq_path

    @staticmethod
    def save_scenario_parquet(scenario: MarketScenario, path: Union[str, Path]) -> Path:
        """Persist a `MarketScenario` to a compressed UTC-indexed Parquet file."""
        if not (HAS_PANDAS and HAS_PYARROW):
            raise ImportError("Saving Parquet requires 'pandas' and 'pyarrow'. Install with: pip install pandas pyarrow")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime(scenario.timestamp_utc),
            "settlement_date": [d.isoformat() for d in scenario.settlement_date],
            "settlement_period": scenario.settlement_period,
            "efa_block_id": scenario.efa_block_id,
            "da_price": scenario.da_price,
            "id_price": scenario.id_price,
            "sip_price": scenario.sip_price,
            "bm_offer_price": scenario.bm_offer_price,
            "bm_bid_price": scenario.bm_bid_price,
            "eac_dcl": scenario.eac_dcl,
            "eac_dch": scenario.eac_dch,
            "eac_dml": scenario.eac_dml,
            "eac_dmh": scenario.eac_dmh,
            "eac_drl": scenario.eac_drl,
            "eac_drh": scenario.eac_drh,
            "eac_qr_pos": scenario.eac_qr_pos,
            "eac_sr_pos": scenario.eac_sr_pos,
            "grid_ci_g_per_kwh": scenario.grid_ci_g_per_kwh,
            "boundary_constrained": scenario.boundary_constrained,
            "curtailment_cap_mw": scenario.curtailment_cap_mw,
            "freq_energy_draw_pu": scenario.freq_energy_draw_pu,
            "niv_is_short": scenario.niv_is_short if scenario.niv_is_short is not None else np.zeros(scenario.n_steps, dtype=bool),
        })
        df.to_parquet(p, index=False, compression="zstd")
        return p

    @staticmethod
    def load_scenario_parquet(
        path: Union[str, Path],
        seed: int = 2026,
        causal_forecasts: Optional[Dict[str, np.ndarray]] = None,
    ) -> MarketScenario:
        """Load a cached UTC-indexed Parquet file directly into a `MarketScenario`."""
        if not (HAS_PANDAS and HAS_PYARROW):
            raise ImportError("Loading Parquet requires 'pandas' and 'pyarrow'. Install with: pip install pandas pyarrow")
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Parquet file not found: {p.resolve()}")
        df = pd.read_parquet(p).sort_values("timestamp_utc").reset_index(drop=True)
        T = len(df)
        rng = np.random.default_rng(seed)
        return MarketScenario(
            n_steps=T,
            timestamp_utc=df["timestamp_utc"].to_numpy(dtype="datetime64[m]"),
            settlement_date=np.asarray([dt.date.fromisoformat(str(x)[:10]) for x in df["settlement_date"]], dtype=object),
            settlement_period=df["settlement_period"].to_numpy(dtype=np.int32),
            efa_block_id=df["efa_block_id"].to_numpy(dtype=np.int32),
            da_price=df["da_price"].to_numpy(dtype=np.float64),
            id_price=df["id_price"].to_numpy(dtype=np.float64),
            sip_price=df["sip_price"].to_numpy(dtype=np.float64),
            bm_offer_price=df["bm_offer_price"].to_numpy(dtype=np.float64),
            bm_bid_price=df["bm_bid_price"].to_numpy(dtype=np.float64),
            eac_dcl=df["eac_dcl"].to_numpy(dtype=np.float64),
            eac_dch=df["eac_dch"].to_numpy(dtype=np.float64),
            eac_dml=df["eac_dml"].to_numpy(dtype=np.float64),
            eac_dmh=df["eac_dmh"].to_numpy(dtype=np.float64),
            eac_drl=df["eac_drl"].to_numpy(dtype=np.float64),
            eac_drh=df["eac_drh"].to_numpy(dtype=np.float64),
            eac_qr_pos=df["eac_qr_pos"].to_numpy(dtype=np.float64),
            eac_sr_pos=df["eac_sr_pos"].to_numpy(dtype=np.float64),
            grid_ci_g_per_kwh=df["grid_ci_g_per_kwh"].to_numpy(dtype=np.float64),
            boundary_constrained=df["boundary_constrained"].to_numpy(dtype=bool),
            curtailment_cap_mw=df["curtailment_cap_mw"].to_numpy(dtype=np.float64),
            freq_energy_draw_pu=df["freq_energy_draw_pu"].to_numpy(dtype=np.float64),
            bm_skip_uniform=rng.random(size=T),
            forecast_noise_matrix=np.zeros((T, 96), dtype=np.float64),
            causal_forecasts=causal_forecasts or {},
            niv_is_short=df["niv_is_short"].to_numpy(dtype=bool),
        )

    def query_lake_duckdb(self, sql: str) -> Any:
        """Run an analytical DuckDB SQL query directly over Parquet files in `data/lake/`."""
        if not HAS_DUCKDB:
            raise ImportError("DuckDB is not installed. Install with: pip install duckdb")
        con = duckdb.connect(database=":memory:")
        try:
            return con.execute(sql).df() if HAS_PANDAS else con.execute(sql).fetchall()
        finally:
            con.close()


# =============================================================================
# 7. STRICT ZERO-LOOKAHEAD HISTORICAL CAUSAL VIEW & ENVIRONMENT
# =============================================================================


class HistoricalCausalView(CausalMarketView):
    """
    Zero-Lookahead Walk-Forward Causal View for Real GB Historical Backtests.

    Causality Guarantees (when `oracle=False`):
      1. NEVER reads any realized array at index `> tau`.
      2. NEVER reads realized `niv_is_short[tau:]` (even current-SP NIV is unknown at Gate Closure).
      3. If `scenario.causal_forecasts` (or `forecast_matrices`) provides pre-computed
         causal ML / cleared D-1 vintages (published `<= tau`), serves those exact arrays.
      4. Otherwise computes strictly causal **Level-Anchored Diurnal Persistence**
         for continuous prices and carbon intensity:
             P_hat(tau + k | tau) = P(src_k) + phi^k * (P(tau) - P(max(0, tau - 48)))
         eliminating artificial `k = 0 -> k = 1` weather-regime cliffs while preserving
         yesterday's diurnal shape, current-EFA-block EAC continuity, short-term (3h)
         boundary constraint persistence, and Beta-smoothed trailing `p_short_bm`
         strictly from indices `< tau`.
    """

    def __init__(
        self,
        scenario: MarketScenario,
        tau: int,
        oracle: bool = False,
        forecast_matrices: Optional[Dict[str, np.ndarray]] = None,
        niv_lookback_steps: int = 336,  # 7-day trailing NIV empirical window
        level_decay_phi: float = 0.92,  # ~4.2h half-life for regime level anchoring
        constraint_persist_steps: int = 6,  # 3h causal persistence for active constraints
    ):
        super().__init__(scenario, tau=tau, oracle=oracle)
        self._fc_mats = forecast_matrices if forecast_matrices is not None else scenario.causal_forecasts
        self._niv_lookback = int(niv_lookback_steps)
        self._level_decay_phi = float(np.clip(level_decay_phi, 0.0, 0.999))
        self._con_persist_steps = max(1, int(constraint_persist_steps))

    def _diurnal_causal_indices(self, horizon: int) -> np.ndarray:
        """
        Return strictly causal indices `<= tau` matching the target time-of-day (48 SP lag):
          k == 0 -> tau
          k >= 1 -> tau + k - 48 * ceil(k / 48), clamped to [0, tau].
        """
        k = np.arange(horizon, dtype=np.int32)
        days_back = (k + 47) // 48
        src = np.where(k == 0, self.tau, self.tau + k - 48 * days_back)
        return np.clip(src, 0, self.tau)

    def get_forecast_window(self, horizon: int) -> Dict[str, np.ndarray]:
        if self.oracle:
            return super().get_forecast_window(horizon)

        t0 = self.tau
        t1 = min(self.n_steps, t0 + horizon)
        h = t1 - t0
        sc = self._scenario
        src_idx = self._diurnal_causal_indices(h)
        leads = np.arange(h, dtype=np.float64)
        decay = np.power(self._level_decay_phi, leads)
        anchor_idx = max(0, t0 - 48)
        efa_win = sc.efa_block_id[t0:t1].copy()
        same_efa_mask = efa_win == efa_win[0]

        def _from_external_matrix(key: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
            if key not in self._fc_mats:
                return None
            mat = self._fc_mats[key]
            max_h = mat.shape[1]
            if h <= max_h:
                return mat[t0, :h].astype(dtype, copy=True)
            pad = np.repeat(mat[t0, -1], h - max_h)
            return np.concatenate([mat[t0], pad]).astype(dtype, copy=False)

        def _get_level_anchored_series(
            key: str,
            clip_lo: Optional[float] = None,
            clip_hi: Optional[float] = None,
        ) -> np.ndarray:
            ext = _from_external_matrix(key, dtype=np.float64)
            if ext is not None:
                return ext
            arr = getattr(sc, key)
            base = arr[src_idx].astype(np.float64, copy=True)
            if self._level_decay_phi > 0.0 and h > 1:
                level_shift = float(arr[t0]) - float(arr[anchor_idx])
                out = base + decay * level_shift
                out[0] = float(arr[t0])
            else:
                out = base
            if clip_lo is not None or clip_hi is not None:
                lo = -np.inf if clip_lo is None else clip_lo
                hi = np.inf if clip_hi is None else clip_hi
                out = np.clip(out, lo, hi)
                out[0] = float(arr[t0])
            return out

        def _get_eac_series(key: str) -> np.ndarray:
            ext = _from_external_matrix(key, dtype=np.float64)
            if ext is not None:
                return ext
            arr = getattr(sc, key)
            out = arr[src_idx].astype(np.float64, copy=True)
            # Current 4-hour EFA clearing price is already known at tau across the active block
            out[same_efa_mask] = float(arr[t0])
            return out

        def _get_series(key: str, dtype: Any = np.float64) -> np.ndarray:
            ext = _from_external_matrix(key, dtype=dtype)
            if ext is not None:
                return ext
            arr = getattr(sc, key)
            return arr[src_idx].astype(dtype, copy=True)

        # Boundary constraint forecast: persist observed regime across short-term (3h) window
        ext_con = _from_external_matrix("boundary_constrained", dtype=bool)
        if ext_con is not None:
            fc_con = ext_con
        else:
            fc_con = sc.boundary_constrained[src_idx].astype(bool, copy=True)
            n_pers = min(h, self._con_persist_steps)
            fc_con[:n_pers] = bool(sc.boundary_constrained[t0])

        # Strictly causal Short-NIV probability from trailing history strictly `< tau`
        ext_pshort = _from_external_matrix("p_short_bm", dtype=np.float64)
        if ext_pshort is not None:
            p_short_arr = ext_pshort
        else:
            if sc.niv_is_short is not None and t0 > 0:
                hist_start = max(0, t0 - self._niv_lookback)
                hist_short = sc.niv_is_short[hist_start:t0]
                # Beta(10, 10) Bayesian shrinkage toward 50/50 prevents noisy edge swings
                p_emp = float((np.sum(hist_short) + 10.0) / (len(hist_short) + 20.0))
            else:
                p_emp = 0.50
            p_short_arr = np.full(h, np.clip(p_emp, 0.10, 0.90), dtype=np.float64)
        p_short_arr = np.where(fc_con, 0.0, p_short_arr)

        da_fc = _get_level_anchored_series("da_price", clip_lo=-180.0, clip_hi=6000.0)
        id_fc = _get_level_anchored_series("id_price", clip_lo=-180.0, clip_hi=6000.0)
        sip_fc = _get_level_anchored_series("sip_price", clip_lo=-180.0, clip_hi=6000.0)
        bm_off_fc = _get_level_anchored_series("bm_offer_price", clip_lo=-180.0, clip_hi=6000.0)
        bm_bid_fc = _get_level_anchored_series("bm_bid_price", clip_lo=-180.0, clip_hi=6000.0)
        # Prevent artificial Bid > Offer inversion when decaying extreme regime shifts
        bm_off_fc = np.maximum(bm_off_fc, bm_bid_fc + 1.0)
        bm_off_fc[0] = float(sc.bm_offer_price[t0])

        ci_fc = _get_level_anchored_series("grid_ci_g_per_kwh", clip_lo=0.0, clip_hi=600.0)

        return {
            "da_price": da_fc,
            "id_price": id_fc,
            "sip_price": sip_fc,
            "bm_offer_price": bm_off_fc,
            "bm_bid_price": bm_bid_fc,
            "eac_dcl": _get_eac_series("eac_dcl"),
            "eac_dch": _get_eac_series("eac_dch"),
            "eac_dml": _get_eac_series("eac_dml"),
            "eac_dmh": _get_eac_series("eac_dmh"),
            "eac_drl": _get_eac_series("eac_drl"),
            "eac_drh": _get_eac_series("eac_drh"),
            "eac_qr_pos": _get_eac_series("eac_qr_pos"),
            "eac_sr_pos": _get_eac_series("eac_sr_pos"),
            "grid_ci_g_per_kwh": ci_fc,
            "boundary_constrained": fc_con,
            "curtailment_cap_mw": _get_series("curtailment_cap_mw"),
            "p_short_bm": p_short_arr,
            "efa_block_id": efa_win,
        }


class HistoricalGBMarketEnv(GBMarketEnv):
    """Drop-in `GBMarketEnv` subclass using `HistoricalCausalView` for real-data runs."""

    def __init__(
        self,
        asset: Any,
        location: LocationConfig,
        scenario: MarketScenario,
        realize_bm_skips: bool = True,
        forecast_matrices: Optional[Dict[str, np.ndarray]] = None,
        level_decay_phi: float = 0.92,
    ):
        super().__init__(asset, location, scenario, realize_bm_skips=realize_bm_skips)
        self._fc_mats = forecast_matrices
        self._level_decay_phi = float(level_decay_phi)

    def get_causal_view(self, oracle: bool = False) -> CausalMarketView:
        return HistoricalCausalView(
            self.scenario,
            tau=self.t,
            oracle=oracle,
            forecast_matrices=self._fc_mats,
            level_decay_phi=self._level_decay_phi,
        )


def run_historical_crn_episode(
    asset: Any,
    location: LocationConfig,
    scenario: MarketScenario,
    strategy: Any,
    realize_bm_skips: bool = True,
    forecast_matrices: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[List[Any], Any]:
    """Run one causal historical backtest episode under Common Random Numbers."""
    env = HistoricalGBMarketEnv(
        asset, location, scenario, realize_bm_skips=realize_bm_skips, forecast_matrices=forecast_matrices
    )
    state = env.reset()
    strategy.reset()
    done = False
    while not done:
        view = env.get_causal_view(oracle=strategy.uses_oracle)
        action = strategy.act(state, view)
        state, _, done, _ = env.step(action)
    return env.records, asset


# =============================================================================
# 8. MODULAR `src/gbflex/` PACKAGE INSTALLER (--install-modules)
# =============================================================================

_MODULAR_SHIM_FILES: Dict[str, str] = {
    "src/gbflex/__init__.py": '''\
"""Great Britain Grid-Scale Flexibility Simulator (Layer 2 + Open Data Lake)."""

from gbflex._compat import (
    AssetAction,
    BESSConfig,
    BoundaryZone,
    CausalMarketView,
    ElectrolyserAsset,
    ElectrolyserConfig,
    ElectrolyserMPCStrategy,
    GBMarketEnv,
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
    SafeBESSGymEnv,
    SoCAwareHeuristicStrategy,
    build_gb_settlement_calendar,
    compute_bess_kpi,
    format_kpi_table,
    run_crn_episode,
    run_invariant_tests,
)
from gbflex.data.carbon_client import CarbonIntensityClient
from gbflex.data.elexon_client import ElexonInsightsClient
from gbflex.data.lake import GBDataLakeBuilder
from gbflex.data.neso_client import (
    NESODataClient,
    evaluate_statutory_droop_pu,
    integrate_frequency_droop_30min,
)
from gbflex.market.historical import (
    HistoricalCausalView,
    HistoricalGBMarketEnv,
    run_historical_crn_episode,
)

__all__ = [
    "AssetAction",
    "BESSConfig",
    "BoundaryZone",
    "CarbonIntensityClient",
    "CausalMarketView",
    "ElexonInsightsClient",
    "ElectrolyserAsset",
    "ElectrolyserConfig",
    "ElectrolyserMPCStrategy",
    "GBDataLakeBuilder",
    "GBMarketEnv",
    "GBScenarioGenerator",
    "H2MnFlowBattery",
    "H2MnFlowConfig",
    "H2MnFlowMPCStrategy",
    "HistoricalCausalView",
    "HistoricalGBMarketEnv",
    "LiIonBESS",
    "LocationConfig",
    "MarketScenario",
    "NESODataClient",
    "PRESET_LOCATIONS",
    "RollingMPCBESSStrategy",
    "SBCRegime",
    "SafeBESSGymEnv",
    "SoCAwareHeuristicStrategy",
    "build_gb_settlement_calendar",
    "compute_bess_kpi",
    "evaluate_statutory_droop_pu",
    "format_kpi_table",
    "integrate_frequency_droop_30min",
    "run_crn_episode",
    "run_historical_crn_episode",
    "run_invariant_tests",
]
''',
    "src/gbflex/_compat.py": '''\
"""Safe bridge allowing `src/gbflex/` to re-export the verified core engine."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gb_flex_sim import *  # noqa: F401, F403
''',
    "src/gbflex/config.py": '''\
"""Pydantic v2 YAML configuration schemas & loaders."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (  # noqa: F401
    BESSConfigSchema,
    ElectrolyserConfigSchema,
    H2MnFlowConfigSchema,
    LocationConfigSchema,
    load_asset_config,
    load_location_config,
    validate_all_configs,
)
''',
    "src/gbflex/data/calendar.py": '''\
"""DST-safe UK half-hourly settlement calendar (46/48/50 SPs)."""

from gbflex._compat import build_gb_settlement_calendar

__all__ = ["build_gb_settlement_calendar"]
''',
    "src/gbflex/data/elexon_client.py": '''\
"""Keyless Elexon Insights BMRS v1 API client."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import ElexonInsightsClient

__all__ = ["ElexonInsightsClient"]
''',
    "src/gbflex/data/carbon_client.py": '''\
"""Keyless NESO UK Carbon Intensity API client (LCHS v4 30-min gate)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import CarbonIntensityClient

__all__ = ["CarbonIntensityClient"]
''',
    "src/gbflex/data/neso_client.py": '''\
"""Rate-limited NESO CKAN client, CSV parsers & 1-second frequency droop integrator."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import (
    NESODataClient,
    evaluate_statutory_droop_pu,
    integrate_frequency_droop_30min,
)

__all__ = [
    "NESODataClient",
    "evaluate_statutory_droop_pu",
    "integrate_frequency_droop_30min",
]
''',
    "src/gbflex/data/lake.py": '''\
"""DST-safe Parquet/DuckDB GB market data lake builder."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import GBDataLakeBuilder

__all__ = ["GBDataLakeBuilder"]
''',
    "src/gbflex/market/historical.py": '''\
"""Zero-lookahead HistoricalCausalView & HistoricalGBMarketEnv backtester."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import (
    HistoricalCausalView,
    HistoricalGBMarketEnv,
    run_historical_crn_episode,
)

__all__ = [
    "HistoricalCausalView",
    "HistoricalGBMarketEnv",
    "run_historical_crn_episode",
]
''',
    "scripts/ingest_gb_data.py": '''\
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
''',
    "tests/test_stage2_data.py": '''\
"""Offline-safe Stage 2 pytest suite (DST joins, NIV, droop curves, NESO EAC, zero-lookahead)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage2_data_pipeline import (
    test_dst_46_and_50_sp_lake_alignment,
    test_elexon_and_carbon_mock_client_parsing,
    test_historical_causal_view_level_anchored_smoothness,
    test_historical_causal_view_zero_lookahead_scramble,
    test_historical_env_end_to_end_bess_backtest,
    test_neso_live_eac_ckan_mock_and_expansion,
    test_neso_local_csv_parsers_and_parquet_roundtrip,
    test_statutory_1s_frequency_droop_integration,
)
''',
    "pyproject.toml": '''\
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
# Note: On CPU-only machines (e.g. Ryzen 7 5825U), install CPU PyTorch FIRST:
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
''',
    "README.md": '''\
# GB Grid-Scale Flexibility Simulator (`gb-flex-sim`)

An open-data, strictly causal Great Britain (GB) grid-scale energy flexibility simulator built around late-2026 NESO/Elexon market rules, supporting **Li-Ion BESS** (LFP/NMC with Xu et al. piecewise wear & ASTM E1049-85 rainflow), **3-Mode PEM/Alkaline Electrolysers** (UK LCHS v4 & HAR LCHA), and **Long-Duration H2-Mn Flow Storage** (Ofgem LDES Cap-and-Floor Window 2).

## Quickstart

```powershell
# 1. Create & activate Python 3.13 virtual environment
python -m venv venv
.\\venv\\Scripts\\Activate.ps1

# 2. Install editable package (core physics + keyless open data lake)
pip install -e .

# 3. Validate all 9 YAML configs & run all 23 offline-safe pytest invariants
python config.py --validate
pytest -v

# 4. Run the 14-day synthetic GB multi-asset benchmark suite
python gb_flex_sim.py

# 5. Pull live keyless GB market data (Elexon SIP/NIV/MID + NESO EAC + Carbon Intensity) & backtest
python scripts/ingest_gb_data.py --live-demo --days 3
```

## Architecture Overview
- **`gb_flex_sim.py`**: Core Layer 2 physics, DST-safe UK calendar (`46/48/50` SPs), Option B+ probabilistic BM MILP solvers (HiGHS), and CRN benchmark scorecard.
- **`stage2_data_pipeline.py` & `src/gbflex/`**: Keyless Elexon BMRS v1, UK Carbon Intensity, and NESO CKAN EAC clients, Parquet/DuckDB lake builder, and zero-lookahead `HistoricalCausalView`.
- **`configs/`**: Pydantic v2 validated YAML profiles for 4 asset classes and 5 GB TNUoS/boundary regions (`B4`, `B6`, `EC5`, `Zone 21`, `Nursling`).
''',
    ".github/workflows/ci.yml": '''\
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
''',
}


def install_modular_package(root_dir: Path, overwrite: bool = True) -> None:
    """Write clean Stage 2 package modules into `src/gbflex/`, `scripts/`, and `tests/`."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 2 modular package files into: {root_dir}")
    for rel_path, content in _MODULAR_SHIM_FILES.items():
        target = root_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not overwrite:
            print(f"  [SKIP]  {rel_path}")
            continue
        target.write_text(content, encoding="utf-8")
        print(f"  [WRITE] {rel_path}")
    print("Done. Run `pip install -e . --no-deps` and `pytest -v` to verify!")


# =============================================================================
# 9. OFFLINE-SAFE STAGE 2 VERIFICATION TESTS (RUNNABLE DIRECTLY OR VIA PYTEST)
# =============================================================================


def test_statutory_1s_frequency_droop_integration() -> None:
    """Verify exact DC/DM/DR droop knees, signs, and 1-second -> 30-min UTC binning."""
    # Exact knee checks for DC: 50.000 -> 0, 49.985 -> 0, 49.800 -> +0.05, 49.500 -> +1.0, 50.500 -> -1.0
    dc_pts = evaluate_statutory_droop_pu(np.array([50.0, 49.985, 49.800, 49.500, 50.500]), "DC")
    assert np.allclose(dc_pts, [0.0, 0.0, 0.05, 1.0, -1.0], atol=1e-9)

    # Exact knee checks for DM & DR
    dm_pts = evaluate_statutory_droop_pu(np.array([49.900, 49.800]), "DM")
    assert np.allclose(dm_pts, [0.05, 1.0], atol=1e-9)
    dr_pts = evaluate_statutory_droop_pu(np.array([49.985, 49.800, 50.200]), "DR")
    assert np.allclose(dr_pts, [0.0, 1.0, -1.0], atol=1e-9)

    # 1,800 seconds pegged at 49.500 Hz in SP 0 -> +0.500 MWh/MW; SP 1 at 50.500 Hz -> -0.500 MWh/MW
    cal = build_gb_settlement_calendar(dt.date(2026, 10, 25), n_days=1)  # 50-SP autumn DST day!
    assert len(cal["timestamp_utc"]) == 50
    t0_sec = cal["timestamp_utc"][0].astype("datetime64[s]")
    ts_sp0 = t0_sec + np.arange(1800, dtype="timedelta64[s]")
    ts_sp1 = t0_sec + np.arange(1800, 3600, dtype="timedelta64[s]")
    all_ts = np.concatenate([ts_sp0, ts_sp1])
    all_f = np.concatenate([np.full(1800, 49.500), np.full(1800, 50.500)])
    integrated = integrate_frequency_droop_30min(all_ts, all_f, cal["timestamp_utc"], service="DC")
    assert abs(integrated[0] - 0.50) < 1e-9
    assert abs(integrated[1] - (-0.50)) < 1e-9
    assert np.all(integrated[2:] == 0.0)


def test_elexon_and_carbon_mock_client_parsing() -> None:
    """Verify Elexon SIP/NIV/MID/BOALF+BOD and Carbon Intensity parsing offline via mocks."""

    def _mock_elexon(url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if "system-prices" in url:
            return {
                "data": [
                    {"settlementPeriod": 1, "systemSellPrice": 92.5, "netImbalanceVolume": 180.0},
                    {"settlementPeriod": 2, "systemSellPrice": 35.0, "netImbalanceVolume": -240.0},
                ]
            }
        if "market-index" in url:
            return {
                "data": [
                    {"settlementDate": "2026-10-01", "settlementPeriod": 1, "dataProvider": "APXMIDP", "price": 80.0, "volume": 100.0},
                    {"settlementDate": "2026-10-01", "settlementPeriod": 1, "dataProvider": "APXMIDP", "price": 100.0, "volume": 300.0},
                    {"settlementDate": "2026-10-01", "settlementPeriod": 2, "dataProvider": "APXMIDP", "price": 50.0, "volume": 200.0},
                ]
            }
        if "/datasets/BOALF" in url:
            return {
                "data": [
                    {"bmUnit": "T_BESS1", "settlementPeriodFrom": 1, "levelFrom": 0.0, "levelTo": 50.0},
                    {"bmUnit": "T_BESS1", "settlementPeriodFrom": 2, "levelFrom": 0.0, "levelTo": -40.0},
                ]
            }
        if "/datasets/BOD" in url:
            return {
                "data": [
                    {"bmUnit": "T_BESS1", "settlementPeriod": 1, "pairId": 1, "offer": 145.0, "bid": 40.0},
                    {"bmUnit": "T_BESS1", "settlementPeriod": 2, "pairId": -1, "offer": 120.0, "bid": -22.0},
                ]
            }
        return {"data": []}

    elexon = ElexonInsightsClient(http_get_fn=_mock_elexon)
    day = dt.date(2026, 10, 1)
    sip = elexon.fetch_system_prices(day, 1)
    mid = elexon.fetch_market_index(day, 1)
    bm = elexon.fetch_bm_indicative_prices(day, 1)

    assert len(sip) == 2 and sip[0]["net_imbalance_volume"] == 180.0 and sip[1]["net_imbalance_volume"] == -240.0
    # Volume-weighted MID for SP 1: (80*100 + 100*300)/400 = 95.0
    assert abs(mid[0]["id_price"] - 95.0) < 1e-9
    assert abs(bm[0]["bm_offer_price"] - 145.0) < 1e-9
    assert abs(bm[1]["bm_bid_price"] - (-22.0)) < 1e-9

    def _mock_carbon(url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "data": [
                {"from": "2026-10-01T00:00Z", "intensity": {"forecast": 110, "actual": 98}},
                {"from": "2026-10-01T00:30Z", "intensity": {"forecast": 105, "actual": None}},
            ]
        }

    carbon = CarbonIntensityClient(http_get_fn=_mock_carbon)
    ci = carbon.fetch_intensity(dt.datetime(2026, 10, 1, 0, 0), dt.datetime(2026, 10, 1, 1, 0))
    assert len(ci) == 2 and ci[0]["grid_ci_g_per_kwh"] == 98.0 and ci[1]["grid_ci_g_per_kwh"] == 105.0


def test_dst_46_and_50_sp_lake_alignment() -> None:
    """Verify exact zero-NaN, zero-duplicate alignment across March (46-SP) and October (50-SP) DST days."""
    builder = GBDataLakeBuilder()
    for start_d, expected_sps in ((dt.date(2026, 3, 29), 46), (dt.date(2026, 10, 25), 50)):
        cal = build_gb_settlement_calendar(start_d, n_days=1)
        assert len(cal["timestamp_utc"]) == expected_sps

        sip_recs = [
            {
                "settlement_date": start_d,
                "settlement_period": sp_i,
                "sip_price": 50.0 + sp_i,
                "net_imbalance_volume": 100.0 if (sp_i % 2 == 1) else -100.0,
            }
            for sp_i in range(1, expected_sps + 1)
        ]
        mid_recs = [
            {"settlement_date": start_d, "settlement_period": sp_i, "id_price": 45.0 + sp_i}
            for sp_i in range(1, expected_sps + 1)
        ]
        ci_recs = [
            {"timestamp_utc": ts, "grid_ci_g_per_kwh": 35.0 + i}
            for i, ts in enumerate(cal["timestamp_utc"])
        ]

        sc, audit = builder.build_scenario_from_records(
            start_date=start_d,
            n_days=1,
            sip_records=sip_recs,
            mid_records=mid_recs,
            carbon_records=ci_recs,
        )
        assert sc.n_steps == expected_sps
        assert audit["missing_sip"] == 0 and audit["missing_niv"] == 0 and audit["missing_ci"] == 0
        assert sc.niv_is_short is not None
        assert bool(sc.niv_is_short[0]) is True and bool(sc.niv_is_short[1]) is False
        assert bool(np.all(np.isfinite(sc.da_price))) and bool(np.all(np.isfinite(sc.sip_price)))


def test_historical_causal_view_zero_lookahead_scramble() -> None:
    """
    Verify `HistoricalCausalView` produces bit-identical forecasts and MPC actions
    when ALL realized future arrays (`t > tau`) AND `niv_is_short[tau:]` are scrambled.
    """
    builder = GBDataLakeBuilder()
    start_d = dt.date(2026, 10, 1)
    cal = build_gb_settlement_calendar(start_d, n_days=3)
    T = len(cal["timestamp_utc"])
    rng = np.random.default_rng(1234)

    sip_recs, mid_recs, ci_recs = [], [], []
    for i in range(T):
        hr = ((int(cal["settlement_period"][i]) - 1) * 0.5) % 24.0
        base = 55.0 + 45.0 * math.exp(-0.5 * ((hr - 18.0) / 2.0) ** 2)
        sip_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "sip_price": base + float(rng.normal(0.0, 12.0)),
            "net_imbalance_volume": float(rng.normal(0.0, 300.0)),
        })
        mid_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "id_price": base,
        })
        ci_recs.append({"timestamp_utc": cal["timestamp_utc"][i], "grid_ci_g_per_kwh": 90.0})

    sc_a, _ = builder.build_scenario_from_records(start_d, 3, sip_recs, mid_recs, ci_recs, seed=7)
    tau = 52
    n_fut = T - tau - 1
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        sip_price=sc_a.sip_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        eac_dcl=sc_a.eac_dcl.copy(),
        boundary_constrained=sc_a.boundary_constrained.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-300.0, 2000.0, size=n_fut)
    sc_b.sip_price[tau + 1 :] = rng.uniform(-300.0, 3000.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(0.0, 3000.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng.uniform(-300.0, 200.0, size=n_fut)
    sc_b.eac_dcl[tau + 1 :] = rng.uniform(0.0, 80.0, size=n_fut)
    sc_b.boundary_constrained[tau + 1 :] = ~sc_b.boundary_constrained[tau + 1 :]
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    v_a = HistoricalCausalView(sc_a, tau=tau, oracle=False)
    v_b = HistoricalCausalView(sc_b, tau=tau, oracle=False)
    fc_a = v_a.get_forecast_window(48)
    fc_b = v_b.get_forecast_window(48)
    for key in fc_a:
        assert np.array_equal(fc_a[key], fc_b[key]), f"Lookahead leak detected in HistoricalCausalView[{key!r}]!"

    cfg = BESSConfig()
    state = LiIonBESS(cfg).get_state()
    mpc_a = RollingMPCBESSStrategy("Hist-MPC-A", cfg, horizon_steps=48, uses_oracle=False)
    mpc_b = RollingMPCBESSStrategy("Hist-MPC-B", cfg, horizon_steps=48, uses_oracle=False)
    assert mpc_a.act(state, v_a) == mpc_b.act(state, v_b), "MPC leaked future historical data!"


def test_historical_causal_view_level_anchored_smoothness() -> None:
    """
    Verify Level-Anchored Diurnal Persistence eliminates the artificial k=0 -> k=1
    price/CI cliff when today's weather regime shifts sharply vs. yesterday, while
    smoothly decaying back toward yesterday's diurnal curve over 24 hours.
    """
    builder = GBDataLakeBuilder()
    start_d = dt.date(2026, 10, 1)
    cal = build_gb_settlement_calendar(start_d, n_days=3)
    T = len(cal["timestamp_utc"])
    sip_recs, mid_recs, ci_recs = [], [], []
    for i in range(T):
        # Day 0: windy (-£40/MWh, 25 g/kWh); Day 1+: calm Dunkelflaute (£450/MWh, 220 g/kWh)
        is_day0 = i < 48
        p_val = -40.0 if is_day0 else 450.0
        ci_val = 25.0 if is_day0 else 220.0
        sip_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "sip_price": p_val,
            "net_imbalance_volume": -100.0 if is_day0 else 250.0,
        })
        mid_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "id_price": p_val,
        })
        ci_recs.append({"timestamp_utc": cal["timestamp_utc"][i], "grid_ci_g_per_kwh": ci_val})

    sc, _ = builder.build_scenario_from_records(start_d, 3, sip_recs, mid_recs, ci_recs, seed=9)
    tau = 48  # First SP of Day 1: today=£450, yesterday=-£40
    view = HistoricalCausalView(sc, tau=tau, oracle=False, level_decay_phi=0.92)
    fc = view.get_forecast_window(48)

    # Exact observation at k=0, smooth continuity at k=1 (no £490 cliff!), monotonic decay
    assert abs(fc["da_price"][0] - 450.0) < 1e-9
    expected_k1 = -40.0 + 0.92 * (450.0 - (-40.0))  # £410.80/MWh
    assert abs(fc["da_price"][1] - expected_k1) < 1e-6
    assert fc["da_price"][1] > 400.0
    assert fc["da_price"][24] < fc["da_price"][6] < fc["da_price"][1]
    assert abs(fc["grid_ci_g_per_kwh"][0] - 220.0) < 1e-9
    assert fc["grid_ci_g_per_kwh"][1] > 195.0


def test_neso_local_csv_parsers_and_parquet_roundtrip() -> None:
    """
    Verify local NESO DA, long-format EAC, OTF boundary constraint, and Stage 5
    PSA skip-rate CSV parsers plus compressed Parquet save/load roundtrip.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        da_csv = tmp / "da.csv"
        da_csv.write_text(
            "timestamp_utc,da_price\n"
            "2026-10-01T00:00:00Z,42.5\n"
            "2026-10-01T01:00:00Z,38.0\n",
            encoding="utf-8",
        )
        eac_csv = tmp / "eac.csv"
        eac_csv.write_text(
            "deliveryStart,deliveryEnd,auctionProduct,clearingPrice\n"
            "2026-10-01T00:00:00Z,2026-10-01T04:00:00Z,DCL,6.25\n"
            "2026-10-01T00:00:00Z,2026-10-01T04:00:00Z,DRH,-9.10\n",
            encoding="utf-8",
        )
        otf_csv = tmp / "otf.csv"
        otf_csv.write_text(
            "timestamp_utc,boundary,flow_mw,limit_mw,curtailment_mw\n"
            "2026-10-01T00:00:00Z,B6,5900,6000,320\n"
            "2026-10-01T00:30:00Z,B6,3000,6000,320\n",
            encoding="utf-8",
        )
        skip_csv = tmp / "skips.csv"
        skip_csv.write_text("date,skip_rate\n2026-10-01,47.0\n2026-10-02,49.0\n", encoding="utf-8")

        da_map = NESODataClient.load_da_prices_csv(da_csv)
        eac_map = NESODataClient.load_eac_prices_csv(eac_csv)
        otf_map = NESODataClient.load_otf_constraints_csv(otf_csv, boundary_name="B6")
        mean_skip = NESODataClient.load_skip_rate_csv(skip_csv)

        ts0 = np.datetime64("2026-10-01T00:00", "m")
        ts1 = np.datetime64("2026-10-01T00:30", "m")
        assert abs(da_map[ts0] - 42.5) < 1e-9
        assert abs(eac_map[ts0]["eac_dcl"] - 6.25) < 1e-9
        assert abs(eac_map[ts1]["eac_drh"] - (-9.10)) < 1e-9
        assert otf_map[ts0] == (True, 320.0) and otf_map[ts1] == (False, 320.0)
        assert abs(mean_skip - 0.48) < 1e-9

        builder = GBDataLakeBuilder(lake_dir=tmp / "lake")
        sc, _ = builder.build_scenario_from_records(
            start_date=dt.date(2026, 10, 1),
            n_days=1,
            sip_records=[{"settlement_date": dt.date(2026, 10, 1), "settlement_period": 1, "sip_price": 75.0, "net_imbalance_volume": -50.0}],
            mid_records=[{"settlement_date": dt.date(2026, 10, 1), "settlement_period": 1, "id_price": 45.0}],
            carbon_records=[{"timestamp_utc": ts0, "grid_ci_g_per_kwh": 32.0}],
            da_map=da_map,
            eac_map=eac_map,
            otf_map=otf_map,
            location=PRESET_LOCATIONS["scotland_south_b6"],
        )
        # 2026-10-01 is in UK BST (UTC+1), so SP 1 starts at 2026-09-30T23:00Z
        # and 2026-10-01T00:00Z / 00:30Z align cleanly onto indices 2 and 3.
        idx0 = int(np.where(sc.timestamp_utc == ts0)[0][0])
        idx1 = int(np.where(sc.timestamp_utc == ts1)[0][0])
        assert idx0 == 2 and idx1 == 3
        assert abs(sc.da_price[idx0] - 42.5) < 1e-9
        assert abs(sc.eac_dcl[idx0] - 6.25) < 1e-9
        assert abs(sc.eac_drh[idx1] - (-9.10)) < 1e-9
        assert bool(sc.boundary_constrained[idx0]) is True and bool(sc.boundary_constrained[idx1]) is False

        if HAS_PANDAS and HAS_PYARROW:
            pq_file = builder.save_scenario_parquet(sc, tmp / "lake" / "roundtrip.parquet")
            sc_reloaded = builder.load_scenario_parquet(pq_file)
            assert sc_reloaded.n_steps == sc.n_steps
            assert np.allclose(sc_reloaded.da_price, sc.da_price)
            assert np.allclose(sc_reloaded.eac_drh, sc.eac_drh)
            assert np.array_equal(sc_reloaded.boundary_constrained, sc.boundary_constrained)
            assert np.array_equal(sc_reloaded.niv_is_short, sc.niv_is_short)


def test_neso_live_eac_ckan_mock_and_expansion() -> None:
    """
    Verify live keyless NESO EAC `datastore_search_sql` parsing (including PQR/PSR),
    4-hour EFA `[deliveryStart, deliveryEnd)` expansion onto 8 half-hourly UTC slots,
    and zero missing EAC values when aligned onto the GB settlement spine.
    """
    captured_sql: List[str] = []

    def _mock_neso_sql(url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        assert "datastore_search_sql" in url
        assert params is not None and "sql" in params
        captured_sql.append(str(params["sql"]))
        return {
            "success": True,
            "result": {
                "records": [
                    {
                        "auctionProduct": "DCL",
                        "deliveryStart": "2026-10-01T00:00:00Z",
                        "deliveryEnd": "2026-10-01T04:00:00Z",
                        "clearingPrice": 5.25,
                    },
                    {
                        "auctionProduct": "DRH",
                        "deliveryStart": "2026-10-01T00:00:00Z",
                        "deliveryEnd": "2026-10-01T04:00:00Z",
                        "clearingPrice": -7.80,
                    },
                    {
                        "auctionProduct": "PQR",
                        "deliveryStart": "2026-10-01T00:00:00Z",
                        "deliveryEnd": "2026-10-01T00:30:00Z",
                        "clearingPrice": 6.40,
                    },
                    {
                        "auctionProduct": "PSR",
                        "deliveryStart": "2026-10-01T00:00:00Z",
                        "deliveryEnd": "2026-10-01T04:00:00Z",
                        "clearingPrice": 4.10,
                    },
                ]
            },
        }

    client = NESODataClient(http_get_fn=_mock_neso_sql)
    eac_map = client.fetch_eac_prices(dt.datetime(2026, 10, 1, 0, 0), dt.datetime(2026, 10, 1, 4, 0))

    assert len(captured_sql) == 1
    assert "2026-09-30T20:00:00Z" in captured_sql[0]  # 4-hour backward padding for 23:00Z EFA block
    # 4-hour DCL/DRH/PSR block must expand cleanly onto all 8 half-hourly UTC slots
    assert len(eac_map) == 8
    ts0 = np.datetime64("2026-10-01T00:00", "m")
    ts7 = np.datetime64("2026-10-01T03:30", "m")
    assert abs(eac_map[ts0]["eac_dcl"] - 5.25) < 1e-9
    assert abs(eac_map[ts7]["eac_dcl"] - 5.25) < 1e-9
    assert abs(eac_map[ts7]["eac_drh"] - (-7.80)) < 1e-9
    assert abs(eac_map[ts0]["eac_qr_pos"] - 6.40) < 1e-9
    assert "eac_qr_pos" not in eac_map[ts7]  # 30-min PQR only covers 00:00 slot
    assert abs(eac_map[ts7]["eac_sr_pos"] - 4.10) < 1e-9


def test_historical_env_end_to_end_bess_backtest() -> None:
    """Verify full 2-day historical backtest via `HistoricalGBMarketEnv` achieves 0 violations & 0 imbalance."""
    builder = GBDataLakeBuilder()
    start_d = dt.date(2026, 10, 1)
    cal = build_gb_settlement_calendar(start_d, n_days=2)
    T = len(cal["timestamp_utc"])
    sip_recs, mid_recs, ci_recs = [], [], []
    for i in range(T):
        hr = ((int(cal["settlement_period"][i]) - 1) * 0.5) % 24.0
        da = 40.0 + 75.0 * math.exp(-0.5 * ((hr - 18.0) / 1.8) ** 2) - 25.0 * math.exp(-0.5 * ((hr - 3.0) / 2.0) ** 2)
        sip_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "sip_price": da + (20.0 if hr >= 16.0 else -15.0),
            "net_imbalance_volume": 250.0 if hr >= 16.0 else -200.0,
        })
        mid_recs.append({
            "settlement_date": cal["settlement_date"][i],
            "settlement_period": int(cal["settlement_period"][i]),
            "id_price": da,
        })
        ci_recs.append({"timestamp_utc": cal["timestamp_utc"][i], "grid_ci_g_per_kwh": 85.0})

    sc, _ = builder.build_scenario_from_records(start_d, 2, sip_recs, mid_recs, ci_recs, seed=2026)
    loc = PRESET_LOCATIONS["south_wales_z21"]
    cfg = BESSConfig()
    bess = LiIonBESS(cfg)
    strat = RollingMPCBESSStrategy("Skip-Aware 48h MPC", cfg, horizon_steps=48, alpha_bm_acc=0.53)
    recs, done_bess = run_historical_crn_episode(bess, loc, sc, strat)
    assert isinstance(done_bess, LiIonBESS)
    assert len(recs) == T
    assert done_bess.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in recs) < 1e-4
    assert sum(r.net_profit_gbp for r in recs) > 0.0


def run_all_stage2_tests() -> None:
    """Execute all 8 offline Stage 2 verification checks."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. Statutory 1s Frequency Droop Integration (DC/DM/DR + 50-SP DST)", test_statutory_1s_frequency_droop_integration),
        ("2. Elexon (SIP/NIV/MID/BOALF+BOD) & Carbon Intensity Mock Parsing", test_elexon_and_carbon_mock_client_parsing),
        ("3. Exact DST 46-SP (Mar) & 50-SP (Oct) Lake Alignment", test_dst_46_and_50_sp_lake_alignment),
        ("4. HistoricalCausalView Zero-Lookahead Scramble Invariant", test_historical_causal_view_zero_lookahead_scramble),
        ("5. HistoricalCausalView Level-Anchored Diurnal Smoothness", test_historical_causal_view_level_anchored_smoothness),
        ("6. NESO DA/EAC/OTF/Skip-Rate CSV Parsers & Parquet Roundtrip", test_neso_local_csv_parsers_and_parquet_roundtrip),
        ("7. NESO Live EAC CKAN SQL Parsing (PQR/PSR) & 4h EFA Expansion", test_neso_live_eac_ckan_mock_and_expansion),
        ("8. End-to-End HistoricalGBMarketEnv BESS Backtest (0 Viol/0 Imb)", test_historical_env_end_to_end_bess_backtest),
    ]
    print("=" * 84)
    print("RUNNING STAGE 2 OPEN DATA LAKE & HISTORICAL BACKTEST TESTS (OFFLINE-SAFE)")
    print("=" * 84)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 84)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 2 TESTS PASSED!")


# =============================================================================
# 10. LIVE KEYLESS GB BACKTEST DEMO & CLI ENTRYPOINT
# =============================================================================


def run_live_gb_demo(
    start_date: dt.date,
    n_days: int,
    location_key: str = "south_wales_z21",
    da_csv: Optional[str] = None,
    eac_csv: Optional[str] = None,
    otf_csv: Optional[str] = None,
    include_bm_stacks: bool = False,
    fetch_live_eac: bool = True,
) -> None:
    """Pull real keyless Elexon + NESO EAC + Carbon Intensity data and run a BESS Strategy Ladder."""
    loc = PRESET_LOCATIONS[location_key]
    builder = GBDataLakeBuilder()
    print(f"Fetching {n_days}-day live keyless GB market window starting {start_date.isoformat()} ({loc.name})...")
    t0 = time.perf_counter()
    sc, audit, pq_path = builder.ingest_live_window(
        start_date=start_date,
        n_days=n_days,
        location=loc,
        da_csv_path=da_csv,
        eac_csv_path=eac_csv,
        otf_csv_path=otf_csv,
        include_bm_stacks=include_bm_stacks,
        fetch_live_eac=fetch_live_eac,
        save_parquet=True,
    )
    print(
        f"Ingested {sc.n_steps} SPs in {time.perf_counter() - t0:.1f}s | Audit: {audit} | "
        f"DA: £{sc.da_price.min():.1f}..£{sc.da_price.max():.1f}/MWh | "
        f"DCL/DRL mean: £{sc.eac_dcl.mean():.2f}/£{sc.eac_drl.mean():.2f}/MW/h | "
        f"Short NIV: {100.0 * float(np.mean(sc.niv_is_short)):.1f}%"
    )
    if pq_path is not None:
        print(f"Cached Parquet lake file: {pq_path}")

    cfg = BESSConfig()
    ladder = [
        (RollingMPCBESSStrategy("0. Oracle MILP (0% Skip Ceiling)", cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), False),
        (RollingMPCBESSStrategy("0b. Oracle MILP (47% Realized Skips)", cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), True),
        (RollingMPCBESSStrategy("4. Skip-Aware 48h MPC (Real Data)", cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), True),
        (SoCAwareHeuristicStrategy(cfg, eac_share=0.35), True),
    ]
    results = []
    for strat, sk in ladder:
        recs, ast = run_historical_crn_episode(LiIonBESS(cfg), loc, sc, strat, realize_bm_skips=sk)
        assert isinstance(ast, LiIonBESS)
        results.append((strat.name, recs, ast, getattr(strat, "solve_times_ms", [])))

    yrs = (len(results[0][1]) * 0.5) / 8760.0
    oracle_net_k = sum(r.net_profit_gbp for r in results[0][1]) / (cfg.p_max_mw * 1000.0 * yrs)
    kpis = [compute_bess_kpi(n, r, a, oracle_net_k, tm) for n, r, a, tm in results]
    print("\n" + format_kpi_table(kpis))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 Open GB Market Data Lake, Package Installer & Historical Backtester."
    )
    parser.add_argument("--test", action="store_true", help="Run all 7 offline Stage 2 verification tests.")
    parser.add_argument("--install-modules", action="store_true", help="Write modular Stage 2 files into src/gbflex/, scripts/, and tests/.")
    parser.add_argument("--live-demo", action="store_true", help="Fetch real keyless Elexon + Carbon Intensity data and run a BESS backtest.")
    parser.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD for --live-demo (defaults to 7 days ago).")
    parser.add_argument("--days", type=int, default=3, help="Number of days for --live-demo (default: 3).")
    parser.add_argument("--location", type=str, default="south_wales_z21", choices=sorted(PRESET_LOCATIONS.keys()), help="GB location preset.")
    parser.add_argument("--da-csv", type=str, default=None, help="Optional local Nord Pool / NESO DA price CSV.")
    parser.add_argument("--eac-csv", type=str, default=None, help="Optional local NESO EAC clearing price CSV.")
    parser.add_argument("--otf-csv", type=str, default=None, help="Optional local NESO OTF boundary limits CSV.")
    parser.add_argument("--include-bm-stacks", action="store_true", help="Also download Elexon BOALF+BOD stacks (slower).")
    parser.add_argument("--no-live-eac", action="store_true", help="Disable live NESO CKAN EAC query and use fallback defaults.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if not (args.test or args.install_modules or args.live_demo):
        run_all_stage2_tests()
        return

    if args.install_modules:
        install_modular_package(args.root, overwrite=True)

    if args.test:
        run_all_stage2_tests()

    if args.live_demo:
        start_d = (
            dt.date.fromisoformat(args.start)
            if args.start
            else (dt.date.today() - dt.timedelta(days=args.days + 4))
        )
        run_live_gb_demo(
            start_date=start_d,
            n_days=args.days,
            location_key=args.location,
            da_csv=args.da_csv,
            eac_csv=args.eac_csv,
            otf_csv=args.otf_csv,
            include_bm_stacks=args.include_bm_stacks,
            fetch_live_eac=(not args.no_live_eac),
        )


if __name__ == "__main__":
    main()