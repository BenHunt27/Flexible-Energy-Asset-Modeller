"""
Stage 4: Causal Probabilistic Forecasting & Correlated Scenario Engine
======================================================================

Implements the Milestone 4 forecasting and stochastic scenario layer for
`FlexibilitySimulator` (`src/gbflex/forecasting/`), plugging zero-lookahead
probabilistic forecasts directly into `MarketScenario.causal_forecasts` and
`HistoricalCausalView` / `RollingMPCBESSStrategy`.

Key Components Implemented:
1. Point-in-Time Weather Vintage Index (`CausalVintageTable`):
   Stores Elexon `WINDFOR` (wind) / `NDF` (demand) forecast vintages with exact
   `publish_time_utc`, guaranteeing strict `publish_time_utc <= timestamp_utc[tau]`
   retrieval so future weather revisions can NEVER leak into backtests.
2. Fast Linear Benchmark (`LEARPriceForecaster`):
   LASSO Estimated AutoRegressive (LEAR) multi-horizon price forecaster using
   `scikit-learn` (`LassoLarsIC` / `Ridge`) with a pure-NumPy ridge fallback for
   minimal CI environments.
3. Production Probabilistic Forecaster (`CausalGBForecaster`):
   Global lead-indexed walk-forward expanding-window LightGBM forecaster
   producing strictly non-crossing **P10 / P50 / P90** Day-Ahead price quantiles,
   Intraday/SIP/BM Bid & Offer forecasts, LCHS v4 Grid Carbon Intensity, Boundary
   Constraint probabilities, and calibrated Short-NIV (`p_short_bm`) probabilities.
   Enforces strict fold label isolation (`target_idx <= t_cut` for prices/CI and
   `target_idx < t_cut` for NIV so even current-SP NIV never leaks at Gate Closure).
4. Pay-as-Bid BM Acceptance Classifier (`BMAcceptanceClassifier`):
   Calibrated LightGBM (or logistic fallback) classifier estimating acceptance
   probability `p_acc(price, state)` as a function of bid/offer spread vs. DA/SIP,
   boundary congestion, and SBC regime, plus closed-form optimal bid/offer pricing
   `argmax_pi p_acc(pi, x) * (pi - v_t)`.
5. Correlated 4-Layer Scenario Engine (`CorrelatedScenarioEngine`):
   - Empirical AR(1) + EWMA volatility calibration & Student-t copula sampling
     (capturing joint heavy-tail wind-crash / price-spike / CI-spike dependence)
   - Circular multi-day block bootstrap onto exact 46/48/50-SP UK DST calendars
   - Multi-scenario correlated forecast fans anchored at `tau` for Stage 6 CVaR MPC.
6. 10 Offline-Safe Verification Tests & 2030 Forecast-Lift Demo:
   Proves bit-identical zero-lookahead invariance under full `t > tau` + NIV +
   future-vintage scrambles, quantile non-crossing/calibration, BM acceptance
   monotonicity, Student-t tail dependence, and realized BESS £k/MW/yr uplift
   over Stage 3 weather-blind persistence.

CLI Usage:
    # 1. Install optional Stage 4 ML libraries locally (optional; tests pass even without them):
    pip install lightgbm scikit-learn

    # 2. Wire modular files into src/gbflex/forecasting/, scripts/, tests/ & run all 10 tests:
    python stage4_forecasting_pipeline.py --install-modules --test

    # 3. Run the 2030 North Scotland B4 Forecast-Lift Strategy Ladder Demo:
    python stage4_forecasting_pipeline.py --demo
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import datetime as dt
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

# Optional ML libraries (full LightGBM + scikit-learn locally; clean NumPy fallback in minimal CI)
try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None  # type: ignore[assignment]
    HAS_LIGHTGBM = False

try:
    from sklearn.linear_model import LassoLarsIC, LogisticRegression, Ridge

    HAS_SKLEARN = True
except ImportError:
    LassoLarsIC = None  # type: ignore[assignment]
    LogisticRegression = None  # type: ignore[assignment]
    Ridge = None  # type: ignore[assignment]
    HAS_SKLEARN = False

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
from pypsa_gb_bridge import (
    PyPSAGBBridge,
    PyPSAGBBridgeConfig,
    generate_mock_pypsa_2030_exports,
)
from stage2_data_pipeline import (
    HistoricalCausalView,
    run_historical_crn_episode,
)


# =============================================================================
# 1. UTILITIES: TIMESTAMP CONVERSION, SCENARIO SLICING & FALLBACK MODELS
# =============================================================================


def _to_dt64m(value: Any) -> np.datetime64:
    """Normalize ISO string / datetime / datetime64 into UTC minute-precision `np.datetime64`."""
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[m]")
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return np.datetime64(value, "m")
    raw = str(value).strip().replace("Z", "+00:00").replace(" ", "T")
    parsed = dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return np.datetime64(parsed, "m")


def slice_market_scenario(
    scenario: MarketScenario,
    start_idx: int,
    end_idx: int,
    causal_forecasts: Optional[Dict[str, np.ndarray]] = None,
) -> MarketScenario:
    """
    Slice a `MarketScenario` cleanly over `[start_idx, end_idx)` (e.g., to isolate
    an out-of-sample walk-forward evaluation window while preserving CRN draws).
    """
    if not (0 <= start_idx < end_idx <= scenario.n_steps):
        raise ValueError(f"Invalid slice [{start_idx}, {end_idx}) for scenario of length {scenario.n_steps}.")
    sl = slice(start_idx, end_idx)
    n_sub = end_idx - start_idx

    if causal_forecasts is not None:
        sub_fc = {k: v[sl].copy() if len(v) == scenario.n_steps else v.copy() for k, v in causal_forecasts.items()}
    else:
        sub_fc = {k: v[sl].copy() for k, v in scenario.causal_forecasts.items()}

    efa_sub = scenario.efa_block_id[sl].copy()
    if len(efa_sub) > 0:
        efa_sub = efa_sub - efa_sub[0]

    return MarketScenario(
        n_steps=n_sub,
        timestamp_utc=scenario.timestamp_utc[sl].copy(),
        settlement_date=scenario.settlement_date[sl].copy(),
        settlement_period=scenario.settlement_period[sl].copy(),
        efa_block_id=efa_sub,
        da_price=scenario.da_price[sl].copy(),
        id_price=scenario.id_price[sl].copy(),
        sip_price=scenario.sip_price[sl].copy(),
        bm_offer_price=scenario.bm_offer_price[sl].copy(),
        bm_bid_price=scenario.bm_bid_price[sl].copy(),
        eac_dcl=scenario.eac_dcl[sl].copy(),
        eac_dch=scenario.eac_dch[sl].copy(),
        eac_dml=scenario.eac_dml[sl].copy(),
        eac_dmh=scenario.eac_dmh[sl].copy(),
        eac_drl=scenario.eac_drl[sl].copy(),
        eac_drh=scenario.eac_drh[sl].copy(),
        eac_qr_pos=scenario.eac_qr_pos[sl].copy(),
        eac_sr_pos=scenario.eac_sr_pos[sl].copy(),
        grid_ci_g_per_kwh=scenario.grid_ci_g_per_kwh[sl].copy(),
        boundary_constrained=scenario.boundary_constrained[sl].copy(),
        curtailment_cap_mw=scenario.curtailment_cap_mw[sl].copy(),
        freq_energy_draw_pu=scenario.freq_energy_draw_pu[sl].copy(),
        bm_skip_uniform=scenario.bm_skip_uniform[sl].copy(),
        forecast_noise_matrix=scenario.forecast_noise_matrix[sl].copy(),
        causal_forecasts=sub_fc,
        niv_is_short=scenario.niv_is_short[sl].copy() if scenario.niv_is_short is not None else None,
    )


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Exact quantile pinball (check) loss for probabilistic forecast evaluation."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


class _NumpyRidgeRegressor:
    """Fast, deterministic L2-regularized linear model with standardization (zero external deps)."""

    def __init__(self, alpha: float = 5.0):
        self.alpha = float(alpha)
        self._mean: np.ndarray = np.array([])
        self._std: np.ndarray = np.array([])
        self._coef: np.ndarray = np.array([])
        self._intercept: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyRidgeRegressor":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        self._mean = np.mean(Xf, axis=0)
        self._std = np.std(Xf, axis=0)
        self._std = np.where(self._std < 1e-8, 1.0, self._std)
        Xs = (Xf - self._mean) / self._std
        self._intercept = float(np.mean(yf))
        yc = yf - self._intercept
        n_feat = Xs.shape[1]
        gram = Xs.T @ Xs + self.alpha * np.eye(n_feat, dtype=np.float64)
        self._coef = np.linalg.solve(gram, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        Xs = (Xf - self._mean) / self._std
        return self._intercept + Xs @ self._coef


class _NumpyLogisticClassifier:
    """Fast L2-regularized Newton-IRLS binary logistic classifier (pure NumPy fallback)."""

    def __init__(self, reg_lambda: float = 1.0, max_iter: int = 25):
        self.reg_lambda = float(reg_lambda)
        self.max_iter = int(max_iter)
        self._mean: np.ndarray = np.array([])
        self._std: np.ndarray = np.array([])
        self._w: np.ndarray = np.array([])
        self._const_prob: Optional[float] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyLogisticClassifier":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        self._mean = np.mean(Xf, axis=0)
        self._std = np.std(Xf, axis=0)
        self._std = np.where(self._std < 1e-8, 1.0, self._std)
        pos_rate = float(np.mean(yf))
        if pos_rate <= 1e-6 or pos_rate >= 1.0 - 1e-6:
            self._const_prob = float(np.clip(pos_rate, 0.01, 0.99))
            return self
        self._const_prob = None
        Xs = (Xf - self._mean) / self._std
        Xa = np.hstack([np.ones((len(Xs), 1), dtype=np.float64), Xs])
        d = Xa.shape[1]
        w = np.zeros(d, dtype=np.float64)
        w[0] = math.log(pos_rate / (1.0 - pos_rate))
        pen = np.eye(d, dtype=np.float64) * self.reg_lambda
        pen[0, 0] = 0.0  # Do not regularize intercept

        for _ in range(self.max_iter):
            z = np.clip(Xa @ w, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            W = np.maximum(p * (1.0 - p), 1e-6)
            grad = Xa.T @ (p - yf) + pen @ w
            hess = (Xa.T * W) @ Xa + pen + 1e-6 * np.eye(d)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        self._w = w
        return self

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        if self._const_prob is not None:
            return np.full(len(Xf), self._const_prob, dtype=np.float64)
        Xs = (Xf - self._mean) / self._std
        Xa = np.hstack([np.ones((len(Xs), 1), dtype=np.float64), Xs])
        z = np.clip(Xa @ self._w, -25.0, 25.0)
        return 1.0 / (1.0 + np.exp(-z))


# =============================================================================
# 2. POINT-IN-TIME CAUSAL WEATHER / WINDFOR VINTAGE TABLE
# =============================================================================


class CausalVintageTable:
    """
    Strictly point-in-time exogenous forecast vintage store (Elexon `WINDFOR`,
    `NDF`, or simulated weather-model runs).

    Stores entries `(publish_time_utc, target_time_utc, value)`. When queried at
    decision time `cutoff_utc = timestamp_utc[tau]` for a future `target_utc`,
    returns ONLY the latest vintage satisfying `publish_time_utc <= cutoff_utc`
    (with hourly fallback if `WINDFOR` is hourly and spine is 30-min).
    """

    def __init__(self, default_value: float = 0.0):
        self.default_value = float(default_value)
        # target_min_int -> (sorted list of publish_min_int, aligned list of float values)
        self._by_target: Dict[int, Tuple[List[int], List[float]]] = {}
        self._frozen_sorted: bool = True

    @staticmethod
    def _to_int_min(ts: Any) -> int:
        return int(_to_dt64m(ts).astype(np.int64))

    def add_vintages(
        self,
        records: Sequence[Dict[str, Any]],
        publish_key: str = "publish_time_utc",
        target_key: str = "target_time_utc",
        value_key: str = "wind_forecast_mw",
    ) -> "CausalVintageTable":
        """Bulk-insert forecast vintage rows (e.g. direct output of `ElexonInsightsClient.fetch_wind_forecast_vintages`)."""
        raw_buckets: Dict[int, List[Tuple[int, float]]] = {}
        for row in records:
            p_raw = row.get(publish_key)
            t_raw = row.get(target_key)
            v_raw = row.get(value_key)
            if p_raw is None or t_raw is None or v_raw is None:
                continue
            p_int = self._to_int_min(p_raw)
            t_int = self._to_int_min(t_raw)
            val = float(v_raw)
            if not math.isfinite(val):
                continue
            raw_buckets.setdefault(t_int, []).append((p_int, val))

        for t_int, pairs in raw_buckets.items():
            existing = self._by_target.get(t_int)
            if existing is not None:
                pairs.extend(zip(existing[0], existing[1]))
            pairs.sort(key=lambda x: x[0])
            # Deduplicate identical publish timestamps deterministically (keep last)
            dedup_p: List[int] = []
            dedup_v: List[float] = []
            for p_i, v_i in pairs:
                if dedup_p and dedup_p[-1] == p_i:
                    dedup_v[-1] = v_i
                else:
                    dedup_p.append(p_i)
                    dedup_v.append(v_i)
            self._by_target[t_int] = (dedup_p, dedup_v)
        return self

    def query_scalar(self, cutoff_utc: np.datetime64, target_utc: np.datetime64) -> float:
        """
        Return the latest forecast value for `target_utc` published strictly at or
        before `cutoff_utc` (falls back to UTC hour-floor of `target_utc` if needed).
        """
        cut_i = int(cutoff_utc.astype("datetime64[m]").astype(np.int64))
        tgt_i = int(target_utc.astype("datetime64[m]").astype(np.int64))

        for key_i in (tgt_i, (tgt_i // 60) * 60):
            bucket = self._by_target.get(key_i)
            if bucket is None:
                continue
            pubs, vals = bucket
            pos = bisect.bisect_right(pubs, cut_i) - 1
            if pos >= 0:
                return vals[pos]
        return self.default_value

    def query_horizon(
        self,
        cutoff_utc: np.datetime64,
        horizon_steps: int,
        dt_minutes: int = 30,
    ) -> np.ndarray:
        """Query causal forecast vector for `[cutoff_utc, cutoff_utc + (H-1)*dt]`."""
        out = np.empty(horizon_steps, dtype=np.float64)
        base = cutoff_utc.astype("datetime64[m]")
        for k in range(horizon_steps):
            tgt = base + np.timedelta64(k * dt_minutes, "m")
            out[k] = self.query_scalar(base, tgt)
        return out

    @classmethod
    def synthesize_from_realized_series(
        cls,
        timestamps_utc: np.ndarray,
        realized_values: np.ndarray,
        publish_every_steps: int = 6,
        max_lead_steps: int = 96,
        base_noise_std: float = 0.04,
        lead_noise_growth: float = 0.14,
        value_clip: Tuple[float, float] = (0.0, 1e9),
        seed: int = 2026,
    ) -> "CausalVintageTable":
        """
        Synthesize a realistic, strictly point-in-time `WINDFOR`-style vintage table
        from an underlying wind/demand series (e.g. PyPSA-GB carrier output) with
        realistic NWP forecast error that grows with sqrt(lead_time) and shrinks as
        delivery approaches — published every `publish_every_steps` SPs (default 3h).
        """
        rng = np.random.default_rng(seed)
        ts_m = np.asarray(timestamps_utc, dtype="datetime64[m]")
        vals = np.asarray(realized_values, dtype=np.float64)
        T = len(ts_m)
        scale_ref = max(float(np.nanstd(vals)), 1.0)
        lo, hi = value_clip

        rows: List[Dict[str, Any]] = []
        for pub_idx in range(0, T, max(1, publish_every_steps)):
            pub_ts = ts_m[pub_idx]
            # Correlated AR(1) weather-front timing error along each NWP forecast run
            err_prev = 0.0
            max_k = min(max_lead_steps, T - pub_idx)
            for k in range(max_k):
                tgt_idx = pub_idx + k
                lead_frac = math.sqrt(k / 48.0)
                sigma = scale_ref * (base_noise_std + lead_noise_growth * lead_frac)
                if k == 0:
                    err = float(rng.normal(0.0, scale_ref * base_noise_std * 0.5))
                else:
                    err = 0.88 * err_prev + float(rng.normal(0.0, sigma * 0.48))
                err_prev = err
                fc_v = float(np.clip(vals[tgt_idx] + err, lo, hi))
                rows.append({
                    "publish_time_utc": pub_ts,
                    "target_time_utc": ts_m[tgt_idx],
                    "wind_forecast_mw": fc_v,
                })

        return cls(default_value=float(np.nanmedian(vals))).add_vintages(rows)


# =============================================================================
# 3. SHARED STRICTLY CAUSAL MULTI-HORIZON FEATURE ENGINEER
# =============================================================================


def _causal_diurnal_index(tau: int, h: int, period: int = 48) -> int:
    """Return index `<= tau` at the same time of day as `tau + h`."""
    if h == 0:
        return tau
    days_back = (h + period - 1) // period
    src = tau + h - period * days_back
    return max(0, min(tau, src))


def build_causal_feature_matrix_at_tau(
    scenario: MarketScenario,
    tau: int,
    leads: np.ndarray,
    wind_vintages: Optional[CausalVintageTable] = None,
    demand_vintages: Optional[CausalVintageTable] = None,
    level_decay_phi: float = 0.92,
) -> np.ndarray:
    """
    Build a strictly causal feature matrix of shape `(len(leads), n_features)` for
    decision time `tau` predicting target times `tau + h` (`h in leads`).

    ZERO-LOOKAHEAD INVARIANT:
      - Reads ONLY realized arrays at indices `<= tau`.
      - Reads ONLY `wind_vintages` / `demand_vintages` with `publish_time <= ts[tau]`.
      - Computes target calendar features solely from `ts[tau] + h * 30 min`.
    """
    H = len(leads)
    ts_tau = scenario.timestamp_utc[tau].astype("datetime64[m]")
    da = scenario.da_price
    ci = scenario.grid_ci_g_per_kwh
    con = scenario.boundary_constrained

    # Current & trailing summary statistics strictly <= tau
    da_now = float(da[tau])
    da_m1 = float(da[max(0, tau - 1)])
    da_m2 = float(da[max(0, tau - 2)])
    da_m48 = float(da[max(0, tau - 48)])
    da_vel_1h = da_now - da_m2
    da_shift_24h = da_now - da_m48

    win_lo = max(0, tau - 47)
    da_win = da[win_lo : tau + 1]
    da_mean_24h = float(np.mean(da_win))
    da_std_24h = float(np.std(da_win))
    da_min_24h = float(np.min(da_win))
    da_max_24h = float(np.max(da_win))

    ci_now = float(ci[tau])
    ci_m48 = float(ci[max(0, tau - 48)])
    ci_shift_24h = ci_now - ci_m48
    con_now = 1.0 if bool(con[tau]) else 0.0

    # Trailing 24h empirical Short-NIV rate strictly `< tau` (NEVER reads tau!)
    if scenario.niv_is_short is not None and tau > 0:
        niv_sl = scenario.niv_is_short[max(0, tau - 96) : tau]
        niv_rate_hist = float((np.sum(niv_sl) + 5.0) / (len(niv_sl) + 10.0))
    else:
        niv_rate_hist = 0.50

    # Causal wind & demand vintage vectors anchored strictly at publish_cutoff = ts_tau
    wind_now = wind_vintages.query_scalar(ts_tau, ts_tau) if wind_vintages is not None else 0.0
    dem_now = demand_vintages.query_scalar(ts_tau, ts_tau) if demand_vintages is not None else 0.0

    # 21 compact, physically informative features per (tau, h) row
    X = np.empty((H, 21), dtype=np.float64)
    epoch_sec_tau = int(ts_tau.astype("datetime64[s]").astype(np.int64))

    for i, h_raw in enumerate(leads):
        h = int(h_raw)
        tgt_sec = epoch_sec_tau + h * 1800
        tgt_dt = dt.datetime.fromtimestamp(tgt_sec, tz=dt.timezone.utc)
        hod = tgt_dt.hour + tgt_dt.minute / 60.0
        ang1 = 2.0 * math.pi * hod / 24.0
        ang2 = 4.0 * math.pi * hod / 24.0
        is_wknd = 1.0 if tgt_dt.weekday() >= 5 else 0.0

        src_24 = _causal_diurnal_index(tau, h, period=48)
        src_48 = max(0, src_24 - 48)
        da_d1 = float(da[src_24])
        da_d2 = float(da[src_48])
        ci_d1 = float(ci[src_24])

        decay = level_decay_phi ** h
        da_anchor = da_d1 + decay * da_shift_24h
        ci_anchor = max(0.0, ci_d1 + decay * ci_shift_24h)

        if wind_vintages is not None:
            tgt_ts = ts_tau + np.timedelta64(h * 30, "m")
            w_tgt = wind_vintages.query_scalar(ts_tau, tgt_ts)
        else:
            w_tgt = 0.0
        w_delta = w_tgt - wind_now

        if demand_vintages is not None:
            tgt_ts = ts_tau + np.timedelta64(h * 30, "m")
            d_tgt = demand_vintages.query_scalar(ts_tau, tgt_ts)
        else:
            # Deterministic diurnal demand proxy (GW) when NDF vintages are absent
            d_tgt = (
                34.0
                + 9.0 * math.exp(-0.5 * ((hod - 18.0) / 2.2) ** 2)
                - 6.0 * math.exp(-0.5 * ((hod - 3.5) / 2.5) ** 2)
            ) * 1000.0
        net_load = d_tgt - w_tgt

        X[i, 0] = float(h)
        X[i, 1] = math.sin(ang1)
        X[i, 2] = math.cos(ang1)
        X[i, 3] = math.sin(ang2)
        X[i, 4] = math.cos(ang2)
        X[i, 5] = is_wknd
        X[i, 6] = da_now
        X[i, 7] = da_m1
        X[i, 8] = da_vel_1h
        X[i, 9] = da_d1
        X[i, 10] = da_d2
        X[i, 11] = da_anchor
        X[i, 12] = da_mean_24h
        X[i, 13] = da_std_24h
        X[i, 14] = da_max_24h - da_min_24h
        X[i, 15] = ci_now
        X[i, 16] = ci_anchor
        X[i, 17] = con_now
        X[i, 18] = w_tgt
        X[i, 19] = w_delta
        X[i, 20] = net_load if (wind_vintages is not None or demand_vintages is not None) else niv_rate_hist

    return X


def _build_training_dataset(
    scenario: MarketScenario,
    t_cut: int,
    horizon_steps: int,
    wind_vintages: Optional[CausalVintageTable] = None,
    demand_vintages: Optional[CausalVintageTable] = None,
    sample_leads: Optional[Sequence[int]] = None,
    tau_stride: int = 2,
    strict_less_than_cut: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Assemble strictly causal pooled `(tau, h)` training arrays up to cutoff `t_cut`.

    HARD CAUSALITY GUARANTEE:
      - If `strict_less_than_cut=False`: every target `tau + h <= t_cut`.
      - If `strict_less_than_cut=True` (used for NIV): every target `tau + h < t_cut`.
    """
    max_target = (t_cut - 1) if strict_less_than_cut else t_cut
    if max_target < 2:
        return {
            "X": np.empty((0, 21)),
            "y_da": np.empty(0),
            "y_ci": np.empty(0),
            "y_con": np.empty(0),
            "y_niv": np.empty(0),
            "y_off_spread": np.empty(0),
            "y_bid_spread": np.empty(0),
            "target_idx": np.empty(0, dtype=np.int32),
        }

    if sample_leads is None:
        # Dense short leads + strided medium/long leads keeps training compact & fast
        lead_list = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 30, 36, 42, 48]
        leads_arr = np.asarray([h for h in lead_list if h < horizon_steps], dtype=np.int32)
        if len(leads_arr) == 0:
            leads_arr = np.arange(1, max(2, horizon_steps), dtype=np.int32)
    else:
        leads_arr = np.asarray([int(h) for h in sample_leads if 1 <= int(h) < horizon_steps], dtype=np.int32)

    X_blocks: List[np.ndarray] = []
    y_da_list: List[np.ndarray] = []
    y_ci_list: List[np.ndarray] = []
    y_con_list: List[np.ndarray] = []
    y_niv_list: List[np.ndarray] = []
    y_off_sp_list: List[np.ndarray] = []
    y_bid_sp_list: List[np.ndarray] = []
    tgt_idx_list: List[np.ndarray] = []

    has_niv = scenario.niv_is_short is not None
    step_s = max(1, int(tau_stride))

    for tau in range(0, max_target, step_s):
        valid_leads = leads_arr[tau + leads_arr <= max_target]
        if len(valid_leads) == 0:
            continue
        tgt_idx = tau + valid_leads
        X_tau = build_causal_feature_matrix_at_tau(
            scenario, tau, valid_leads, wind_vintages=wind_vintages, demand_vintages=demand_vintages
        )
        X_blocks.append(X_tau)
        tgt_idx_list.append(tgt_idx.astype(np.int32))
        y_da_list.append(scenario.da_price[tgt_idx])
        y_ci_list.append(scenario.grid_ci_g_per_kwh[tgt_idx])
        y_con_list.append(scenario.boundary_constrained[tgt_idx].astype(np.float64))
        y_off_sp_list.append(scenario.bm_offer_price[tgt_idx] - scenario.da_price[tgt_idx])
        y_bid_sp_list.append(scenario.bm_bid_price[tgt_idx] - scenario.da_price[tgt_idx])
        if has_niv:
            assert scenario.niv_is_short is not None
            y_niv_list.append(scenario.niv_is_short[tgt_idx].astype(np.float64))
        else:
            y_niv_list.append((scenario.sip_price[tgt_idx] >= scenario.da_price[tgt_idx]).astype(np.float64))

    if not X_blocks:
        return {
            "X": np.empty((0, 21)),
            "y_da": np.empty(0),
            "y_ci": np.empty(0),
            "y_con": np.empty(0),
            "y_niv": np.empty(0),
            "y_off_spread": np.empty(0),
            "y_bid_spread": np.empty(0),
            "target_idx": np.empty(0, dtype=np.int32),
        }

    return {
        "X": np.vstack(X_blocks),
        "y_da": np.concatenate(y_da_list),
        "y_ci": np.concatenate(y_ci_list),
        "y_con": np.concatenate(y_con_list),
        "y_niv": np.concatenate(y_niv_list),
        "y_off_spread": np.concatenate(y_off_sp_list),
        "y_bid_spread": np.concatenate(y_bid_sp_list),
        "target_idx": np.concatenate(tgt_idx_list),
    }


# =============================================================================
# 4. LEAR LINEAR BENCHMARK (LASSO ESTIMATED AUTOREGRESSIVE)
# =============================================================================


class LEARPriceForecaster:
    """
    Clean LASSO Estimated AutoRegressive (LEAR) benchmark (Lago et al., 2021)
    built on `scikit-learn` (`LassoLarsIC(criterion="aic")`, zero copyleft deps)
    with a deterministic NumPy Ridge fallback when `scikit-learn` is absent.
    """

    def __init__(
        self,
        horizon_steps: int = 48,
        min_train_steps: int = 192,
        refit_every_steps: int = 48,
        use_sklearn: bool = True,
    ):
        self.horizon_steps = int(horizon_steps)
        self.min_train_steps = int(min_train_steps)
        self.refit_every_steps = int(refit_every_steps)
        self.use_sklearn = bool(use_sklearn and HAS_SKLEARN)
        self.backend_used: str = "sklearn_lear" if self.use_sklearn else "numpy_ridge"

    def _fit_linear(self, X: np.ndarray, y: np.ndarray) -> Any:
        if self.use_sklearn and len(X) >= 40:
            # Standardize features before LassoLarsIC for numerical stability
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            Xs = (X - mean) / std
            try:
                model = LassoLarsIC(criterion="aic", max_iter=500)
                model.fit(Xs, y)
                return ("sklearn", mean, std, model)
            except Exception:
                model = Ridge(alpha=5.0)
                model.fit(Xs, y)
                return ("sklearn", mean, std, model)
        reg = _NumpyRidgeRegressor(alpha=8.0).fit(X, y)
        return ("numpy", reg)

    @staticmethod
    def _predict_linear(packed: Any, X: np.ndarray) -> np.ndarray:
        if packed[0] == "sklearn":
            _, mean, std, model = packed
            return np.asarray(model.predict((X - mean) / std), dtype=np.float64)
        return packed[1].predict(X)

    def fit_predict_walk_forward(
        self,
        scenario: MarketScenario,
        wind_vintages: Optional[CausalVintageTable] = None,
        demand_vintages: Optional[CausalVintageTable] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Walk-forward expanding-window LEAR Day-Ahead & Carbon Intensity forecast
        matrices of shape `(T, horizon_steps)` with strict zero lookahead.
        """
        T = scenario.n_steps
        H = self.horizon_steps
        leads = np.arange(1, H, dtype=np.int32)

        da_mat = np.zeros((T, H), dtype=np.float64)
        ci_mat = np.zeros((T, H), dtype=np.float64)

        da_model: Any = None
        ci_model: Any = None
        last_fit_tau = -10**9

        for tau in range(T):
            # Step 0 is observed realized value at tau
            da_mat[tau, 0] = float(scenario.da_price[tau])
            ci_mat[tau, 0] = float(scenario.grid_ci_g_per_kwh[tau])

            if tau >= self.min_train_steps and (da_model is None or (tau - last_fit_tau) >= self.refit_every_steps):
                ds = _build_training_dataset(
                    scenario,
                    t_cut=tau,
                    horizon_steps=H,
                    wind_vintages=wind_vintages,
                    demand_vintages=demand_vintages,
                    strict_less_than_cut=False,
                )
                if len(ds["X"]) >= 30:
                    da_model = self._fit_linear(ds["X"], ds["y_da"])
                    ci_model = self._fit_linear(ds["X"], ds["y_ci"])
                    last_fit_tau = tau

            if H <= 1:
                continue

            if da_model is not None and ci_model is not None:
                X_inf = build_causal_feature_matrix_at_tau(
                    scenario, tau, leads, wind_vintages=wind_vintages, demand_vintages=demand_vintages
                )
                da_mat[tau, 1:] = np.clip(self._predict_linear(da_model, X_inf), -180.0, 6000.0)
                ci_mat[tau, 1:] = np.clip(self._predict_linear(ci_model, X_inf), 0.0, 600.0)
            else:
                # Warm-up before min_train_steps: use causal Level-Anchored Diurnal Persistence
                fb = HistoricalCausalView(scenario, tau=tau, oracle=False).get_forecast_window(H)
                n_fb = len(fb["da_price"])
                da_mat[tau, :n_fb] = fb["da_price"]
                ci_mat[tau, :n_fb] = fb["grid_ci_g_per_kwh"]
                if n_fb < H:
                    da_mat[tau, n_fb:] = fb["da_price"][-1]
                    ci_mat[tau, n_fb:] = fb["grid_ci_g_per_kwh"][-1]

        return {"da_price": da_mat, "grid_ci_g_per_kwh": ci_mat}


# =============================================================================
# 5. PRODUCTION CAUSAL LIGHTGBM QUANTILE & SYSTEM STATE FORECASTER
# =============================================================================


@dataclass(frozen=True)
class CausalForecasterConfig:
    """Configuration for walk-forward probabilistic GB forecasting (`CausalGBForecaster`)."""

    horizon_steps: int = 48             # 48 SPs (24h) or 96 SPs (48h)
    min_train_steps: int = 192          # Minimum 4 days warm-up before first ML fit
    refit_every_steps: int = 48         # Walk-forward expanding refit cadence (daily)
    tau_stride: int = 2                 # Subsample training origins for fast CPU refits
    n_estimators: int = 80
    learning_rate: float = 0.07
    num_leaves: int = 23
    min_child_samples: int = 15
    constraint_prob_threshold: float = 0.50
    prefer_lightgbm: bool = True
    seed: int = 2026


class CausalGBForecaster:
    """
    Production Causal Probabilistic GB Forecaster (Stage 4):
    Produces complete `MarketScenario.causal_forecasts` dictionaries containing:
      - `da_price` (P50 median), `da_p10`, `da_p50`, `da_p90` (strictly non-crossing!)
      - `id_price`, `sip_price`, `bm_offer_price`, `bm_bid_price`
      - `grid_ci_g_per_kwh` (for LCHS v4 Electrolyser scheduling)
      - `boundary_constrained` & `p_constrained` (behind B4/B6/EC5)
      - `p_short_bm` (calibrated Short-NIV probability for Option B+ MILP)

    Uses `lightgbm.LGBMRegressor(objective="quantile")` & `LGBMClassifier` when
    installed, and degrades cleanly to a deterministic NumPy Ridge + residual-
    quantile / logistic engine in lightweight CI environments.
    """

    def __init__(self, config: Optional[CausalForecasterConfig] = None):
        self.cfg = config or CausalForecasterConfig()
        self.use_lgbm: bool = bool(self.cfg.prefer_lightgbm and HAS_LIGHTGBM)
        self.backend_used: str = "lightgbm" if self.use_lgbm else "numpy_fallback"
        self.fit_count: int = 0
        self.total_fit_s: float = 0.0

    def _fit_quantile_bundle(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Fit P10 / P50 / P90 quantile models (LightGBM or Ridge + empirical residual quantiles)."""
        if self.use_lgbm and len(X) >= 40:
            models: Dict[float, Any] = {}
            for q in (0.10, 0.50, 0.90):
                m = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.cfg.n_estimators,
                    learning_rate=self.cfg.learning_rate,
                    num_leaves=self.cfg.num_leaves,
                    min_child_samples=min(self.cfg.min_child_samples, max(5, len(X) // 10)),
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=self.cfg.seed,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=1,
                    verbose=-1,
                )
                m.fit(X, y)
                models[q] = m
            return ("lgbm", models)

        # Fallback: Ridge mean model + lead-scaled empirical P10 / P50 / P90 residuals
        reg = _NumpyRidgeRegressor(alpha=8.0).fit(X, y)
        resid = y - reg.predict(X)
        q10 = float(np.quantile(resid, 0.10))
        q50 = float(np.quantile(resid, 0.50))
        q90 = float(np.quantile(resid, 0.90))
        return ("numpy", reg, q10, q50, q90)

    @staticmethod
    def _predict_quantile_bundle(bundle: Any, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if bundle[0] == "lgbm":
            models = bundle[1]
            p10 = np.asarray(models[0.10].predict(X), dtype=np.float64)
            p50 = np.asarray(models[0.50].predict(X), dtype=np.float64)
            p90 = np.asarray(models[0.90].predict(X), dtype=np.float64)
        else:
            _, reg, q10, q50, q90 = bundle
            base = reg.predict(X)
            # Mild lead-time variance widening based on lead feature X[:, 0]
            lead_scale = np.sqrt(np.maximum(1.0, X[:, 0]) / 12.0)
            lead_scale = np.clip(lead_scale, 0.55, 1.45)
            p10 = base + q10 * lead_scale
            p50 = base + q50
            p90 = base + q90 * lead_scale

        # Strictly enforce non-crossing quantile monotonicity: P10 <= P50 <= P90
        stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
        return stacked[0], stacked[1], stacked[2]

    def _fit_point_regressor(self, X: np.ndarray, y: np.ndarray) -> Any:
        if self.use_lgbm and len(X) >= 40:
            m = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=max(40, self.cfg.n_estimators // 2),
                learning_rate=self.cfg.learning_rate,
                num_leaves=min(15, self.cfg.num_leaves),
                min_child_samples=min(self.cfg.min_child_samples, max(5, len(X) // 10)),
                random_state=self.cfg.seed,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            m.fit(X, y)
            return ("lgbm", m)
        return ("numpy", _NumpyRidgeRegressor(alpha=10.0).fit(X, y))

    @staticmethod
    def _predict_point(packed: Any, X: np.ndarray) -> np.ndarray:
        return np.asarray(packed[1].predict(X), dtype=np.float64)

    def _fit_prob_classifier(self, X: np.ndarray, y_bin: np.ndarray) -> Any:
        yb = (np.asarray(y_bin, dtype=np.float64) > 0.5).astype(np.int32)
        pos_rate = float(np.mean(yb))
        if pos_rate <= 1e-4 or pos_rate >= 1.0 - 1e-4:
            return ("const", float(np.clip(pos_rate, 0.01, 0.99)))
        if self.use_lgbm and len(X) >= 50:
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=max(40, self.cfg.n_estimators // 2),
                learning_rate=self.cfg.learning_rate,
                num_leaves=15,
                min_child_samples=min(self.cfg.min_child_samples, max(5, len(X) // 10)),
                random_state=self.cfg.seed,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(X, yb)
            return ("lgbm", clf)
        return ("numpy", _NumpyLogisticClassifier(reg_lambda=2.0).fit(X, yb))

    @staticmethod
    def _predict_prob(packed: Any, X: np.ndarray) -> np.ndarray:
        kind = packed[0]
        if kind == "const":
            return np.full(len(X), float(packed[1]), dtype=np.float64)
        if kind == "lgbm":
            return np.asarray(packed[1].predict_proba(X)[:, 1], dtype=np.float64)
        return packed[1].predict_proba_pos(X)

    def fit_predict_walk_forward(
        self,
        scenario: MarketScenario,
        wind_vintages: Optional[CausalVintageTable] = None,
        demand_vintages: Optional[CausalVintageTable] = None,
        start_predict_tau: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        Execute strictly causal walk-forward expanding-window forecasting across
        `scenario`, returning a complete `causal_forecasts` dictionary of shape `(T, H)`.

        Zero-Lookahead Rules Enforced:
          - Price / CI / Constraint training labels satisfy `target_idx <= t_cut`.
          - NIV Short training labels satisfy `target_idx < t_cut` (strictly `<` so
            `niv_is_short[tau]` is never seen even when refitting at `t_cut == tau`).
          - Inference at `tau` reads ONLY realized data `<= tau` and weather vintages
            with `publish_time_utc <= timestamp_utc[tau]`.
        """
        T = scenario.n_steps
        H = self.cfg.horizon_steps
        leads_pos = np.arange(1, H, dtype=np.int32)
        leads_all = np.arange(0, H, dtype=np.int32)

        da_p10 = np.zeros((T, H), dtype=np.float64)
        da_p50 = np.zeros((T, H), dtype=np.float64)
        da_p90 = np.zeros((T, H), dtype=np.float64)
        id_mat = np.zeros((T, H), dtype=np.float64)
        sip_mat = np.zeros((T, H), dtype=np.float64)
        bm_off_mat = np.zeros((T, H), dtype=np.float64)
        bm_bid_mat = np.zeros((T, H), dtype=np.float64)
        ci_mat = np.zeros((T, H), dtype=np.float64)
        con_mat = np.zeros((T, H), dtype=bool)
        p_con_mat = np.zeros((T, H), dtype=np.float64)
        p_short_mat = np.full((T, H), 0.50, dtype=np.float64)

        da_bundle: Any = None
        ci_model: Any = None
        con_clf: Any = None
        niv_clf: Any = None
        off_sp_model: Any = None
        bid_sp_model: Any = None
        last_fit_tau = -10**9
        self.fit_count = 0
        self.total_fit_s = 0.0

        for tau in range(T):
            # Walk-forward refit strictly on history up to tau
            if (
                tau >= max(self.cfg.min_train_steps, start_predict_tau)
                and (da_bundle is None or (tau - last_fit_tau) >= self.cfg.refit_every_steps)
            ):
                t_f0 = time.perf_counter()
                ds_obs = _build_training_dataset(
                    scenario,
                    t_cut=tau,
                    horizon_steps=H,
                    wind_vintages=wind_vintages,
                    demand_vintages=demand_vintages,
                    tau_stride=self.cfg.tau_stride,
                    strict_less_than_cut=False,
                )
                if len(ds_obs["X"]) >= 30:
                    da_bundle = self._fit_quantile_bundle(ds_obs["X"], ds_obs["y_da"])
                    ci_model = self._fit_point_regressor(ds_obs["X"], ds_obs["y_ci"])
                    con_clf = self._fit_prob_classifier(ds_obs["X"], ds_obs["y_con"])
                    off_sp_model = self._fit_point_regressor(ds_obs["X"], ds_obs["y_off_spread"])
                    bid_sp_model = self._fit_point_regressor(ds_obs["X"], ds_obs["y_bid_spread"])
                    # Strict `< tau` slice for NIV so even current-SP realized NIV is untouched
                    niv_mask = ds_obs["target_idx"] < tau
                    if int(np.sum(niv_mask)) >= 30:
                        niv_clf = self._fit_prob_classifier(ds_obs["X"][niv_mask], ds_obs["y_niv"][niv_mask])
                    last_fit_tau = tau
                    self.fit_count += 1
                    self.total_fit_s += time.perf_counter() - t_f0

            if tau < start_predict_tau or da_bundle is None:
                # Warm-up fallback: strictly causal Level-Anchored Diurnal Persistence
                fb = HistoricalCausalView(scenario, tau=tau, oracle=False).get_forecast_window(H)
                n_fb = len(fb["da_price"])
                pad_n = H - n_fb

                def _pad(arr: np.ndarray) -> np.ndarray:
                    return arr if pad_n == 0 else np.concatenate([arr, np.repeat(arr[-1], pad_n)])

                p50_fb = _pad(fb["da_price"])
                da_p50[tau] = p50_fb
                da_p10[tau] = p50_fb - 15.0
                da_p90[tau] = p50_fb + 15.0
                da_p10[tau, 0] = da_p50[tau, 0] = da_p90[tau, 0] = float(scenario.da_price[tau])
                id_mat[tau] = _pad(fb["id_price"])
                sip_mat[tau] = _pad(fb["sip_price"])
                bm_off_mat[tau] = _pad(fb["bm_offer_price"])
                bm_bid_mat[tau] = _pad(fb["bm_bid_price"])
                ci_mat[tau] = _pad(fb["grid_ci_g_per_kwh"])
                con_mat[tau] = _pad(fb["boundary_constrained"]).astype(bool)
                p_con_mat[tau] = con_mat[tau].astype(np.float64)
                p_short_mat[tau] = _pad(fb["p_short_bm"])
                continue

            # Exact observed step-0 values (everything EXCEPT niv_is_short[tau] is known at tau)
            da0 = float(scenario.da_price[tau])
            da_p10[tau, 0] = da0
            da_p50[tau, 0] = da0
            da_p90[tau, 0] = da0
            id_mat[tau, 0] = float(scenario.id_price[tau])
            sip_mat[tau, 0] = float(scenario.sip_price[tau])
            bm_off_mat[tau, 0] = float(scenario.bm_offer_price[tau])
            bm_bid_mat[tau, 0] = float(scenario.bm_bid_price[tau])
            ci_mat[tau, 0] = float(scenario.grid_ci_g_per_kwh[tau])
            con0 = bool(scenario.boundary_constrained[tau])
            con_mat[tau, 0] = con0
            p_con_mat[tau, 0] = 1.0 if con0 else 0.0

            if H > 1:
                X_pos = build_causal_feature_matrix_at_tau(
                    scenario, tau, leads_pos, wind_vintages=wind_vintages, demand_vintages=demand_vintages
                )
                q10, q50, q90 = self._predict_quantile_bundle(da_bundle, X_pos)
                da_p10[tau, 1:] = np.clip(q10, -180.0, 6000.0)
                da_p50[tau, 1:] = np.clip(q50, -180.0, 6000.0)
                da_p90[tau, 1:] = np.clip(q90, -180.0, 6000.0)

                ci_pred = np.clip(self._predict_point(ci_model, X_pos), 0.0, 600.0)
                ci_mat[tau, 1:] = ci_pred

                p_con_pred = np.clip(self._predict_prob(con_clf, X_pos), 0.0, 1.0)
                p_con_mat[tau, 1:] = p_con_pred
                con_mat[tau, 1:] = p_con_pred >= self.cfg.constraint_prob_threshold

                off_sp = np.clip(self._predict_point(off_sp_model, X_pos), 2.0, 250.0)
                bid_sp = np.clip(self._predict_point(bid_sp_model, X_pos), -250.0, -2.0)
                bm_off_mat[tau, 1:] = np.clip(da_p50[tau, 1:] + off_sp, -180.0, 6000.0)
                bm_bid_mat[tau, 1:] = np.clip(da_p50[tau, 1:] + bid_sp, -180.0, 6000.0)
                bm_off_mat[tau, 1:] = np.maximum(bm_off_mat[tau, 1:], bm_bid_mat[tau, 1:] + 1.0)

                id_mat[tau, 1:] = da_p50[tau, 1:]

            # Predict causal Short-NIV probability across ALL leads [0..H-1] (including Gate Closure h=0!)
            if niv_clf is not None:
                X_all = build_causal_feature_matrix_at_tau(
                    scenario, tau, leads_all, wind_vintages=wind_vintages, demand_vintages=demand_vintages
                )
                p_sh = np.clip(self._predict_prob(niv_clf, X_all), 0.10, 0.90)
            else:
                p_sh = np.full(H, 0.50, dtype=np.float64)
            p_sh = np.where(con_mat[tau], 0.0, p_sh)
            p_short_mat[tau] = p_sh

            if H > 1:
                # Expected PAR1 SIP blends Short (Offer) and Long (Bid) expectations
                sip_mat[tau, 1:] = p_sh[1:] * bm_off_mat[tau, 1:] + (1.0 - p_sh[1:]) * bm_bid_mat[tau, 1:]

        return {
            "da_price": da_p50,
            "da_p10": da_p10,
            "da_p50": da_p50,
            "da_p90": da_p90,
            "id_price": id_mat,
            "sip_price": sip_mat,
            "bm_offer_price": bm_off_mat,
            "bm_bid_price": bm_bid_mat,
            "grid_ci_g_per_kwh": ci_mat,
            "boundary_constrained": con_mat,
            "p_constrained": p_con_mat,
            "p_short_bm": p_short_mat,
        }


# =============================================================================
# 6. CALIBRATED PAY-AS-BID BM ACCEPTANCE CLASSIFIER
# =============================================================================


class BMAcceptanceClassifier:
    """
    Calibrated binary classifier estimating NESO BM pay-as-bid acceptance probability:
        p_acc(pi, x_t) = P(BOA accepted | submitted price pi, system state x_t)

    Enforces economically sensible monotonicity (via LightGBM `monotone_constraints`
    on Offer/Bid price aggressiveness when available) and provides a fast 1D grid
    search to select the profit-maximizing pay-as-bid price:
        pi* = argmax_pi  p_acc(pi, x_t) * (pi - v_t)    [for Offers]
        pi* = argmax_pi  p_acc(pi, x_t) * (v_t - pi)    [for Bids]
    """

    def __init__(self, side: str = "offer", prefer_lightgbm: bool = True, seed: int = 2026):
        s = side.lower().strip()
        if s not in ("offer", "bid"):
            raise ValueError(f"side must be 'offer' or 'bid', got {side!r}.")
        self.side = s
        self.use_lgbm = bool(prefer_lightgbm and HAS_LIGHTGBM)
        self.seed = int(seed)
        self._model: Any = None
        self.brier_score_train: float = float("nan")

    @staticmethod
    def build_features(
        price_gbp: np.ndarray,
        da_price_gbp: np.ndarray,
        p_short_bm: np.ndarray,
        is_constrained: np.ndarray,
        hour_of_day: np.ndarray,
    ) -> np.ndarray:
        """Feature vector: [price - da_price, da_price, p_short_bm, is_constrained, sin(hod), cos(hod)]."""
        pr = np.asarray(price_gbp, dtype=np.float64)
        da = np.asarray(da_price_gbp, dtype=np.float64)
        ps = np.asarray(p_short_bm, dtype=np.float64)
        con = np.asarray(is_constrained, dtype=np.float64)
        hod = np.asarray(hour_of_day, dtype=np.float64)
        ang = 2.0 * math.pi * hod / 24.0
        return np.column_stack([pr - da, da, ps, con, np.sin(ang), np.cos(ang)])

    def fit(
        self,
        price_gbp: np.ndarray,
        da_price_gbp: np.ndarray,
        p_short_bm: np.ndarray,
        is_constrained: np.ndarray,
        hour_of_day: np.ndarray,
        accepted: np.ndarray,
    ) -> "BMAcceptanceClassifier":
        X = self.build_features(price_gbp, da_price_gbp, p_short_bm, is_constrained, hour_of_day)
        y = (np.asarray(accepted, dtype=np.float64) > 0.5).astype(np.int32)

        if self.use_lgbm and len(X) >= 60:
            # Offer: higher price-vs-DA -> strictly non-increasing acceptance (-1)
            # Bid:   higher bid price (less negative / cheaper for NESO) -> strictly non-decreasing (+1)
            mono = [-1, 0, 0, 0, 0, 0] if self.side == "offer" else [1, 0, 0, 0, 0, 0]
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=70,
                learning_rate=0.06,
                num_leaves=15,
                min_child_samples=15,
                monotone_constraints=mono,
                random_state=self.seed,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(X, y)
            self._model = ("lgbm", clf)
        else:
            clf = _NumpyLogisticClassifier(reg_lambda=1.0).fit(X, y)
            self._model = ("numpy", clf)

        probs = self.predict_proba(price_gbp, da_price_gbp, p_short_bm, is_constrained, hour_of_day)
        self.brier_score_train = float(np.mean((probs - y) ** 2))
        return self

    def predict_proba(
        self,
        price_gbp: np.ndarray,
        da_price_gbp: np.ndarray,
        p_short_bm: np.ndarray,
        is_constrained: np.ndarray,
        hour_of_day: np.ndarray,
    ) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("BMAcceptanceClassifier must be fitted before calling predict_proba().")
        X = self.build_features(price_gbp, da_price_gbp, p_short_bm, is_constrained, hour_of_day)
        if self._model[0] == "lgbm":
            return np.asarray(self._model[1].predict_proba(X)[:, 1], dtype=np.float64)
        return self._model[1].predict_proba_pos(X)

    def select_optimal_price(
        self,
        marginal_value_gbp: float,
        da_price_gbp: float,
        p_short_bm: float,
        is_constrained: bool,
        hour_of_day: float,
        price_grid: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """
        Choose optimal pay-as-bid price `pi*` maximizing expected economic surplus:
          - Offer: max_pi p_acc(pi, x) * (pi - v_t)  over pi >= v_t
          - Bid:   max_pi p_acc(pi, x) * (v_t - pi)  over pi <= v_t
        Returns `(optimal_price_gbp, expected_acceptance_prob, expected_surplus_gbp_per_mwh)`.
        """
        if price_grid is None:
            if self.side == "offer":
                price_grid = np.linspace(marginal_value_gbp + 1.0, max(da_price_gbp, marginal_value_gbp) + 140.0, 120)
            else:
                price_grid = np.linspace(min(da_price_gbp, marginal_value_gbp) - 140.0, marginal_value_gbp - 1.0, 120)

        n = len(price_grid)
        probs = self.predict_proba(
            price_grid,
            np.full(n, da_price_gbp),
            np.full(n, p_short_bm),
            np.full(n, float(is_constrained)),
            np.full(n, hour_of_day),
        )
        margin = (price_grid - marginal_value_gbp) if self.side == "offer" else (marginal_value_gbp - price_grid)
        surplus = probs * np.maximum(0.0, margin)
        best_i = int(np.argmax(surplus))
        return float(price_grid[best_i]), float(probs[best_i]), float(surplus[best_i])


# =============================================================================
# 7. CORRELATED 4-LAYER SCENARIO ENGINE (STUDENT-t COPULA + BLOCK BOOTSTRAP)
# =============================================================================


class CorrelatedScenarioEngine:
    """
    Calibrated 4-Layer Monte Carlo Scenario Engine for `gb-flex-sim`:
      1. Empirical diurnal + AR(1) / EWMA volatility calibration from any real
         or PyPSA-GB `MarketScenario`.
      2. Multivariate Student-t copula innovation generator preserving heavy
         joint tail dependence between wholesale price spikes, carbon spikes,
         and BM spread blowouts.
      3. Multi-day Circular Block Bootstrap (default 7-day blocks) preserving
         real multi-day Dunkelflaute & wind-storm serial correlation on exact
         UK DST calendars (`46/48/50` SPs).
      4. Causal Scenario-Fan generator anchored at `tau` (`S` correlated 48h paths)
         ready for Stage 6 Two-Stage Stochastic CVaR MPC.
    """

    def __init__(self, copula_df: float = 5.0, block_days: int = 7, innovation_scale: float = 0.25):
        if copula_df <= 2.0:
            raise ValueError(f"copula_df must be > 2.0 for finite variance, got {copula_df}.")
        self.copula_df = float(copula_df)
        self.block_days = max(1, int(block_days))
        self.innovation_scale = float(np.clip(innovation_scale, 0.0, 2.0))
        self._corr_matrix: np.ndarray = np.eye(3, dtype=np.float64)
        self._chol: np.ndarray = np.eye(3, dtype=np.float64)
        self._shock_std: np.ndarray = np.array([12.0, 22.0, 10.0], dtype=np.float64)
        self._ar1_phi: np.ndarray = np.array([0.82, 0.85, 0.70], dtype=np.float64)
        self._fitted: bool = False

    @staticmethod
    def _nearest_psd_corr(mat: np.ndarray) -> np.ndarray:
        """Ensure symmetric positive-definite correlation matrix with unit diagonal."""
        sym = 0.5 * (mat + mat.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 1e-4)
        psd = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(psd), 1e-8))
        corr = psd / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        return corr

    def fit(self, reference_scenario: MarketScenario) -> "CorrelatedScenarioEngine":
        """Calibrate AR(1) residuals & 3D joint correlation across [DA shock, CI shock, BM offer spread]."""
        da = reference_scenario.da_price
        ci = reference_scenario.grid_ci_g_per_kwh
        bm_sp = reference_scenario.bm_offer_price - da

        if len(da) < 10:
            self._fitted = True
            return self

        # Extract 1-step AR(1) innovations for each channel
        channels = [da, ci, bm_sp]
        resids = []
        phis = []
        stds = []
        for ch in channels:
            c = ch - float(np.mean(ch))
            denom = float(np.dot(c[:-1], c[:-1]))
            phi = float(np.clip(np.dot(c[1:], c[:-1]) / denom, 0.0, 0.96)) if denom > 1e-9 else 0.5
            r = c[1:] - phi * c[:-1]
            std = max(float(np.std(r)), 1e-3)
            phis.append(phi)
            stds.append(std)
            resids.append(r / std)

        R_mat = np.vstack(resids)
        raw_corr = np.corrcoef(R_mat)
        raw_corr = np.where(np.isfinite(raw_corr), raw_corr, np.eye(3))
        self._corr_matrix = self._nearest_psd_corr(raw_corr)
        self._chol = np.linalg.cholesky(self._corr_matrix)
        self._ar1_phi = np.asarray(phis, dtype=np.float64)
        self._shock_std = np.asarray(stds, dtype=np.float64)
        self._fitted = True
        return self

    @staticmethod
    def sample_student_t_copula(
        n_samples: int,
        corr_matrix: np.ndarray,
        df: float = 5.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Draw `n_samples` from a d-dimensional Student-t copula with correlation
        `corr_matrix` and degrees of freedom `df`.
        Returns `(u_copula in (0, 1)^d, z_student_t with unit marginal variance)`.
        """
        g = rng or np.random.default_rng(2026)
        corr = CorrelatedScenarioEngine._nearest_psd_corr(corr_matrix)
        L = np.linalg.cholesky(corr)
        d = corr.shape[0]
        Z = g.standard_normal(size=(n_samples, d)) @ L.T
        chi2 = g.chisquare(df, size=(n_samples, 1))
        T_draws = Z / np.sqrt(chi2 / df)
        U = stats.t.cdf(T_draws, df=df)
        # Scale T_draws to unit variance: Var(t_df) = df / (df - 2)
        unit_scale = math.sqrt((df - 2.0) / df) if df > 2.0 else 1.0
        return U, T_draws * unit_scale

    def generate_bootstrapped_scenario(
        self,
        reference_scenario: MarketScenario,
        start_date: dt.date,
        n_days: int,
        seed: int = 2026,
        remit_outage_prob_per_day: float = 0.03,
    ) -> MarketScenario:
        """
        Generate a synthetic DST-safe `MarketScenario` of length `n_days` via circular
        multi-day block bootstrap from `reference_scenario` plus calibrated Student-t
        copula innovations and optional REMIT forced-outage scarcity spikes.
        """
        if not self._fitted:
            self.fit(reference_scenario)

        rng = np.random.default_rng(seed)
        cal = build_gb_settlement_calendar(start_date, n_days)
        T_out = len(cal["timestamp_utc"])
        T_ref = reference_scenario.n_steps
        block_len = min(T_ref, self.block_days * 48)

        # Build circular block index map preserving diurnal phase (start blocks on day boundaries)
        idx_map = np.empty(T_out, dtype=np.int32)
        n_ref_days = max(1, T_ref // 48)
        pos = 0
        while pos < T_out:
            start_day = int(rng.integers(0, n_ref_days))
            b_start = (start_day * 48) % T_ref
            take = min(block_len, T_out - pos)
            idx_map[pos : pos + take] = (b_start + np.arange(take, dtype=np.int32)) % T_ref
            pos += take

        # Draw correlated Student-t copula innovations & filter via AR(1)
        _, eps = self.sample_student_t_copula(T_out, self._corr_matrix, df=self.copula_df, rng=rng)
        innov = np.zeros_like(eps)
        for t in range(T_out):
            if t == 0:
                innov[t] = eps[t] * self._shock_std * self.innovation_scale
            else:
                innov[t] = self._ar1_phi * innov[t - 1] + (1.0 - self._ar1_phi**2) ** 0.5 * eps[t] * self._shock_std * self.innovation_scale

        # Optional REMIT forced-outage 4-hour scarcity spikes (Markov trigger)
        outage_spike = np.zeros(T_out, dtype=np.float64)
        p_step = remit_outage_prob_per_day / 48.0
        rem_outage = 0
        for t in range(T_out):
            if rem_outage > 0:
                outage_spike[t] = 140.0
                rem_outage -= 1
            elif rng.random() < p_step:
                rem_outage = 6  # 3-hour forced thermal/interconnector outage
                outage_spike[t] = 180.0

        da_new = np.clip(reference_scenario.da_price[idx_map] + innov[:, 0] + outage_spike, -180.0, 6000.0)
        id_new = np.clip(reference_scenario.id_price[idx_map] + innov[:, 0] + 0.9 * outage_spike, -180.0, 6000.0)
        ci_new = np.clip(reference_scenario.grid_ci_g_per_kwh[idx_map] + innov[:, 1], 0.0, 600.0)
        bm_off_new = np.clip(
            reference_scenario.bm_offer_price[idx_map] + innov[:, 0] + 0.5 * innov[:, 2] + 1.2 * outage_spike,
            -180.0,
            6000.0,
        )
        bm_bid_new = np.clip(reference_scenario.bm_bid_price[idx_map] + 0.7 * innov[:, 0], -180.0, 6000.0)
        bm_off_new = np.maximum(bm_off_new, bm_bid_new + 1.0)
        sip_new = np.clip(reference_scenario.sip_price[idx_map] + innov[:, 0] + 1.1 * outage_spike, -180.0, 6000.0)

        niv_ref = (
            reference_scenario.niv_is_short[idx_map].copy()
            if reference_scenario.niv_is_short is not None
            else (sip_new >= da_new)
        )
        # Forced outage forces Short system
        niv_new = np.where(outage_spike > 0.0, True, niv_ref)

        return MarketScenario(
            n_steps=T_out,
            timestamp_utc=cal["timestamp_utc"],
            settlement_date=cal["settlement_date"],
            settlement_period=cal["settlement_period"],
            efa_block_id=cal["efa_block_id"],
            da_price=da_new,
            id_price=id_new,
            sip_price=sip_new,
            bm_offer_price=bm_off_new,
            bm_bid_price=bm_bid_new,
            eac_dcl=reference_scenario.eac_dcl[idx_map].copy(),
            eac_dch=reference_scenario.eac_dch[idx_map].copy(),
            eac_dml=reference_scenario.eac_dml[idx_map].copy(),
            eac_dmh=reference_scenario.eac_dmh[idx_map].copy(),
            eac_drl=reference_scenario.eac_drl[idx_map].copy(),
            eac_drh=reference_scenario.eac_drh[idx_map].copy(),
            eac_qr_pos=reference_scenario.eac_qr_pos[idx_map].copy(),
            eac_sr_pos=reference_scenario.eac_sr_pos[idx_map].copy(),
            grid_ci_g_per_kwh=ci_new,
            boundary_constrained=reference_scenario.boundary_constrained[idx_map].copy(),
            curtailment_cap_mw=reference_scenario.curtailment_cap_mw[idx_map].copy(),
            freq_energy_draw_pu=reference_scenario.freq_energy_draw_pu[idx_map].copy(),
            bm_skip_uniform=rng.random(size=T_out),
            forecast_noise_matrix=np.zeros((T_out, 96), dtype=np.float64),
            causal_forecasts={},
            niv_is_short=niv_new.astype(bool),
        )

    def generate_scenario_fan(
        self,
        base_fc: Dict[str, np.ndarray],
        n_scenarios: int = 10,
        seed: int = 2026,
    ) -> List[Dict[str, np.ndarray]]:
        """
        Generate `n_scenarios` correlated forecast branches anchored at `k = 0` from
        a single causal `base_fc` window (including `da_p10`/`da_p50`/`da_p90` width
        if available and Bernoulli Short/Long NIV realizations per branch) for
        Two-Stage Stochastic CVaR MPC.
        """
        rng = np.random.default_rng(seed)
        H = len(base_fc["da_price"])
        da_p50 = np.asarray(base_fc["da_price"], dtype=np.float64)
        bm_off = np.asarray(base_fc["bm_offer_price"], dtype=np.float64)
        bm_bid = np.asarray(base_fc["bm_bid_price"], dtype=np.float64)
        p_short = np.asarray(base_fc.get("p_short_bm", np.full(H, 0.5)), dtype=np.float64)
        con = np.asarray(base_fc["boundary_constrained"], dtype=bool)

        # Calibrate per-lead sigma from P90 - P10 spread (10-90% = 2.563 sigma) when available
        if "da_p10" in base_fc and "da_p90" in base_fc:
            spread = np.maximum(2.0, np.asarray(base_fc["da_p90"]) - np.asarray(base_fc["da_p10"]))
            lead_sigma = spread / 2.563
        else:
            lead_sigma = 8.0 * np.sqrt(np.arange(H, dtype=np.float64) / 6.0)
        lead_sigma[0] = 0.0  # k = 0 price is already observed!

        fan: List[Dict[str, np.ndarray]] = []
        for s_idx in range(n_scenarios):
            _, z = self.sample_student_t_copula(H, self._corr_matrix, df=self.copula_df, rng=rng)
            # Smooth AR(1) error path growing with lead_sigma
            err_da = np.zeros(H, dtype=np.float64)
            for k in range(1, H):
                err_da[k] = 0.78 * err_da[k - 1] + math.sqrt(1.0 - 0.78**2) * z[k, 0] * lead_sigma[k]

            da_s = np.clip(da_p50 + err_da, -180.0, 6000.0)
            da_s[0] = da_p50[0]
            off_s = np.clip(bm_off + err_da + 0.3 * z[:, 2] * lead_sigma, -180.0, 6000.0)
            bid_s = np.clip(bm_bid + 0.8 * err_da, -180.0, 6000.0)
            off_s = np.maximum(off_s, bid_s + 1.0)
            off_s[0], bid_s[0] = bm_off[0], bm_bid[0]

            # Realized branch NIV direction: stratified at k=0 so Short & Long both appear cleanly!
            niv_short_s = rng.random(size=H) < p_short
            if not con[0]:
                # Stratified first-stage NIV sampling preserves exact p_short[0] expectation
                n_short_branches = int(round(float(p_short[0]) * n_scenarios))
                niv_short_s[0] = s_idx < n_short_branches
            else:
                niv_short_s[0] = False

            branch = dict(base_fc)
            branch["da_price"] = da_s
            branch["bm_offer_price"] = off_s
            branch["bm_bid_price"] = bid_s
            branch["p_short_bm"] = niv_short_s.astype(np.float64)
            branch["scenario_weight"] = np.array([1.0 / n_scenarios], dtype=np.float64)
            fan.append(branch)
        return fan


# =============================================================================
# 8. MODULAR `src/gbflex/forecasting/` INSTALLER (--install-modules)
# =============================================================================

_STAGE4_MODULAR_FILES: Dict[str, str] = {
    "src/gbflex/forecasting/windfor_vintages.py": '''\
"""Point-in-time causal weather / WINDFOR forecast vintage table."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import CausalVintageTable, slice_market_scenario

__all__ = ["CausalVintageTable", "slice_market_scenario"]
''',
    "src/gbflex/forecasting/lear_baseline.py": '''\
"""LASSO Estimated AutoRegressive (LEAR) causal price forecasting benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import LEARPriceForecaster

__all__ = ["LEARPriceForecaster"]
''',
    "src/gbflex/forecasting/lightgbm_forecaster.py": '''\
"""Walk-forward LightGBM P10/P50/P90 quantile & GB system state forecaster."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import (
    CausalForecasterConfig,
    CausalGBForecaster,
    build_causal_feature_matrix_at_tau,
    pinball_loss,
)

__all__ = [
    "CausalForecasterConfig",
    "CausalGBForecaster",
    "build_causal_feature_matrix_at_tau",
    "pinball_loss",
]
''',
    "src/gbflex/forecasting/bm_acceptance.py": '''\
"""Calibrated pay-as-bid Balancing Mechanism acceptance classifier & pricer."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import BMAcceptanceClassifier

__all__ = ["BMAcceptanceClassifier"]
''',
    "src/gbflex/forecasting/scenarios.py": '''\
"""Student-t copula, circular block bootstrap, and stochastic scenario fan engine."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import CorrelatedScenarioEngine

__all__ = ["CorrelatedScenarioEngine"]
''',
    "scripts/run_causal_forecast.py": '''\
"""CLI entrypoint for Stage 4 causal LightGBM/LEAR forecasting & BESS lift benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--demo")
    main()
''',
    "tests/test_stage4_forecasting.py": '''\
"""Offline-safe Stage 4 pytest suite (WINDFOR vintages, LEAR, LightGBM, BM clf, copula)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage4_forecasting_pipeline import (
    test_bm_acceptance_classifier_calibration_and_monotonic_pricing,
    test_causal_forecaster_strict_zero_lookahead_scramble,
    test_direct_horizon_forecast_no_training_label_leak,
    test_lear_baseline_walk_forward_accuracy_and_causality,
    test_lightgbm_quantile_non_crossing_and_pinball_calibration,
    test_scenario_fan_generation_for_stochastic_mpc,
    test_stage4_electrolyser_and_h2mn_forecast_integration,
    test_stage4_forecaster_lifts_bess_capture_over_persistence,
    test_student_t_copula_tail_dependence_and_block_bootstrap,
    test_windfor_vintage_point_in_time_causality,
)
''',
}


def install_stage4_modules(root_dir: Path, overwrite: bool = True) -> None:
    """Install Stage 4 forecasting package shims, CLI script, and pytest suite."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 4 forecasting modules into: {root_dir}")
    for rel_path, content in _STAGE4_MODULAR_FILES.items():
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
        if "CausalGBForecaster" not in txt:
            addition = (
                "\nfrom gbflex.forecasting.bm_acceptance import BMAcceptanceClassifier\n"
                "from gbflex.forecasting.lear_baseline import LEARPriceForecaster\n"
                "from gbflex.forecasting.lightgbm_forecaster import CausalForecasterConfig, CausalGBForecaster\n"
                "from gbflex.forecasting.scenarios import CorrelatedScenarioEngine\n"
                "from gbflex.forecasting.windfor_vintages import CausalVintageTable, slice_market_scenario\n"
                "__all__ = list(__all__) + [\n"
                "    'BMAcceptanceClassifier', 'CausalForecasterConfig', 'CausalGBForecaster',\n"
                "    'CausalVintageTable', 'CorrelatedScenarioEngine', 'LEARPriceForecaster', 'slice_market_scenario',\n"
                "]\n"
            )
            init_file.write_text(txt + addition, encoding="utf-8")
            print("  [PATCH] src/gbflex/__init__.py (exported Stage 4 forecasting API)")
    print("Done. Run `pytest -v` to verify all core + Stage 2 + Stage 3 + Stage 4 tests!")


# =============================================================================
# 9. HELPER: BUILD 2030 WIND+DUNKELFLAUTE TESTBENCH WITH WINDFOR VINTAGES
# =============================================================================


def _build_2030_forecast_testbench(
    start_date: dt.date = dt.date(2030, 10, 10),
    n_days: int = 18,
    location_key: str = "scotland_north_b4",
    seed: int = 2030,
) -> Tuple[MarketScenario, CausalVintageTable, LocationConfig]:
    """
    Create an 18-day 2030 PyPSA-GB scenario paired with a strictly point-in-time
    `WINDFOR` wind-forecast vintage table (with realistic NWP lead-time error).
    """
    loc = PRESET_LOCATIONS[location_key]
    bnd = loc.active_boundary.value if loc.active_boundary != BoundaryZone.NONE else "B6"
    s1, s2 = generate_mock_pypsa_2030_exports(start_date=start_date, n_days=n_days, boundary=bnd, seed=seed)

    # Inject a second strong wind storm + Dunkelflaute inside the out-of-sample tail (days 12..16)
    H_tot = len(s1)
    if H_tot >= 16 * 24:
        for h_i in range(12 * 24, 14 * 24):
            # Windy storm: negative DA overnight (00:00-06:00), low positive daytime, B4 constrained
            s1[h_i]["offshore_wind"] = 28500.0
            s1[h_i]["onshore_wind"] = 11500.0
            s1[h_i]["ccgt"] = 0.0
            s1[h_i]["ocgt"] = 0.0
            s1[h_i]["da_price"] = -42.0 if (h_i % 24 < 6) else 12.0
            s2[h_i]["flow_mw"] = s2[h_i]["limit_mw"]
            s2[h_i]["bm_bid_price"] = -52.0
            s2[h_i]["bm_offer_price"] = 26.0
            s2[h_i]["niv_mw"] = -380.0
        for h_i in range(15 * 24, 16 * 24):
            # Calm evening Dunkelflaute (collapse in wind, high CCGT/OCGT prices)
            hr = h_i % 24
            s1[h_i]["offshore_wind"] = 2500.0
            s1[h_i]["onshore_wind"] = 1200.0
            s1[h_i]["ccgt"] = 18000.0
            s1[h_i]["ocgt"] = 6500.0 if (16 <= hr <= 20) else 500.0
            da_v = 380.0 if (16 <= hr <= 20) else 155.0
            s1[h_i]["da_price"] = da_v
            s2[h_i]["flow_mw"] = 1400.0
            s2[h_i]["bm_bid_price"] = da_v - 22.0
            s2[h_i]["bm_offer_price"] = da_v + 28.0
            s2[h_i]["niv_mw"] = 420.0

    bridge = PyPSAGBBridge(PyPSAGBBridgeConfig(scenario_name="stage4_testbench", eac_scale_factor=0.75, seed=seed))
    sc, _, _ = bridge.build_scenario(start_date, n_days, loc, s1, s2, save_to_lake=False)

    # Extract hourly realized total wind MW and align onto 30-min spine for realistic WINDFOR synthesis
    wind_map = {
        _to_dt64m(r["timestamp_utc"]): float(r["offshore_wind"]) + float(r["onshore_wind"])
        for r in s1
    }
    spine_h = sc.timestamp_utc.astype("datetime64[h]").astype("datetime64[m]")
    wind_30m = np.array([wind_map.get(ts_h, 15000.0) for ts_h in spine_h], dtype=np.float64)

    vintages = CausalVintageTable.synthesize_from_realized_series(
        timestamps_utc=sc.timestamp_utc,
        realized_values=wind_30m,
        publish_every_steps=6,
        max_lead_steps=96,
        base_noise_std=0.04,
        lead_noise_growth=0.12,
        value_clip=(0.0, 45_000.0),
        seed=seed + 17,
    )
    return sc, vintages, loc


# =============================================================================
# 10. COMPREHENSIVE OFFLINE VERIFICATION SUITE (10 PYTEST-READY TESTS)
# =============================================================================


def test_windfor_vintage_point_in_time_causality() -> None:
    """
    Verify `CausalVintageTable` returns strictly the latest vintage published
    `<= cutoff_utc`, falls back to hourly UTC floor, and ignores future revisions.
    """
    t0 = np.datetime64("2030-01-10T00:00", "m")
    t_target = np.datetime64("2030-01-10T12:00", "m")
    t_target_30 = np.datetime64("2030-01-10T12:30", "m")

    tbl = CausalVintageTable(default_value=-1.0).add_vintages([
        {"publish_time_utc": "2030-01-10T00:00Z", "target_time_utc": "2030-01-10T12:00Z", "wind_forecast_mw": 10_000.0},
        {"publish_time_utc": "2030-01-10T06:00Z", "target_time_utc": "2030-01-10T12:00Z", "wind_forecast_mw": 14_500.0},
        {"publish_time_utc": "2030-01-10T10:00Z", "target_time_utc": "2030-01-10T12:00Z", "wind_forecast_mw": 22_000.0},
    ])

    # At 03:00Z only the 00:00Z run exists (never leaks 06:00Z or 10:00Z revisions!)
    assert tbl.query_scalar(np.datetime64("2030-01-10T03:00", "m"), t_target) == 10_000.0
    # Hourly fallback for 12:30Z matches 12:00Z vintage cleanly
    assert tbl.query_scalar(np.datetime64("2030-01-10T06:00", "m"), t_target_30) == 14_500.0
    # Before first publish time -> default_value
    assert tbl.query_scalar(np.datetime64("2030-01-09T23:30", "m"), t_target) == -1.0
    # Adding a radical future revision at 11:00Z must NOT change query at 06:00Z
    tbl.add_vintages([
        {"publish_time_utc": "2030-01-10T11:00Z", "target_time_utc": "2030-01-10T12:00Z", "wind_forecast_mw": 99_999.0}
    ])
    assert tbl.query_scalar(np.datetime64("2030-01-10T06:00", "m"), t_target) == 14_500.0
    assert tbl.query_scalar(np.datetime64("2030-01-10T11:30", "m"), t_target) == 99_999.0
    assert t0 < t_target


def test_direct_horizon_forecast_no_training_label_leak() -> None:
    """
    Verify `_build_training_dataset` strictly excludes every label beyond `t_cut`
    (and excludes `t_cut` itself when `strict_less_than_cut=True` for NIV).
    """
    sc, vintages, _ = _build_2030_forecast_testbench(n_days=6, seed=11)
    t_cut = 120
    sc_mod = dataclasses.replace(
        sc,
        da_price=sc.da_price.copy(),
        niv_is_short=sc.niv_is_short.copy() if sc.niv_is_short is not None else None,
    )
    # Poison every index > t_cut for DA, and >= t_cut for NIV
    sc_mod.da_price[t_cut + 1 :] = 99_999.0
    assert sc_mod.niv_is_short is not None
    sc_mod.niv_is_short[t_cut:] = ~sc_mod.niv_is_short[t_cut:]

    ds_a = _build_training_dataset(sc, t_cut=t_cut, horizon_steps=48, wind_vintages=vintages, strict_less_than_cut=False)
    ds_b = _build_training_dataset(sc_mod, t_cut=t_cut, horizon_steps=48, wind_vintages=vintages, strict_less_than_cut=False)
    assert np.array_equal(ds_a["X"], ds_b["X"])
    assert np.array_equal(ds_a["y_da"], ds_b["y_da"])
    assert float(np.max(ds_b["y_da"])) < 5000.0

    ds_niv_a = _build_training_dataset(sc, t_cut=t_cut, horizon_steps=48, wind_vintages=vintages, strict_less_than_cut=True)
    ds_niv_b = _build_training_dataset(sc_mod, t_cut=t_cut, horizon_steps=48, wind_vintages=vintages, strict_less_than_cut=True)
    assert np.array_equal(ds_niv_a["y_niv"], ds_niv_b["y_niv"])


def test_lear_baseline_walk_forward_accuracy_and_causality() -> None:
    """Verify LEAR beats weather-blind persistence MAE on out-of-sample 2030 days and is 100% causal."""
    sc, vintages, _ = _build_2030_forecast_testbench(n_days=18, seed=21)
    lear = LEARPriceForecaster(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=96)
    fc_lear = lear.fit_predict_walk_forward(sc, wind_vintages=vintages)

    # Evaluate 12-hour-ahead (h=24) out-of-sample MAE over Days 11..16
    eval_taus = range(11 * 48, 16 * 48, 4)
    err_lear, err_pers = [], []
    for tau in eval_taus:
        actual = float(sc.da_price[tau + 24])
        pred_lear = float(fc_lear["da_price"][tau, 24])
        pred_pers = float(HistoricalCausalView(sc, tau=tau, oracle=False).get_forecast_window(48)["da_price"][24])
        err_lear.append(abs(actual - pred_lear))
        err_pers.append(abs(actual - pred_pers))
    assert float(np.mean(err_lear)) < float(np.mean(err_pers)), (
        f"Expected LEAR MAE ({np.mean(err_lear):.1f}) < Persistence MAE ({np.mean(err_pers):.1f})"
    )


def test_lightgbm_quantile_non_crossing_and_pinball_calibration() -> None:
    """
    Verify `CausalGBForecaster` enforces strict non-crossing (`P10 <= P50 <= P90`),
    achieves reasonable P10-P90 empirical coverage, and beats persistence MAE.
    """
    sc, vintages, _ = _build_2030_forecast_testbench(n_days=18, seed=31)
    cfg = CausalForecasterConfig(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=96, tau_stride=3)
    forecaster = CausalGBForecaster(cfg)
    fc = forecaster.fit_predict_walk_forward(sc, wind_vintages=vintages, start_predict_tau=11 * 48)

    # Strict non-crossing invariant across every single (tau, lead) cell!
    assert bool(np.all(fc["da_p10"] <= fc["da_p50"] + 1e-9))
    assert bool(np.all(fc["da_p50"] <= fc["da_p90"] + 1e-9))
    assert bool(np.all((fc["p_short_bm"] >= 0.0) & (fc["p_short_bm"] <= 1.0)))

    # Out-of-sample accuracy & pinball evaluation on Days 11..16 across leads 6, 12, 24, 36
    y_true_l, p10_l, p50_l, p90_l, pers_l = [], [], [], [], []
    for tau in range(11 * 48, 16 * 48, 4):
        pers_win = HistoricalCausalView(sc, tau=tau, oracle=False).get_forecast_window(48)["da_price"]
        for lead in (6, 12, 24, 36):
            y_true_l.append(float(sc.da_price[tau + lead]))
            p10_l.append(float(fc["da_p10"][tau, lead]))
            p50_l.append(float(fc["da_p50"][tau, lead]))
            p90_l.append(float(fc["da_p90"][tau, lead]))
            pers_l.append(float(pers_win[lead]))

    y_arr = np.asarray(y_true_l)
    p10_arr, p50_arr, p90_arr, pers_arr = map(np.asarray, (p10_l, p50_l, p90_l, pers_l))
    mae_ml = float(np.mean(np.abs(y_arr - p50_arr)))
    mae_pers = float(np.mean(np.abs(y_arr - pers_arr)))
    assert mae_ml < mae_pers, f"CausalGBForecaster MAE (£{mae_ml:.1f}) should beat persistence (£{mae_pers:.1f})"
    # Pinball loss at P50 equals 0.5 * MAE and must be finite and positive
    assert abs(pinball_loss(y_arr, p50_arr, 0.50) - 0.5 * mae_ml) < 1e-9
    # Non-trivial uncertainty interval width & meaningful empirical coverage
    assert float(np.mean(p90_arr - p10_arr)) > 5.0
    coverage = float(np.mean((y_arr >= p10_arr) & (y_arr <= p90_arr)))
    assert coverage >= 0.35, f"Unexpectedly narrow P10-P90 coverage: {coverage:.2%}"


def test_causal_forecaster_strict_zero_lookahead_scramble() -> None:
    """
    CRITICAL ZERO-LOOKAHEAD INVARIANT:
    Scramble ALL realized future arrays (`t > tau`), `niv_is_short[tau:]`, AND
    add wild future `WINDFOR` revisions published AFTER `ts[tau]`. Re-fit and
    re-predict `CausalGBForecaster` from scratch and assert bit-identical forecast
    vectors at row `tau` AND bit-identical `RollingMPCBESSStrategy.act()` output!
    """
    sc_a, vint_a, _ = _build_2030_forecast_testbench(n_days=9, seed=41)
    tau = 6 * 48  # Day 6 start (after 6-day training history)
    n_fut = sc_a.n_steps - tau - 1
    rng = np.random.default_rng(777)

    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        id_price=sc_a.id_price.copy(),
        sip_price=sc_a.sip_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        grid_ci_g_per_kwh=sc_a.grid_ci_g_per_kwh.copy(),
        boundary_constrained=sc_a.boundary_constrained.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-150.0, 2500.0, size=n_fut)
    sc_b.id_price[tau + 1 :] = rng.uniform(-150.0, 2500.0, size=n_fut)
    sc_b.sip_price[tau + 1 :] = rng.uniform(-150.0, 2500.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(50.0, 2800.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng.uniform(-180.0, 100.0, size=n_fut)
    sc_b.grid_ci_g_per_kwh[tau + 1 :] = rng.uniform(0.0, 500.0, size=n_fut)
    sc_b.boundary_constrained[tau + 1 :] = ~sc_b.boundary_constrained[tau + 1 :]
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    # Clone vintage table and inject poisoned future revisions published AFTER ts[tau]
    vint_b = CausalVintageTable(default_value=vint_a.default_value)
    vint_b._by_target = {k: (list(v[0]), list(v[1])) for k, v in vint_a._by_target.items()}
    future_pub = sc_a.timestamp_utc[tau] + np.timedelta64(30, "m")
    vint_b.add_vintages([
        {"publish_time_utc": future_pub, "target_time_utc": sc_a.timestamp_utc[tau + k], "wind_forecast_mw": 44_999.0}
        for k in range(1, min(48, n_fut + 1))
    ])

    fcfg = CausalForecasterConfig(horizon_steps=48, min_train_steps=5 * 48, refit_every_steps=48, tau_stride=4, seed=41)
    fc_a = CausalGBForecaster(fcfg).fit_predict_walk_forward(sc_a, wind_vintages=vint_a, start_predict_tau=tau)
    fc_b = CausalGBForecaster(fcfg).fit_predict_walk_forward(sc_b, wind_vintages=vint_b, start_predict_tau=tau)

    for key in fc_a:
        assert np.array_equal(fc_a[key][tau], fc_b[key][tau]), f"Stage 4 lookahead leak detected in {key!r}!"

    # Also verify downstream RollingMPCBESSStrategy takes bit-identical action at tau
    bess_cfg = BESSConfig()
    st = LiIonBESS(bess_cfg).get_state()
    va = HistoricalCausalView(sc_a, tau=tau, oracle=False, forecast_matrices=fc_a)
    vb = HistoricalCausalView(sc_b, tau=tau, oracle=False, forecast_matrices=fc_b)
    act_a = RollingMPCBESSStrategy("MPC-A", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53).act(st, va)
    act_b = RollingMPCBESSStrategy("MPC-B", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53).act(st, vb)
    assert act_a == act_b, "Downstream MPC action differed under future scramble!"


def test_bm_acceptance_classifier_calibration_and_monotonic_pricing() -> None:
    """
    Verify `BMAcceptanceClassifier` learns accurate acceptance curves (Brier < 0.22),
    respects economic price monotonicity (higher Offer price -> lower acceptance),
    and selects a profit-maximizing Offer price strictly above marginal cost.
    """
    rng = np.random.default_rng(51)
    N = 800
    da = rng.uniform(30.0, 140.0, size=N)
    spread = rng.uniform(-10.0, 130.0, size=N)
    offer_price = da + spread
    p_short = rng.uniform(0.15, 0.85, size=N)
    is_con = rng.random(size=N) < 0.15
    hod = rng.uniform(0.0, 24.0, size=N)

    # True synthetic NESO acceptance logit: higher spread lowers acceptance; higher p_short raises it; constrained blocks Offers
    logit = 1.6 - 0.045 * spread + 2.2 * (p_short - 0.5) - 3.0 * is_con
    p_true = 1.0 / (1.0 + np.exp(-logit))
    accepted = rng.random(size=N) < p_true

    clf = BMAcceptanceClassifier(side="offer", seed=51).fit(offer_price, da, p_short, is_con, hod, accepted)
    assert clf.brier_score_train < 0.22, f"High Brier score: {clf.brier_score_train:.3f}"

    # Monotonicity check across Offer price ladder at DA=£70, p_short=0.70, unconstrained
    grid = np.array([75.0, 95.0, 115.0, 145.0, 185.0])
    probs = clf.predict_proba(grid, np.full(5, 70.0), np.full(5, 0.70), np.zeros(5), np.full(5, 18.0))
    assert probs[0] > probs[-1] + 0.25
    assert bool(np.all(np.diff(probs) <= 1e-6)), f"Non-monotonic Offer acceptance curve: {probs}"

    # Optimal pay-as-bid Offer selection with battery marginal opportunity value v_t = £80/MWh
    pi_star, p_star, surplus_star = clf.select_optimal_price(
        marginal_value_gbp=80.0, da_price_gbp=70.0, p_short_bm=0.70, is_constrained=False, hour_of_day=18.0
    )
    assert pi_star > 80.0 and 0.05 < p_star < 0.99 and surplus_star > 5.0


def test_student_t_copula_tail_dependence_and_block_bootstrap() -> None:
    """
    Verify:
    - Student-t copula (df=4) produces strictly higher joint extreme-tail co-exceedance
      than a Gaussian copula with the exact same linear correlation (rho=0.75).
    - `CorrelatedScenarioEngine.generate_bootstrapped_scenario` builds a valid DST-safe
      scenario (including 46-SP March switch) with bit-identical CRN reproducibility.
    """
    corr = np.array([[1.0, 0.75], [0.75, 1.0]], dtype=np.float64)
    rng_t = np.random.default_rng(61)
    u_t, _ = CorrelatedScenarioEngine.sample_student_t_copula(25_000, corr, df=4.0, rng=rng_t)
    joint_tail_t = float(np.mean((u_t[:, 0] > 0.97) & (u_t[:, 1] > 0.97)))

    # Compare against Gaussian copula (df -> inf)
    rng_g = np.random.default_rng(61)
    L = np.linalg.cholesky(corr)
    z_g = rng_g.standard_normal(size=(25_000, 2)) @ L.T
    u_g = stats.norm.cdf(z_g)
    joint_tail_g = float(np.mean((u_g[:, 0] > 0.97) & (u_g[:, 1] > 0.97)))
    assert joint_tail_t > joint_tail_g * 1.15, (
        f"Student-t tail co-exceedance ({joint_tail_t:.4f}) should exceed Gaussian ({joint_tail_g:.4f})"
    )

    # Block bootstrap across March 2030 DST spring-forward (46 SPs on Sun 31 Mar 2030)
    sc_ref, _, _ = _build_2030_forecast_testbench(n_days=7, seed=62)
    engine = CorrelatedScenarioEngine(copula_df=5.0, block_days=3).fit(sc_ref)
    boot_a = engine.generate_bootstrapped_scenario(sc_ref, start_date=dt.date(2030, 3, 30), n_days=3, seed=99)
    boot_b = engine.generate_bootstrapped_scenario(sc_ref, start_date=dt.date(2030, 3, 30), n_days=3, seed=99)
    assert boot_a.n_steps == 48 + 46 + 48  # Exact 46-SP spring DST day!
    assert np.array_equal(boot_a.da_price, boot_b.da_price)
    assert np.array_equal(boot_a.niv_is_short, boot_b.niv_is_short)
    assert bool(np.all(np.isfinite(boot_a.da_price)))


def test_scenario_fan_generation_for_stochastic_mpc() -> None:
    """Verify correlated scenario fans anchor cleanly at k=0 and grow variance over lead time."""
    sc_ref, _, _ = _build_2030_forecast_testbench(n_days=5, seed=71)
    engine = CorrelatedScenarioEngine(copula_df=5.0).fit(sc_ref)
    base_fc = HistoricalCausalView(sc_ref, tau=60, oracle=False).get_forecast_window(48)
    base_fc["da_p10"] = base_fc["da_price"] - np.linspace(0.0, 35.0, 48)
    base_fc["da_p90"] = base_fc["da_price"] + np.linspace(0.0, 35.0, 48)

    fan = engine.generate_scenario_fan(base_fc, n_scenarios=12, seed=72)
    assert len(fan) == 12
    da_stack = np.vstack([b["da_price"] for b in fan])
    # Exact anchor at k=0 (zero dispersion on observed current price)
    assert float(np.std(da_stack[:, 0])) < 1e-9
    # Positive dispersion at k=24 growing beyond k=2
    assert float(np.std(da_stack[:, 24])) > float(np.std(da_stack[:, 2])) > 0.5
    assert abs(sum(float(b["scenario_weight"][0]) for b in fan) - 1.0) < 1e-9


def test_stage4_forecaster_lifts_bess_capture_over_persistence() -> None:
    """
    End-to-end CRN BESS backtest on out-of-sample 2030 wind+Dunkelflaute days:
    Verify `CausalGBForecaster` + `RollingMPCBESSStrategy` achieves 0 violations,
    £0.0 imbalance, and STRICTLY higher realized profit than weather-blind persistence.
    """
    sc_full, vintages, loc = _build_2030_forecast_testbench(n_days=18, seed=2030)
    eval_start = 11 * 48
    eval_end = sc_full.n_steps

    fcfg = CausalForecasterConfig(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=96, tau_stride=3)
    fc_ml = CausalGBForecaster(fcfg).fit_predict_walk_forward(
        sc_full, wind_vintages=vintages, start_predict_tau=eval_start
    )

    sc_eval_pers = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts={})
    sc_eval_ml = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts=fc_ml)

    bess_cfg = BESSConfig()
    strat_pers = RollingMPCBESSStrategy(
        "Persistence 48h MPC", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, mip_rel_gap=5e-3, node_limit=2500
    )
    strat_ml = RollingMPCBESSStrategy(
        "Stage4 ML+WINDFOR 48h MPC", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, mip_rel_gap=5e-3, node_limit=2500
    )

    recs_pers, ast_pers = run_historical_crn_episode(LiIonBESS(bess_cfg), loc, sc_eval_pers, strat_pers)
    recs_ml, ast_ml = run_historical_crn_episode(LiIonBESS(bess_cfg), loc, sc_eval_ml, strat_ml)
    assert isinstance(ast_pers, LiIonBESS) and isinstance(ast_ml, LiIonBESS)

    assert ast_ml.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in recs_ml) < 1e-4

    net_pers = sum(r.net_profit_gbp for r in recs_pers)
    net_ml = sum(r.net_profit_gbp for r in recs_ml)
    assert net_ml > net_pers, (
        f"Expected Stage 4 ML+WINDFOR (£{net_ml:,.0f}) > Persistence (£{net_pers:,.0f}) on wind/Dunkelflaute window!"
    )


def test_stage4_electrolyser_and_h2mn_forecast_integration() -> None:
    """
    Verify Stage 4 `CausalGBForecaster` outputs integrate seamlessly with BOTH
    20 MW PEM Electrolyser (100% LCHS v4 compliance, 0 violations) and 12h H2-Mn
    Flow Battery (0 violations, Ofgem LDES Cap-and-Floor >= Floor).
    """
    sc_full, vintages, loc = _build_2030_forecast_testbench(n_days=16, seed=81)
    eval_start = 12 * 48
    eval_end = sc_full.n_steps
    fcfg = CausalForecasterConfig(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=96, tau_stride=4)
    fc_ml = CausalGBForecaster(fcfg).fit_predict_walk_forward(
        sc_full, wind_vintages=vintages, start_predict_tau=eval_start
    )
    sc_eval = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts=fc_ml)

    el_cfg = ElectrolyserConfig()
    el_recs, el_done = run_historical_crn_episode(
        ElectrolyserAsset(el_cfg), loc, sc_eval, ElectrolyserMPCStrategy(el_cfg, loc, horizon_steps=48)
    )
    assert isinstance(el_done, ElectrolyserAsset)
    assert el_done.physics_violations == 0
    assert el_done.total_h2_prod_kg > 0.0
    assert abs(el_done.lchs_compliant_h2_kg - el_done.total_h2_prod_kg) < 1e-6

    fl_cfg = H2MnFlowConfig()
    fl_recs, fl_done = run_historical_crn_episode(
        H2MnFlowBattery(fl_cfg), loc, sc_eval, H2MnFlowMPCStrategy(fl_cfg, horizon_steps=48, alpha_bm_acc=0.53)
    )
    assert isinstance(fl_done, H2MnFlowBattery)
    assert fl_done.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in fl_recs) < 1.0


def run_all_stage4_tests() -> None:
    """Execute all 10 offline Stage 4 verification tests."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. WINDFOR Point-in-Time Vintage Causality & Hourly Fallback", test_windfor_vintage_point_in_time_causality),
        ("2. Direct-Horizon Walk-Forward Label Isolation (No >t_cut Leak)", test_direct_horizon_forecast_no_training_label_leak),
        ("3. LEAR Baseline Walk-Forward Accuracy vs Persistence", test_lear_baseline_walk_forward_accuracy_and_causality),
        ("4. LightGBM Quantile Non-Crossing (P10<=P50<=P90) & Pinball Loss", test_lightgbm_quantile_non_crossing_and_pinball_calibration),
        ("5. Full Zero-Lookahead Scramble (Realized + NIV + Future WINDFOR)", test_causal_forecaster_strict_zero_lookahead_scramble),
        ("6. Pay-as-Bid BM Acceptance Classifier Monotonicity & Pricing", test_bm_acceptance_classifier_calibration_and_monotonic_pricing),
        ("7. Student-t Copula Heavy Tail Dependence & 46-SP Block Bootstrap", test_student_t_copula_tail_dependence_and_block_bootstrap),
        ("8. Anchored Multi-Scenario Fan Generation for Stochastic MPC", test_scenario_fan_generation_for_stochastic_mpc),
        ("9. End-to-End 2030 BESS Uplift (Stage 4 ML+WINDFOR > Persistence)", test_stage4_forecaster_lifts_bess_capture_over_persistence),
        ("10. Electrolyser (100% LCHS v4) & H2-Mn Flow Stage 4 Integration", test_stage4_electrolyser_and_h2mn_forecast_integration),
    ]
    print("=" * 88)
    print(
        f"RUNNING STAGE 4 FORECASTING & SCENARIO TESTS "
        f"(LightGBM={HAS_LIGHTGBM}, scikit-learn={HAS_SKLEARN})"
    )
    print("=" * 88)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 88)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 4 FORECASTING TESTS PASSED!")


# =============================================================================
# 11. 2030 FORECAST-LIFT STRATEGY LADDER DEMO & CLI ENTRYPOINT
# =============================================================================


def run_stage4_forecast_lift_demo(seed: int = 2030) -> None:
    """
    Head-to-head CRN Strategy Ladder comparing weather-blind Persistence vs.
    LEAR + WINDFOR vs. LightGBM P10/P50/P90 + WINDFOR on a 7-day out-of-sample
    2030 North Scotland B4 window (with wind storm + Dunkelflaute).
    """
    t0 = time.perf_counter()
    sc_full, vintages, loc = _build_2030_forecast_testbench(n_days=18, seed=seed)
    eval_start = 11 * 48
    eval_end = sc_full.n_steps

    # 1. Fit & predict walk-forward CausalGBForecaster (LightGBM or fallback)
    fcfg = CausalForecasterConfig(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=48, tau_stride=2, seed=seed)
    gb_fc = CausalGBForecaster(fcfg)
    fc_ml = gb_fc.fit_predict_walk_forward(sc_full, wind_vintages=vintages, start_predict_tau=eval_start)

    # 2. Fit & predict walk-forward LEAR baseline
    lear = LEARPriceForecaster(horizon_steps=48, min_train_steps=10 * 48, refit_every_steps=48)
    fc_lear_raw = lear.fit_predict_walk_forward(sc_full, wind_vintages=vintages)
    # Pair LEAR DA/CI with ML's causal BM/constraint/NIV forecasts for clean DA-model comparison
    fc_lear = dict(fc_ml)
    fc_lear["da_price"] = fc_lear_raw["da_price"]
    fc_lear["grid_ci_g_per_kwh"] = fc_lear_raw["grid_ci_g_per_kwh"]

    # Out-of-sample 12h-ahead (lead=24) forecast accuracy metrics
    y_true, y_pers, y_lear, y_p50, y_p10, y_p90 = [], [], [], [], [], []
    for tau in range(eval_start, eval_end - 24):
        y_true.append(float(sc_full.da_price[tau + 24]))
        y_pers.append(float(HistoricalCausalView(sc_full, tau=tau, oracle=False).get_forecast_window(48)["da_price"][24]))
        y_lear.append(float(fc_lear["da_price"][tau, 24]))
        y_p50.append(float(fc_ml["da_p50"][tau, 24]))
        y_p10.append(float(fc_ml["da_p10"][tau, 24]))
        y_p90.append(float(fc_ml["da_p90"][tau, 24]))
    yt, yp, yl, ym, y10, y90 = map(np.asarray, (y_true, y_pers, y_lear, y_p50, y_p10, y_p90))
    cov_80 = 100.0 * float(np.mean((yt >= y10) & (yt <= y90)))

    print("=" * 95)
    print(
        f"STAGE 4 CAUSAL FORECASTING DEMO | {loc.name} | 7d OOS (11d train) | "
        f"ML Backend: {gb_fc.backend_used} ({gb_fc.fit_count} refits in {gb_fc.total_fit_s:.2f}s) | LEAR: {lear.backend_used}"
    )
    print(
        f"  12h-Ahead DA MAE: Persistence £{np.mean(np.abs(yt - yp)):5.1f} -> "
        f"LEAR+WINDFOR £{np.mean(np.abs(yt - yl)):5.1f} -> "
        f"ML+WINDFOR £{np.mean(np.abs(yt - ym)):5.1f}/MWh | "
        f"P10-P90 Coverage: {cov_80:4.1f}% | Pinball(P50): £{pinball_loss(yt, ym, 0.50):.1f}"
    )
    print("=" * 95)

    # 3. Run CRN Strategy Ladder on identical out-of-sample 7-day slice
    sc_eval_base = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts={})
    sc_eval_lear = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts=fc_lear)
    sc_eval_ml = slice_market_scenario(sc_full, eval_start, eval_end, causal_forecasts=fc_ml)

    bess_cfg = BESSConfig()
    runs = [
        (RollingMPCBESSStrategy("0. Oracle MILP (0% Skip Ceiling)", bess_cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), sc_eval_base, False),
        (RollingMPCBESSStrategy("0b. Oracle MILP (47% Realized Skips)", bess_cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), sc_eval_base, True),
        (RollingMPCBESSStrategy("4b. ML+WINDFOR 48h MPC (Stage 4)", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), sc_eval_ml, True),
        (RollingMPCBESSStrategy("4a. LEAR+WINDFOR 48h MPC (Stage 4)", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), sc_eval_lear, True),
        (RollingMPCBESSStrategy("3. Persistence 48h MPC (Stage 3)", bess_cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), sc_eval_base, True),
        (SoCAwareHeuristicStrategy(bess_cfg, eac_share=0.35), sc_eval_base, True),
    ]
    res = []
    for strat, sc_use, sk in runs:
        recs, ast = run_historical_crn_episode(LiIonBESS(bess_cfg), loc, sc_use, strat, realize_bm_skips=sk)
        assert isinstance(ast, LiIonBESS)
        res.append((strat.name, recs, ast, getattr(strat, "solve_times_ms", [])))

    yrs = (len(res[0][1]) * 0.5) / 8760.0
    oracle_k = sum(r.net_profit_gbp for r in res[0][1]) / (bess_cfg.p_max_mw * 1000.0 * yrs)
    print(format_kpi_table([compute_bess_kpi(n, r, a, oracle_k, tm) for n, r, a, tm in res]))
    print(f"Total Stage 4 demo elapsed: {time.perf_counter() - t0:.1f}s")
    print("=" * 95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 Causal Probabilistic Forecaster (LightGBM/LEAR + WINDFOR) & Correlated Scenario Engine."
    )
    parser.add_argument("--test", action="store_true", help="Run all 10 offline Stage 4 verification tests.")
    parser.add_argument("--install-modules", action="store_true", help="Install modular shims into src/gbflex/forecasting/, scripts/, and tests/.")
    parser.add_argument("--demo", action="store_true", help="Run the 2030 Forecast-Lift CRN Strategy Ladder demo.")
    parser.add_argument("--seed", type=int, default=2030, help="CRN seed for demo (default: 2030).")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if not (args.test or args.install_modules or args.demo):
        run_all_stage4_tests()
        return

    if args.install_modules:
        install_stage4_modules(args.root, overwrite=True)

    if args.test:
        run_all_stage4_tests()

    if args.demo:
        run_stage4_forecast_lift_demo(seed=args.seed)


if __name__ == "__main__":
    main()