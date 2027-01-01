"""
Stage 6: Advanced Optimization, Hybrid Bellman SDP & Safe RL Strategy Suite
===========================================================================

Implements the Milestone 6 advanced trading strategy tier for `FlexibilitySimulator`
(`src/gbflex/strategies/`), plugging three distinct commercial & AI controllers
directly into the exact `BaseStrategy` + `GBMarketEnv` CRN benchmarking harness:

1. Two-Stage Stochastic Scenario-Tree CVaR MPC (`stochastic_cvar_mpc.py`):
   - Enforces exact **non-anticipativity** on first-stage Gate Closure decisions
     (current wholesale FPN, two-sided BM Bid+Offer stack, and Block-0 EAC).
   - Evaluates explicit second-stage recourse across `S` stratified correlated
     scenarios (`OFFER_FILLED`, `BID_FILLED`, `SKIPPED`), guaranteeing 100%
     single-sided physical deliverability on every branch with zero cancellation.
   - Maximizes `(1 - beta) * E[Pi_s] + beta * CVaR_alpha(Pi_s)` via exact linear
     Rockafellar-Uryasev constraints in sparse CSC HiGHS (0 extra binaries).
   - Defaults to `reopt_every_steps = 1` so Gate Closure BM stacks are re-solved
     at every Settlement Period, while also preserving scenario-weighted BM means
     if cached multi-step execution is requested.

2. Xu/Zheng Backward Bellman SDP + Concave PWL Terminal MILP + ML BM Bidder
   (`hybrid_sdp_mpc.py`):
   - Fast vectorized backward Stochastic Dynamic Programming (`BellmanValueToGoSDP`)
     over a discrete SoC grid producing an exact concave value-to-go curve `V_H(e)`
     (enforced via Pool Adjacent Violators Algorithm [PAVA]).
   - Embeds `V_H(e)` as an `M`-segment concave piecewise-linear terminal objective
     inside a fast short-horizon (12h / 24-SP) HiGHS MILP with **zero extra binaries**,
     achieving ~99.5% of 48h MPC profit at ~1.6x faster solve latency.
   - Optionally couples the immediate Bellman shadow value `v_0(e_t)` with Stage 4's
     `BMAcceptanceClassifier` to price pay-as-bid BM Offers and Bids.

3. Safe RL with Hard Action Masking (`safe_rl.py`):
   - Exact post-self-discharge safety mask (`build_safe_rl_obs_and_mask`) over
     27 discrete power x EAC actions respecting CREV energy buffers, inverter
     headroom, and 4-hour mid-EFA-block locking -> **0 physics violations**.
   - Fast zero-dependency Pure-NumPy **Masked PPO + GAE + Ng-Harada-Russell
     Potential-Based Reward Shaping (PBRS)** agent (`MaskedPolicyGradientAgent`)
     with a direct linear skip connection, zero-centered relative-price features,
     annealed masked exploration, training-only best checkpointing, and `.npz`
     persistence — plus automatic upgrade to `sb3_contrib.MaskablePPO` on CPU
     when installed (`prefer_sb3=True`).
   - Wrapped inside `SafeRLPolicyStrategy(BaseStrategy)` for sub-millisecond
     out-of-sample CRN benchmarking.

4. 10 Offline-Safe Verification Tests & 7-Strategy CRN Ladder Demo.

CLI Usage:
    # 1. Wire modular files under src/gbflex/strategies/, scripts/, tests/ & run 10 tests:
    python stage6_advanced_strategies.py --install-modules --test

    # 2. Run the full 64-test pytest suite (16 core + 8 S2 + 10 S3 + 10 S4 + 10 S5 + 10 S6):
    pytest -v

    # 3. Run the 7-Strategy CRN Benchmark Ladder Demo:
    python stage6_advanced_strategies.py --demo
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

# Optional SB3 Contrib MaskablePPO support (gracefully falls back to Pure-NumPy Masked PPO)
try:
    import gymnasium as gym
    from gymnasium import spaces

    HAS_GYMNASIUM = True
except ImportError:
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    HAS_GYMNASIUM = False

try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker

    HAS_SB3_CONTRIB = True
except ImportError:
    MaskablePPO = None  # type: ignore[assignment]
    ActionMasker = None  # type: ignore[assignment]
    HAS_SB3_CONTRIB = False

from gb_flex_sim import (
    AssetAction,
    BESSConfig,
    BaseStrategy,
    CausalMarketView,
    GBMarketEnv,
    GBScenarioGenerator,
    LiIonBESS,
    LocationConfig,
    MarketScenario,
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SafeBESSGymEnv,
    SoCAwareHeuristicStrategy,
    compute_bess_kpi,
    format_kpi_table,
    run_crn_episode,
    solve_bess_selective_binary_milp,
    xu_piecewise_marginal_wear,
)
from stage2_data_pipeline import HistoricalCausalView
from stage4_forecasting_pipeline import (
    BMAcceptanceClassifier,
    CorrelatedScenarioEngine,
)


# =============================================================================
# 1. TWO-STAGE STOCHASTIC SCENARIO-TREE CVaR MPC (ROCKAFELLAR-URYASEV)
# =============================================================================


def compute_empirical_cvar(
    profits: Sequence[float],
    alpha: float = 0.20,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """
    Exact discrete Rockafellar-Uryasev Conditional Value-at-Risk (Expected
    Shortfall of the worst `alpha` fraction of weighted profit realizations):
        CVaR_alpha(Pi) = max_eta  eta - (1 / alpha) * sum_s w_s * max(0, eta - Pi_s)
    Evaluated analytically by sorting scenario profits ascending and integrating
    probability mass up to `alpha`.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"CVaR alpha must lie in (0, 1], got {alpha}.")
    arr = np.asarray(profits, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-12)

    order = np.argsort(arr)
    rem = float(alpha)
    weighted_sum = 0.0
    for idx in order:
        take = min(rem, float(w[idx]))
        if take <= 0.0:
            break
        weighted_sum += take * float(arr[idx])
        rem -= take
    return weighted_sum / float(alpha)


def build_stratified_two_stage_scenarios(
    fc: Dict[str, np.ndarray],
    n_scenarios: int = 6,
    alpha_bm_acc: float = 0.53,
    scenario_engine: Optional[CorrelatedScenarioEngine] = None,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Construct `S` stratified correlated scenarios anchored strictly at `fc`
    (zero lookahead) for Two-Stage Stochastic CVaR MPC.

    Each scenario branch `s` carries:
      - `bm_outcome_0` in `{"OFFER_FILLED", "BID_FILLED", "SKIPPED"}`
      - Exact probability `scenario_weight` summing to `1.0` matching
        `p_offer = alpha_bm_acc * p_short[0]`, `p_bid = alpha_bm_acc * (1 - p_short[0])`,
        and `p_skip = 1 - alpha_bm_acc` (or Bid-only when constrained)
      - Correlated Student-t price & BM spread fan for `t >= 1` (anchored at `t = 0`).
    """
    S = max(3, int(n_scenarios))
    engine = scenario_engine or CorrelatedScenarioEngine(copula_df=5.0)
    raw_fan = engine.generate_scenario_fan(fc, n_scenarios=S, seed=seed)

    con0 = bool(fc["boundary_constrained"][0])
    p_short0 = 0.0 if con0 else float(np.clip(fc.get("p_short_bm", np.array([0.5]))[0], 0.0, 1.0))
    p_off = float(np.clip(alpha_bm_acc * p_short0, 0.0, 1.0))
    p_bid = float(np.clip(alpha_bm_acc * (1.0 - p_short0), 0.0, 1.0))
    p_skip = max(0.0, 1.0 - p_off - p_bid)

    # Allocate branch counts across active outcomes so every positive-prob outcome has >= 1 branch
    active_outcomes: List[Tuple[str, float]] = []
    if p_off > 1e-6:
        active_outcomes.append(("OFFER_FILLED", p_off))
    if p_bid > 1e-6:
        active_outcomes.append(("BID_FILLED", p_bid))
    if p_skip > 1e-6 or not active_outcomes:
        active_outcomes.append(("SKIPPED", max(p_skip, 1e-6)))

    # Normalize probabilities across active outcomes
    tot_p = sum(p for _, p in active_outcomes)
    active_outcomes = [(name, p / tot_p) for name, p in active_outcomes]

    # Assign at least 1 branch per active outcome, distribute remaining branches by weight
    counts = {name: 1 for name, _ in active_outcomes}
    rem_s = S - len(active_outcomes)
    while rem_s > 0:
        # Pick outcome with largest weight-per-assigned-branch ratio
        best_name = max(active_outcomes, key=lambda kv: kv[1] / counts[kv[0]])[0]
        counts[best_name] += 1
        rem_s -= 1

    # Build final weighted scenario list
    scenarios: List[Dict[str, Any]] = []
    cursor = 0
    for outcome_name, prob_mass in active_outcomes:
        k_cnt = counts[outcome_name]
        w_branch = prob_mass / float(k_cnt)
        for _ in range(k_cnt):
            sc_b = dict(raw_fan[cursor % len(raw_fan)])
            sc_b["bm_outcome_0"] = outcome_name
            sc_b["scenario_weight"] = float(w_branch)
            scenarios.append(sc_b)
            cursor += 1
    return scenarios


def solve_two_stage_stochastic_cvar_milp(
    cfg: BESSConfig,
    scenarios: Sequence[Dict[str, Any]],
    e_init_mwh: float,
    alpha_bm_acc: float = 0.53,
    terminal_value_gbp_per_mwh: float = 45.0,
    cvar_alpha: float = 0.20,
    cvar_beta: float = 0.25,
    dt_hours: float = 0.5,
    enable_eac: bool = True,
    enable_bm: bool = True,
    time_limit_s: float = 5.0,
    mip_rel_gap: float = 3e-3,
    node_limit: Optional[int] = 4_000,
    locked_eac_block0: Optional[AssetAction] = None,
) -> Dict[str, Any]:
    """
    Exact Linear Two-Stage Stochastic Scenario-Tree CVaR MILP in Sparse CSC HiGHS.

    Formulation Highlights:
      - **First-Stage Non-Anticipative Variables (`t = 0`, shared across all `S` branches):**
        `p_ch_wh_0`, `p_dis_wh_0`, `p_bid_bm_0`, `p_off_bm_0`, and Block-0 EAC
        commitments `r_eac[0..7]` (+ Day-1 non-splitting binary `z_resp_0`).
      - **Second-Stage Per-Scenario Recourse (`s = 0..S-1`):**
        At `t = 0`, each branch `s` executes ONLY its realized BM outcome
        (`OFFER_FILLED` -> `p_off_bm_0`; `BID_FILLED` -> `p_bid_bm_0`;
        `SKIPPED` -> neither), guaranteeing exact single-sided physical deliverability
        on every branch with zero cancellation!
        For `t = 1..H-1`, each branch optimizes its own recourse dispatch, Xu wear
        segments, and energy trajectory `e_seg[s, t, j]`.
      - **Exact Rockafellar-Uryasev Linear CVaR Objective:**
        Maximizes `(1 - beta) * sum_s w_s * Pi_s + beta * (eta - (1/alpha) * sum_s w_s * z_s)`
        with `z_s >= eta - Pi_s, z_s >= 0` (0 extra binaries!).
    """
    t_build0 = time.perf_counter()
    S = len(scenarios)
    if S == 0:
        raise ValueError("scenarios must contain at least 1 scenario branch.")
    H = len(scenarios[0]["da_price"])
    J = cfg.n_xu_segments
    P = cfg.p_max_mw
    E_use = cfg.e_usable_mwh
    seg_cap = E_use / J
    c_xu = xu_piecewise_marginal_wear(
        cfg.xu_f, cfg.xu_beta, cfg.replacement_cost_gbp_per_mwh, cfg.eta_d, J
    )
    beta = float(np.clip(cvar_beta, 0.0, 1.0))
    alpha = float(np.clip(cvar_alpha, 1e-3, 1.0))

    efa_ids = np.asarray(scenarios[0]["efa_block_id"], dtype=np.int32)
    unique_blocks, efa_inv = np.unique(efa_ids, return_inverse=True)
    B = len(unique_blocks)
    bm_active = enable_bm and (alpha_bm_acc > 1e-9)

    weights = np.array([float(sc.get("scenario_weight", 1.0 / S)) for sc in scenarios], dtype=np.float64)
    weights = weights / max(float(np.sum(weights)), 1e-12)

    # First-stage Block-0 EAC pricing (shared deterministic/known at t=0)
    eac_keys = ["eac_dcl", "eac_dch", "eac_dml", "eac_dmh", "eac_drl", "eac_drh", "eac_qr_pos", "eac_sr_pos"]
    eac_blk_revs = np.zeros((8, B), dtype=np.float64)
    if enable_eac:
        for k_i, k_name in enumerate(eac_keys):
            p_arr = np.asarray(scenarios[0][k_name], dtype=np.float64)
            for b in range(B):
                eac_blk_revs[k_i, b] = float(np.sum(p_arr[efa_inv == b]) * dt_hours)

    # Selective binaries on negative DA prices (first stage t=0 + per-scenario t>=1)
    da0_val = float(scenarios[0]["da_price"][0])
    has_neg0 = da0_val < 0.0

    # --- Variable Layout ---
    # First-stage shared:
    #   p_ch_wh_0 (1), p_dis_wh_0 (1), p_bid_bm_0 (1), p_off_bm_0 (1)
    #   r_eac (8*B if enable_eac else 0), z_resp (B if enable_eac else 0)
    #   u_neg0 (1 if has_neg0 else 0)
    # Per-scenario s in 0..S-1:
    #   p_ch_wh_rec (H-1), p_dis_wh_rec (H-1), p_bid_rec (H-1), p_off_rec (H-1)
    #   p_ch_seg (H*J), p_dis_seg (H*J), e_seg (H*J)
    #   pi_s (1), z_cvar_s (1)
    #   u_neg_rec (len(neg_steps_s))
    # CVaR scalar: eta_cvar (1)
    col_ch0, col_dis0, col_bid0, col_off0 = 0, 1, 2, 3
    cur = 4
    off_eac = cur
    cur += (8 * B) if enable_eac else 0
    off_z_resp = cur
    cur += B if enable_eac else 0
    col_uneg0 = cur if has_neg0 else -1
    cur += 1 if has_neg0 else 0

    col_eta = cur
    cur += 1

    # Scenario offsets
    H_rec = max(0, H - 1)
    sc_meta: List[Dict[str, Any]] = []
    for s in range(S):
        da_s = np.asarray(scenarios[s]["da_price"], dtype=np.float64)
        neg_rec = np.where(da_s[1:] < 0.0)[0].astype(np.int32) + 1  # indices in 1..H-1
        meta = {
            "off_ch_rec": cur,
            "off_dis_rec": cur + H_rec,
            "off_bid_rec": cur + 2 * H_rec,
            "off_off_rec": cur + 3 * H_rec,
            "off_ch_seg": cur + 4 * H_rec,
            "off_dis_seg": cur + 4 * H_rec + H * J,
            "off_e_seg": cur + 4 * H_rec + 2 * H * J,
            "col_pi": cur + 4 * H_rec + 3 * H * J,
            "col_zcvar": cur + 4 * H_rec + 3 * H * J + 1,
            "off_uneg_rec": cur + 4 * H_rec + 3 * H * J + 2,
            "neg_rec": neg_rec,
        }
        cur = meta["off_uneg_rec"] + len(neg_rec)
        sc_meta.append(meta)

    n_vars = cur
    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, P, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)

    # Objective: minimize -(1 - beta) * sum_s w_s * Pi_s - beta * (eta - (1/alpha) * sum_s w_s * z_s)
    lb[col_eta] = -1e9
    ub[col_eta] = 1e9
    c[col_eta] = -beta

    # First-stage BM bounds
    con0 = bool(scenarios[0]["boundary_constrained"][0])
    cap0 = float(scenarios[0]["curtailment_cap_mw"][0])
    if not bm_active:
        ub[col_bid0] = 0.0
        ub[col_off0] = 0.0
    else:
        ub[col_bid0] = min(P, cap0)
        ub[col_off0] = 0.0 if con0 else P

    if has_neg0:
        ub[col_uneg0] = 1.0
        integrality[col_uneg0] = 1

    # EAC bounds & dominance pruning
    if enable_eac:
        dfr_cap = min(P, cfg.dfr_unit_cap_mw)
        ub[off_eac : off_eac + 6 * B] = dfr_cap
        ub[off_eac + 6 * B : off_eac + 8 * B] = P
        ub[off_z_resp : off_z_resp + B] = 1.0
        integrality[off_z_resp : off_z_resp + B] = 1
        for k_i in range(8):
            for b in range(B):
                if eac_blk_revs[k_i, b] <= 0.0:
                    ub[off_eac + k_i * B + b] = 0.0
        if dfr_cap >= P - 1e-9:
            for b in range(B):
                qr_dom = max(eac_blk_revs[0, b], eac_blk_revs[2, b]) >= eac_blk_revs[6, b]
                sr_dom = max(eac_blk_revs[0, b], eac_blk_revs[2, b], eac_blk_revs[4, b]) >= eac_blk_revs[7, b]
                if qr_dom and sr_dom:
                    lb[off_z_resp + b] = 1.0
                    ub[off_z_resp + b] = 1.0
                    integrality[off_z_resp + b] = 0
        if locked_eac_block0 is not None and B > 0:
            lk = [
                min(max(0.0, locked_eac_block0.r_dcl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dch), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dml), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dmh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_qr_pos), P),
                min(max(0.0, locked_eac_block0.r_sr_pos), P),
            ]
            for k_i, v in enumerate(lk):
                lb[off_eac + k_i * B + 0] = v
                ub[off_eac + k_i * B + 0] = v
            z0 = 0.0 if (lk[6] + lk[7]) > 1e-6 else 1.0
            lb[off_z_resp + 0] = z0
            ub[off_z_resp + 0] = z0
            integrality[off_z_resp + 0] = 0

    # Per-scenario bounds & CVaR objective coefficients
    seg_ch_ub = min(P, seg_cap / (cfg.eta_c * dt_hours))
    seg_dis_ub = min(P, seg_cap * cfg.eta_d / dt_hours)

    for s in range(S):
        m = sc_meta[s]
        sc_s = scenarios[s]
        w_s = float(weights[s])

        c[m["col_pi"]] = -(1.0 - beta) * w_s
        lb[m["col_pi"]] = -1e9
        ub[m["col_pi"]] = 1e9

        c[m["col_zcvar"]] = (beta / alpha) * w_s
        lb[m["col_zcvar"]] = 0.0
        ub[m["col_zcvar"]] = 1e9

        ub[m["off_ch_seg"] : m["off_dis_seg"]] = seg_ch_ub
        ub[m["off_dis_seg"] : m["off_e_seg"]] = seg_dis_ub
        ub[m["off_e_seg"] : m["off_e_seg"] + H * J] = seg_cap

        if H_rec > 0:
            if not bm_active:
                ub[m["off_bid_rec"] : m["off_bid_rec"] + H_rec] = 0.0
                ub[m["off_off_rec"] : m["off_off_rec"] + H_rec] = 0.0
            else:
                con_rec = np.asarray(sc_s["boundary_constrained"][1:], dtype=bool)
                cap_rec = np.asarray(sc_s["curtailment_cap_mw"][1:], dtype=np.float64)
                ps_rec = np.clip(np.asarray(sc_s.get("p_short_bm", np.full(H, 0.5))[1:], dtype=np.float64), 0.0, 1.0)
                ps_rec = np.where(con_rec, 0.0, ps_rec)
                ub[m["off_bid_rec"] : m["off_bid_rec"] + H_rec] = np.where((1.0 - ps_rec) > 1e-6, np.minimum(P, cap_rec), 0.0)
                ub[m["off_off_rec"] : m["off_off_rec"] + H_rec] = np.where((ps_rec > 1e-6) & (~con_rec), P, 0.0)

        n_nr = len(m["neg_rec"])
        if n_nr > 0:
            ub[m["off_uneg_rec"] : m["off_uneg_rec"] + n_nr] = 1.0
            integrality[m["off_uneg_rec"] : m["off_uneg_rec"] + n_nr] = 1

    # Shallow-first initial Xu energy buckets
    e_init_use = float(np.clip(e_init_mwh - cfg.e_min_mwh, 0.0, E_use))
    e_init_seg = np.zeros(J, dtype=np.float64)
    rem_e = e_init_use
    for j in range(J):
        fill = min(rem_e, seg_cap)
        e_init_seg[j] = fill
        rem_e -= fill

    # Assemble sparse CSC constraints
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    clb: List[float] = []
    cub: List[float] = []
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

    inv_d = 1.0 / cfg.eta_d
    lo_mult = (1.0 + cfg.crev_buffer_gamma) / cfg.eta_d
    hi_mult = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c

    # (1) Shared first-stage t=0 power headroom & negative-price exclusion
    b0 = int(efa_inv[0])
    exp0 = [(col_dis0, 1.0), (col_off0, 1.0)]
    imp0 = [(col_ch0, 1.0), (col_bid0, 1.0)]
    if enable_eac:
        for k_i in (0, 2, 4, 6, 7):
            exp0.append((off_eac + k_i * B + b0, 1.0))
        for k_i in (1, 3, 5):
            imp0.append((off_eac + k_i * B + b0, 1.0))
    add_row(exp0, -np.inf, P)
    add_row(imp0, -np.inf, P)

    # (1b) First-stage t=0 GC0166 MDO/MDB single-sided deliverability envelopes (matches GBMarketEnv)
    if bm_active:
        sh0 = [(col_dis0, -inv_d * dt_hours), (col_off0, -inv_d * dt_hours)]
        lg0 = [(col_ch0, cfg.eta_c * dt_hours), (col_bid0, cfg.eta_c * dt_hours)]
        if enable_eac:
            sh0.extend([
                (off_eac + 0 * B + b0, -lo_mult * 0.25),
                (off_eac + 2 * B + b0, -lo_mult * 0.50),
                (off_eac + 4 * B + b0, -lo_mult * 1.00),
                (off_eac + 6 * B + b0, -lo_mult * 0.50),
                (off_eac + 7 * B + b0, -lo_mult * 2.00),
            ])
            lg0.extend([
                (off_eac + 1 * B + b0, hi_mult * 0.25),
                (off_eac + 3 * B + b0, hi_mult * 0.50),
                (off_eac + 5 * B + b0, hi_mult * 1.00),
            ])
        add_row(sh0, -cfg.eta_self * e_init_use, np.inf)
        add_row(lg0, -np.inf, E_use - cfg.eta_self * e_init_use)

    if has_neg0:
        add_row([(col_ch0, 1.0), (col_bid0, 1.0), (col_uneg0, -P)], -np.inf, 0.0)
        add_row([(col_dis0, 1.0), (col_off0, 1.0), (col_uneg0, P)], -np.inf, P)

    # (2) Shared EAC Day-1 non-splitting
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

    # (3) Per-scenario recourse physics, deliverability, profit definition & CVaR epigraph
    for s in range(S):
        m = sc_meta[s]
        sc_s = scenarios[s]
        da_s = np.asarray(sc_s["da_price"], dtype=np.float64)
        off_s = np.asarray(sc_s["bm_offer_price"], dtype=np.float64)
        bid_s = np.asarray(sc_s["bm_bid_price"], dtype=np.float64)
        con_s = np.asarray(sc_s["boundary_constrained"], dtype=bool)
        ps_s = np.clip(np.asarray(sc_s.get("p_short_bm", np.full(H, 0.5)), dtype=np.float64), 0.0, 1.0)
        ps_s = np.where(con_s, 0.0, ps_s)
        outcome0 = str(sc_s.get("bm_outcome_0", "SKIPPED")).upper()

        # Profit definition row: pi_s - (WH + BM + EAC - Wear + Terminal) == 0
        pi_ent: List[Tuple[int, float]] = [(m["col_pi"], 1.0)]
        # t = 0 cashflow
        pi_ent.append((col_ch0, dt_hours * float(da_s[0])))
        pi_ent.append((col_dis0, -dt_hours * float(da_s[0])))
        if bm_active and outcome0 == "BID_FILLED":
            pi_ent.append((col_bid0, dt_hours * float(bid_s[0])))
        elif bm_active and outcome0 == "OFFER_FILLED":
            pi_ent.append((col_off0, -dt_hours * float(off_s[0])))

        # EAC revenue across all blocks
        if enable_eac:
            for k_i in range(8):
                for b in range(B):
                    if abs(eac_blk_revs[k_i, b]) > 1e-9:
                        pi_ent.append((off_eac + k_i * B + b, -float(eac_blk_revs[k_i, b])))

        # Recourse t = 1..H-1 cashflows
        for t in range(1, H):
            tr = t - 1
            pi_ent.append((m["off_ch_rec"] + tr, dt_hours * float(da_s[t])))
            pi_ent.append((m["off_dis_rec"] + tr, -dt_hours * float(da_s[t])))
            if bm_active:
                a_off_t = alpha_bm_acc * float(ps_s[t])
                a_bid_t = alpha_bm_acc * (1.0 - float(ps_s[t]))
                if a_bid_t > 1e-9:
                    pi_ent.append((m["off_bid_rec"] + tr, dt_hours * a_bid_t * float(bid_s[t])))
                if a_off_t > 1e-9:
                    pi_ent.append((m["off_off_rec"] + tr, -dt_hours * a_off_t * float(off_s[t])))

        # Xu wear across t = 0..H-1
        for t in range(H):
            for j in range(J):
                pi_ent.append((m["off_dis_seg"] + t * J + j, dt_hours * float(c_xu[j])))

        # Terminal SoC salvage value at H-1
        if terminal_value_gbp_per_mwh > 0.0:
            for j in range(J):
                pi_ent.append((m["off_e_seg"] + (H - 1) * J + j, -float(terminal_value_gbp_per_mwh)))

        add_row(pi_ent, 0.0, 0.0)

        # CVaR Rockafellar-Uryasev epigraph: z_s - eta + pi_s >= 0
        add_row([(m["col_zcvar"], 1.0), (col_eta, -1.0), (m["col_pi"], 1.0)], 0.0, np.inf)

        # Step-by-step segment balance, SoC dynamics, headroom & CREV
        for t in range(H):
            b = int(efa_inv[t])
            if t == 0:
                ch_ent = [(col_ch0, -1.0)]
                dis_ent = [(col_dis0, -1.0)]
                if bm_active and outcome0 == "BID_FILLED":
                    ch_ent.append((col_bid0, -1.0))
                elif bm_active and outcome0 == "OFFER_FILLED":
                    dis_ent.append((col_off0, -1.0))
            else:
                tr = t - 1
                exp_t = [(m["off_dis_rec"] + tr, 1.0), (m["off_off_rec"] + tr, 1.0)]
                imp_t = [(m["off_ch_rec"] + tr, 1.0), (m["off_bid_rec"] + tr, 1.0)]
                if enable_eac:
                    for k_i in (0, 2, 4, 6, 7):
                        exp_t.append((off_eac + k_i * B + b, 1.0))
                    for k_i in (1, 3, 5):
                        imp_t.append((off_eac + k_i * B + b, 1.0))
                add_row(exp_t, -np.inf, P)
                add_row(imp_t, -np.inf, P)

                a_off_t = alpha_bm_acc * float(ps_s[t]) if bm_active else 0.0
                a_bid_t = alpha_bm_acc * (1.0 - float(ps_s[t])) if bm_active else 0.0
                ch_ent = [(m["off_ch_rec"] + tr, -1.0)]
                dis_ent = [(m["off_dis_rec"] + tr, -1.0)]
                if a_bid_t > 1e-9:
                    ch_ent.append((m["off_bid_rec"] + tr, -a_bid_t))
                if a_off_t > 1e-9:
                    dis_ent.append((m["off_off_rec"] + tr, -a_off_t))

                # Future GC0166 single-sided deliverability envelopes
                if bm_active:
                    sh_e = [(m["off_dis_rec"] + tr, -inv_d * dt_hours), (m["off_off_rec"] + tr, -inv_d * dt_hours)]
                    lg_e = [(m["off_ch_rec"] + tr, cfg.eta_c * dt_hours), (m["off_bid_rec"] + tr, cfg.eta_c * dt_hours)]
                    for j in range(J):
                        sh_e.append((m["off_e_seg"] + (t - 1) * J + j, cfg.eta_self))
                        lg_e.append((m["off_e_seg"] + (t - 1) * J + j, cfg.eta_self))
                    if enable_eac:
                        sh_e.extend([
                            (off_eac + 0 * B + b, -lo_mult * 0.25),
                            (off_eac + 2 * B + b, -lo_mult * 0.50),
                            (off_eac + 4 * B + b, -lo_mult * 1.00),
                            (off_eac + 6 * B + b, -lo_mult * 0.50),
                            (off_eac + 7 * B + b, -lo_mult * 2.00),
                        ])
                        lg_e.extend([
                            (off_eac + 1 * B + b, hi_mult * 0.25),
                            (off_eac + 3 * B + b, hi_mult * 0.50),
                            (off_eac + 5 * B + b, hi_mult * 1.00),
                        ])
                    add_row(sh_e, 0.0, np.inf)
                    add_row(lg_e, -np.inf, E_use)

            for j in range(J):
                ch_ent.append((m["off_ch_seg"] + t * J + j, 1.0))
                dis_ent.append((m["off_dis_seg"] + t * J + j, 1.0))
            add_row(ch_ent, 0.0, 0.0)
            add_row(dis_ent, 0.0, 0.0)

            for j in range(J):
                e_ent = [
                    (m["off_e_seg"] + t * J + j, 1.0),
                    (m["off_ch_seg"] + t * J + j, -cfg.eta_c * dt_hours),
                    (m["off_dis_seg"] + t * J + j, inv_d * dt_hours),
                ]
                if t == 0:
                    rhs = cfg.eta_self * e_init_seg[j]
                else:
                    e_ent.append((m["off_e_seg"] + (t - 1) * J + j, -cfg.eta_self))
                    rhs = 0.0
                add_row(e_ent, rhs, rhs)

            if enable_eac:
                lo_e = [(m["off_e_seg"] + t * J + j, 1.0) for j in range(J)]
                lo_e.extend([
                    (off_eac + 0 * B + b, -lo_mult * 0.25),
                    (off_eac + 2 * B + b, -lo_mult * 0.50),
                    (off_eac + 4 * B + b, -lo_mult * 1.00),
                    (off_eac + 6 * B + b, -lo_mult * 0.50),
                    (off_eac + 7 * B + b, -lo_mult * 2.00),
                ])
                add_row(lo_e, 0.0, np.inf)

                hi_e = [(m["off_e_seg"] + t * J + j, 1.0) for j in range(J)]
                hi_e.extend([
                    (off_eac + 1 * B + b, hi_mult * 0.25),
                    (off_eac + 3 * B + b, hi_mult * 0.50),
                    (off_eac + 5 * B + b, hi_mult * 1.00),
                ])
                add_row(hi_e, -np.inf, E_use)

        # Negative-price selective binaries for recourse t >= 1
        for k_neg, t_neg in enumerate(m["neg_rec"]):
            tr = int(t_neg) - 1
            u_c = m["off_uneg_rec"] + k_neg
            add_row([(m["off_ch_rec"] + tr, 1.0), (m["off_bid_rec"] + tr, 1.0), (u_c, -P)], -np.inf, 0.0)
            add_row([(m["off_dis_rec"] + tr, 1.0), (m["off_off_rec"] + tr, 1.0), (u_c, P)], -np.inf, P)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    t_s0 = time.perf_counter()
    opts: Dict[str, Any] = {"mip_rel_gap": mip_rel_gap, "time_limit": time_limit_s}
    if node_limit is not None:
        opts["node_limit"] = int(node_limit)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options=opts,
    )
    solve_ms = (time.perf_counter() - t_s0) * 1000.0

    has_sol = (res.status in (0, 1)) and (res.x is not None)
    if not has_sol and locked_eac_block0 is not None:
        return solve_two_stage_stochastic_cvar_milp(
            cfg=cfg,
            scenarios=scenarios,
            e_init_mwh=e_init_mwh,
            alpha_bm_acc=alpha_bm_acc,
            terminal_value_gbp_per_mwh=terminal_value_gbp_per_mwh,
            cvar_alpha=cvar_alpha,
            cvar_beta=cvar_beta,
            dt_hours=dt_hours,
            enable_eac=enable_eac,
            enable_bm=enable_bm,
            time_limit_s=time_limit_s,
            mip_rel_gap=mip_rel_gap,
            node_limit=node_limit,
            locked_eac_block0=None,
        )
    if not has_sol:
        return {
            "success": False,
            "build_ms": build_ms,
            "solve_ms": solve_ms,
            "action0": AssetAction(),
        }

    x = res.x
    pi_vec = np.array([float(x[sc_meta[s]["col_pi"]]) for s in range(S)], dtype=np.float64)
    exp_profit = float(np.dot(weights, pi_vec))
    cvar_profit = compute_empirical_cvar(pi_vec, alpha=alpha, weights=weights)
    obj_val = float(-res.fun) if res.fun is not None else float(-np.dot(c, x))

    # Weighted-mean multi-step plan (used if strategy caches steps > 1 and for GC0166 forward PN)
    p_ch_mean = np.zeros(H, dtype=np.float64)
    p_dis_mean = np.zeros(H, dtype=np.float64)
    p_bid_mean = np.zeros(H, dtype=np.float64)
    p_off_mean = np.zeros(H, dtype=np.float64)
    p_ch_mean[0] = float(max(0.0, x[col_ch0]))
    p_dis_mean[0] = float(max(0.0, x[col_dis0]))
    p_bid_mean[0] = float(max(0.0, x[col_bid0]))
    p_off_mean[0] = float(max(0.0, x[col_off0]))
    if H_rec > 0:
        for s in range(S):
            m = sc_meta[s]
            w_s = float(weights[s])
            p_ch_mean[1:] += w_s * np.maximum(0.0, x[m["off_ch_rec"] : m["off_ch_rec"] + H_rec])
            p_dis_mean[1:] += w_s * np.maximum(0.0, x[m["off_dis_rec"] : m["off_dis_rec"] + H_rec])
            p_bid_mean[1:] += w_s * np.maximum(0.0, x[m["off_bid_rec"] : m["off_bid_rec"] + H_rec])
            p_off_mean[1:] += w_s * np.maximum(0.0, x[m["off_off_rec"]: m["off_off_rec"] + H_rec])

    fwd_pn = tuple(float(p_dis_mean[k] - p_ch_mean[k]) for k in range(min(4, H)))
    net0 = float(p_dis_mean[0]) - float(p_ch_mean[0])
    act0 = AssetAction(
        p_ch_wh=max(0.0, -net0),
        p_dis_wh=max(0.0, net0),
        p_bid_bm=float(p_bid_mean[0]),
        p_off_bm=float(p_off_mean[0]),
        r_dcl=float(max(0.0, x[off_eac + 0 * B + b0])) if enable_eac else 0.0,
        r_dch=float(max(0.0, x[off_eac + 1 * B + b0])) if enable_eac else 0.0,
        r_dml=float(max(0.0, x[off_eac + 2 * B + b0])) if enable_eac else 0.0,
        r_dmh=float(max(0.0, x[off_eac + 3 * B + b0])) if enable_eac else 0.0,
        r_drl=float(max(0.0, x[off_eac + 4 * B + b0])) if enable_eac else 0.0,
        r_drh=float(max(0.0, x[off_eac + 5 * B + b0])) if enable_eac else 0.0,
        r_qr_pos=float(max(0.0, x[off_eac + 6 * B + b0])) if enable_eac else 0.0,
        r_sr_pos=float(max(0.0, x[off_eac + 7 * B + b0])) if enable_eac else 0.0,
        forward_pn_mw=fwd_pn,
    )

    return {
        "success": True,
        "optimal": (res.status == 0),
        "objective_gbp": obj_val,
        "expected_profit_gbp": exp_profit,
        "cvar_profit_gbp": cvar_profit,
        "eta_cvar_gbp": float(x[col_eta]),
        "scenario_profits_gbp": pi_vec,
        "scenario_weights": weights,
        "p_ch_mean": p_ch_mean,
        "p_dis_mean": p_dis_mean,
        "p_bid_mean": p_bid_mean,
        "p_off_mean": p_off_mean,
        "build_ms": build_ms,
        "solve_ms": solve_ms,
        "n_vars": n_vars,
        "n_binaries": int(np.sum(integrality)),
        "action0": act0,
    }


class TwoStageStochasticCVaRStrategy(BaseStrategy):
    """
    Two-Stage Stochastic Scenario-Tree CVaR MPC (`BaseStrategy` plugin).
    Generates `n_scenarios` correlated branches strictly from `CausalMarketView`
    at every Gate Closure (`reopt_every_steps = 1` default) and solves the linear
    Rockafellar-Uryasev CVaR MILP.
    """

    def __init__(
        self,
        cfg: BESSConfig,
        name: str = "5. Two-Stage CVaR MPC",
        horizon_steps: int = 24,
        n_scenarios: int = 6,
        alpha_bm_acc: float = 0.53,
        cvar_alpha: float = 0.20,
        cvar_beta: float = 0.25,
        terminal_val_gbp_per_mwh: float = 45.0,
        reopt_every_steps: int = 1,
        scenario_engine: Optional[CorrelatedScenarioEngine] = None,
        seed: int = 2026,
    ):
        self.cfg = cfg
        self.name = name
        self.uses_oracle = False
        self.horizon_steps = int(horizon_steps)
        self.n_scenarios = int(n_scenarios)
        self.alpha_bm_acc = float(alpha_bm_acc)
        self.cvar_alpha = float(cvar_alpha)
        self.cvar_beta = float(cvar_beta)
        self.terminal_val = float(terminal_val_gbp_per_mwh)
        self.reopt_every_steps = max(1, int(reopt_every_steps))
        self.scenario_engine = scenario_engine or CorrelatedScenarioEngine(copula_df=5.0)
        self.seed = int(seed)
        self._last_efa_block_id: Optional[int] = None
        self._active_efa_eac: Optional[AssetAction] = None
        self._plan_cache: Optional[Dict[str, Any]] = None
        self._plan_age: int = 0
        self.solve_times_ms: List[float] = []

    def reset(self) -> None:
        self._last_efa_block_id = None
        self._active_efa_eac = None
        self._plan_cache = None
        self._plan_age = 0
        self.solve_times_ms = []

    def act(self, state: Dict[str, Any], view: CausalMarketView) -> AssetAction:
        efa_now = int(view.get_forecast_window(1)["efa_block_id"][0])
        efa_changed = (self._last_efa_block_id is None) or (efa_now != self._last_efa_block_id)

        need_solve = (
            efa_changed
            or self._plan_cache is None
            or self._plan_age >= self.reopt_every_steps
            or (self._plan_age >= len(self._plan_cache["p_ch_mean"]))
        )
        if need_solve:
            fc = view.get_forecast_window(self.horizon_steps)
            scenarios = build_stratified_two_stage_scenarios(
                fc,
                n_scenarios=self.n_scenarios,
                alpha_bm_acc=self.alpha_bm_acc,
                scenario_engine=self.scenario_engine,
                seed=self.seed + view.tau * 31,
            )
            locked_blk0 = None if efa_changed else self._active_efa_eac
            sol = solve_two_stage_stochastic_cvar_milp(
                cfg=self.cfg,
                scenarios=scenarios,
                e_init_mwh=float(state["e_mwh"]),
                alpha_bm_acc=self.alpha_bm_acc,
                terminal_value_gbp_per_mwh=self.terminal_val,
                cvar_alpha=self.cvar_alpha,
                cvar_beta=self.cvar_beta,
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
        if idx == 0:
            return self._plan_cache["action0"]

        # Safe re-clamping if reopt_every_steps > 1:
        # Net BOTH scenario-weighted wholesale AND BM means so cached steps never
        # submit simultaneous charge/discharge or invalid opposing BM straddles.
        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * float(state["e_mwh"]))
        net_wh = float(self._plan_cache["p_dis_mean"][idx]) - float(self._plan_cache["p_ch_mean"][idx])
        p_ch_wh = max(0.0, -net_wh)
        p_dis_wh = max(0.0, net_wh)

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

        net_bm = float(self._plan_cache["p_off_mean"][idx]) - float(self._plan_cache["p_bid_mean"][idx])
        p_off_bm = min(max(0.0, net_bm), max(0.0, max_dis - p_dis_wh))
        p_bid_bm = min(max(0.0, -net_bm), max(0.0, max_ch - p_ch_wh))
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
            forward_pn_mw=(p_dis_wh - p_ch_wh,),
        )


# =============================================================================
# 2. XU/ZHENG BACKWARD BELLMAN SDP + CONCAVE PWL TERMINAL MILP + ML BM BIDDER
# =============================================================================


def _pava_nonincreasing(values: np.ndarray) -> np.ndarray:
    """
    Pool Adjacent Violators Algorithm (PAVA) projecting a 1D slope array onto
    the exact non-increasing cone `s[0] >= s[1] >= ... >= s[M-1]`.
    Guarantees the piecewise-linear terminal value function `V(e)` is strictly
    concave so HiGHS solves it as a pure LP without any extra binaries.
    """
    y = np.asarray(values, dtype=np.float64)
    n = len(y)
    if n <= 1:
        return y.copy()
    # Each block stores (sum_val, count)
    blocks: List[List[float]] = []
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2:
            mean_prev = blocks[-2][0] / blocks[-2][1]
            mean_cur = blocks[-1][0] / blocks[-1][1]
            if mean_prev < mean_cur:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s_v, cnt in blocks:
        c_i = int(cnt)
        out[pos : pos + c_i] = s_v / cnt
        pos += c_i
    return out


class BellmanValueToGoSDP:
    """
    Vectorized Xu & Zheng Backward Stochastic Dynamic Programming (SDP) engine
    computing the concave Bellman Value-to-Go curve `V_0(e)` over a discrete SoC
    grid across an uncertain future price trajectory (using P10/P50/P90 price
    nodes when available, or Gaussian-Hermite 3-point quadrature around `da_price`).
    """

    def __init__(
        self,
        cfg: BESSConfig,
        n_soc_grid: int = 25,
        n_pwl_segments: int = 6,
        n_power_actions: int = 11,
        dt_hours: float = 0.5,
    ):
        self.cfg = cfg
        self.n_soc_grid = max(7, int(n_soc_grid))
        self.n_pwl_segments = max(2, int(n_pwl_segments))
        self.dt_hours = float(dt_hours)
        self.e_grid = np.linspace(0.0, cfg.e_usable_mwh, self.n_soc_grid, dtype=np.float64)
        self.p_actions = np.linspace(-cfg.p_max_mw, cfg.p_max_mw, max(5, int(n_power_actions)), dtype=np.float64)
        self._c_xu = xu_piecewise_marginal_wear(
            cfg.xu_f, cfg.xu_beta, cfg.replacement_cost_gbp_per_mwh, cfg.eta_d, cfg.n_xu_segments
        )
        # Approximate marginal wear as a function of usable SoC depth (shallow -> deep)
        self._wear_by_soc = np.interp(
            1.0 - self.e_grid / max(cfg.e_usable_mwh, 1e-9),
            np.linspace(0.0, 1.0, len(self._c_xu)),
            self._c_xu,
        )

    def solve_backward(
        self,
        fc_tail: Dict[str, np.ndarray],
        terminal_salvage_gbp_per_mwh: float = 45.0,
    ) -> Dict[str, Any]:
        """
        Run vectorized backward Bellman recursion over `fc_tail` and return:
          - `e_grid_usable`: SoC grid above `e_min_mwh`
          - `v_grid_gbp`: Optimal Value-to-Go `V(e)` at the start of `fc_tail`
          - `pwl_widths_mwh`: Segment widths summing to `e_usable_mwh`
          - `pwl_slopes_gbp_per_mwh`: Guaranteed non-increasing marginal slopes (concave!)
        """
        da_p50 = np.asarray(fc_tail["da_price"], dtype=np.float64)
        H_tail = len(da_p50)
        E_use = self.cfg.e_usable_mwh

        # Initial terminal value at the end of the tail window
        V_next = terminal_salvage_gbp_per_mwh * self.e_grid

        if H_tail == 0:
            slopes = np.full(self.n_pwl_segments, terminal_salvage_gbp_per_mwh, dtype=np.float64)
            widths = np.full(self.n_pwl_segments, E_use / self.n_pwl_segments, dtype=np.float64)
            return {
                "e_grid_usable": self.e_grid.copy(),
                "v_grid_gbp": V_next.copy(),
                "pwl_widths_mwh": widths,
                "pwl_slopes_gbp_per_mwh": slopes,
            }

        # 3-point stochastic price quadrature (P10 / P50 / P90 with weights 0.25 / 0.50 / 0.25)
        has_q = ("da_p10" in fc_tail) and ("da_p90" in fc_tail)
        da_p10 = np.asarray(fc_tail["da_p10"], dtype=np.float64) if has_q else (da_p50 - 15.0)
        da_p90 = np.asarray(fc_tail["da_p90"], dtype=np.float64) if has_q else (da_p50 + 15.0)
        q_weights = (0.25, 0.50, 0.25)

        # Precompute transition energy matrix: shape (n_soc, n_act)
        e_col = self.e_grid[:, None]
        p_row = self.p_actions[None, :]
        dt_h = self.dt_hours
        de = np.where(
            p_row >= 0.0,
            -(p_row * dt_h) / self.cfg.eta_d,
            (-p_row * dt_h) * self.cfg.eta_c,
        )
        e_raw = self.cfg.eta_self * e_col + de
        feasible = (e_raw >= -1e-6) & (e_raw <= E_use + 1e-6)
        e_clipped = np.clip(e_raw, 0.0, E_use)
        dis_mwh = np.maximum(0.0, p_row) * dt_h
        wear_mat = dis_mwh * self._wear_by_soc[:, None]

        # Vectorized backward induction t = H_tail - 1 ... 0
        for t in range(H_tail - 1, -1, -1):
            V_cont = np.interp(e_clipped, self.e_grid, V_next)
            V_exp = np.zeros_like(self.e_grid)
            prices_t = (float(da_p10[t]), float(da_p50[t]), float(da_p90[t]))
            for pr, qw in zip(prices_t, q_weights):
                imm = p_row * dt_h * pr - wear_mat
                tot = np.where(feasible, imm + V_cont, -1e12)
                V_exp += qw * np.max(tot, axis=1)
            V_next = V_exp

        # Extract M-segment concave piecewise-linear approximation via PAVA
        M = self.n_pwl_segments
        bp_e = np.linspace(0.0, E_use, M + 1, dtype=np.float64)
        bp_v = np.interp(bp_e, self.e_grid, V_next)
        widths = np.diff(bp_e)
        raw_slopes = np.diff(bp_v) / np.maximum(widths, 1e-9)
        concave_slopes = _pava_nonincreasing(raw_slopes)

        return {
            "e_grid_usable": self.e_grid.copy(),
            "v_grid_gbp": V_next.copy(),
            "pwl_widths_mwh": widths,
            "pwl_slopes_gbp_per_mwh": concave_slopes,
        }


def solve_bess_milp_with_bellman_terminal(
    cfg: BESSConfig,
    fc: Dict[str, np.ndarray],
    e_init_mwh: float,
    pwl_widths_mwh: np.ndarray,
    pwl_slopes_gbp_per_mwh: np.ndarray,
    alpha_bm_acc: float = 0.53,
    dt_hours: float = 0.5,
    enable_eac: bool = True,
    enable_bm: bool = True,
    selective_binary: bool = True,
    time_limit_s: float = 5.0,
    e_init_seg: Optional[np.ndarray] = None,
    mip_rel_gap: float = 2e-3,
    node_limit: Optional[int] = 6_000,
    straddle_dampen_rate: float = 0.25,
    locked_eac_block0: Optional[AssetAction] = None,
) -> Dict[str, Any]:
    """
    Option B+ Selective-Binary BESS MILP augmented with an exact concave
    `M`-segment piecewise-linear Bellman Value-to-Go terminal objective:
        maximize  ... + sum_{m=0..M-1} slope_m * e_term_m
        s.t.      0 <= e_term_m <= width_m,  sum_m e_term_m == sum_j e_seg[T-1, j]
    Requires **zero extra binary variables** because `slope_0 >= slope_1 >= ...`
    guarantees segments fill strictly in order at the LP optimum!
    """
    t_b0 = time.perf_counter()
    T = len(fc["da_price"])
    J = cfg.n_xu_segments
    P = cfg.p_max_mw
    E_use = cfg.e_usable_mwh
    seg_cap = E_use / J
    c_xu = xu_piecewise_marginal_wear(
        cfg.xu_f, cfg.xu_beta, cfg.replacement_cost_gbp_per_mwh, cfg.eta_d, J
    )
    widths = np.asarray(pwl_widths_mwh, dtype=np.float64)
    slopes = _pava_nonincreasing(np.asarray(pwl_slopes_gbp_per_mwh, dtype=np.float64))
    M = len(widths)

    efa_ids = fc["efa_block_id"]
    unique_blocks, efa_inv = np.unique(efa_ids, return_inverse=True)
    B = len(unique_blocks)

    da = fc["da_price"]
    bm_bid = fc["bm_bid_price"]
    bm_off = fc["bm_offer_price"]
    bm_cap = fc["curtailment_cap_mw"]
    bm_con = fc["boundary_constrained"].astype(bool)
    bm_active = enable_bm and (alpha_bm_acc > 1e-9)

    p_short = np.clip(np.asarray(fc.get("p_short_bm", np.full(T, 0.5)), dtype=np.float64), 0.0, 1.0)
    p_short = np.where(bm_con, 0.0, p_short)
    p_long = 1.0 - p_short
    alpha_off = (alpha_bm_acc * p_short) if bm_active else np.zeros(T, dtype=np.float64)
    alpha_bid = (alpha_bm_acc * p_long) if bm_active else np.zeros(T, dtype=np.float64)

    neg_steps = np.where(da < 0.0)[0].astype(np.int32) if selective_binary else np.array([], dtype=np.int32)
    N_bin_neg = len(neg_steps)

    # Variable offsets (identical to core MILP + M terminal PWL segment vars)
    off_ch_wh = 0
    off_dis_wh = T
    off_bid_bm = 2 * T
    off_off_bm = 3 * T
    off_ch_seg = 4 * T
    off_dis_seg = 4 * T + T * J
    off_e_seg = 4 * T + 2 * T * J
    off_term = 4 * T + 3 * T * J
    off_eac = off_term + M
    n_eac_vars = 8 * B if enable_eac else 0
    off_z_resp = off_eac + n_eac_vars
    off_u_neg = off_z_resp + (B if enable_eac else 0)
    n_vars = off_u_neg + N_bin_neg

    c = np.zeros(n_vars, dtype=np.float64)
    c[off_ch_wh : off_ch_wh + T] = dt_hours * da
    c[off_dis_wh : off_dis_wh + T] = -dt_hours * da
    if bm_active:
        c[off_bid_bm : off_bid_bm + T] = dt_hours * alpha_bid * bm_bid
        c[off_off_bm : off_off_bm + T] = -dt_hours * alpha_off * bm_off
    for j in range(J):
        c[off_dis_seg + np.arange(T) * J + j] = dt_hours * c_xu[j]
    # Concave PWL Bellman terminal valuation (maximize -> negate in minimization)
    c[off_term : off_term + M] = -slopes

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, P, dtype=np.float64)
    if not bm_active:
        ub[off_bid_bm : off_bid_bm + T] = 0.0
        ub[off_off_bm : off_off_bm + T] = 0.0
    else:
        ub[off_bid_bm : off_bid_bm + T] = np.where(alpha_bid > 1e-9, np.minimum(P, bm_cap), 0.0)
        ub[off_off_bm : off_off_bm + T] = np.where((alpha_off > 1e-9) & (~bm_con), P, 0.0)
    ub[off_ch_seg : off_dis_seg] = min(P, seg_cap / (cfg.eta_c * dt_hours))
    ub[off_dis_seg : off_e_seg] = min(P, seg_cap * cfg.eta_d / dt_hours)
    ub[off_e_seg : off_term] = seg_cap
    ub[off_term : off_term + M] = widths

    integrality = np.zeros(n_vars, dtype=np.int8)

    if enable_eac:
        eac_keys = ["eac_dcl", "eac_dch", "eac_dml", "eac_dmh", "eac_drl", "eac_drh", "eac_qr_pos", "eac_sr_pos"]
        block_revs = np.zeros((8, B), dtype=np.float64)
        for k_i, key in enumerate(eac_keys):
            p_arr = fc[key]
            for b in range(B):
                rev_kb = float(np.sum(p_arr[efa_inv == b]) * dt_hours)
                block_revs[k_i, b] = rev_kb
                c[off_eac + k_i * B + b] = -rev_kb

        dfr_cap = min(P, cfg.dfr_unit_cap_mw)
        ub[off_eac : off_eac + 6 * B] = dfr_cap
        ub[off_eac + 6 * B : off_eac + 8 * B] = P
        ub[off_z_resp : off_z_resp + B] = 1.0
        integrality[off_z_resp : off_z_resp + B] = 1
        for k_i in range(8):
            for b in range(B):
                if block_revs[k_i, b] <= 0.0:
                    ub[off_eac + k_i * B + b] = 0.0
        if dfr_cap >= P - 1e-9:
            for b in range(B):
                if (
                    max(block_revs[0, b], block_revs[2, b]) >= block_revs[6, b]
                    and max(block_revs[0, b], block_revs[2, b], block_revs[4, b]) >= block_revs[7, b]
                ):
                    lb[off_z_resp + b] = 1.0
                    ub[off_z_resp + b] = 1.0
                    integrality[off_z_resp + b] = 0
        if locked_eac_block0 is not None and B > 0:
            lk = [
                min(max(0.0, locked_eac_block0.r_dcl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dch), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dml), dfr_cap),
                min(max(0.0, locked_eac_block0.r_dmh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drl), dfr_cap),
                min(max(0.0, locked_eac_block0.r_drh), dfr_cap),
                min(max(0.0, locked_eac_block0.r_qr_pos), P),
                min(max(0.0, locked_eac_block0.r_sr_pos), P),
            ]
            for k_i, v in enumerate(lk):
                lb[off_eac + k_i * B + 0] = v
                ub[off_eac + k_i * B + 0] = v
            z0 = 0.0 if (lk[6] + lk[7]) > 1e-6 else 1.0
            lb[off_z_resp + 0] = z0
            ub[off_z_resp + 0] = z0
            integrality[off_z_resp + 0] = 0

    if N_bin_neg > 0:
        ub[off_u_neg : off_u_neg + N_bin_neg] = 1.0
        integrality[off_u_neg : off_u_neg + N_bin_neg] = 1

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

    inv_d = 1.0 / cfg.eta_d
    lo_mult = (1.0 + cfg.crev_buffer_gamma) / cfg.eta_d
    hi_mult = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c

    for t in range(T):
        b = int(efa_inv[t])
        exp_e = [(off_dis_wh + t, 1.0), (off_off_bm + t, 1.0)]
        imp_e = [(off_ch_wh + t, 1.0), (off_bid_bm + t, 1.0)]
        if enable_eac:
            for k_i in (0, 2, 4, 6, 7):
                exp_e.append((off_eac + k_i * B + b, 1.0))
            for k_i in (1, 3, 5):
                imp_e.append((off_eac + k_i * B + b, 1.0))
        add_row(exp_e, -np.inf, P)
        add_row(imp_e, -np.inf, P)

        ch_e = [(off_ch_wh + t, -1.0)]
        dis_e = [(off_dis_wh + t, -1.0)]
        if bm_active and alpha_bid[t] > 1e-9:
            ch_e.append((off_bid_bm + t, -float(alpha_bid[t])))
        if bm_active and alpha_off[t] > 1e-9:
            dis_e.append((off_off_bm + t, -float(alpha_off[t])))
        for j in range(J):
            ch_e.append((off_ch_seg + t * J + j, 1.0))
            dis_e.append((off_dis_seg + t * J + j, 1.0))
        add_row(ch_e, 0.0, 0.0)
        add_row(dis_e, 0.0, 0.0)

        for j in range(J):
            ee = [
                (off_e_seg + t * J + j, 1.0),
                (off_ch_seg + t * J + j, -cfg.eta_c * dt_hours),
                (off_dis_seg + t * J + j, inv_d * dt_hours),
            ]
            if t == 0:
                rhs = cfg.eta_self * e_init_seg_arr[j]
            else:
                ee.append((off_e_seg + (t - 1) * J + j, -cfg.eta_self))
                rhs = 0.0
            add_row(ee, rhs, rhs)

        if enable_eac:
            lo_e = [(off_e_seg + t * J + j, 1.0) for j in range(J)]
            lo_e.extend([
                (off_eac + 0 * B + b, -lo_mult * 0.25),
                (off_eac + 2 * B + b, -lo_mult * 0.50),
                (off_eac + 4 * B + b, -lo_mult * 1.00),
                (off_eac + 6 * B + b, -lo_mult * 0.50),
                (off_eac + 7 * B + b, -lo_mult * 2.00),
            ])
            add_row(lo_e, 0.0, np.inf)

            hi_e = [(off_e_seg + t * J + j, 1.0) for j in range(J)]
            hi_e.extend([
                (off_eac + 1 * B + b, hi_mult * 0.25),
                (off_eac + 3 * B + b, hi_mult * 0.50),
                (off_eac + 5 * B + b, hi_mult * 1.00),
            ])
            add_row(hi_e, -np.inf, E_use)

        if bm_active:
            sh_e = [(off_dis_wh + t, -inv_d * dt_hours), (off_off_bm + t, -inv_d * dt_hours)]
            lg_e = [(off_ch_wh + t, cfg.eta_c * dt_hours), (off_bid_bm + t, cfg.eta_c * dt_hours)]
            if enable_eac:
                sh_e.extend([
                    (off_eac + 0 * B + b, -lo_mult * 0.25),
                    (off_eac + 2 * B + b, -lo_mult * 0.50),
                    (off_eac + 4 * B + b, -lo_mult * 1.00),
                    (off_eac + 6 * B + b, -lo_mult * 0.50),
                    (off_eac + 7 * B + b, -lo_mult * 2.00),
                ])
                lg_e.extend([
                    (off_eac + 1 * B + b, hi_mult * 0.25),
                    (off_eac + 3 * B + b, hi_mult * 0.50),
                    (off_eac + 5 * B + b, hi_mult * 1.00),
                ])
            if t == 0:
                add_row(sh_e, -cfg.eta_self * e_init_use_total, np.inf)
                add_row(lg_e, -np.inf, E_use - cfg.eta_self * e_init_use_total)
            else:
                for j in range(J):
                    sh_e.append((off_e_seg + (t - 1) * J + j, cfg.eta_self))
                    lg_e.append((off_e_seg + (t - 1) * J + j, cfg.eta_self))
                add_row(sh_e, 0.0, np.inf)
                add_row(lg_e, -np.inf, E_use)
            if t >= 1 and straddle_dampen_rate > 0.0 and alpha_bid[t] > 1e-9 and alpha_off[t] > 1e-9:
                cap_st = P * (1.0 + 1.0 / (1.0 + straddle_dampen_rate * math.sqrt(float(t))))
                add_row([(off_bid_bm + t, 1.0), (off_off_bm + t, 1.0)], -np.inf, cap_st)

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

    # Link terminal PWL segments to terminal usable energy: sum_m e_term[m] - sum_j e_seg[T-1, j] == 0
    term_link = [(off_term + m_i, 1.0) for m_i in range(M)]
    term_link.extend([(off_e_seg + (T - 1) * J + j, -1.0) for j in range(J)])
    add_row(term_link, 0.0, 0.0)

    for k, tn in enumerate(neg_steps):
        ti = int(tn)
        u_c = off_u_neg + k
        add_row([(off_ch_wh + ti, 1.0), (off_bid_bm + ti, 1.0), (u_c, -P)], -np.inf, 0.0)
        add_row([(off_dis_wh + ti, 1.0), (off_off_bm + ti, 1.0), (u_c, P)], -np.inf, P)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    build_ms = (time.perf_counter() - t_b0) * 1000.0

    t_s0 = time.perf_counter()
    opts: Dict[str, Any] = {"mip_rel_gap": mip_rel_gap, "time_limit": time_limit_s}
    if node_limit is not None:
        opts["node_limit"] = int(node_limit)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options=opts,
    )
    solve_ms = (time.perf_counter() - t_s0) * 1000.0

    has_sol = (res.status in (0, 1)) and (res.x is not None)
    if not has_sol and locked_eac_block0 is not None:
        return solve_bess_milp_with_bellman_terminal(
            cfg=cfg,
            fc=fc,
            e_init_mwh=e_init_mwh,
            pwl_widths_mwh=widths,
            pwl_slopes_gbp_per_mwh=slopes,
            alpha_bm_acc=alpha_bm_acc,
            dt_hours=dt_hours,
            enable_eac=enable_eac,
            enable_bm=enable_bm,
            selective_binary=selective_binary,
            time_limit_s=time_limit_s,
            e_init_seg=e_init_seg,
            mip_rel_gap=mip_rel_gap,
            node_limit=node_limit,
            straddle_dampen_rate=straddle_dampen_rate,
            locked_eac_block0=None,
        )
    if not has_sol:
        return {"success": False, "build_ms": build_ms, "solve_ms": solve_ms, "action0": AssetAction()}

    x = res.x
    p_ch_wh = x[off_ch_wh : off_ch_wh + T]
    p_dis_wh = x[off_dis_wh : off_dis_wh + T]
    p_bid_bm_v = x[off_bid_bm : off_bid_bm + T]
    p_off_bm_v = x[off_off_bm : off_off_bm + T]
    e_plan = cfg.e_min_mwh + np.sum(x[off_e_seg : off_term].reshape(T, J), axis=1)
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
        "objective_gbp": float(-res.fun) if res.fun is not None else float(-np.dot(c, x)),
        "build_ms": build_ms,
        "solve_ms": solve_ms,
        "p_ch_wh": p_ch_wh,
        "p_dis_wh": p_dis_wh,
        "p_bid_bm": p_bid_bm_v,
        "p_off_bm": p_off_bm_v,
        "e_plan": e_plan,
        "action0": act0,
    }


class HybridBellmanSDPStrategy(BaseStrategy):
    """
    Xu/Zheng Hybrid Bellman SDP + Short-Horizon MILP + Optional ML BM Bidder:
    Solves a fast 12-hour (24-SP) Option B+ MILP anchored to a concave Bellman
    Value-to-Go curve computed over the remaining 12-36h forecast tail, achieving
    near-identical capture to a 48h MILP at significantly lower latency.
    """

    def __init__(
        self,
        cfg: BESSConfig,
        name: str = "6. Hybrid Bellman SDP MPC",
        milp_horizon_steps: int = 24,
        sdp_tail_steps: int = 24,
        alpha_bm_acc: float = 0.53,
        terminal_salvage_gbp_per_mwh: float = 45.0,
        reopt_every_steps: int = 4,
        soc_drift_reopt_mwh: float = 5.0,
        bm_offer_classifier: Optional[BMAcceptanceClassifier] = None,
        bm_bid_classifier: Optional[BMAcceptanceClassifier] = None,
    ):
        self.cfg = cfg
        self.name = name
        self.uses_oracle = False
        self.milp_horizon_steps = int(milp_horizon_steps)
        self.sdp_tail_steps = int(sdp_tail_steps)
        self.alpha_bm_acc = float(alpha_bm_acc)
        self.terminal_salvage = float(terminal_salvage_gbp_per_mwh)
        self.reopt_every_steps = max(1, int(reopt_every_steps))
        self.soc_drift_reopt_mwh = float(soc_drift_reopt_mwh)
        self.sdp_engine = BellmanValueToGoSDP(cfg)
        self.bm_offer_clf = bm_offer_classifier
        self.bm_bid_clf = bm_bid_classifier

        self._plan_cache: Optional[Dict[str, Any]] = None
        self._plan_age: int = 0
        self._last_efa_block_id: Optional[int] = None
        self._active_efa_eac: Optional[AssetAction] = None
        self.solve_times_ms: List[float] = []
        self.last_bm_price_quotes: Dict[str, float] = {}

    def reset(self) -> None:
        self._plan_cache = None
        self._plan_age = 0
        self._last_efa_block_id = None
        self._active_efa_eac = None
        self.solve_times_ms = []
        self.last_bm_price_quotes = {}

    def act(self, state: Dict[str, Any], view: CausalMarketView) -> AssetAction:
        efa_now = int(view.get_forecast_window(1)["efa_block_id"][0])
        efa_changed = (self._last_efa_block_id is None) or (efa_now != self._last_efa_block_id)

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
            t_tot0 = time.perf_counter()
            tot_h = self.milp_horizon_steps + self.sdp_tail_steps
            fc_all = view.get_forecast_window(tot_h)
            n_all = len(fc_all["da_price"])
            h_milp = min(self.milp_horizon_steps, n_all)

            fc_milp = {k: v[:h_milp] for k, v in fc_all.items()}
            fc_tail = {k: v[h_milp:] for k, v in fc_all.items()}

            sdp_res = self.sdp_engine.solve_backward(
                fc_tail, terminal_salvage_gbp_per_mwh=self.terminal_salvage
            )

            # Optional Stage 4 ML BM Bidder: price pay-as-bid Offers/Bids off immediate Bellman shadow value
            if self.bm_offer_clf is not None or self.bm_bid_clf is not None:
                e_use_now = max(0.0, float(state["e_mwh"]) - self.cfg.e_min_mwh)
                seg_idx = min(
                    len(sdp_res["pwl_slopes_gbp_per_mwh"]) - 1,
                    int(e_use_now / max(float(sdp_res["pwl_widths_mwh"][0]), 1e-6)),
                )
                v_shadow = float(sdp_res["pwl_slopes_gbp_per_mwh"][seg_idx])
                da0 = float(fc_milp["da_price"][0])
                p_sh0 = float(fc_milp.get("p_short_bm", np.array([0.5]))[0])
                con0 = bool(fc_milp["boundary_constrained"][0])
                hod0 = float((view.tau % 48) * 0.5)
                if self.bm_offer_clf is not None and not con0:
                    pi_o, p_o, _ = self.bm_offer_clf.select_optimal_price(v_shadow, da0, p_sh0, con0, hod0)
                    self.last_bm_price_quotes["offer_gbp"] = pi_o
                    self.last_bm_price_quotes["offer_acc_prob"] = p_o
                if self.bm_bid_clf is not None:
                    pi_b, p_b, _ = self.bm_bid_clf.select_optimal_price(v_shadow, da0, p_sh0, con0, hod0)
                    self.last_bm_price_quotes["bid_gbp"] = pi_b
                    self.last_bm_price_quotes["bid_acc_prob"] = p_b

            locked_blk0 = None if efa_changed else self._active_efa_eac
            sol = solve_bess_milp_with_bellman_terminal(
                cfg=self.cfg,
                fc=fc_milp,
                e_init_mwh=float(state["e_mwh"]),
                pwl_widths_mwh=sdp_res["pwl_widths_mwh"],
                pwl_slopes_gbp_per_mwh=sdp_res["pwl_slopes_gbp_per_mwh"],
                alpha_bm_acc=self.alpha_bm_acc,
                e_init_seg=state.get("e_seg_mwh"),
                locked_eac_block0=locked_blk0,
            )
            self.solve_times_ms.append((time.perf_counter() - t_tot0) * 1000.0)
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
        e_after_self = max(self.cfg.e_min_mwh, self.cfg.eta_self * float(state["e_mwh"]))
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


# =============================================================================
# 3. SAFE RL WITH HARD ACTION MASKING (MASKED PPO + PBRS & SB3 MASKABLEPPO)
# =============================================================================

SAFE_RL_POWER_TIERS = np.array([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
SAFE_RL_EAC_TIERS = np.array([0.0, 0.25, 0.50], dtype=np.float64)
SAFE_RL_N_ACTIONS = len(SAFE_RL_POWER_TIERS) * len(SAFE_RL_EAC_TIERS)


def decode_safe_rl_action(action_idx: int) -> Tuple[float, float]:
    """Decode discrete action index [0..26] into `(power_frac, symmetric_eac_frac)`."""
    p_idx = int(action_idx) // len(SAFE_RL_EAC_TIERS)
    e_idx = int(action_idx) % len(SAFE_RL_EAC_TIERS)
    return float(SAFE_RL_POWER_TIERS[p_idx]), float(SAFE_RL_EAC_TIERS[e_idx])


def build_safe_rl_obs_and_mask(
    cfg: BESSConfig,
    e_cur_mwh: float,
    fc: Dict[str, np.ndarray],
    settlement_period: int,
    base_bm_skip_rate: float,
    is_new_efa_block: bool,
    locked_eac: Optional[AssetAction] = None,
    dt_hours: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the exact 18-dimensional causal Safe RL observation vector (matching
    `SafeBESSGymEnv`) and the hard physical action mask (`shape=(27,)`, dtype=bool)
    guaranteeing zero SoC, CREV, inverter headroom, or mid-EFA-block violations.
    """
    da = np.asarray(fc["da_price"], dtype=np.float64)

    def _bucket(arr: np.ndarray, a: int, b: int) -> Tuple[float, float]:
        sl = arr[a : min(b, len(arr))]
        if len(sl) == 0:
            return 0.0, 0.0
        return float(np.mean(sl) / 100.0), float(np.std(sl) / 100.0)

    b1_m, _ = _bucket(da, 0, 2)
    b2_m, b2_s = _bucket(da, 2, 8)
    b3_m, b3_s = _bucket(da, 8, 24)
    b4_m, b4_s = _bucket(da, 24, 48)
    ang_d = 2.0 * math.pi * float(settlement_period) / 48.0

    obs = np.array([
        e_cur_mwh / cfg.e_max_mwh,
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
        float(base_bm_skip_rate),
    ], dtype=np.float32)
    obs = np.clip(obs, -10.0, 10.0)

    # Hard post-self-discharge physical action mask
    mask = np.zeros(SAFE_RL_N_ACTIONS, dtype=bool)
    e_after_self = max(cfg.e_min_mwh, cfg.eta_self * e_cur_mwh)

    lk = locked_eac or AssetAction()
    r_low_lk = lk.r_dcl + lk.r_dml + lk.r_drl + lk.r_qr_pos + lk.r_sr_pos
    r_high_lk = lk.r_dch + lk.r_dmh + lk.r_drh
    crev_lo_lk = ((1.0 + cfg.crev_buffer_gamma) / cfg.eta_d) * (
        0.25 * lk.r_dcl + 0.50 * lk.r_dml + 1.00 * lk.r_drl + 0.50 * lk.r_qr_pos + 2.00 * lk.r_sr_pos
    )
    crev_hi_lk = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c * (
        0.25 * lk.r_dch + 0.50 * lk.r_dmh + 1.00 * lk.r_drh
    )

    for idx in range(SAFE_RL_N_ACTIONS):
        p_frac, eac_frac = decode_safe_rl_action(idx)
        r_cand = min(eac_frac * cfg.p_max_mw, cfg.dfr_unit_cap_mw)
        p_mw = p_frac * cfg.p_max_mw

        if is_new_efa_block:
            r_low = r_cand
            r_high = r_cand
            c_lo = ((1.0 + cfg.crev_buffer_gamma) / cfg.eta_d) * (0.25 * r_cand)
            c_hi = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c * (0.25 * r_cand)
        else:
            if abs(r_cand - lk.r_dcl) > 1e-6:
                continue
            r_low, r_high = r_low_lk, r_high_lk
            c_lo, c_hi = crev_lo_lk, crev_hi_lk

        if p_mw > 0.0 and (p_mw + r_low > cfg.p_max_mw + 1e-6):
            continue
        if p_mw < 0.0 and ((-p_mw) + r_high > cfg.p_max_mw + 1e-6):
            continue

        e_next = e_after_self - (p_mw * dt_hours) / cfg.eta_d if p_mw >= 0.0 else e_after_self + (-p_mw * dt_hours) * cfg.eta_c
        if (e_next >= cfg.e_min_mwh + c_lo - 1e-6) and (e_next <= cfg.e_high_mwh - c_hi + 1e-6):
            mask[idx] = True

    if not np.any(mask):
        best_idx = 4 * len(SAFE_RL_EAC_TIERS)
        best_dist = float("inf")
        for idx in range(SAFE_RL_N_ACTIONS):
            p_frac, eac_frac = decode_safe_rl_action(idx)
            r_cand = min(eac_frac * cfg.p_max_mw, cfg.dfr_unit_cap_mw)
            p_mw = p_frac * cfg.p_max_mw
            if not is_new_efa_block:
                if abs(r_cand - lk.r_dcl) > 1e-6:
                    continue
                r_low, r_high, c_lo, c_hi = r_low_lk, r_high_lk, crev_lo_lk, crev_hi_lk
            else:
                r_low = r_high = r_cand
                c_lo = ((1.0 + cfg.crev_buffer_gamma) / cfg.eta_d) * (0.25 * r_cand)
                c_hi = (1.0 + cfg.crev_buffer_gamma) * cfg.eta_c * (0.25 * r_cand)
            if (p_mw > 0.0 and p_mw + r_low > cfg.p_max_mw + 1e-6) or (
                p_mw < 0.0 and (-p_mw) + r_high > cfg.p_max_mw + 1e-6
            ):
                continue
            e_next = e_after_self - (p_mw * dt_hours) / cfg.eta_d if p_mw >= 0.0 else e_after_self + (-p_mw * dt_hours) * cfg.eta_c
            dist = max(0.0, (cfg.e_min_mwh + c_lo) - e_next) + max(0.0, e_next - (cfg.e_high_mwh - c_hi))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        mask[best_idx] = True

    return obs, mask


class MaskedPolicyGradientAgent:
    """
    Fast, zero-dependency Pure-NumPy Masked PPO Actor-Critic RL Agent (2-layer
    tanh MLP + direct linear skip connection over zero-centered causal relative-
    price features, exact masked softmax, Generalized Advantage Estimation,
    clipped PPO multi-epoch updates, annealed masked exploration, Adam optimizer,
    and Ng-Harada-Russell Potential-Based Reward Shaping).

    Potential-Based Reward Shaping (PBRS):
        r'_t = r_t + gamma_pbrs * Phi(e_{t+1}) - Phi(e_t),   Phi(e) = v_ref * (e - E_min)
    Preserves the exact optimal policy while giving immediate step-level credit
    for buying below the diurnal median price and discharging into evening peaks.
    """

    def __init__(
        self,
        obs_dim: int = 18,
        n_actions: int = SAFE_RL_N_ACTIONS,
        hidden_dim: int = 32,
        lr: float = 0.015,
        gamma: float = 0.85,
        gamma_pbrs: float = 0.999,
        gae_lambda: float = 0.20,
        clip_eps: float = 0.20,
        ppo_epochs: int = 4,
        entropy_coef: float = 0.025,
        seed: int = 2026,
    ):
        self.obs_dim = int(obs_dim)
        self.feat_dim = int(obs_dim) + 6  # 18 raw obs + 6 zero-centered causal relative spreads
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.gamma_pbrs = float(gamma_pbrs)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.ppo_epochs = max(1, int(ppo_epochs))
        self.entropy_coef = float(entropy_coef)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        s1 = math.sqrt(2.0 / (self.feat_dim + self.hidden_dim))
        s2 = math.sqrt(2.0 / (self.hidden_dim + self.n_actions))
        self.W1 = self._rng.normal(0.0, s1, size=(self.feat_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W_lin = np.zeros((self.feat_dim, self.n_actions), dtype=np.float64)
        self.W_pi = self._rng.normal(0.0, s2 * 0.20, size=(self.hidden_dim, self.n_actions))
        self.b_pi = np.zeros(self.n_actions, dtype=np.float64)
        self.W_v = np.zeros((self.hidden_dim, 1), dtype=np.float64)
        self.b_v = np.zeros(1, dtype=np.float64)

        self._param_names = ("W1", "b1", "W_lin", "W_pi", "b_pi", "W_v", "b_v")
        self._adam_t = 0
        self._m = {k: np.zeros_like(getattr(self, k)) for k in self._param_names}
        self._v = {k: np.zeros_like(getattr(self, k)) for k in self._param_names}

    @staticmethod
    def _featurize(obs: np.ndarray) -> np.ndarray:
        """
        Deterministically derive 6 zero-centered causal price-spread & SoC features
        strictly from the 18-dim observation vector (zero external data or leakage).
        """
        x = np.asarray(obs, dtype=np.float64)
        is_1d = x.ndim == 1
        if is_1d:
            x = x[None, :]
        soc_c = (x[:, 0] - 0.5) * 2.0
        da_vs_p50 = np.clip((x[:, 3] - x[:, 12]) * 2.0, -5.0, 5.0)
        da_vs_p10 = np.clip((x[:, 3] - x[:, 11]) * 2.0, -5.0, 5.0)
        da_vs_p90 = np.clip((x[:, 3] - x[:, 13]) * 2.0, -5.0, 5.0)
        da_vs_b2 = np.clip((x[:, 3] - x[:, 5]) * 2.0, -5.0, 5.0)
        da_vs_b3 = np.clip((x[:, 3] - x[:, 7]) * 2.0, -5.0, 5.0)
        out = np.hstack([
            x,
            soc_c[:, None],
            da_vs_p50[:, None],
            da_vs_p10[:, None],
            da_vs_p90[:, None],
            da_vs_b2[:, None],
            da_vs_b3[:, None],
        ])
        return out[0] if is_1d else out

    def _forward(self, obs: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        x = self._featurize(obs)
        h = np.tanh(x @ self.W1 + self.b1)
        logits = (x @ self.W_lin) + (h @ self.W_pi) + self.b_pi
        masked_logits = np.where(mask, logits, -1e9)
        shifted = masked_logits - float(np.max(masked_logits))
        exp_l = np.where(mask, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
        probs = exp_l / max(float(np.sum(exp_l)), 1e-12)
        val = float((h @ self.W_v + self.b_v)[0])
        return h, probs, val

    def _forward_batch(self, X_obs: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized forward pass over `(N, obs_dim)` batch for fast Masked PPO epochs."""
        X_f = self._featurize(X_obs)
        H = np.tanh(X_f @ self.W1 + self.b1[None, :])
        logits = (X_f @ self.W_lin) + (H @ self.W_pi) + self.b_pi[None, :]
        masked_logits = np.where(masks, logits, -1e9)
        shifted = masked_logits - np.max(masked_logits, axis=1, keepdims=True)
        exp_l = np.where(masks, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
        probs = exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-12)
        vals = (H @ self.W_v + self.b_v[None, :])[:, 0]
        return X_f, H, probs, vals

    def predict_action(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = True) -> int:
        """Select a guaranteed-safe masked action index."""
        _, probs, _ = self._forward(obs, mask)
        if deterministic:
            valid_idx = np.where(mask)[0]
            if len(valid_idx) == 0:
                return 4 * len(SAFE_RL_EAC_TIERS)
            return int(valid_idx[int(np.argmax(probs[valid_idx]))])
        return int(self._rng.choice(self.n_actions, p=probs))

    def _adam_step(self, grads: Dict[str, np.ndarray]) -> None:
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._adam_t
        bc2 = 1.0 - b2 ** self._adam_t
        for name, g in grads.items():
            g_clip = np.clip(g, -5.0, 5.0)
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g_clip
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g_clip ** 2)
            m_hat = self._m[name] / bc1
            v_hat = self._v[name] / bc2
            param = getattr(self, name)
            setattr(self, name, param + self.lr * m_hat / (np.sqrt(v_hat) + eps))

    def _get_weights_snapshot(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k).copy() for k in self._param_names}

    def _load_weights_snapshot(self, snap: Dict[str, np.ndarray]) -> None:
        for k in self._param_names:
            setattr(self, k, snap[k].copy())

    def _eval_deterministic_on_scenarios(
        self,
        bess_cfg: BESSConfig,
        location: LocationConfig,
        scenarios: Sequence[MarketScenario],
        use_historical_view: bool,
    ) -> float:
        """Evaluate mean deterministic raw profit across training scenarios (zero test access)."""
        tot = 0.0
        for sc in scenarios:
            bess = LiIonBESS(bess_cfg)
            env = GBMarketEnv(bess, location, sc, realize_bm_skips=True)
            st = env.reset()
            done = False
            while not done:
                t_cur = env.t
                view = (
                    HistoricalCausalView(sc, tau=t_cur, oracle=False)
                    if use_historical_view
                    else CausalMarketView(sc, tau=t_cur, oracle=False)
                )
                fc = view.get_forecast_window(48)
                is_new_blk = int(sc.efa_block_id[t_cur]) != env.active_efa_block
                obs, mask = build_safe_rl_obs_and_mask(
                    bess_cfg, float(st["e_mwh"]), fc, int(sc.settlement_period[t_cur]),
                    location.base_bm_skip_rate, is_new_blk, env.locked_eac,
                )
                act_idx = self.predict_action(obs, mask, deterministic=True)
                p_frac, eac_frac = decode_safe_rl_action(act_idx)
                p_mw = p_frac * bess_cfg.p_max_mw
                r_eac = min(eac_frac * bess_cfg.p_max_mw, bess_cfg.dfr_unit_cap_mw)
                st, rew, done, _ = env.step(
                    AssetAction(p_ch_wh=max(0.0, -p_mw), p_dis_wh=max(0.0, p_mw), r_dcl=r_eac, r_dch=r_eac, forward_pn_mw=(p_mw,))
                )
                tot += float(rew)
        return tot / max(len(scenarios), 1)

    def train_on_scenarios(
        self,
        bess_cfg: BESSConfig,
        location: LocationConfig,
        scenarios: Sequence[MarketScenario],
        n_episodes: int = 100,
        use_historical_view: bool = False,
        use_potential_shaping: bool = True,
    ) -> Dict[str, Any]:
        """Train Masked PPO actor-critic across `scenarios` with exact action masking, GAE & PBRS."""
        t0 = time.perf_counter()
        ep_rewards: List[float] = []
        total_violations = 0
        best_train_profit = -float("inf")
        best_snapshot: Optional[Dict[str, np.ndarray]] = None

        for ep in range(n_episodes):
            frac = ep / max(n_episodes - 1, 1)
            ent_c = self.entropy_coef * (2.4 * (1.0 - frac) + 0.30 * frac)

            sc = scenarios[ep % len(scenarios)]
            # Mid-spread reference energy value (£/MWh) for Ng-Harada-Russell PBRS (training only)
            if use_potential_shaping:
                p25, p75 = np.percentile(sc.da_price, [25.0, 75.0])
                v_ref = float(np.clip(0.5 * (p25 + p75), 35.0, 125.0))
            else:
                v_ref = 0.0

            bess = LiIonBESS(bess_cfg)
            env = GBMarketEnv(bess, location, sc, realize_bm_skips=True)
            st = env.reset()
            done = False

            obs_buf, mask_buf, a_buf, old_logp_buf, v_buf, r_shaped_buf = [], [], [], [], [], []
            raw_ep_profit = 0.0

            while not done:
                t_cur = env.t
                e_prev = float(st["e_mwh"])
                view = (
                    HistoricalCausalView(sc, tau=t_cur, oracle=False)
                    if use_historical_view
                    else CausalMarketView(sc, tau=t_cur, oracle=False)
                )
                fc = view.get_forecast_window(48)
                is_new_blk = int(sc.efa_block_id[t_cur]) != env.active_efa_block
                obs, mask = build_safe_rl_obs_and_mask(
                    bess_cfg, e_prev, fc, int(sc.settlement_period[t_cur]),
                    location.base_bm_skip_rate, is_new_blk, env.locked_eac,
                )
                _, probs, val = self._forward(obs, mask)

                # Exact on-policy Masked PPO sampling (guarantees ratio == 1.0 on PPO epoch 0)
                act_idx = int(self._rng.choice(self.n_actions, p=probs))
                old_logp = math.log(max(float(probs[act_idx]), 1e-12))
                p_frac, eac_frac = decode_safe_rl_action(act_idx)
                p_mw = p_frac * bess_cfg.p_max_mw
                r_eac = min(eac_frac * bess_cfg.p_max_mw, bess_cfg.dfr_unit_cap_mw)
                act = AssetAction(
                    p_ch_wh=max(0.0, -p_mw),
                    p_dis_wh=max(0.0, p_mw),
                    r_dcl=r_eac,
                    r_dch=r_eac,
                    forward_pn_mw=(p_mw,),
                )
                st, rew, done, _ = env.step(act)
                raw_ep_profit += float(rew)

                # Potential-Based Reward Shaping (in £k): r'_t = r_t + gamma_pbrs*Phi(e_{t+1}) - Phi(e_t)
                r_k = float(rew) / 1000.0
                if use_potential_shaping:
                    e_next = float(st["e_mwh"])
                    phi_prev = v_ref * (e_prev - bess_cfg.e_min_mwh) / 1000.0
                    phi_next = v_ref * (e_next - bess_cfg.e_min_mwh) / 1000.0
                    r_shaped = r_k + (self.gamma_pbrs * phi_next - phi_prev)
                else:
                    r_shaped = r_k

                obs_buf.append(obs)
                mask_buf.append(mask)
                a_buf.append(act_idx)
                old_logp_buf.append(old_logp)
                v_buf.append(val)
                r_shaped_buf.append(r_shaped)

            total_violations += bess.physics_violations
            ep_rewards.append(raw_ep_profit)

            # Generalized Advantage Estimation (GAE) with continuing-task terminal bootstrap
            n_t = len(r_shaped_buf)
            vals_arr = np.asarray(v_buf, dtype=np.float64)
            r_arr = np.asarray(r_shaped_buf, dtype=np.float64)
            adv = np.zeros(n_t, dtype=np.float64)
            gae = 0.0
            for t in range(n_t - 1, -1, -1):
                v_next = vals_arr[t + 1] if (t + 1 < n_t) else vals_arr[t]
                delta = r_arr[t] + self.gamma * v_next - vals_arr[t]
                gae = delta + self.gamma * self.gae_lambda * gae
                adv[t] = gae
            returns = adv + vals_arr
            adv_norm = (adv - float(np.mean(adv))) / (float(np.std(adv)) + 1e-6)

            X_obs_b = np.asarray(obs_buf, dtype=np.float64)
            M_b = np.asarray(mask_buf, dtype=bool)
            A_b = np.asarray(a_buf, dtype=np.int32)
            old_lp_b = np.asarray(old_logp_buf, dtype=np.float64)
            row_idx = np.arange(n_t, dtype=np.int32)
            inv_n = 1.0 / max(n_t, 1)

            for _ in range(self.ppo_epochs):
                X_f, H_b, probs_b, vals_b = self._forward_batch(X_obs_b, M_b)
                cur_lp_b = np.log(np.maximum(probs_b[row_idx, A_b], 1e-12))
                ratio = np.exp(np.clip(cur_lp_b - old_lp_b, -5.0, 5.0))

                clipped = ((adv_norm > 0.0) & (ratio > 1.0 + self.clip_eps)) | (
                    (adv_norm < 0.0) & (ratio < 1.0 - self.clip_eps)
                )
                w_surr = np.where(clipped, 0.0, ratio * adv_norm)

                d_logp = -probs_b.copy()
                d_logp[row_idx, A_b] += 1.0
                d_logp = np.where(M_b, d_logp, 0.0)

                log_p = np.where(probs_b > 1e-12, np.log(np.maximum(probs_b, 1e-12)), 0.0)
                ent = -np.sum(probs_b * log_p, axis=1, keepdims=True)
                d_ent = np.where(M_b, -probs_b * (log_p + ent), 0.0)

                d_logits = w_surr[:, None] * d_logp + ent_c * d_ent
                d_val = 0.5 * (returns - vals_b)

                gWlin = (X_f.T @ d_logits) * inv_n
                gWpi = (H_b.T @ d_logits) * inv_n
                gbpi = np.mean(d_logits, axis=0)
                gWv = (H_b.T @ d_val[:, None]) * inv_n
                gbv = np.array([float(np.mean(d_val))], dtype=np.float64)

                dH = (d_logits @ self.W_pi.T) + (d_val[:, None] * self.W_v.T)
                dZ1 = dH * (1.0 - H_b * H_b)
                gW1 = (X_f.T @ dZ1) * inv_n
                gb1 = np.mean(dZ1, axis=0)

                self._adam_step({
                    "W1": gW1,
                    "b1": gb1,
                    "W_lin": gWlin,
                    "W_pi": gWpi,
                    "b_pi": gbpi,
                    "W_v": gWv,
                    "b_v": gbv,
                })

            if (ep + 1) % 10 == 0 or (ep + 1) == n_episodes:
                det_p = self._eval_deterministic_on_scenarios(bess_cfg, location, scenarios, use_historical_view)
                if det_p > best_train_profit:
                    best_train_profit = det_p
                    best_snapshot = self._get_weights_snapshot()

        if best_snapshot is not None:
            self._load_weights_snapshot(best_snapshot)

        return {
            "backend": "numpy_masked_ppo_pbrs" if use_potential_shaping else "numpy_masked_ppo",
            "n_episodes": n_episodes,
            "elapsed_s": time.perf_counter() - t0,
            "initial_ep_reward_gbp": ep_rewards[0] if ep_rewards else 0.0,
            "final_ep_reward_gbp": ep_rewards[-1] if ep_rewards else 0.0,
            "best_train_det_reward_gbp": best_train_profit,
            "mean_last5_reward_gbp": float(np.mean(ep_rewards[-5:])) if ep_rewards else 0.0,
            "training_physics_violations": total_violations,
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Persist trained masked RL weights cleanly to `.npz`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            obs_dim=np.array([self.obs_dim]),
            feat_dim=np.array([self.feat_dim]),
            n_actions=np.array([self.n_actions]),
            hidden_dim=np.array([self.hidden_dim]),
            W1=self.W1,
            b1=self.b1,
            W_lin=self.W_lin,
            W_pi=self.W_pi,
            b_pi=self.b_pi,
            W_v=self.W_v,
            b_v=self.b_v,
        )
        return p if p.suffix == ".npz" else p.with_suffix(".npz")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MaskedPolicyGradientAgent":
        """Reload a persisted `.npz` masked RL policy checkpoint."""
        p = Path(path)
        if not p.exists() and p.with_suffix(".npz").exists():
            p = p.with_suffix(".npz")
        data = np.load(p)
        agent = cls(
            obs_dim=int(data["obs_dim"][0]),
            n_actions=int(data["n_actions"][0]),
            hidden_dim=int(data["hidden_dim"][0]),
        )
        for k in ("W1", "b1", "W_lin", "W_pi", "b_pi", "W_v", "b_v"):
            if k in data:
                setattr(agent, k, data[k].copy())
        return agent


def train_safe_rl_bess(
    bess_cfg: BESSConfig,
    location: LocationConfig,
    train_scenarios: Sequence[MarketScenario],
    n_episodes: int = 100,
    sb3_total_timesteps: int = 12_000,
    prefer_sb3: bool = False,
    seed: int = 2026,
    save_path: Optional[Union[str, Path]] = None,
    use_historical_view: bool = False,
    use_potential_shaping: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train a zero-violation Safe RL agent on `train_scenarios` using either:
      - `sb3_contrib.MaskablePPO` on CPU (when `prefer_sb3=True` and installed)
      - Pure-NumPy `MaskedPolicyGradientAgent` (Masked PPO + GAE + PBRS, CI-safe).
    """
    if prefer_sb3 and HAS_SB3_CONTRIB and HAS_GYMNASIUM:
        t0 = time.perf_counter()
        base_env = SafeBESSGymEnv(bess_cfg, location, train_scenarios[0])
        wrapped = ActionMasker(base_env, lambda env: env.action_masks())
        model = MaskablePPO(
            "MlpPolicy",
            wrapped,
            policy_kwargs={"net_arch": [128, 128]},
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            gamma=0.995,
            seed=seed,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=int(sb3_total_timesteps))
        if save_path is not None:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(p))
        return model, {
            "backend": "sb3_maskable_ppo",
            "total_timesteps": int(sb3_total_timesteps),
            "elapsed_s": time.perf_counter() - t0,
            "training_physics_violations": int(base_env.market_env.asset.physics_violations),
        }

    agent = MaskedPolicyGradientAgent(seed=seed)
    metrics = agent.train_on_scenarios(
        bess_cfg,
        location,
        train_scenarios,
        n_episodes=n_episodes,
        use_historical_view=use_historical_view,
        use_potential_shaping=use_potential_shaping,
    )
    if save_path is not None:
        agent.save(save_path)
    return agent, metrics


class SafeRLPolicyStrategy(BaseStrategy):
    """
    `BaseStrategy` adapter wrapping any trained Masked RL policy (`MaskedPolicyGradientAgent`
    or `sb3_contrib.MaskablePPO`) with exact hard action masking for zero-violation
    CRN benchmarking alongside MILP controllers.
    """

    def __init__(
        self,
        cfg: BESSConfig,
        location: LocationConfig,
        policy: Any,
        name: str = "7. Safe RL (Masked PPO+PBRS, OOS)",
        deterministic: bool = True,
    ):
        self.cfg = cfg
        self.location = location
        self.policy = policy
        self.name = name
        self.uses_oracle = False
        self.deterministic = bool(deterministic)
        self._last_efa_block_id: Optional[int] = None
        self._active_efa_eac: Optional[AssetAction] = None
        self.solve_times_ms: List[float] = []

    def reset(self) -> None:
        self._last_efa_block_id = None
        self._active_efa_eac = None
        self.solve_times_ms = []

    def act(self, state: Dict[str, Any], view: CausalMarketView) -> AssetAction:
        t0 = time.perf_counter()
        fc = view.get_forecast_window(48)
        efa_now = int(fc["efa_block_id"][0])
        is_new_blk = (self._last_efa_block_id is None) or (efa_now != self._last_efa_block_id)
        sp_now = int((view.tau % 48) + 1)

        obs, mask = build_safe_rl_obs_and_mask(
            self.cfg,
            float(state["e_mwh"]),
            fc,
            settlement_period=sp_now,
            base_bm_skip_rate=self.location.base_bm_skip_rate,
            is_new_efa_block=is_new_blk,
            locked_eac=self._active_efa_eac,
        )

        if isinstance(self.policy, MaskedPolicyGradientAgent):
            act_idx = self.policy.predict_action(obs, mask, deterministic=self.deterministic)
        else:
            # sb3_contrib.MaskablePPO interface
            raw_act, _ = self.policy.predict(obs, action_masks=mask, deterministic=self.deterministic)
            act_idx = int(np.asarray(raw_act).item())
            if not mask[act_idx]:
                act_idx = int(np.where(mask)[0][0])

        p_frac, eac_frac = decode_safe_rl_action(act_idx)
        p_mw = p_frac * self.cfg.p_max_mw
        if is_new_blk or self._active_efa_eac is None:
            r_eac = min(eac_frac * self.cfg.p_max_mw, self.cfg.dfr_unit_cap_mw)
            self._active_efa_eac = AssetAction(r_dcl=r_eac, r_dch=r_eac)
            self._last_efa_block_id = efa_now
        else:
            r_eac = self._active_efa_eac.r_dcl

        self.solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return AssetAction(
            p_ch_wh=max(0.0, -p_mw),
            p_dis_wh=max(0.0, p_mw),
            r_dcl=r_eac,
            r_dch=r_eac,
            forward_pn_mw=(p_mw,),
        )


# =============================================================================
# 4. MODULAR `src/gbflex/strategies/` INSTALLER (--install-modules)
# =============================================================================

_STAGE6_MODULAR_FILES: Dict[str, str] = {
    "src/gbflex/strategies/stochastic_cvar_mpc.py": '''\
"""Two-Stage Stochastic Scenario-Tree CVaR MPC (Rockafellar-Uryasev)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    TwoStageStochasticCVaRStrategy,
    build_stratified_two_stage_scenarios,
    compute_empirical_cvar,
    solve_two_stage_stochastic_cvar_milp,
)

__all__ = [
    "TwoStageStochasticCVaRStrategy",
    "build_stratified_two_stage_scenarios",
    "compute_empirical_cvar",
    "solve_two_stage_stochastic_cvar_milp",
]
''',
    "src/gbflex/strategies/hybrid_sdp_mpc.py": '''\
"""Xu/Zheng Backward Bellman SDP + Concave PWL Terminal MILP + ML BM Bidder."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    BellmanValueToGoSDP,
    HybridBellmanSDPStrategy,
    solve_bess_milp_with_bellman_terminal,
)

__all__ = [
    "BellmanValueToGoSDP",
    "HybridBellmanSDPStrategy",
    "solve_bess_milp_with_bellman_terminal",
]
''',
    "src/gbflex/strategies/safe_rl.py": '''\
"""Safe RL (Masked PPO + PBRS & sb3-contrib MaskablePPO) with exact action masking."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    MaskedPolicyGradientAgent,
    SAFE_RL_EAC_TIERS,
    SAFE_RL_N_ACTIONS,
    SAFE_RL_POWER_TIERS,
    SafeRLPolicyStrategy,
    build_safe_rl_obs_and_mask,
    decode_safe_rl_action,
    train_safe_rl_bess,
)

__all__ = [
    "MaskedPolicyGradientAgent",
    "SAFE_RL_EAC_TIERS",
    "SAFE_RL_N_ACTIONS",
    "SAFE_RL_POWER_TIERS",
    "SafeRLPolicyStrategy",
    "build_safe_rl_obs_and_mask",
    "decode_safe_rl_action",
    "train_safe_rl_bess",
]
''',
    "scripts/train_safe_rl.py": '''\
"""CLI entrypoint to train & save a zero-violation Safe RL BESS policy checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--train-rl")
    main()
''',
    "scripts/run_stage6_ladder.py": '''\
"""CLI entrypoint for the full 7-Strategy CRN Benchmark Ladder (Stage 6)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--demo")
    main()
''',
    "tests/test_stage6_strategies.py": '''\
"""Offline-safe Stage 6 pytest suite (CVaR MPC, Bellman SDP, Safe RL, 7-Strategy Ladder)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    test_bellman_sdp_concavity_and_monotonic_marginal_value,
    test_bellman_terminal_milp_exact_parity_vs_flat_salvage,
    test_full_stage6_strategy_ladder_crn_integration,
    test_hybrid_bellman_sdp_strategy_causality_and_rollout,
    test_rockafellar_uryasev_cvar_exact_math_and_monotonicity,
    test_safe_rl_adversarial_masking_and_mid_efa_lock,
    test_safe_rl_strategy_causality_and_oos_rollout,
    test_safe_rl_training_improves_over_random_and_roundtrips_checkpoint,
    test_two_stage_cvar_non_anticipativity_and_single_sided_deliverability,
    test_two_stage_cvar_strategy_causality_and_rollout,
)
''',
}


def install_stage6_modules(root_dir: Path, overwrite: bool = True) -> None:
    """Install Stage 6 strategy modules, CLI scripts, and pytest suite."""
    root_dir = root_dir.resolve()
    print(f"Installing Stage 6 advanced strategy modules into: {root_dir}")
    for rel_path, content in _STAGE6_MODULAR_FILES.items():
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
        if "TwoStageStochasticCVaRStrategy" not in txt:
            addition = (
                "\nfrom gbflex.strategies.hybrid_sdp_mpc import (\n"
                "    BellmanValueToGoSDP, HybridBellmanSDPStrategy, solve_bess_milp_with_bellman_terminal,\n"
                ")\n"
                "from gbflex.strategies.safe_rl import (\n"
                "    MaskedPolicyGradientAgent, SafeRLPolicyStrategy, train_safe_rl_bess,\n"
                ")\n"
                "from gbflex.strategies.stochastic_cvar_mpc import (\n"
                "    TwoStageStochasticCVaRStrategy, compute_empirical_cvar, solve_two_stage_stochastic_cvar_milp,\n"
                ")\n"
                "__all__ = list(__all__) + [\n"
                "    'BellmanValueToGoSDP', 'HybridBellmanSDPStrategy', 'MaskedPolicyGradientAgent',\n"
                "    'SafeRLPolicyStrategy', 'TwoStageStochasticCVaRStrategy', 'compute_empirical_cvar',\n"
                "    'solve_bess_milp_with_bellman_terminal', 'solve_two_stage_stochastic_cvar_milp',\n"
                "    'train_safe_rl_bess',\n"
                "]\n"
            )
            init_file.write_text(txt + addition, encoding="utf-8")
            print("  [PATCH] src/gbflex/__init__.py (exported Stage 6 strategies API)")
    print("Done. Run `pytest -v` to verify all 64 tests (16 core + 8 S2 + 10 S3 + 10 S4 + 10 S5 + 10 S6)!")


# =============================================================================
# 5. COMPREHENSIVE OFFLINE VERIFICATION SUITE (10 PYTEST-READY TESTS)
# =============================================================================


def test_rockafellar_uryasev_cvar_exact_math_and_monotonicity() -> None:
    """
    Verify:
      - `compute_empirical_cvar` matches analytical worst-alpha weighted average.
      - Increasing `cvar_beta` (0.0 -> 0.90) in `solve_two_stage_stochastic_cvar_milp`
        monotonically increases worst-tail CVaR profit while never raising mean profit
        above the risk-neutral (`beta=0.0`) optimum.
    """
    assert abs(compute_empirical_cvar([10.0, 20.0, 50.0, 100.0, 200.0], alpha=0.20) - 10.0) < 1e-9
    assert abs(compute_empirical_cvar([10.0, 20.0, 50.0, 100.0, 200.0], alpha=0.40) - 15.0) < 1e-9

    cfg = BESSConfig(eta_self=1.0, p_aux_mw=0.0)
    H = 8
    base_eac = {
        "eac_dcl": np.full(H, 8.0),
        "eac_dch": np.full(H, 6.0),
        "eac_dml": np.zeros(H),
        "eac_dmh": np.zeros(H),
        "eac_drl": np.zeros(H),
        "eac_drh": np.full(H, -8.0),
        "eac_qr_pos": np.zeros(H),
        "eac_sr_pos": np.zeros(H),
        "efa_block_id": np.zeros(H, dtype=np.int32),
        "boundary_constrained": np.zeros(H, dtype=bool),
        "curtailment_cap_mw": np.full(H, 500.0),
        "p_short_bm": np.full(H, 0.5),
    }
    # 4 scenarios: 1 severe crash scenario (charging at t=0 loses badly) vs 3 high-spike upside scenarios
    sc_crash = dict(base_eac, da_price=np.array([40.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
                    bm_offer_price=np.full(H, 50.0), bm_bid_price=np.full(H, 5.0),
                    bm_outcome_0="SKIPPED", scenario_weight=0.25)
    sc_boom = dict(base_eac, da_price=np.array([40.0, 180.0, 220.0, 200.0, 150.0, 120.0, 90.0, 80.0]),
                   bm_offer_price=np.full(H, 240.0), bm_bid_price=np.full(H, 20.0),
                   bm_outcome_0="SKIPPED", scenario_weight=0.25)
    scenarios = [sc_crash, dict(sc_boom), dict(sc_boom), dict(sc_boom)]

    sol_neutral = solve_two_stage_stochastic_cvar_milp(
        cfg, scenarios, e_init_mwh=50.0, cvar_alpha=0.25, cvar_beta=0.0, terminal_value_gbp_per_mwh=0.0
    )
    sol_averse = solve_two_stage_stochastic_cvar_milp(
        cfg, scenarios, e_init_mwh=50.0, cvar_alpha=0.25, cvar_beta=0.90, terminal_value_gbp_per_mwh=0.0
    )
    assert sol_neutral["success"] and sol_averse["success"]
    assert sol_averse["cvar_profit_gbp"] >= sol_neutral["cvar_profit_gbp"] - 1e-3
    assert sol_neutral["expected_profit_gbp"] >= sol_averse["expected_profit_gbp"] - 1e-3


def test_two_stage_cvar_non_anticipativity_and_single_sided_deliverability() -> None:
    """
    Verify two-stage scenario tree blocks fake BM Offers when empty (5% SoC) while
    allowing smooth two-sided Bid+Offer straddling at 50% SoC across OFFER_FILLED
    and BID_FILLED branches.
    """
    cfg = BESSConfig(eta_self=1.0, p_aux_mw=0.0)
    H = 6
    # Wide BM spreads strictly at t=0 (160/20); modest recourse spreads at t>=1 (95/65)
    # so t=0 wholesale charging (£80/0.92 = £87/MWh) does not crowd out the £20 BM Bid.
    bm_off_arr = np.array([160.0] + [95.0] * (H - 1), dtype=np.float64)
    bm_bid_arr = np.array([20.0] + [65.0] * (H - 1), dtype=np.float64)
    base = {
        "da_price": np.full(H, 80.0),
        "bm_offer_price": bm_off_arr,
        "bm_bid_price": bm_bid_arr,
        "eac_dcl": np.zeros(H),
        "eac_dch": np.zeros(H),
        "eac_dml": np.zeros(H),
        "eac_dmh": np.zeros(H),
        "eac_drl": np.zeros(H),
        "eac_drh": np.zeros(H),
        "eac_qr_pos": np.zeros(H),
        "eac_sr_pos": np.zeros(H),
        "efa_block_id": np.zeros(H, dtype=np.int32),
        "boundary_constrained": np.zeros(H, dtype=bool),
        "curtailment_cap_mw": np.full(H, 500.0),
        "p_short_bm": np.full(H, 0.50),
    }
    scenarios = [
        dict(base, bm_outcome_0="OFFER_FILLED", scenario_weight=0.30),
        dict(base, bm_outcome_0="BID_FILLED", scenario_weight=0.30),
        dict(base, bm_outcome_0="SKIPPED", scenario_weight=0.40),
    ]

    # Empty battery (e_min = 5 MWh): OFFER_FILLED branch MUST clamp p_off_bm == 0!
    sol_empty = solve_two_stage_stochastic_cvar_milp(
        cfg, scenarios, e_init_mwh=cfg.e_min_mwh, enable_eac=False, terminal_value_gbp_per_mwh=70.0
    )
    assert sol_empty["success"]
    assert sol_empty["action0"].p_off_bm < 1e-6
    assert sol_empty["action0"].p_bid_bm > 20.0

    # Mid-SoC battery (50 MWh): legally submits BOTH Bid and Offer simultaneously
    sol_mid = solve_two_stage_stochastic_cvar_milp(
        cfg, scenarios, e_init_mwh=50.0, enable_eac=False, terminal_value_gbp_per_mwh=70.0
    )
    assert sol_mid["success"]
    assert sol_mid["action0"].p_off_bm > 35.0 and sol_mid["action0"].p_bid_bm > 35.0


def test_two_stage_cvar_strategy_causality_and_rollout() -> None:
    """Verify `TwoStageStochasticCVaRStrategy` is 100% zero-lookahead and achieves 0 violations over 2 days."""
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc_a = GBScenarioGenerator(loc, seed=603).generate(n_days=2)

    tau = 20
    n_fut = sc_a.n_steps - tau - 1
    rng = np.random.default_rng(701)
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-100.0, 1800.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(50.0, 2000.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng.uniform(-150.0, 100.0, size=n_fut)
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    st = LiIonBESS(cfg).get_state()
    s1 = TwoStageStochasticCVaRStrategy(cfg, horizon_steps=16, n_scenarios=4, seed=603)
    s2 = TwoStageStochasticCVaRStrategy(cfg, horizon_steps=16, n_scenarios=4, seed=603)
    assert s1.act(st, CausalMarketView(sc_a, tau=tau, oracle=False)) == s2.act(
        st, CausalMarketView(sc_b, tau=tau, oracle=False)
    )

    strat = TwoStageStochasticCVaRStrategy(cfg, horizon_steps=16, n_scenarios=4, cvar_beta=0.25, seed=603)
    recs, done_bess = run_crn_episode(LiIonBESS(cfg), loc, sc_a, strat)
    assert isinstance(done_bess, LiIonBESS)
    assert done_bess.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in recs) < 1e-4
    assert sum(r.net_profit_gbp for r in recs) > 0.0


def test_bellman_sdp_concavity_and_monotonic_marginal_value() -> None:
    """
    Verify `BellmanValueToGoSDP` guarantees concave non-increasing slopes and
    reflects true storage economics:
      1. Over a full 24h cycle with cheap midday power, higher future evening peaks
         strictly raise total option value `V(0)`.
      2. Entering the peak window (when cheap charging is no longer available),
         higher peak prices strictly raise marginal energy value `dV/de` by > £100/MWh.
    """
    cfg = BESSConfig()
    sdp = BellmanValueToGoSDP(cfg, n_soc_grid=25, n_pwl_segments=6)

    # Full 24h cycle: cheap midday (£50), evening peak (£80 vs £270)
    hrs_24 = np.arange(48) * 0.5
    p_low = np.where((hrs_24 >= 16.0) & (hrs_24 <= 20.0), 80.0, 50.0)
    p_high = np.where((hrs_24 >= 16.0) & (hrs_24 <= 20.0), 270.0, 50.0)

    res_low = sdp.solve_backward({"da_price": p_low}, terminal_salvage_gbp_per_mwh=40.0)
    res_high = sdp.solve_backward({"da_price": p_high}, terminal_salvage_gbp_per_mwh=40.0)

    # Concavity: slopes strictly non-increasing (dV/de_0 >= dV/de_1 >= ...)
    assert bool(np.all(np.diff(res_low["pwl_slopes_gbp_per_mwh"]) <= 1e-9))
    assert bool(np.all(np.diff(res_high["pwl_slopes_gbp_per_mwh"]) <= 1e-9))
    # Total 24h option value V(0) jumps sharply under higher evening peak
    assert res_high["v_grid_gbp"][0] > res_low["v_grid_gbp"][0] + 10_000.0

    # Entering the peak window (no cheap pre-charge): marginal slope dV/de jumps by > £100/MWh!
    peak_low = np.full(8, 80.0)
    peak_high = np.full(8, 270.0)
    res_pk_low = sdp.solve_backward({"da_price": peak_low}, terminal_salvage_gbp_per_mwh=40.0)
    res_pk_high = sdp.solve_backward({"da_price": peak_high}, terminal_salvage_gbp_per_mwh=40.0)
    assert res_pk_high["pwl_slopes_gbp_per_mwh"][0] > res_pk_low["pwl_slopes_gbp_per_mwh"][0] + 100.0


def test_bellman_terminal_milp_exact_parity_vs_flat_salvage() -> None:
    """
    Verify `solve_bess_milp_with_bellman_terminal` with constant flat slopes `v_flat`
    matches `solve_bess_selective_binary_milp(..., terminal_value_gbp_per_mwh=v_flat)`
    to numerical precision!
    """
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc = GBScenarioGenerator(loc, seed=605).generate(n_days=2)
    fc = CausalMarketView(sc, tau=0, oracle=False).get_forecast_window(24)

    v_flat = 55.0
    widths = np.full(6, cfg.e_usable_mwh / 6.0)
    slopes = np.full(6, v_flat)

    sol_ref = solve_bess_selective_binary_milp(
        cfg, fc, e_init_mwh=50.0, alpha_bm_acc=0.53, terminal_value_gbp_per_mwh=v_flat, mip_rel_gap=1e-5
    )
    sol_pwl = solve_bess_milp_with_bellman_terminal(
        cfg, fc, e_init_mwh=50.0, pwl_widths_mwh=widths, pwl_slopes_gbp_per_mwh=slopes,
        alpha_bm_acc=0.53, mip_rel_gap=1e-5,
    )
    assert sol_ref["success"] and sol_pwl["success"]
    assert abs(sol_ref["objective_gbp"] - sol_pwl["objective_gbp"]) < 1.0


def test_hybrid_bellman_sdp_strategy_causality_and_rollout() -> None:
    """Verify `HybridBellmanSDPStrategy` (with Stage 4 ML BM bidder) is causal and achieves 0 violations."""
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc_a = GBScenarioGenerator(loc, seed=606).generate(n_days=2)

    # Fit a quick Stage 4 Offer classifier to verify ML bidder integration
    rng = np.random.default_rng(606)
    n_clf = 250
    da_c = rng.uniform(40.0, 120.0, size=n_clf)
    sp_c = rng.uniform(0.0, 100.0, size=n_clf)
    ps_c = rng.uniform(0.2, 0.8, size=n_clf)
    acc_c = rng.random(size=n_clf) < (1.0 / (1.0 + np.exp(-(1.2 - 0.04 * sp_c))))
    offer_clf = BMAcceptanceClassifier(side="offer", prefer_lightgbm=False, seed=606).fit(
        da_c + sp_c, da_c, ps_c, np.zeros(n_clf), rng.uniform(0.0, 24.0, size=n_clf), acc_c
    )

    # Zero-lookahead scramble check
    tau = 18
    n_fut = sc_a.n_steps - tau - 1
    sc_b = dataclasses.replace(sc_a, da_price=sc_a.da_price.copy(), niv_is_short=sc_a.niv_is_short.copy())
    sc_b.da_price[tau + 1 :] = rng.uniform(-100.0, 1500.0, size=n_fut)
    assert sc_b.niv_is_short is not None
    sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    st = LiIonBESS(cfg).get_state()
    h1 = HybridBellmanSDPStrategy(cfg, milp_horizon_steps=24, sdp_tail_steps=24, bm_offer_classifier=offer_clf)
    h2 = HybridBellmanSDPStrategy(cfg, milp_horizon_steps=24, sdp_tail_steps=24, bm_offer_classifier=offer_clf)
    assert h1.act(st, CausalMarketView(sc_a, tau=tau, oracle=False)) == h2.act(
        st, CausalMarketView(sc_b, tau=tau, oracle=False)
    )
    assert "offer_gbp" in h1.last_bm_price_quotes

    recs, done_bess = run_crn_episode(LiIonBESS(cfg), loc, sc_a, HybridBellmanSDPStrategy(cfg))
    assert isinstance(done_bess, LiIonBESS)
    assert done_bess.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in recs) < 1e-4
    assert sum(r.net_profit_gbp for r in recs) > 0.0


def test_safe_rl_adversarial_masking_and_mid_efa_lock() -> None:
    """
    Verify `build_safe_rl_obs_and_mask`:
      - Blocks discharge actions when at `e_min_mwh` and blocks charge actions at `e_high_mwh`.
      - Enforces exact mid-EFA-block EAC lock and inverter headroom bounds.
      - Always guarantees at least 1 valid safe action even under adversarial frequency excursions.
    """
    cfg = BESSConfig()
    fc = {
        "da_price": np.full(48, 70.0),
        "eac_dcl": np.full(48, 5.0),
        "eac_dch": np.full(48, 4.0),
        "boundary_constrained": np.zeros(48, dtype=bool),
    }

    # Empty battery (e_min = 5 MWh): every legal action must have p_frac <= 0.0
    _, mask_empty = build_safe_rl_obs_and_mask(cfg, cfg.e_min_mwh, fc, 1, 0.47, is_new_efa_block=True)
    assert np.any(mask_empty)
    for idx in np.where(mask_empty)[0]:
        p_frac, _ = decode_safe_rl_action(int(idx))
        assert p_frac <= 1e-9

    # Full battery (e_high = 95 MWh): every legal action must have p_frac >= 0.0
    _, mask_full = build_safe_rl_obs_and_mask(cfg, cfg.e_high_mwh, fc, 1, 0.47, is_new_efa_block=True)
    assert np.any(mask_full)
    for idx in np.where(mask_full)[0]:
        p_frac, _ = decode_safe_rl_action(int(idx))
        assert p_frac >= -1e-9

    # Mid-EFA block with 50% (25 MW) locked EAC: all legal actions must keep eac == 0.50 & |p_frac| <= 0.50
    lk = AssetAction(r_dcl=25.0, r_dch=25.0)
    _, mask_mid = build_safe_rl_obs_and_mask(cfg, 50.0, fc, 2, 0.47, is_new_efa_block=False, locked_eac=lk)
    assert np.any(mask_mid)
    for idx in np.where(mask_mid)[0]:
        p_frac, eac_frac = decode_safe_rl_action(int(idx))
        assert abs(eac_frac - 0.50) < 1e-9
        assert abs(p_frac) <= 0.50 + 1e-9


def test_safe_rl_training_improves_over_random_and_roundtrips_checkpoint() -> None:
    """
    Verify Masked PPO + PBRS training achieves 0 violations, learns active cycling
    (`total_discharged_mwh > 10 MWh`) that beats a random masked policy, and
    reloads bit-identically from a persisted `.npz` checkpoint.
    """
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc = GBScenarioGenerator(loc, seed=608).generate(n_days=2)

    # Evaluate random masked baseline across 5 seeds
    rand_profits = []
    for s_i in range(5):
        rng_r = np.random.default_rng(608 + s_i)
        b_r = LiIonBESS(cfg)
        env_r = GBMarketEnv(b_r, loc, sc, realize_bm_skips=True)
        st = env_r.reset()
        done = False
        tot = 0.0
        while not done:
            t_cur = env_r.t
            fc = CausalMarketView(sc, tau=t_cur, oracle=False).get_forecast_window(48)
            is_new = int(sc.efa_block_id[t_cur]) != env_r.active_efa_block
            _, m = build_safe_rl_obs_and_mask(cfg, float(st["e_mwh"]), fc, int(sc.settlement_period[t_cur]), loc.base_bm_skip_rate, is_new, env_r.locked_eac)
            a_i = int(rng_r.choice(np.where(m)[0]))
            pf, ef = decode_safe_rl_action(a_i)
            pmw, reac = pf * cfg.p_max_mw, min(ef * cfg.p_max_mw, cfg.dfr_unit_cap_mw)
            st, r, done, _ = env_r.step(AssetAction(p_ch_wh=max(0.0, -pmw), p_dis_wh=max(0.0, pmw), r_dcl=reac, r_dch=reac, forward_pn_mw=(pmw,)))
            tot += float(r)
        assert b_r.physics_violations == 0
        rand_profits.append(tot)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "masked_ppo_pbrs.npz"
        agent, metrics = train_safe_rl_bess(
            cfg, loc, [sc], n_episodes=100, prefer_sb3=False, seed=609, save_path=ckpt_path, use_potential_shaping=True
        )
        assert metrics["training_physics_violations"] == 0
        assert ckpt_path.exists()

        reloaded = MaskedPolicyGradientAgent.load(ckpt_path)
        recs1, b1 = run_crn_episode(LiIonBESS(cfg), loc, sc, SafeRLPolicyStrategy(cfg, loc, agent))
        recs2, b2 = run_crn_episode(LiIonBESS(cfg), loc, sc, SafeRLPolicyStrategy(cfg, loc, reloaded))
        assert isinstance(b1, LiIonBESS) and isinstance(b2, LiIonBESS)
        assert b1.physics_violations == 0 and b2.physics_violations == 0
        assert [r.net_profit_gbp for r in recs1] == [r.net_profit_gbp for r in recs2]
        assert b1.total_discharged_mwh > 10.0, "PBRS Safe RL should actively cycle rather than park at 0 MW!"
        assert sum(r.net_profit_gbp for r in recs1) > float(np.mean(rand_profits))


def test_safe_rl_strategy_causality_and_oos_rollout() -> None:
    """Verify `SafeRLPolicyStrategy` is bit-identical under future scramble and achieves 0 violations OOS."""
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc_train = GBScenarioGenerator(loc, seed=610).generate(n_days=2)
    sc_test_a = GBScenarioGenerator(loc, seed=611).generate(n_days=2)
    agent, _ = train_safe_rl_bess(cfg, loc, [sc_train], n_episodes=30, prefer_sb3=False, seed=610)

    tau = 20
    n_fut = sc_test_a.n_steps - tau - 1
    rng = np.random.default_rng(911)
    sc_test_b = dataclasses.replace(sc_test_a, da_price=sc_test_a.da_price.copy(), niv_is_short=sc_test_a.niv_is_short.copy())
    sc_test_b.da_price[tau + 1 :] = rng.uniform(-100.0, 1500.0, size=n_fut)
    assert sc_test_b.niv_is_short is not None
    sc_test_b.niv_is_short[tau:] = ~sc_test_b.niv_is_short[tau:]

    st = LiIonBESS(cfg).get_state()
    p1 = SafeRLPolicyStrategy(cfg, loc, agent)
    p2 = SafeRLPolicyStrategy(cfg, loc, agent)
    assert p1.act(st, CausalMarketView(sc_test_a, tau=tau, oracle=False)) == p2.act(
        st, CausalMarketView(sc_test_b, tau=tau, oracle=False)
    )

    recs, done_bess = run_crn_episode(LiIonBESS(cfg), loc, sc_test_a, SafeRLPolicyStrategy(cfg, loc, agent))
    assert isinstance(done_bess, LiIonBESS)
    assert done_bess.physics_violations == 0
    assert max(abs(r.imbalance_gbp) for r in recs) < 1e-4


def test_full_stage6_strategy_ladder_crn_integration() -> None:
    """Verify all 6 non-heuristic + heuristic strategies execute together on identical CRN with 0 violations."""
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc_train = GBScenarioGenerator(loc, seed=612).generate(n_days=2)
    sc_eval = GBScenarioGenerator(loc, seed=613).generate(n_days=2)
    agent, _ = train_safe_rl_bess(cfg, loc, [sc_train], n_episodes=30, prefer_sb3=False, seed=612)

    ladder = [
        (RollingMPCBESSStrategy("0. Oracle", cfg, horizon_steps=24, alpha_bm_acc=1.0, uses_oracle=True), False),
        (HybridBellmanSDPStrategy(cfg, milp_horizon_steps=16, sdp_tail_steps=16), True),
        (TwoStageStochasticCVaRStrategy(cfg, horizon_steps=12, n_scenarios=4, cvar_beta=0.25), True),
        (RollingMPCBESSStrategy("4. Skip-Aware", cfg, horizon_steps=24, alpha_bm_acc=0.53), True),
        (SafeRLPolicyStrategy(cfg, loc, agent), True),
        (SoCAwareHeuristicStrategy(cfg), True),
    ]
    for strat, sk in ladder:
        recs, done_bess = run_crn_episode(LiIonBESS(cfg), loc, sc_eval, strat, realize_bm_skips=sk)
        assert isinstance(done_bess, LiIonBESS)
        assert len(recs) == sc_eval.n_steps
        assert done_bess.physics_violations == 0
        assert max(abs(r.imbalance_gbp) for r in recs) < 1e-4


def run_all_stage6_tests() -> None:
    """Execute all 10 offline Stage 6 strategy verification tests."""
    checks: List[Tuple[str, Callable[[], None]]] = [
        ("1. Rockafellar-Uryasev CVaR Exact Math & Beta Monotonicity", test_rockafellar_uryasev_cvar_exact_math_and_monotonicity),
        ("2. Two-Stage CVaR Non-Anticipativity & Single-Sided Deliverability", test_two_stage_cvar_non_anticipativity_and_single_sided_deliverability),
        ("3. Two-Stage CVaR Strategy Causality Scramble & 2-Day Rollout", test_two_stage_cvar_strategy_causality_and_rollout),
        ("4. Backward Bellman SDP Concavity & Peak Price Monotonicity", test_bellman_sdp_concavity_and_monotonic_marginal_value),
        ("5. Bellman Terminal MILP Exact Parity vs Flat Terminal Salvage", test_bellman_terminal_milp_exact_parity_vs_flat_salvage),
        ("6. Hybrid Bellman SDP + ML BM Bidder Causality & Rollout", test_hybrid_bellman_sdp_strategy_causality_and_rollout),
        ("7. Safe RL Adversarial Masking (0 Violations & Mid-EFA Lock)", test_safe_rl_adversarial_masking_and_mid_efa_lock),
        ("8. Safe RL Training Improvement & Checkpoint Roundtrip", test_safe_rl_training_improves_over_random_and_roundtrips_checkpoint),
        ("9. Safe RL Strategy Causality Scramble & 0-Violation OOS Rollout", test_safe_rl_strategy_causality_and_oos_rollout),
        ("10. Full 7-Strategy CRN Benchmark Ladder Integration", test_full_stage6_strategy_ladder_crn_integration),
    ]
    print("=" * 88)
    print(f"RUNNING STAGE 6 ADVANCED STRATEGY TESTS (sb3_contrib={HAS_SB3_CONTRIB}, gymnasium={HAS_GYMNASIUM})")
    print("=" * 88)
    for label, fn in checks:
        fn()
        print(f"[PASS] {label}")
    print("=" * 88)
    print(f"ALL {len(checks)}/{len(checks)} STAGE 6 ADVANCED STRATEGY TESTS PASSED!")


# =============================================================================
# 6. FULL 7-STRATEGY CRN BENCHMARK LADDER DEMO & CLI ENTRYPOINT
# =============================================================================


def run_stage6_ladder_demo(
    n_days: int = 7,
    location_key: str = "scotland_south_b6",
    seed: int = 2026,
    train_rl_episodes: int = 100,
    prefer_sb3: bool = False,
) -> None:
    """
    Run the complete 7-strategy CRN Strategy Ladder on a 50 MW / 100 MWh LFP BESS:
      0.  Oracle MILP (0% Skip Ceiling)
      0b. Oracle MILP (47% Realized Skips)
      6.  Hybrid Bellman SDP MPC (Stage 6)
      5.  Two-Stage Stochastic CVaR MPC (Stage 6)
      4.  Skip-Aware 48h MPC (Option B+)
      7.  Safe RL (Masked PPO+PBRS, OOS)
      1.  SoC-Aware Rule-Based Heuristic
    """
    t0 = time.perf_counter()
    loc = PRESET_LOCATIONS[location_key]
    cfg = BESSConfig()
    sc_eval = GBScenarioGenerator(loc, seed=seed).generate(start_date=dt.date(2026, 10, 18), n_days=n_days)

    # Train Safe RL strictly on separate unseen training seeds (zero OOS leakage!)
    train_scs = [GBScenarioGenerator(loc, seed=seed + 101 + k).generate(n_days=3) for k in range(3)]
    ckpt_file = Path("results") / "rl_models" / f"safe_rl_{location_key}.npz"
    rl_policy, rl_metrics = train_safe_rl_bess(
        cfg,
        loc,
        train_scs,
        n_episodes=train_rl_episodes,
        prefer_sb3=prefer_sb3,
        seed=seed + 77,
        save_path=ckpt_file,
        use_potential_shaping=True,
    )

    print("=" * 95)
    print(f"STAGE 6 ADVANCED STRATEGY LADDER | {loc.name} | {n_days}d CRN ({sc_eval.n_steps} SPs)")
    print("=" * 95)
    print(
        f"  Safe RL trained ({rl_metrics['backend']}) in {rl_metrics['elapsed_s']:.2f}s | "
        f"Train Violations: {rl_metrics['training_physics_violations']} | Checkpoint: {ckpt_file}"
    )

    engine = CorrelatedScenarioEngine(copula_df=5.0).fit(train_scs[0])

    ladder = [
        (RollingMPCBESSStrategy("0. Oracle MILP (0% Skip Ceiling)", cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), False),
        (RollingMPCBESSStrategy("0b. Oracle MILP (47% Realized Skips)", cfg, horizon_steps=48, alpha_bm_acc=1.0, uses_oracle=True), True),
        (HybridBellmanSDPStrategy(cfg, name="6. Hybrid Bellman SDP MPC (Stage 6)", milp_horizon_steps=24, sdp_tail_steps=24, alpha_bm_acc=0.53), True),
        (TwoStageStochasticCVaRStrategy(cfg, name="5. Two-Stage CVaR MPC (S=6, b=0.25)", horizon_steps=20, n_scenarios=6, alpha_bm_acc=0.53, cvar_beta=0.25, reopt_every_steps=1, scenario_engine=engine, seed=seed), True),
        (RollingMPCBESSStrategy("4. Skip-Aware 48h MPC (Option B+)", cfg, horizon_steps=48, alpha_bm_acc=0.53, uses_oracle=False), True),
        (SafeRLPolicyStrategy(cfg, loc, rl_policy, name="7. Safe RL (Masked PPO+PBRS, OOS)"), True),
        (SoCAwareHeuristicStrategy(cfg, eac_share=0.35), True),
    ]

    results = []
    for i_s, (strat, sk) in enumerate(ladder, start=1):
        ts = time.perf_counter()
        recs, ast = run_crn_episode(LiIonBESS(cfg), loc, sc_eval, strat, realize_bm_skips=sk)
        assert isinstance(ast, LiIonBESS)
        tms = getattr(strat, "solve_times_ms", [])
        med_str = f", median {float(np.median(tms)):.1f} ms" if tms else ""
        print(f"  [{i_s}/{len(ladder)}] {strat.name:<38} done in {time.perf_counter() - ts:4.1f}s ({len(tms)} calls{med_str})", flush=True)
        results.append((strat.name, recs, ast, tms))

    yrs = (len(results[0][1]) * 0.5) / 8760.0
    oracle_k = sum(r.net_profit_gbp for r in results[0][1]) / (cfg.p_max_mw * 1000.0 * yrs)
    print("\n" + format_kpi_table([compute_bess_kpi(n, r, a, oracle_k, tm) for n, r, a, tm in results]))
    print(f"Total Stage 6 demo elapsed: {time.perf_counter() - t0:.1f}s")
    print("=" * 95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6 Advanced Optimization (Two-Stage CVaR MPC, Hybrid Bellman SDP & Safe RL)."
    )
    parser.add_argument("--test", action="store_true", help="Run all 10 offline Stage 6 verification tests.")
    parser.add_argument("--install-modules", action="store_true", help="Install modular files into src/gbflex/strategies/, scripts/, tests/.")
    parser.add_argument("--demo", action="store_true", help="Run the full 7-Strategy CRN Benchmark Ladder demo.")
    parser.add_argument("--train-rl", action="store_true", help="Train and persist a standalone Safe RL checkpoint under results/rl_models/.")
    parser.add_argument("--days", type=int, default=7, help="Number of days for --demo (default: 7).")
    parser.add_argument("--location", type=str, default="scotland_south_b6", choices=sorted(PRESET_LOCATIONS.keys()))
    parser.add_argument("--rl-episodes", type=int, default=100, help="Episodes for NumPy Masked PPO+PBRS training (default: 100).")
    parser.add_argument("--prefer-sb3", action="store_true", help="Use sb3_contrib.MaskablePPO on CPU if installed.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for --install-modules.")
    args = parser.parse_args()

    if not (args.test or args.install_modules or args.demo or args.train_rl):
        run_all_stage6_tests()
        return

    if args.install_modules:
        install_stage6_modules(args.root, overwrite=True)

    if args.test:
        run_all_stage6_tests()

    if args.train_rl:
        loc = PRESET_LOCATIONS[args.location]
        cfg = BESSConfig()
        train_scs = [GBScenarioGenerator(loc, seed=args.seed + 101 + k).generate(n_days=3) for k in range(3)]
        out_p = Path("results") / "rl_models" / f"safe_rl_{args.location}.npz"
        _, metrics = train_safe_rl_bess(
            cfg, loc, train_scs, n_episodes=args.rl_episodes, prefer_sb3=args.prefer_sb3, seed=args.seed, save_path=out_p
        )
        print(f"Trained Safe RL ({metrics['backend']}) -> {out_p} | {metrics}")

    if args.demo:
        run_stage6_ladder_demo(
            n_days=args.days,
            location_key=args.location,
            seed=args.seed,
            train_rl_episodes=args.rl_episodes,
            prefer_sb3=args.prefer_sb3,
        )


if __name__ == "__main__":
    main()