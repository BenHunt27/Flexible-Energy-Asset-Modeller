"""
Comprehensive Verification & Regression Suite for `gb_flex_sim.py`
==================================================================

Covers the testing gaps beyond the 6 built-in invariants in `gb_flex_sim.py`:
  1. MILP-to-Settlement Financial Reconciliation (BESS, Electrolyser, H2-Mn)
  2. EAC Day-1 Non-Splitting, 4-Hour EFA Locking & Negative DRH Pricing
  3. RollingMPCBESSStrategy Causality & EFA-Transition Re-Optimization
  4. Exact ASTM E1049-85 Rainflow Counting & Nonlinear DoD Fade Scaling
  5. Multi-Step Xu Virtual Bucket Sync & Article 18 `adj4` CREV Recovery Queue
  6. Electrolyser 3-Mode Transitions, Cold Starts, LCHS Gate & Concave Part-Load SEC
  7. H2-Mn Negative-Price Mutual Exclusion & Ofgem LDES Cap-and-Floor (All 4 Regimes)
  8. Regional GB Policy Switches (SBC 3A/3AA/3AA_max, P462, TNUoS Credits, DUoS, BICS)
  9. Common Random Numbers (CRN) Bit-Identical Reproducibility & Full-Year DST Count

Run with pytest (recommended):
    pytest -v test_gb_flex_sim.py

Or run standalone without pytest:
    python test_gb_flex_sim.py
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

from gb_flex_sim import (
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
    PRESET_LOCATIONS,
    RollingMPCBESSStrategy,
    SBCRegime,
    build_gb_settlement_calendar,
    compute_rainflow_fade_pct,
    rainflow_cycle_counts,
    run_crn_episode,
    run_invariant_tests,
    solve_bess_selective_binary_milp,
    solve_electrolyser_3mode_milp,
    solve_h2mn_flow_milp,
)


# =============================================================================
# 1. MILP-TO-SETTLEMENT RECONCILIATION (CATCHES SIGN / DT / EFFICIENCY MISMATCHES)
# =============================================================================


def test_bess_milp_reconciles_with_market_env() -> None:
    """
    Under zero self-discharge, zero aux, zero frequency draw, zero BM skips, and
    a single 4-hour EFA block, the HiGHS BESS MILP objective must match realized
    GBMarketEnv (wholesale + EAC + Xu degradation) profit within MIP tolerance.
    """
    cfg = BESSConfig(eta_self=1.0, p_aux_mw=0.0, soc_init_frac=0.50)
    loc = dataclasses.replace(
        PRESET_LOCATIONS["south_wales_z21"],
        wider_gen_tnuos_gbp_per_mw_yr=0.0,
        active_boundary=BoundaryZone.NONE,
    )
    sc = GBScenarioGenerator(loc, seed=42).generate(n_days=2)
    # Isolate a single contiguous 8-SP EFA block with zero frequency draw
    blk0 = sc.efa_block_id[0]
    n_blk = int(np.sum(sc.efa_block_id == blk0))
    sc_blk = dataclasses.replace(
        sc,
        n_steps=n_blk,
        timestamp_utc=sc.timestamp_utc[:n_blk],
        settlement_date=sc.settlement_date[:n_blk],
        settlement_period=sc.settlement_period[:n_blk],
        efa_block_id=sc.efa_block_id[:n_blk],
        da_price=np.array([15.0, -20.0, 10.0, 25.0, 95.0, 140.0, 120.0, 60.0])[:n_blk],
        id_price=sc.id_price[:n_blk],
        sip_price=sc.sip_price[:n_blk],
        bm_offer_price=sc.bm_offer_price[:n_blk],
        bm_bid_price=sc.bm_bid_price[:n_blk],
        eac_dcl=sc.eac_dcl[:n_blk],
        eac_dch=sc.eac_dch[:n_blk],
        eac_dml=sc.eac_dml[:n_blk],
        eac_dmh=sc.eac_dmh[:n_blk],
        eac_drl=sc.eac_drl[:n_blk],
        eac_drh=sc.eac_drh[:n_blk],
        eac_qr_pos=sc.eac_qr_pos[:n_blk],
        eac_sr_pos=sc.eac_sr_pos[:n_blk],
        grid_ci_g_per_kwh=sc.grid_ci_g_per_kwh[:n_blk],
        boundary_constrained=np.zeros(n_blk, dtype=bool),
        curtailment_cap_mw=sc.curtailment_cap_mw[:n_blk],
        freq_energy_draw_pu=np.zeros(n_blk, dtype=np.float64),
        bm_skip_uniform=sc.bm_skip_uniform[:n_blk],
        forecast_noise_matrix=sc.forecast_noise_matrix[:n_blk],
        causal_forecasts={},
    )

    bess = LiIonBESS(cfg)
    fc = CausalMarketView(sc_blk, tau=0, oracle=True).get_forecast_window(n_blk)
    sol = solve_bess_selective_binary_milp(
        cfg=cfg,
        fc=fc,
        e_init_mwh=bess.e_mwh,
        terminal_value_gbp_per_mwh=0.0,
        enable_eac=True,
        enable_bm=False,
        selective_binary=True,
        e_init_seg=bess.e_seg_mwh,
    )
    assert sol["success"], "BESS MILP failed to solve."

    env = GBMarketEnv(bess, loc, sc_blk, realize_bm_skips=False)
    env.reset()
    base = sol["action0"]
    for t in range(n_blk):
        act = AssetAction(
            p_ch_wh=float(max(0.0, sol["p_ch_wh"][t])),
            p_dis_wh=float(max(0.0, sol["p_dis_wh"][t])),
            r_dcl=base.r_dcl,
            r_dch=base.r_dch,
            r_dml=base.r_dml,
            r_dmh=base.r_dmh,
            r_drl=base.r_drl,
            r_drh=base.r_drh,
            r_qr_pos=base.r_qr_pos,
            r_sr_pos=base.r_sr_pos,
        )
        env.step(act)

    # Compare MILP objective against realized WH + EAC + Xu wear (excluding AAHEDC levy)
    realized_core_gbp = sum(r.wholesale_gbp + r.eac_gbp + r.deg_gbp for r in env.records)
    realized_imb_gbp = sum(abs(r.imbalance_gbp) for r in env.records)
    assert realized_imb_gbp < 1e-5, f"Expected zero imbalance, got £{realized_imb_gbp:.4f}"
    assert abs(sol["objective_gbp"] - realized_core_gbp) < 5.0, (
        f"BESS MILP objective (£{sol['objective_gbp']:.2f}) diverged from "
        f"GBMarketEnv realized (£{realized_core_gbp:.2f})"
    )


def test_electrolyser_milp_reconciles_with_market_env() -> None:
    """
    Verify single-step 3-mode Electrolyser MILP objective (net of terminal tank
    salvage) matches GBMarketEnv realized net profit to numerical precision.
    """
    cfg = ElectrolyserConfig()
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc = GBScenarioGenerator(loc, seed=101).generate(n_days=1)
    # Low price & low CI so electrolyser runs ON purely on wholesale (no BM bid)
    sc.da_price[0] = 25.0
    sc.grid_ci_g_per_kwh[0] = 20.0
    sc.boundary_constrained[0] = False

    fc = CausalMarketView(sc, tau=0, oracle=True).get_forecast_window(1)
    elec = ElectrolyserAsset(cfg)
    elec.reset()
    elec.mode = 0  # Force OFF -> ON cold start to verify cold-start cost alignment too!

    sol = solve_electrolyser_3mode_milp(
        cfg=cfg, location=loc, fc=fc, prev_mode=0, h2_tank_init_kg=elec.h2_tank_kg
    )
    assert sol["success"] and sol["action0"].elec_mode == 2

    env = GBMarketEnv(elec, loc, sc, realize_bm_skips=False)
    env.reset()
    elec.mode = 0
    _, _, _, rec = env.step(sol["action0"])

    net_h2_rev = cfg.lcha_strike_gbp_per_kg - cfg.water_consumables_gbp_per_kg
    milp_step_profit = sol["objective_gbp"] - 0.35 * net_h2_rev * elec.h2_tank_kg
    assert elec.cold_starts == 1
    assert abs(milp_step_profit - rec.net_profit_gbp) < 1e-3, (
        f"Electrolyser MILP (£{milp_step_profit:.4f}) != Env (£{rec.net_profit_gbp:.4f})"
    )


def test_h2mn_milp_reconciles_with_market_env() -> None:
    """
    Verify H2-Mn MILP pumping-adjusted objective matches GBMarketEnv realized
    wholesale + stack wear cashflows (and zero imbalance) on a single step.
    """
    cfg = H2MnFlowConfig()
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc = GBScenarioGenerator(loc, seed=102).generate(n_days=1)
    sc.da_price[0] = 150.0  # Strong export price
    sc.boundary_constrained[0] = False

    fc = CausalMarketView(sc, tau=0, oracle=True).get_forecast_window(1)
    flow = H2MnFlowBattery(cfg)
    sol = solve_h2mn_flow_milp(
        cfg=cfg,
        fc=fc,
        e_init_mwh=flow.e_mwh,
        alpha_bm_acc=0.0,  # Wholesale only
        terminal_value_gbp_per_mwh=0.0,
    )
    assert sol["success"] and sol["action0"].p_dis_wh > 40.0

    env = GBMarketEnv(flow, loc, sc, realize_bm_skips=False)
    env.reset()
    _, _, _, rec = env.step(sol["action0"])

    env_core = rec.wholesale_gbp + rec.deg_gbp
    assert abs(rec.imbalance_gbp) < 1e-6, f"Phantom H2-Mn imbalance: £{rec.imbalance_gbp:.4f}"
    assert abs(sol["objective_gbp"] - env_core) < 1e-3, (
        f"H2-Mn MILP (£{sol['objective_gbp']:.4f}) != Env (£{env_core:.4f})"
    )


# =============================================================================
# 2. EAC DAY-1 NON-SPLITTING, 4-HOUR EFA LOCKING & NEGATIVE DRH PRICING
# =============================================================================


def test_eac_day1_non_splitting_and_efa_block_locking() -> None:
    """
    Verify:
    - Submitting both Response & Reserve simultaneously zeroes out the smaller group.
    - Mid-EFA-block changes to EAC bids are ignored until the next 4-hour block.
    - Negative DRH clearing price produces negative EAC revenue (provider pays NESO).
    """
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc = GBScenarioGenerator(loc, seed=55).generate(n_days=1)
    sc.freq_energy_draw_pu[:] = 0.0
    sc.eac_drh[:] = -10.0  # Provider pays £10/MW/h

    env = GBMarketEnv(LiIonBESS(BESSConfig()), loc, sc, realize_bm_skips=False)
    env.reset()

    # Step 0 (start of block 0): Response (20 MW) > Reserve (10 MW) -> Reserve zeroed
    _, _, _, rec0 = env.step(AssetAction(r_dcl=20.0, r_qr_pos=10.0))
    assert env.locked_eac.r_dcl == 20.0
    assert env.locked_eac.r_qr_pos == 0.0
    assert abs(rec0.eac_gbp - (20.0 * sc.eac_dcl[0] * 0.5)) < 1e-6

    # Step 1 (still block 0): Attempt to switch to Reserve mid-block -> ignored!
    assert sc.efa_block_id[1] == sc.efa_block_id[0]
    env.step(AssetAction(r_dcl=0.0, r_qr_pos=30.0))
    assert env.locked_eac.r_dcl == 20.0
    assert env.locked_eac.r_qr_pos == 0.0

    # Advance to start of next EFA block
    while sc.efa_block_id[env.t] == sc.efa_block_id[0]:
        env.step(AssetAction())

    # New block: Reserve (25 MW) > Response (5 MW) -> Response zeroed
    env.step(AssetAction(r_dcl=5.0, r_qr_pos=25.0))
    assert env.locked_eac.r_dcl == 0.0
    assert env.locked_eac.r_qr_pos == 25.0

    # Advance to next EFA block and test negative DRH cashflow sign
    cur_blk = sc.efa_block_id[env.t - 1]
    while sc.efa_block_id[env.t] == cur_blk:
        env.step(AssetAction())
    _, _, _, rec_drh = env.step(AssetAction(r_drh=10.0))
    assert abs(rec_drh.eac_gbp - (-50.0)) < 1e-6, f"Expected -£50 DRH cost, got £{rec_drh.eac_gbp}"

    # Verify single-binary MILP dominance pruning still selects Reserve when QR+ beats Response
    fc_resv = CausalMarketView(sc, tau=0, oracle=True).get_forecast_window(8)
    fc_resv["eac_dcl"][:] = 2.0
    fc_resv["eac_dch"][:] = 0.0
    fc_resv["eac_dml"][:] = 3.0
    fc_resv["eac_dmh"][:] = 0.0
    fc_resv["eac_drl"][:] = 4.0
    fc_resv["eac_drh"][:] = -8.0
    fc_resv["eac_qr_pos"][:] = 25.0  # Reserve strictly beats Response
    fc_resv["eac_sr_pos"][:] = 1.0
    sol_resv = solve_bess_selective_binary_milp(
        BESSConfig(), fc_resv, e_init_mwh=50.0, enable_eac=True, enable_bm=False
    )
    assert sol_resv["success"]
    a_r = sol_resv["action0"]
    assert a_r.r_qr_pos > 10.0 and (a_r.r_dcl + a_r.r_dml + a_r.r_drl) < 1e-6


# =============================================================================
# 3. ROLLING MPC CAUSALITY & EFA-TRANSITION RE-OPTIMIZATION TRIGGER
# =============================================================================


def test_rolling_mpc_causality_and_efa_reopt_trigger() -> None:
    """
    Verify:
    - RollingMPCBESSStrategy (oracle=False) produces bit-identical actions when
      all realized market arrays at t > tau are scrambled.
    - Even with a huge `reopt_every_steps`, RollingMPCBESSStrategy automatically
      re-solves on every 4-hour EFA block transition so EAC bids never go stale.
    """
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc_a = GBScenarioGenerator(loc, seed=314).generate(n_days=3)
    tau = 16
    rng = np.random.default_rng(777)
    n_fut = sc_a.n_steps - tau - 1
    sc_b = dataclasses.replace(
        sc_a,
        da_price=sc_a.da_price.copy(),
        bm_bid_price=sc_a.bm_bid_price.copy(),
        bm_offer_price=sc_a.bm_offer_price.copy(),
        eac_dcl=sc_a.eac_dcl.copy(),
        boundary_constrained=sc_a.boundary_constrained.copy(),
        niv_is_short=sc_a.niv_is_short.copy() if sc_a.niv_is_short is not None else None,
    )
    sc_b.da_price[tau + 1 :] = rng.uniform(-300.0, 2000.0, size=n_fut)
    sc_b.bm_bid_price[tau + 1 :] = rng.uniform(-300.0, 300.0, size=n_fut)
    sc_b.bm_offer_price[tau + 1 :] = rng.uniform(0.0, 3000.0, size=n_fut)
    sc_b.eac_dcl[tau + 1 :] = rng.uniform(0.0, 100.0, size=n_fut)
    sc_b.boundary_constrained[tau + 1 :] = ~sc_b.boundary_constrained[tau + 1 :]
    if sc_b.niv_is_short is not None:
        sc_b.niv_is_short[tau:] = ~sc_b.niv_is_short[tau:]

    state = LiIonBESS(cfg).get_state()
    mpc_a = RollingMPCBESSStrategy("MPC-A", cfg, horizon_steps=48, uses_oracle=False)
    mpc_b = RollingMPCBESSStrategy("MPC-B", cfg, horizon_steps=48, uses_oracle=False)
    act_a = mpc_a.act(state, CausalMarketView(sc_a, tau=tau, oracle=False))
    act_b = mpc_b.act(state, CausalMarketView(sc_b, tau=tau, oracle=False))
    assert act_a == act_b, "RollingMPCBESSStrategy leaked future realized data!"

    # Pure EFA transition trigger check across 20 SPs (~3 distinct EFA blocks; SoC-drift trigger disabled)
    mpc_efa = RollingMPCBESSStrategy(
        "MPC-EFA", cfg, horizon_steps=24, reopt_every_steps=99, soc_drift_reopt_mwh=1e9
    )
    env = GBMarketEnv(LiIonBESS(cfg), loc, sc_a)
    st = env.reset()
    n_test = 20
    for _ in range(n_test):
        a = mpc_efa.act(st, env.get_causal_view(oracle=False))
        st, _, _, _ = env.step(a)
    n_distinct_efa = len(np.unique(sc_a.efa_block_id[:n_test]))
    assert len(mpc_efa.solve_times_ms) == n_distinct_efa, (
        f"Expected {n_distinct_efa} EFA-boundary solves, got {len(mpc_efa.solve_times_ms)}"
    )


# =============================================================================
# 4. EXACT ASTM E1049-85 RAINFLOW COUNTING & NONLINEAR FADE SCALING
# =============================================================================


def test_rainflow_astm_reference_path_and_nonlinearity() -> None:
    """
    Verify ASTM E1049-85 4-point stack output on the reference 6-point SoC path
    [0.20, 0.90, 0.60, 0.75, 0.15, 0.85] and confirm 1 deep 100% cycle causes
    strictly more cycle fade than 5 shallow 20% cycles of identical MWh throughput.
    """
    ref_path = [0.20, 0.90, 0.60, 0.75, 0.15, 0.85]
    cycles = rainflow_cycle_counts(ref_path)
    full_cycles = [(round(d, 4), c) for d, c in cycles if c == 1.0]
    half_cycles = sorted((round(d, 4), c) for d, c in cycles if c == 0.5)

    assert full_cycles == [(0.15, 1.0)], f"Unexpected full cycles: {full_cycles}"
    assert half_cycles == [(0.70, 0.5), (0.70, 0.5), (0.75, 0.5)], f"Unexpected half cycles: {half_cycles}"

    # Nonlinearity: 1 full 0->1->0 cycle vs 5 shallow 0.4->0.6->0.4 cycles (same 2.0 total swing)
    deep_trace = [0.0, 1.0, 0.0]
    shallow_trace = [0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4]
    rf_deep = compute_rainflow_fade_pct(deep_trace, xu_f=5.24e-4, xu_beta=2.03, calendar_fade_pct_per_yr=0.0, n_steps=10)
    rf_shallow = compute_rainflow_fade_pct(shallow_trace, xu_f=5.24e-4, xu_beta=2.03, calendar_fade_pct_per_yr=0.0, n_steps=10)
    # Ratio should equal 1^2.03 / (5 * 0.2^2.03) ~= 5.248x
    ratio = rf_deep["cycle_fade_pct"] / rf_shallow["cycle_fade_pct"]
    expected_ratio = 1.0 / (5.0 * (0.2 ** 2.03))
    assert abs(ratio - expected_ratio) < 1e-4, f"Rainflow nonlinearity ratio {ratio:.4f} != {expected_ratio:.4f}"


# =============================================================================
# 5. MULTI-STEP XU BUCKET SYNC & ARTICLE 18 `adj4` RECOVERY QUEUE
# =============================================================================


def test_bess_xu_bucket_sync_and_adj4_crev_queue() -> None:
    """
    Verify:
    - Across a noisy 48-SP episode with self-discharge and frequency draws,
      sum(e_seg_mwh) remains synchronized with (e_mwh - e_min_mwh) at every step.
    - A frequency drawdown breaching e_min + CREV_low queues an adj4 recovery
      obligation that matures exactly 4 Settlement Periods later.
    """
    cfg = BESSConfig()
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc = GBScenarioGenerator(loc, seed=88).generate(n_days=1)
    bess = LiIonBESS(cfg)
    env = GBMarketEnv(bess, loc, sc)
    st = env.reset()
    strat = RollingMPCBESSStrategy("MPC", cfg, horizon_steps=48, reopt_every_steps=4)
    seg_cap = cfg.e_usable_mwh / cfg.n_xu_segments

    for _ in range(sc.n_steps):
        act = strat.act(st, env.get_causal_view(oracle=False))
        st, _, _, _ = env.step(act)
        usable = bess.e_mwh - cfg.e_min_mwh
        assert abs(float(np.sum(bess.e_seg_mwh)) - usable) < 1e-6
        assert np.all(bess.e_seg_mwh >= -1e-9)
        assert np.all(bess.e_seg_mwh <= seg_cap + 1e-6)

    # Test adj4 queue 4-SP lag directly
    bess_q = LiIonBESS(BESSConfig(soc_init_frac=0.10, eta_self=1.0))  # 10 MWh (e_min = 5 MWh)
    eac_act = AssetAction(r_dcl=20.0)  # CREV_low = (1.2/0.92)*5 = 6.52 MWh -> e_min+CREV = 11.52 MWh
    phys = bess_q.step_physics(0.0, 0.0, eac_action=eac_act, freq_draw_pu=0.10)  # 2 MWh draw
    assert phys["crev_breach_mwh"] > 3.0
    # Breach sits at the tail of the 4-SP queue; 3 idle steps bring it to slot 0 (due at t+4)
    for _ in range(3):
        assert bess_q.get_state()["pending_adj4_mwh"] == 0.0
        bess_q.step_physics(0.0, 0.0, eac_action=AssetAction(), freq_draw_pu=0.0)
    assert abs(bess_q.get_state()["pending_adj4_mwh"] - phys["crev_breach_mwh"]) < 1e-6


# =============================================================================
# 6. ELECTROLYSER 3-MODE TRANSITIONS, LCHS GATE & CONCAVE PART-LOAD SEC
# =============================================================================


def test_electrolyser_physics_cold_start_lchs_and_concave_sec() -> None:
    """
    Verify:
    - Peak efficiency (lowest kWh/kg SEC) occurs at 40% part load (8 MW on 20 MW PEM),
      strictly better than 15% minimum load and 100% full load.
    - OFF -> ON triggers £350 cold start; HOT_STANDBY -> ON incurs 0 cold starts.
    - `enforce_lchs_v4=True` drops ON -> HOT_STANDBY when `lchs_eligible=False`.
    - H2 tank overflow is clamped cleanly at `h2_tank_max_kg`.
    """
    cfg = ElectrolyserConfig()
    elec = ElectrolyserAsset(cfg)

    # Concave part-load SEC check (stack kWh per kg H2)
    def stack_sec(p_mw: float) -> float:
        kg = elec.h2_production_kg(p_mw)
        return (p_mw * 0.5 * 1000.0) / kg

    sec_15 = stack_sec(3.0)   # 15%
    sec_40 = stack_sec(8.0)   # 40% optimal part load (~50.44 kWh/kg)
    sec_100 = stack_sec(20.0) # 100% full load (~54.35 kWh/kg)
    assert sec_40 < sec_15 and sec_40 < sec_100
    assert abs(sec_40 - 50.44) < 0.25 and abs(sec_100 - 54.35) < 0.25

    # Warm start (HOT_STANDBY -> ON) vs Cold start (OFF -> ON)
    elec.reset()  # Starts in mode=1 (HOT_STANDBY)
    out_warm = elec.step_physics(10.0, 0.0, AssetAction(), 0.0, elec_mode=2, lchs_eligible=True)
    assert out_warm["cold_start"] == 0.0 and elec.cold_starts == 0

    elec.step_physics(0.0, 0.0, AssetAction(), 0.0, elec_mode=0, lchs_eligible=True)  # Shut OFF
    out_cold = elec.step_physics(10.0, 0.0, AssetAction(), 0.0, elec_mode=2, lchs_eligible=True)
    assert out_cold["cold_start"] == 1.0 and elec.cold_starts == 1

    # LCHS v4 rejection forces HOT_STANDBY with 0 H2 produced
    out_rej = elec.step_physics(15.0, 0.0, AssetAction(), 0.0, elec_mode=2, lchs_eligible=False)
    assert elec.mode == 1 and out_rej["h2_prod_kg"] == 0.0

    # Tank overflow clamp
    elec.h2_tank_kg = cfg.h2_tank_max_kg - 5.0
    out_full = elec.step_physics(20.0, 0.0, AssetAction(), 0.0, elec_mode=2, h2_offtake_kg=0.0, lchs_eligible=True)
    assert abs(elec.h2_tank_kg - cfg.h2_tank_max_kg) < 1e-6
    assert abs(out_full["h2_prod_kg"] - 5.0) < 1e-6


# =============================================================================
# 7. H2-MN NEGATIVE-PRICE EXCLUSION & OFGEM LDES CAP-AND-FLOOR (ALL 4 REGIMES)
# =============================================================================


def test_h2mn_negative_price_exclusion_and_ldes_cap_and_floor() -> None:
    """
    Verify:
    - H2-Mn Selective-Binary MILP prevents simultaneous charge/discharge at -£200/MWh
      even when starting completely full (where an unguarded LP burns fake heat).
    - Ofgem LDES Cap-and-Floor handles all 4 payoff regimes accurately.
    """
    cfg = H2MnFlowConfig(stack_wear_gbp_per_mwh=0.0, soc_init_frac=0.95)
    fc_neg = {
        "da_price": np.array([-200.0, -200.0, 120.0, 120.0]),
        "bm_bid_price": np.array([-200.0, -200.0, 80.0, 80.0]),
        "bm_offer_price": np.array([0.0, 0.0, 160.0, 160.0]),
        "curtailment_cap_mw": np.full(4, 100.0),
        "boundary_constrained": np.zeros(4, dtype=bool),
    }
    sol = solve_h2mn_flow_milp(cfg, fc_neg, e_init_mwh=cfg.e_high_mwh, terminal_value_gbp_per_mwh=0.0)
    assert sol["success"]
    a0 = sol["action0"]
    assert min(a0.p_ch_wh + a0.p_bid_bm, a0.p_dis_wh + a0.p_off_bm) < 1e-6

    flow = H2MnFlowBattery(H2MnFlowConfig())
    # 1. Below Floor & meets MAT (>=95%) -> topped up to £85k
    r1 = flow.apply_ldes_cap_and_floor(60_000.0, realized_availability=0.98)
    assert r1["regime"] == "FLOOR_TOPUP" and abs(r1["settled_gbp_per_mw_yr"] - 85_000.0) < 1e-6
    # 2. Below Floor & FAILS MAT (<95%) -> NO floor top-up!
    r2 = flow.apply_ldes_cap_and_floor(60_000.0, realized_availability=0.90)
    assert r2["regime"] == "MERCHANT_BAND" and abs(r2["settled_gbp_per_mw_yr"] - 60_000.0) < 1e-6
    # 3. Inside Merchant Band -> 1-for-1
    r3 = flow.apply_ldes_cap_and_floor(120_000.0, realized_availability=0.98)
    assert r3["regime"] == "MERCHANT_BAND" and abs(r3["settled_gbp_per_mw_yr"] - 120_000.0) < 1e-6
    # 4. Above Soft Cap (£200k vs £155k cap) -> £155k + 30% * £45k = £168.5k
    r4 = flow.apply_ldes_cap_and_floor(200_000.0, realized_availability=0.98)
    assert r4["regime"] == "SOFT_CAP_SHARE" and abs(r4["settled_gbp_per_mw_yr"] - 168_500.0) < 1e-6


# =============================================================================
# 8. GB POLICY SWITCHES: SBC REGIMES, P462, TNUOS CREDITS, DUOS & BICS CLIFF
# =============================================================================


def test_gb_policy_switches_sbc_p462_tnuos_duos_and_bics() -> None:
    """
    Verify every regional/regulatory policy knob moves market economics in the
    exact direction specified by late-2026 GB rules.
    """
    loc_b4 = PRESET_LOCATIONS["scotland_north_b4"]
    sc_base = GBScenarioGenerator(loc_b4, seed=2026).generate(n_days=7)
    sc_p462 = GBScenarioGenerator(
        dataclasses.replace(loc_b4, p462_active=True), seed=2026
    ).generate(n_days=7)

    # P462 compresses negative BM subsidy bid floors (mean constrained bid becomes higher / less negative)
    con_mask = sc_base.boundary_constrained
    assert np.any(con_mask)
    assert float(np.mean(sc_p462.bm_bid_price[con_mask])) > float(np.mean(sc_base.bm_bid_price[con_mask])) + 20.0

    # SBC regimes behind active constraint: 3A (0.15) < 3AA_max (0.45) < 3AA (0.65); offers blocked (0.05)
    t_con = int(np.where(con_mask)[0][0])
    acc_by_sbc = {}
    for regime in (SBCRegime.OPT_3A, SBCRegime.OPT_3AA_MAX, SBCRegime.OPT_3AA):
        env_sbc = GBMarketEnv(LiIonBESS(BESSConfig()), dataclasses.replace(loc_b4, sbc_regime=regime), sc_base)
        acc_by_sbc[regime] = env_sbc._effective_bm_acceptance(t_con, is_bid=True)
        assert abs(env_sbc._effective_bm_acceptance(t_con, is_bid=False) - 0.05) < 1e-9
    assert acc_by_sbc[SBCRegime.OPT_3A] < acc_by_sbc[SBCRegime.OPT_3AA_MAX] < acc_by_sbc[SBCRegime.OPT_3AA]

    # TNUoS locational credit (Southern Nursling > 0) vs charge (North Scotland < 0) on idle step
    sc_idle = GBScenarioGenerator(PRESET_LOCATIONS["southern_nursling"], seed=1).generate(n_days=1)
    env_south = GBMarketEnv(LiIonBESS(BESSConfig()), PRESET_LOCATIONS["southern_nursling"], sc_idle)
    env_north = GBMarketEnv(LiIonBESS(BESSConfig()), PRESET_LOCATIONS["scotland_north_b4"], sc_idle)
    env_south.reset()
    env_north.reset()
    _, _, _, r_s = env_south.step(AssetAction())
    _, _, _, r_n = env_north.step(AssetAction())
    assert r_s.levies_gbp > 0.0, "Southern England transmission BESS should receive a TNUoS credit."
    assert r_n.levies_gbp < 0.0, "North Scotland transmission BESS should pay a TNUoS charge."

    # Distribution-connected BESS pays DUoS import charge and 0 Wider Gen TNUoS
    loc_dist = LocationConfig(
        name="Dist Test",
        tnuos_gen_zone=2,
        tnuos_dem_zone=1,
        connection_voltage="distribution",
        wider_gen_tnuos_gbp_per_mw_yr=6_750.0,  # Must be ignored for distribution-connected!
        duos_import_gbp_per_mwh=12.0,
    )
    env_dist = GBMarketEnv(LiIonBESS(BESSConfig()), loc_dist, sc_idle)
    env_dist.reset()
    _, _, _, r_d = env_dist.step(AssetAction(p_ch_wh=20.0))  # 10 MWh import -> 10 * (0.42 + 12.0) = £124.20
    assert abs(r_d.levies_gbp - (-124.20)) < 1e-4

    # Electrolyser BICS/EII levy cliff (£61.00 - £3.20 = £57.80/MWh differential)
    sc_el = GBScenarioGenerator(loc_b4, seed=2).generate(n_days=1)
    sc_el.grid_ci_g_per_kwh[0] = 20.0
    el_cfg = ElectrolyserConfig()
    env_ex = GBMarketEnv(ElectrolyserAsset(el_cfg), dataclasses.replace(loc_b4, bics_eii_exempt=True), sc_el)
    env_gr = GBMarketEnv(ElectrolyserAsset(el_cfg), dataclasses.replace(loc_b4, bics_eii_exempt=False), sc_el)
    env_ex.reset()
    env_gr.reset()
    act_el = AssetAction(elec_mode=2, elec_power_mw=10.0)
    _, _, _, r_ex = env_ex.step(act_el)
    _, _, _, r_gr = env_gr.step(act_el)
    mwh_in = abs(r_ex.p_net_metered) * 0.5
    levy_diff_per_mwh = (r_ex.levies_gbp - r_gr.levies_gbp) / mwh_in
    assert abs(levy_diff_per_mwh - 57.80) < 1e-4


# =============================================================================
# 9. CRN REPRODUCIBILITY & FULL-YEAR UK DST SETTLEMENT PERIOD COUNT
# =============================================================================


def test_crn_reproducibility_and_full_year_dst_calendar() -> None:
    """
    Verify:
    - Two identical CRN runs produce bit-identical settlement cashflows quickly
      without hitting non-deterministic wall-clock timeouts.
    - Full calendar year 2026 contains exactly 17,520 half-hourly SPs (365 * 48)
      with strictly monotonic 30-minute UTC increments across both DST switches.
    """
    loc = PRESET_LOCATIONS["scotland_south_b6"]
    sc1 = GBScenarioGenerator(loc, seed=2026).generate(n_days=1)
    sc2 = GBScenarioGenerator(loc, seed=2026).generate(n_days=1)
    cfg = BESSConfig()

    bess1 = LiIonBESS(cfg)
    bess2 = LiIonBESS(cfg)
    strat1 = RollingMPCBESSStrategy("MPC", cfg, horizon_steps=48, node_limit=10_000)
    strat2 = RollingMPCBESSStrategy("MPC", cfg, horizon_steps=48, node_limit=10_000)
    recs1, _ = run_crn_episode(bess1, loc, sc1, strat1)
    recs2, _ = run_crn_episode(bess2, loc, sc2, strat2)
    assert [r.net_profit_gbp for r in recs1] == [r.net_profit_gbp for r in recs2]
    # Prove the fast run genuinely solved and dispatched with zero physics violations
    assert bess1.physics_violations == 0
    assert len(strat1.solve_times_ms) >= 6
    assert bess1.total_discharged_mwh > 10.0
    assert sum(r.eac_gbp for r in recs1) > 100.0
    assert sum(r.net_profit_gbp for r in recs1) > 0.0
    assert float(np.median(strat1.solve_times_ms)) < 2000.0

    cal_2026 = build_gb_settlement_calendar(dt.date(2026, 1, 1), n_days=365)
    assert len(cal_2026["timestamp_utc"]) == 17_520
    assert bool(np.all(np.diff(cal_2026["timestamp_utc"].astype(np.int64)) == 30))


# =============================================================================
# 10. BUILT-IN INVARIANTS WRAPPER (RUNS ALL 6 CORE INVARIANTS INSIDE PYTEST)
# =============================================================================


def test_builtin_six_invariants() -> None:
    """Ensure `pytest` also executes all 6 built-in physics/causality/RL invariants."""
    assert run_invariant_tests() is True


# =============================================================================
# 11. REAL IMBALANCE CASHOUT SIGN & >100 MW NESO DFR UNIT CAP
# =============================================================================


def test_imbalance_cashout_sign_and_large_unit_dfr_cap() -> None:
    """
    Verify:
    - Contracting a 20 MW wholesale export when completely empty during a £500/MWh
      SIP spike triggers an exact -£5,000 imbalance cashout penalty.
    - On a 150 MW BESS, NESO's 100 MW DFR cap constrains dynamic response while
      still allowing >100 MW Reserve (QR+) when uncapped Reserve outpays DFR.
    """
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc = GBScenarioGenerator(loc, seed=99).generate(n_days=1)
    sc.da_price[0] = 80.0
    sc.sip_price[0] = 500.0
    sc.freq_energy_draw_pu[0] = 0.0

    # Empty battery (5 MWh == e_min_mwh) selling 20 MW (10 MWh) -> 10 MWh short @ £500/MWh
    cfg_empty = BESSConfig(eta_self=1.0, p_aux_mw=0.0, soc_init_frac=0.05)
    env = GBMarketEnv(LiIonBESS(cfg_empty), loc, sc, realize_bm_skips=False)
    env.reset()
    _, _, _, rec = env.step(AssetAction(p_dis_wh=20.0))
    assert abs(rec.imbalance_gbp - (-5_000.0)) < 1e-4, f"Expected -£5,000 cashout, got £{rec.imbalance_gbp:.2f}"
    assert rec.net_profit_gbp < 0.0

    # 150 MW transmission BESS: DFR capped at 100 MW, Reserve uncapped up to 150 MW
    cfg_150 = BESSConfig(p_max_mw=150.0, e_max_mwh=300.0, dfr_unit_cap_mw=100.0, soc_init_frac=0.50)
    fc_dfr = CausalMarketView(sc, tau=0, oracle=True).get_forecast_window(8)
    fc_dfr["efa_block_id"][:] = 0
    fc_dfr["da_price"][:] = 50.0  # Flat DA isolates pure EAC selection
    fc_dfr["eac_dcl"][:] = 30.0
    fc_dfr["eac_dch"][:] = 30.0
    fc_dfr["eac_dml"][:] = 0.0
    fc_dfr["eac_dmh"][:] = 0.0
    fc_dfr["eac_drl"][:] = 0.0
    fc_dfr["eac_drh"][:] = -10.0
    fc_dfr["eac_qr_pos"][:] = 1.0
    fc_dfr["eac_sr_pos"][:] = 1.0

    sol_dfr = solve_bess_selective_binary_milp(
        cfg_150, fc_dfr, e_init_mwh=150.0, enable_eac=True, enable_bm=False, terminal_value_gbp_per_mwh=0.0
    )
    assert sol_dfr["success"]
    a_dfr = sol_dfr["action0"]
    assert 99.0 <= a_dfr.r_dcl <= 100.0 + 1e-6
    assert 99.0 <= a_dfr.r_dch <= 100.0 + 1e-6

    # Now make 150 MW QR+ (£20/MW/h -> £3,000/h) beat 100 MW capped DCL (£15/MW/h -> £1,500/h)
    fc_resv = {k: v.copy() for k, v in fc_dfr.items()}
    fc_resv["eac_dcl"][:] = 15.0
    fc_resv["eac_dch"][:] = 0.0
    fc_resv["eac_qr_pos"][:] = 20.0
    sol_resv = solve_bess_selective_binary_milp(
        cfg_150, fc_resv, e_init_mwh=150.0, enable_eac=True, enable_bm=False, terminal_value_gbp_per_mwh=0.0
    )
    assert sol_resv["success"]
    a_resv = sol_resv["action0"]
    assert a_resv.r_qr_pos > 120.0 and a_resv.r_dcl < 1e-6


# =============================================================================
# 12. END-TO-END ELECTROLYSER & H2-MN MPC STRATEGY ROLLOUTS
# =============================================================================


def test_electrolyser_and_h2mn_mpc_strategy_episodes() -> None:
    """
    Verify both non-BESS MPC strategy wrappers execute a full 1-day CRN episode
    with zero physics violations, 100% LCHS v4 compliance, and valid SoC/imbalance.
    """
    loc_b4 = PRESET_LOCATIONS["scotland_north_b4"]
    sc_1d = GBScenarioGenerator(loc_b4, seed=2026).generate(n_days=1)

    el_cfg = ElectrolyserConfig()
    el_strat = ElectrolyserMPCStrategy(el_cfg, loc_b4, horizon_steps=24)
    el_recs, el_done = run_crn_episode(ElectrolyserAsset(el_cfg), loc_b4, sc_1d, el_strat)
    assert isinstance(el_done, ElectrolyserAsset)
    assert len(el_recs) == sc_1d.n_steps
    assert el_done.physics_violations == 0
    assert el_done.total_h2_prod_kg > 0.0
    assert abs(el_done.lchs_compliant_h2_kg - el_done.total_h2_prod_kg) < 1e-6

    fl_cfg = H2MnFlowConfig()
    fl_strat = H2MnFlowMPCStrategy(fl_cfg, horizon_steps=24, alpha_bm_acc=0.53)
    fl_recs, fl_done = run_crn_episode(H2MnFlowBattery(fl_cfg), loc_b4, sc_1d, fl_strat)
    assert isinstance(fl_done, H2MnFlowBattery)
    assert len(fl_recs) == sc_1d.n_steps
    assert fl_done.physics_violations == 0
    soc_arr = np.asarray(fl_done.soc_trace)
    assert bool(np.all((soc_arr >= fl_cfg.soc_min_frac - 1e-6) & (soc_arr <= fl_cfg.soc_max_frac + 1e-6)))
    assert max(abs(r.imbalance_gbp) for r in fl_recs) < 1.0


# =============================================================================
# 13. PYDANTIC YAML CONFIG VALIDATION (POSITIVE & NEGATIVE SCHEMA CHECKS)
# =============================================================================


def test_yaml_config_schemas_and_negative_validation() -> None:
    """
    If `config.py`, `pydantic`, and `pyyaml` are available locally, verify:
    - Invalid physical/GB regulatory parameters are rejected with ValueError.
    - Any generated YAML profiles under `configs/` pass strict schema validation.
    """
    try:
        import config as cfg_mod
    except ImportError:
        return
    if not (cfg_mod.HAS_PYDANTIC and cfg_mod.HAS_YAML):
        return

    def _assert_rejected(fn: Callable[[], object], label: str) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValidationError for invalid config: {label}")

    _assert_rejected(
        lambda: cfg_mod.LocationConfigSchema(name="Bad", tnuos_gen_zone=99, tnuos_dem_zone=1),
        "tnuos_gen_zone > 27",
    )
    _assert_rejected(
        lambda: cfg_mod.BESSConfigSchema(name="Bad", p_max_mw=50.0, e_max_mwh=100.0, eta_c=1.2),
        "eta_c > 1.0",
    )
    _assert_rejected(
        lambda: cfg_mod.ElectrolyserConfigSchema(
            name="Bad", p_max_mw=20.0, seg_marginal_yields_kg_per_mwh=(18.0, 20.0, 16.0)
        ),
        "non-concave electrolyser yields",
    )
    _assert_rejected(
        lambda: cfg_mod.H2MnFlowConfigSchema(
            name="Bad", p_max_mw=50.0, ldes_floor_gbp_per_mw_yr=160_000.0, ldes_soft_cap_gbp_per_mw_yr=155_000.0
        ),
        "LDES floor >= soft cap",
    )

    root = Path.cwd()
    if (root / "configs/assets").exists() and (root / "configs/locations").exists():
        assert cfg_mod.validate_all_configs(root) is True


# =============================================================================
# 14. OPTION B+: PROBABILISTIC BM ENVELOPES, STRADDLE DAMPENING & DRIFT RE-SOLVE
# =============================================================================


def test_option_b_plus_probabilistic_bm_envelopes_and_dampening() -> None:
    """
    Verify all Option B+ mechanisms:
    - Linear GC0166 deliverability envelopes block fake Offers when empty (5% SoC),
      while enabling smooth two-sided Bid+Offer straddling at 50% SoC under 51%/49% NIV.
    - Future straddle dampening (t >= 1) strictly caps multi-step straddling while
      leaving immediate Gate Closure (t = 0) untouched at 100% capacity.
    - Realized GBMarketEnv settlement enforces strictly one-sided locational NIV
      (Short -> Offer only, Long/Constrained -> Bid only) with 0 physics violations.
    - Mandatory SoC-drift re-solve triggers immediately after a BM fill while
      preserving locked block-0 EAC commitments mid-EFA block.
    """
    cfg = BESSConfig(eta_self=1.0, p_aux_mw=0.0)
    T = 8
    fc_51 = {
        "da_price": np.full(T, 80.0),
        "bm_bid_price": np.full(T, 25.0),
        "bm_offer_price": np.full(T, 155.0),
        "curtailment_cap_mw": np.full(T, 500.0),
        "boundary_constrained": np.zeros(T, dtype=bool),
        "p_short_bm": np.full(T, 0.51),  # 51% Short / 49% Long
        "efa_block_id": np.zeros(T, dtype=np.int32),
    }

    # 1. Empty battery (e = e_min = 5 MWh): Short-World envelope MUST block fake Offers at t=0
    sol_empty = solve_bess_selective_binary_milp(
        cfg, fc_51, e_init_mwh=cfg.e_min_mwh, alpha_bm_acc=0.53,
        enable_eac=False, enable_bm=True, terminal_value_gbp_per_mwh=60.0,
    )
    assert sol_empty["success"]
    assert sol_empty["action0"].p_off_bm < 1e-6, "Empty battery should not submit a BM Offer!"
    assert sol_empty["action0"].p_bid_bm > 10.0, "Empty battery should still submit a profitable BM Bid!"

    # 2. Mid-SoC battery (50 MWh): submits BOTH Bid & Offer smoothly at t=0 (100% untouched),
    #    while straddle dampening strictly tightens combined BM volume for t >= 1.
    sol_undamp = solve_bess_selective_binary_milp(
        cfg, fc_51, e_init_mwh=50.0, alpha_bm_acc=0.53,
        enable_eac=False, enable_bm=True, terminal_value_gbp_per_mwh=60.0,
        straddle_dampen_rate=0.0,
    )
    sol_damp = solve_bess_selective_binary_milp(
        cfg, fc_51, e_init_mwh=50.0, alpha_bm_acc=0.53,
        enable_eac=False, enable_bm=True, terminal_value_gbp_per_mwh=60.0,
        straddle_dampen_rate=0.35,
    )
    assert sol_undamp["success"] and sol_damp["success"]
    # At t=0, both sides active and unaffected by future dampening
    assert sol_damp["p_bid_bm"][0] > 40.0 and sol_damp["p_off_bm"][0] > 40.0
    assert abs((sol_damp["p_bid_bm"][0] + sol_damp["p_off_bm"][0]) - (sol_undamp["p_bid_bm"][0] + sol_undamp["p_off_bm"][0])) < 1e-3
    # For t >= 1, dampened combined straddle is strictly below undampened
    fut_sum_undamp = float(np.sum(sol_undamp["p_bid_bm"][1:] + sol_undamp["p_off_bm"][1:]))
    fut_sum_damp = float(np.sum(sol_damp["p_bid_bm"][1:] + sol_damp["p_off_bm"][1:]))
    assert fut_sum_damp < fut_sum_undamp - 20.0

    # 3. GBMarketEnv one-sided realized NIV settlement (submitting both Bid & Offer -> 0 violations)
    loc = PRESET_LOCATIONS["south_wales_z21"]
    sc = GBScenarioGenerator(loc, seed=404).generate(n_days=1)
    assert sc.niv_is_short is not None
    sc.niv_is_short[0] = True   # Short -> Offer only
    sc.niv_is_short[1] = False  # Long -> Bid only
    sc.bm_offer_price[0] = 150.0
    sc.bm_bid_price[1] = 20.0
    sc.freq_energy_draw_pu[:] = 0.0

    bess_env = LiIonBESS(cfg)
    env = GBMarketEnv(bess_env, loc, sc, realize_bm_skips=False)
    env.reset()
    # Submit 30 MW Bid AND 30 MW Offer simultaneously at Gate Closure
    _, _, _, r0 = env.step(AssetAction(p_bid_bm=30.0, p_off_bm=30.0))
    _, _, _, r1 = env.step(AssetAction(p_bid_bm=30.0, p_off_bm=30.0))
    assert bess_env.physics_violations == 0
    assert abs(r0.bm_gbp - (30.0 * 150.0 * 0.5)) < 1e-4, "Short SP should accept Offer only"
    assert abs(r1.bm_gbp - (-30.0 * 20.0 * 0.5)) < 1e-4, "Long SP should accept Bid only"

    # 4. Mandatory re-solve on BM-fill SoC drift + locked mid-EFA EAC preservation
    sc_dr = GBScenarioGenerator(PRESET_LOCATIONS["scotland_south_b6"], seed=505).generate(n_days=2)
    assert sc_dr.niv_is_short is not None
    sc_dr.niv_is_short[0] = True
    sc_dr.bm_skip_uniform[0] = 0.0  # Guarantee BM fill on step 0
    sc_dr.efa_block_id[:4] = 0      # Ensure steps 0 and 1 are in the same EFA block
    mpc = RollingMPCBESSStrategy(
        "MPC-Drift", cfg, horizon_steps=24, reopt_every_steps=99, soc_drift_reopt_mwh=1.5
    )
    bess_dr = LiIonBESS(cfg)
    env_dr = GBMarketEnv(bess_dr, PRESET_LOCATIONS["scotland_south_b6"], sc_dr, realize_bm_skips=False)
    st0 = env_dr.reset()
    act0 = mpc.act(st0, env_dr.get_causal_view(oracle=False))
    assert len(mpc.solve_times_ms) == 1
    # Simulate an unexpected 15 MWh SoC jump from a BM fill at step 0
    st1 = dict(st0)
    st1["e_mwh"] = float(mpc._plan_cache["e_plan"][0]) - 15.0
    env_dr.t = 1  # Same EFA block (efa_block_id[1] == 0)
    act1 = mpc.act(st1, env_dr.get_causal_view(oracle=False))
    assert len(mpc.solve_times_ms) == 2, "SoC drift > 1.5 MWh must trigger immediate re-solve!"
    assert abs(act1.r_dcl - act0.r_dcl) < 1e-5 and abs(act1.r_dch - act0.r_dch) < 1e-5


# =============================================================================
# STANDALONE RUNNER (WORKS EVEN WITHOUT PYTEST INSTALLED)
# =============================================================================


def _run_all() -> None:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("1a. BESS MILP-to-Env Financial Reconciliation", test_bess_milp_reconciles_with_market_env),
        ("1b. Electrolyser MILP-to-Env Reconciliation", test_electrolyser_milp_reconciles_with_market_env),
        ("1c. H2-Mn Flow MILP-to-Env Reconciliation", test_h2mn_milp_reconciles_with_market_env),
        ("2.  EAC Day-1 Non-Splitting, EFA Locking & Neg DRH", test_eac_day1_non_splitting_and_efa_block_locking),
        ("3.  Rolling MPC Causality & EFA Re-Opt Trigger", test_rolling_mpc_causality_and_efa_reopt_trigger),
        ("4.  ASTM E1049-85 Rainflow & Nonlinear DoD Fade", test_rainflow_astm_reference_path_and_nonlinearity),
        ("5.  Multi-Step Xu Bucket Sync & adj4 CREV Queue", test_bess_xu_bucket_sync_and_adj4_crev_queue),
        ("6.  Electrolyser Cold Start, LCHS Gate & Part-Load SEC", test_electrolyser_physics_cold_start_lchs_and_concave_sec),
        ("7.  H2-Mn Neg-Price Exclusion & Ofgem LDES Regimes", test_h2mn_negative_price_exclusion_and_ldes_cap_and_floor),
        ("8.  GB Policy Switches (SBC/P462/TNUoS/DUoS/BICS)", test_gb_policy_switches_sbc_p462_tnuos_duos_and_bics),
        ("9.  CRN Reproducibility & Full-Year 2026 DST Calendar", test_crn_reproducibility_and_full_year_dst_calendar),
        ("10. Built-In 6 Physics/Causality/RL Invariants", test_builtin_six_invariants),
        ("11. Imbalance Cashout Sign & >100 MW DFR Unit Cap", test_imbalance_cashout_sign_and_large_unit_dfr_cap),
        ("12. Electrolyser & H2-Mn MPC End-to-End Rollouts", test_electrolyser_and_h2mn_mpc_strategy_episodes),
        ("13. Pydantic YAML Config Positive & Negative Checks", test_yaml_config_schemas_and_negative_validation),
        ("14. Option B+ Envelopes, Dampening & SoC-Drift Re-Solve", test_option_b_plus_probabilistic_bm_envelopes_and_dampening),
    ]
    print("=" * 82)
    print("RUNNING EXTENDED VERIFICATION SUITE (test_gb_flex_sim.py)")
    print("=" * 82)
    passed = 0
    for label, fn in tests:
        fn()
        passed += 1
        print(f"[PASS] {label}")
    print("=" * 82)
    print(f"ALL {passed}/{len(tests)} EXTENDED TESTS PASSED!")


if __name__ == "__main__":
    _run_all()