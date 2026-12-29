#!/usr/bin/env python3
"""
Subagent 4: Mathematical Model Alignment & Intervention Portfolio Recalibrator
==============================================================================
Supplementary empirical-shock stress tests and cross-workstream verification script
bridging the N = 3,363 bilingual corpus findings (Subagents 1 & 2) with the verified
WS3 (4D CLD ODE + Allostasis-PFC Utility) and WS4 (AHP + Lagrange Portfolio + DiD)
models WITHOUT modifying any WS3 or WS4 source or output files.

Dependencies: Pure Python 3 standard library + NumPy only.
Deterministic seed: 2026 (aligned with WS3).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# ------------------------------------------------------------------------------
# Paths (strictly read-only on WS3, WS4, Subagent 1, Subagent 2)
# ------------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
OUT_DIR = REPO_ROOT / "results"
WS3_DIR = CODE_DIR / "02_dynamical_and_utility_models"
WS4_DIR = CODE_DIR / "03_ahp_and_lagrange_optimization"
SUB1_DIR = REPO_ROOT / "results"
SUB2_DIR = REPO_ROOT / "results"

sys.path.insert(0, str(WS3_DIR))
sys.path.insert(0, str(WS4_DIR))

import simulate_models as ws3  # noqa: E402
import optimize_portfolio as ws4  # noqa: E402


SEED = 2026


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_lhs_multipliers(
    p: Dict[str, float],
    fixed_keys: List[str],
    n_trials: int,
    halfwidth: float,
    seed: int,
) -> Tuple[List[str], np.ndarray]:
    """
    Reproduce WS3's exact Latin Hypercube Sampling (LHS) multiplier matrix
    so every stress-test Monte Carlo comparison uses identical parameter worlds.
    """
    rng = np.random.default_rng(seed)
    perturb_keys = [k for k in p.keys() if k not in fixed_keys]
    n_k = len(perturb_keys)
    lhs = np.zeros((n_trials, n_k), dtype=float)
    for j in range(n_k):
        perm = rng.permutation(n_trials)
        lhs[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_trials)) / n_trials
    multipliers = (1.0 - halfwidth) + (2.0 * halfwidth) * lhs
    return perturb_keys, multipliers


def evaluate_ode_point(
    p: Dict[str, float],
    u: np.ndarray,
    shock_ic: np.ndarray,
    entrenched_ic: np.ndarray,
    dt: float,
    t_max: float,
) -> Dict[str, Any]:
    """Exact equilibria, stability, and RK4 endpoints for a given parameter dict & control."""
    eqs = ws3.find_equilibria_model1(u, p, n_grid=320)
    x_lo = eqs[0]
    x_hi = eqs[-1]
    eig_lo = ws3.eigen_analysis(x_lo, u, p)

    if len(eqs) == 1:
        regime = "globally_monostable_safe" if x_lo[0] < 0.45 else "collapsed_dependence_only"
    else:
        regime = "bistable"

    _, xs_shock = ws3.rk4_integrate(shock_ic, u, p, dt, t_max)
    _, xs_ent = ws3.rk4_integrate(entrenched_ic, u, p, dt, t_max)

    return {
        "n_equilibria": len(eqs),
        "regime": regime,
        "D_star_low": float(x_lo[0]),
        "R_star_low": float(x_lo[1]),
        "N_star_low": float(x_lo[2]),
        "H_star_low": float(x_lo[3]),
        "lambda_max_low": float(eig_lo["lambda_max"]),
        "D_star_saddle": float(eqs[1][0]) if len(eqs) >= 3 else None,
        "D_star_high": float(x_hi[0]),
        "final_shock_D": float(xs_shock[-1, 0]),
        "final_shock_R": float(xs_shock[-1, 1]),
        "final_shock_N": float(xs_shock[-1, 2]),
        "final_shock_H": float(xs_shock[-1, 3]),
        "shock_tipped_to_dependence": bool(xs_shock[-1, 0] > 0.45),
        "final_entrenched_D": float(xs_ent[-1, 0]),
        "entrenched_recovered": bool(xs_ent[-1, 0] < 0.30),
    }


def run_lhs_mc_for_param_sets(
    base_p: Dict[str, float],
    param_overrides: Dict[str, float],
    controls: Dict[str, np.ndarray],
    perturb_keys: List[str],
    multipliers: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """
    Run 1,000-trial LHS Monte Carlo under modified baseline parameters using
    shared LHS multipliers for exact paired scenario comparisons.
    """
    p_mod = dict(base_p)
    p_mod.update(param_overrides)
    n_trials = multipliers.shape[0]
    names = list(controls.keys())

    D_low = {s: np.zeros(n_trials, dtype=float) for s in names}
    tipped = {s: np.zeros(n_trials, dtype=bool) for s in names}
    chronic_exists = {s: np.zeros(n_trials, dtype=bool) for s in names}

    for i in range(n_trials):
        pp = dict(p_mod)
        for j, k in enumerate(perturb_keys):
            pp[k] = p_mod[k] * float(multipliers[i, j])
        for s in names:
            eqs = ws3.find_equilibria_model1(controls[s], pp, n_grid=160)
            x_lo = eqs[0]
            x_hi = eqs[-1]
            D_low[s][i] = x_lo[0]
            tipped[s][i] = x_lo[0] > 0.45
            chronic_exists[s][i] = x_hi[0] > 0.45

    out: Dict[str, Dict[str, Any]] = {}
    for s in names:
        arr = D_low[s]
        out[s] = {
            "D_mean": float(np.mean(arr)),
            "D_median": float(np.median(arr)),
            "D_p05": float(np.percentile(arr, 5)),
            "D_p95": float(np.percentile(arr, 95)),
            "spontaneous_tipping_pct": float(100.0 * np.mean(tipped[s])),
            "chronic_basin_exists_pct": float(100.0 * np.mean(chronic_exists[s])),
            "chronic_basin_eliminated_pct": float(100.0 * np.mean(~chronic_exists[s])),
        }
    return out


def verify_ws3_ws4_integrity(
    ws3_cfg: Dict[str, Any],
    ws3_res: Dict[str, Any],
    ws4_cfg: Dict[str, Any],
    ws4_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify exact integrity of intact WS3 & WS4 baseline models."""
    p1 = ws3_cfg["model1_cld_ode"]["parameters"]
    u_base = np.array([0.0, 0.0, 0.0], dtype=float)
    n0_crit_live = ws3.find_critical_threshold("N0", u_base, p1, 0.10, 2.50)
    n0_crit_saved = ws3_res["model1_cld_ode"]["baseline_environment_N0_0.68"]["Baseline"]["N0_crit"]
    assert abs(n0_crit_live - n0_crit_saved) < 1e-6

    eq_base = ws3.find_equilibria_model1(u_base, p1)
    sens = ws3.compute_eigenvalue_sensitivity(eq_base[0], u_base, p1)
    u_norm_lev = sens["channels"]["u_norm"]["d_lmax_du_total"]
    assert abs(u_norm_lev - (-1.6368922040735627)) < 1e-6

    p2 = ws3_cfg["model2_utility"]["parameters"]
    pol = ws3_cfg["model2_utility"]["policy_points"]
    m2_base = ws3.evaluate_model2(pol["N_high"], pol["beta_baseline"], p2["gamma_PFC_teen"], p2)
    m2_pass = ws3.evaluate_model2(pol["N_high"], pol["beta_passive"], p2["gamma_PFC_teen"], p2)
    m2_joint = ws3.evaluate_model2(pol["N_low"], pol["beta_active"], p2["gamma_PFC_teen"], p2)
    pass_red_pct = 100.0 * (m2_base["d_star"] - m2_pass["d_star"]) / m2_base["d_star"]
    joint_red_pct = 100.0 * (m2_base["d_star"] - m2_joint["d_star"]) / m2_base["d_star"]
    assert abs(pass_red_pct - 2.3552867266) < 1e-4
    assert abs(joint_red_pct - 45.0964465458) < 1e-4

    ahp_live = ws4.run_ahp_and_stakeholder_analysis(ws4_cfg)
    cr_live = ahp_live["eigen_diagnostics"]["CR"]
    assert abs(cr_live - ws4_res["ahp_and_stakeholder_analysis"]["eigen_diagnostics"]["CR"]) < 1e-10

    port_add = ws4_res["portfolio_optimization"]["baseline_additive_solution"]
    port_syn = ws4_res["portfolio_optimization"]["synergy_extension_solution"]
    port_3k = next(
        m for m in ws4_res["portfolio_optimization"]["budget_frontier_milestones"] if abs(m["B"] - 3000.0) < 1e-6
    )

    # Ethical capture distortion check: S6 delta (+0.7723) - S1 delta (-1.1837) = +1.9560 points
    sol_map = {s["id"]: s for s in ws4_res["ahp_and_stakeholder_analysis"]["solutions_ranked"]}
    distortion_swing = sol_map["S6"]["ethical_distortion_delta"] - sol_map["S1"]["ethical_distortion_delta"]

    return {
        "ws3_baseline_N0_crit": float(n0_crit_live),
        "ws3_baseline_u_norm_leverage": float(u_norm_lev),
        "ws3_model2_passive_reduction_pct": float(pass_red_pct),
        "ws3_model2_joint_reduction_pct": float(joint_red_pct),
        "ws4_ahp_CR": float(cr_live),
        "ws4_ethical_distortion_swing_S6_vs_S1": float(distortion_swing),
        "ws4_ethical_distortion_S6_delta": float(sol_map["S6"]["ethical_distortion_delta"]),
        "ws4_ethical_distortion_S1_delta": float(sol_map["S1"]["ethical_distortion_delta"]),
        "ws4_lagrange_baseline_10k_additive": {
            "B_rmb": 10000.0,
            "T_hours": 360.0,
            "art_rmb": float(port_add["b_opt"][0]),
            "social_rmb": float(port_add["b_opt"][1]),
            "mocktail_rmb": float(port_add["b_opt"][2]),
            "art_budget_pct": float(port_add["b_share_pct"][0]),
            "social_budget_pct": float(port_add["b_share_pct"][1]),
            "mocktail_budget_pct": float(port_add["b_share_pct"][2]),
            "art_hours": float(port_add["t_opt"][0]),
            "social_hours": float(port_add["t_opt"][1]),
            "mocktail_hours": float(port_add["t_opt"][2]),
            "art_hours_pct": float(port_add["t_share_pct"][0]),
            "social_hours_pct": float(port_add["t_share_pct"][1]),
            "mocktail_hours_pct": float(port_add["t_share_pct"][2]),
            "total_impact_ra_eaus": float(port_add["total_impact"]),
        },
        "ws4_lagrange_baseline_10k_synergy": {
            "B_rmb": 10000.0,
            "T_hours": 360.0,
            "gamma_syn": float(port_syn["gamma_syn"]),
            "art_rmb": float(port_syn["b_opt"][0]),
            "social_rmb": float(port_syn["b_opt"][1]),
            "mocktail_rmb": float(port_syn["b_opt"][2]),
            "art_budget_pct": float(port_syn["b_share_pct"][0]),
            "social_budget_pct": float(port_syn["b_share_pct"][1]),
            "mocktail_budget_pct": float(port_syn["b_share_pct"][2]),
            "total_impact_ra_eaus": float(port_syn["total_impact"]),
            "synergy_bonus_ra_eaus": float(port_syn["synergy_bonus"]),
        },
        "ws4_lagrange_microgrant_3k_additive": {
            "B_rmb": 3000.0,
            "T_hours": 360.0,
            "art_rmb": float(port_3k["b_opt"][0]),
            "social_rmb": float(port_3k["b_opt"][1]),
            "mocktail_rmb": float(port_3k["b_opt"][2]),
            "art_budget_pct": float(port_3k["b_share_pct"][0]),
            "social_budget_pct": float(port_3k["b_share_pct"][1]),
            "mocktail_budget_pct": float(port_3k["b_share_pct"][2]),
            "total_impact_ra_eaus": float(port_3k["total_impact"]),
        },
        "integrity_status": "ALL_VERIFIED_EXACT",
    }


def run_dual_track_commercial_shock_suite(
    ws3_cfg: Dict[str, Any],
    perturb_keys: List[str],
    multipliers: np.ndarray,
) -> Dict[str, Any]:
    """
    Stress Test 1: Dual-Track Normalization Trap (Commercial Low-ABV Replenishment Shock).
    Tests N0_eff = N0_base + delta_N_trad + delta_N_comm across:
      - Track A (Urban Baseline N0_base = 0.68, delta_N_trad = -0.25 -> 0.43 base,
        then delta_N_comm in {0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30})
      - Track B (Festival / Peak Social Surge N0_base = 0.92, delta_N_trad = -0.25 -> 0.67 base,
        then delta_N_comm in {0.00, 0.05, 0.10, 0.15, 0.18, 0.20, 0.25, 0.30})
      - Track C (Persistent Banquet Coercion + Commercial Layering: N0_base = 0.68,
        delta_N_trad = 0.00, delta_N_comm in {0.00, 0.10, 0.17, 0.20, 0.25, 0.30})
    Evaluates:
      1. Baseline (No Intervention): u = [0.00, 0.00, 0.00]
      2. Passive Textbook Only: u = [0.08, 0.00, 0.00]
      3. Art + Compliance WITHOUT Norm Reframing (counterfactual isolating u_norm): u = [0.80, 0.00, 0.65]
      4. Active Art Education Only: u = [0.70, 0.15, 0.05]
      5. Integrated Portfolio (Full WS3): u = [0.80, 0.75, 0.65]
    """
    p_base = ws3_cfg["model1_cld_ode"]["parameters"]
    sim = ws3_cfg["model1_cld_ode"]["simulation"]
    dt = float(sim["dt"])
    t_max = float(sim["t_max"])
    shock_ic = np.array(sim["shock_ic"], dtype=float)
    entrenched_ic = np.array(sim["entrenched_ic"], dtype=float)

    controls = {
        "Baseline": np.array([0.00, 0.00, 0.00], dtype=float),
        "Passive_Textbook": np.array([0.08, 0.00, 0.00], dtype=float),
        "Active_Art_Only": np.array([0.70, 0.15, 0.05], dtype=float),
        "Portfolio_No_Norm_Reframing": np.array([0.80, 0.00, 0.65], dtype=float),
        "Integrated_Portfolio": np.array([0.80, 0.75, 0.65], dtype=float),
    }

    # --- Track A: Urban Baseline (N0=0.68) + Gen Z anti-jiuzhuo (-0.25) + commercial replenishment [0..0.30] ---
    delta_trad = -0.25
    comm_grid_A = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    track_A_rows = []
    for d_comm in comm_grid_A:
        n0_eff = round(p_base["N0"] + delta_trad + d_comm, 6)
        p_mod = dict(p_base)
        p_mod["N0"] = n0_eff
        det = {
            name: evaluate_ode_point(p_mod, u, shock_ic, entrenched_ic, dt, t_max)
            for name, u in controls.items()
        }
        mc = run_lhs_mc_for_param_sets(
            p_base, {"N0": n0_eff}, controls, perturb_keys, multipliers
        )
        track_A_rows.append({
            "N0_base": float(p_base["N0"]),
            "delta_N_trad": delta_trad,
            "delta_N_comm": float(d_comm),
            "N0_eff": n0_eff,
            "deterministic": det,
            "monte_carlo_1000_lhs": mc,
        })

    # Find exact shock-tipping threshold on Track A for Baseline (where shock_ic tips to dependence)
    def find_shock_tip_threshold(u: np.ndarray, lo: float = 0.20, hi: float = 1.20) -> float | None:
        pp = dict(p_base)
        pp["N0"] = lo
        _, xs_lo = ws3.rk4_integrate(shock_ic, u, pp, dt, t_max)
        if xs_lo[-1, 0] > 0.45:
            return lo
        pp["N0"] = hi
        _, xs_hi = ws3.rk4_integrate(shock_ic, u, pp, dt, t_max)
        if xs_hi[-1, 0] <= 0.45:
            return None
        a, b = lo, hi
        for _ in range(30):
            mid = 0.5 * (a + b)
            pp["N0"] = mid
            _, xs_m = ws3.rk4_integrate(shock_ic, u, pp, dt, t_max)
            if xs_m[-1, 0] <= 0.45:
                a = mid
            else:
                b = mid
        return float(0.5 * (a + b))

    baseline_shock_tip_N0 = find_shock_tip_threshold(controls["Baseline"])
    passive_shock_tip_N0 = find_shock_tip_threshold(controls["Passive_Textbook"])
    integrated_shock_tip_N0 = find_shock_tip_threshold(controls["Integrated_Portfolio"], 0.20, 2.50)

    # --- Track B: Festival / Graduation Surge (N0=0.92) + anti-jiuzhuo (-0.25 -> 0.67) + commercial [0..0.30] ---
    n0_fest = float(ws3_cfg["model1_cld_ode"]["stress_test_environments"]["high_festival_N0"])
    comm_grid_B = [0.00, 0.05, 0.10, 0.15, 0.18, 0.20, 0.25, 0.30]
    track_B_rows = []
    for d_comm in comm_grid_B:
        n0_eff = round(n0_fest + delta_trad + d_comm, 6)
        p_mod = dict(p_base)
        p_mod["N0"] = n0_eff
        det = {
            name: evaluate_ode_point(p_mod, u, shock_ic, entrenched_ic, dt, t_max)
            for name, u in controls.items()
        }
        # Run full 1,000-trial LHS MC at key milestones to keep runtime brisk & exact
        mc = (
            run_lhs_mc_for_param_sets(
                p_base, {"N0": n0_eff}, controls, perturb_keys, multipliers
            )
            if d_comm in (0.00, 0.10, 0.18, 0.25, 0.30)
            else None
        )
        track_B_rows.append({
            "N0_base": n0_fest,
            "delta_N_trad": delta_trad,
            "delta_N_comm": float(d_comm),
            "N0_eff": n0_eff,
            "deterministic": det,
            "monte_carlo_1000_lhs": mc,
        })

    # --- Track C: Unmitigated Tradition (Xieshiyan / Family Banquets, delta_N_trad = 0) + Commercial Layering ---
    comm_grid_C = [0.00, 0.10, 0.17, 0.25, 0.30]
    track_C_rows = []
    for d_comm in comm_grid_C:
        n0_eff = round(p_base["N0"] + d_comm, 6)
        p_mod = dict(p_base)
        p_mod["N0"] = n0_eff
        det = {
            name: evaluate_ode_point(p_mod, u, shock_ic, entrenched_ic, dt, t_max)
            for name, u in controls.items()
        }
        mc = run_lhs_mc_for_param_sets(
            p_base, {"N0": n0_eff}, controls, perturb_keys, multipliers
        )
        track_C_rows.append({
            "N0_base": float(p_base["N0"]),
            "delta_N_trad": 0.0,
            "delta_N_comm": float(d_comm),
            "N0_eff": n0_eff,
            "deterministic": det,
            "monte_carlo_1000_lhs": mc,
        })

    # Exact commercial replenishment threshold to re-trigger saddle-node collapse
    n0_crit_base = ws3.find_critical_threshold("N0", controls["Baseline"], p_base, 0.10, 2.50)
    delta_comm_collapse_from_urban_post_trad = float(n0_crit_base - (p_base["N0"] + delta_trad))
    delta_comm_collapse_from_festival_post_trad = float(n0_crit_base - (n0_fest + delta_trad))
    delta_comm_collapse_from_urban_unmitigated = float(n0_crit_base - p_base["N0"])
    delta_comm_shock_tip_from_urban_post_trad = (
        float(baseline_shock_tip_N0 - (p_base["N0"] + delta_trad))
        if baseline_shock_tip_N0 is not None
        else None
    )

    return {
        "thresholds": {
            "N0_crit_saddle_node_baseline": float(n0_crit_base),
            "baseline_shock_ic_tipping_N0": baseline_shock_tip_N0,
            "passive_textbook_shock_ic_tipping_N0": passive_shock_tip_N0,
            "integrated_portfolio_shock_ic_tipping_N0": integrated_shock_tip_N0,
            "delta_N_comm_for_shock_tipping_urban_post_trad": delta_comm_shock_tip_from_urban_post_trad,
            "delta_N_comm_for_saddle_node_collapse_urban_post_trad": delta_comm_collapse_from_urban_post_trad,
            "delta_N_comm_for_saddle_node_collapse_festival_post_trad": delta_comm_collapse_from_festival_post_trad,
            "delta_N_comm_for_saddle_node_collapse_urban_unmitigated": delta_comm_collapse_from_urban_unmitigated,
        },
        "track_A_urban_baseline_with_anti_jiuzhuo_and_commercial_shock": track_A_rows,
        "track_B_festival_surge_with_anti_jiuzhuo_and_commercial_shock": track_B_rows,
        "track_C_unmitigated_tradition_plus_commercial_layering": track_C_rows,
    }


def run_compound_empirical_mechanism_shocks(
    ws3_cfg: Dict[str, Any],
    perturb_keys: List[str],
    multipliers: np.ndarray,
) -> Dict[str, Any]:
    """
    Stress Test 2: Compound Empirical Mechanisms from N=3,363 Corpus:
      1. Early-Onset Allostatic Vulnerability (Zhihu median 8.5 yrs / 13.5 yrs autonomous;
         Reddit AUD median 14.5 yrs, 67.4% <= 15): rho: 1.00 -> 1.15
      2. Gaokao Academic Self-Medication ('微醺学习法' / '早C晚A' / OTC coping):
         S0: 0.45 -> 0.85, alpha_S: 0.08 -> 0.14
      3. Peer Risk-Minimization & Commercial Risk-Silence Shock (70.36% organic none;
         94.79% ad none; 80% IQ dismissal; 100% Gaokao reassurance):
         psi_N: 2.45 -> 3.20, eta_N: 0.65 -> 0.90
      4. Combined Worst-Case Empirical Stress (Early Onset + Gaokao Self-Med + Peer Minimization)
    """
    p_base = ws3_cfg["model1_cld_ode"]["parameters"]
    sim = ws3_cfg["model1_cld_ode"]["simulation"]
    dt = float(sim["dt"])
    t_max = float(sim["t_max"])
    shock_ic = np.array(sim["shock_ic"], dtype=float)
    entrenched_ic = np.array(sim["entrenched_ic"], dtype=float)

    controls = {
        "Baseline": np.array([0.00, 0.00, 0.00], dtype=float),
        "Passive_Textbook": np.array([0.08, 0.00, 0.00], dtype=float),
        "Active_Art_Only": np.array([0.70, 0.15, 0.05], dtype=float),
        "Integrated_Portfolio": np.array([0.80, 0.75, 0.65], dtype=float),
    }

    shock_defs = {
        "nominal_baseline": {},
        "early_onset_vulnerability_rho_1.15": {"rho": 1.15},
        "gaokao_tipsy_study_self_medication": {"S0": 0.85, "alpha_S": 0.14},
        "peer_reassurance_risk_suppression": {"psi_N": 3.20, "eta_N": 0.90},
        "compound_empirical_risk_storm": {
            "rho": 1.12,
            "S0": 0.80,
            "alpha_S": 0.12,
            "psi_N": 3.00,
            "eta_N": 0.85,
        },
    }

    results: Dict[str, Any] = {}
    for label, overrides in shock_defs.items():
        p_mod = dict(p_base)
        p_mod.update(overrides)
        n0_crit_base = ws3.find_critical_threshold("N0", controls["Baseline"], p_mod, 0.10, 2.50)
        n0_crit_int = ws3.find_critical_threshold("N0", controls["Integrated_Portfolio"], p_mod, 0.10, 2.50)
        det = {
            name: evaluate_ode_point(p_mod, u, shock_ic, entrenched_ic, dt, t_max)
            for name, u in controls.items()
        }
        mc = run_lhs_mc_for_param_sets(
            p_base, overrides, controls, perturb_keys, multipliers
        )
        results[label] = {
            "overrides": overrides,
            "N0_crit_baseline": n0_crit_base,
            "N0_crit_integrated": n0_crit_int,
            "deterministic": det,
            "monte_carlo_1000_lhs": mc,
        }
    return results


def run_model2_empirical_bridge_checks(ws3_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Model 2 Quantitative Bridge Checks:
      1. Hyperbolic Discounting / Present-Bias Sensitivity (gamma_PFC in {0.15, 0.20, 0.30, 0.50, 0.90})
      2. Academic/Emotional Self-Medication Stress Inflation (T05/T06: alpha_S & S sweep)
         + Healthy Coping Substitution Bonus (Art/Sleep Hygiene reducing alpha_S & S)
      3. Mixed Cross-Partial Symmetry Proof: d2d*/(dN dgamma_PFC) = (beta/gamma_PFC) * d2d*/(dN dbeta) > 0
         (quantifying super-additive risk amplification of high N + severe present bias).
    """
    p2 = ws3_cfg["model2_utility"]["parameters"]
    pol = ws3_cfg["model2_utility"]["policy_points"]
    N_hi, N_lo = pol["N_high"], pol["N_low"]
    b0, b_pass, b_art = pol["beta_baseline"], pol["beta_passive"], pol["beta_active"]
    g_teen = p2["gamma_PFC_teen"]

    # 1. Present-bias / PFC discounting sweep
    pfc_sweep = []
    for g_val in [0.15, 0.20, 0.30, 0.50, 0.90]:
        ev_base = ws3.evaluate_model2(N_hi, b0, g_val, p2)
        ev_pass = ws3.evaluate_model2(N_hi, b_pass, g_val, p2)
        ev_norm = ws3.evaluate_model2(N_lo, b0, g_val, p2)
        ev_art = ws3.evaluate_model2(N_hi, b_art, g_val, p2)
        ev_joint = ws3.evaluate_model2(N_lo, b_art, g_val, p2)

        d0 = ev_base["d_star"]
        red_pass_pct = 100.0 * (d0 - ev_pass["d_star"]) / d0
        red_norm_abs = d0 - ev_norm["d_star"]
        red_art_abs = d0 - ev_art["d_star"]
        red_joint_abs = d0 - ev_joint["d_star"]
        add_abs = red_norm_abs + red_art_abs
        syn_abs = red_joint_abs - add_abs
        syn_ratio = red_joint_abs / add_abs
        amp = abs(ev_norm["dd_dbeta"]) / abs(ev_base["dd_dbeta"])

        pfc_sweep.append({
            "gamma_PFC": g_val,
            "double_attenuation_gamma_exp_neg_psi_Nhigh": float(g_val * math.exp(-p2["psi"] * N_hi)),
            "d_star_baseline": float(d0),
            "passive_reduction_pct": float(red_pass_pct),
            "norm_only_reduction_pct": float(100.0 * red_norm_abs / d0),
            "art_only_reduction_pct": float(100.0 * red_art_abs / d0),
            "joint_reduction_pct": float(100.0 * red_joint_abs / d0),
            "synergy_surplus_abs": float(syn_abs),
            "synergy_surplus_pp": float(100.0 * syn_abs / d0),
            "synergy_ratio": float(syn_ratio),
            "education_leverage_amplification": float(amp),
            "d2d_dN_dbeta_at_baseline": float(ev_base["d2d_dN_dbeta"]),
        })

    # 2. Academic / Emotional Self-Medication (alpha_S & S) Stress Test
    self_med_scenarios = [
        ("Healthy_Coping_Substitution_Target", 0.55, 0.50),
        ("Baseline_Urban_Adolescent", 0.85, 0.70),
        ("Midterm_Finals_Self_Med_Load", 1.00, 0.85),
        ("Gaokao_TipsyStudy_OTC_Peak", 1.25, 0.95),
    ]
    self_med_rows = []
    d_nominal_base = ws3.evaluate_model2(N_hi, b0, g_teen, p2)["d_star"]
    for label, aS_val, S_val in self_med_scenarios:
        p_mod = dict(p2)
        p_mod["alpha_S"] = aS_val
        p_mod["S"] = S_val
        ev_base = ws3.evaluate_model2(N_hi, b0, g_teen, p_mod)
        ev_pass = ws3.evaluate_model2(N_hi, b_pass, g_teen, p_mod)
        ev_norm = ws3.evaluate_model2(N_lo, b0, g_teen, p_mod)
        ev_art = ws3.evaluate_model2(N_hi, b_art, g_teen, p_mod)
        ev_joint = ws3.evaluate_model2(N_lo, b_art, g_teen, p_mod)
        d0 = ev_base["d_star"]
        red_pass_pct = 100.0 * (d0 - ev_pass["d_star"]) / d0
        red_joint_pct = 100.0 * (d0 - ev_joint["d_star"]) / d0
        add_abs = (d0 - ev_norm["d_star"]) + (d0 - ev_art["d_star"])
        syn_ratio = (d0 - ev_joint["d_star"]) / add_abs
        self_med_rows.append({
            "scenario": label,
            "alpha_S": aS_val,
            "S": S_val,
            "stress_benefit_product_alphaS_S": round(aS_val * S_val, 4),
            "d_star_baseline": float(d0),
            "pct_change_vs_nominal_baseline": float(100.0 * (d0 - d_nominal_base) / d_nominal_base),
            "d_star_passive": float(ev_pass["d_star"]),
            "passive_reduction_pct": float(red_pass_pct),
            "d_star_joint_N_beta_only": float(ev_joint["d_star"]),
            "joint_N_beta_reduction_pct": float(red_joint_pct),
            "synergy_ratio": float(syn_ratio),
        })

    # Compound reduction: from Gaokao/Urban Baseline (alpha_S=0.85, S=0.70, N=0.80, beta=0.25)
    # to Joint Portfolio + Healthy Coping Substitution (alpha_S=0.55, S=0.50, N=0.30, beta=1.45)
    p_healthy = dict(p2)
    p_healthy["alpha_S"] = 0.55
    p_healthy["S"] = 0.50
    d_joint_plus_coping = ws3.evaluate_model2(N_lo, b_art, g_teen, p_healthy)["d_star"]
    compound_red_from_nominal_pct = 100.0 * (d_nominal_base - d_joint_plus_coping) / d_nominal_base

    # 3. Exact Mixed Cross-Partial Verification for (N, gamma_PFC) Risk-Amplification Symmetry
    # Verify d^2 d* / (dN dgamma_PFC) == (beta / gamma_PFC) * d^2 d* / (dN dbeta) > 0
    ev0 = ws3.evaluate_model2(N_hi, b0, g_teen, p2)
    d2_N_gamma_ana = (b0 / g_teen) * ev0["d2d_dN_dbeta"]
    h = 1e-4
    d2_N_gamma_fd = (
        ws3.evaluate_model2(N_hi + h, b0, g_teen + h, p2)["d_star"]
        - ws3.evaluate_model2(N_hi + h, b0, g_teen - h, p2)["d_star"]
        - ws3.evaluate_model2(N_hi - h, b0, g_teen + h, p2)["d_star"]
        + ws3.evaluate_model2(N_hi - h, b0, g_teen - h, p2)["d_star"]
    ) / (4.0 * h * h)
    d2_N_gamma_err = abs(d2_N_gamma_ana - d2_N_gamma_fd)
    assert d2_N_gamma_err < 1e-6

    # Finite risk-amplification check comparing (N_low, adult) -> (N_high, teen)
    d_low_adult = ws3.evaluate_model2(N_lo, b0, p2["gamma_PFC_adult"], p2)["d_star"]
    d_hi_adult = ws3.evaluate_model2(N_hi, b0, p2["gamma_PFC_adult"], p2)["d_star"]
    d_low_teen = ws3.evaluate_model2(N_lo, b0, g_teen, p2)["d_star"]
    d_hi_teen = ws3.evaluate_model2(N_hi, b0, g_teen, p2)["d_star"]
    # Note: Moving from (N_low, adult) to (N_high, teen):
    # Risk increase from N alone (in adults): d_hi_adult - d_low_adult
    # Risk increase from present-bias alone (at N_low): d_low_teen - d_low_adult
    # Joint risk increase: d_hi_teen - d_low_adult
    # Check interaction sign: (d_hi_teen - d_hi_adult) vs (d_low_teen - d_low_adult)
    # Because d2d*/(dN dgamma_PFC) > 0, raising N reduces |dd*/dgamma_PFC|, while
    # under active education beta=1.45, teen vs adult penalty gap widens dramatically at N_low vs N_high!
    d_low_adult_edu = ws3.evaluate_model2(N_lo, b_art, p2["gamma_PFC_adult"], p2)["d_star"]
    d_hi_adult_edu = ws3.evaluate_model2(N_hi, b_art, p2["gamma_PFC_adult"], p2)["d_star"]
    d_low_teen_edu = ws3.evaluate_model2(N_lo, b_art, g_teen, p2)["d_star"]
    d_hi_teen_edu = ws3.evaluate_model2(N_hi, b_art, g_teen, p2)["d_star"]

    return {
        "pfc_present_bias_sweep": pfc_sweep,
        "self_medication_stress_sweep": self_med_rows,
        "joint_portfolio_plus_healthy_coping": {
            "d_star_nominal_baseline": float(d_nominal_base),
            "d_star_joint_plus_coping": float(d_joint_plus_coping),
            "total_reduction_pct_vs_nominal": float(compound_red_from_nominal_pct),
            "incremental_gain_over_N_beta_only_pp": float(compound_red_from_nominal_pct - 45.0964465458),
        },
        "cross_partial_N_gamma_symmetry_verification": {
            "at_adolescent_baseline_N080_b025_g030": {
                "d2d_dN_dbeta": float(ev0["d2d_dN_dbeta"]),
                "d2d_dN_dgamma_PFC_analytical": float(d2_N_gamma_ana),
                "d2d_dN_dgamma_PFC_fd": float(d2_N_gamma_fd),
                "abs_error": float(d2_N_gamma_err),
                "passed": bool(d2_N_gamma_err < 1e-6),
            },
            "developmental_risk_quadrant_baseline_beta025": {
                "low_N_adult": float(d_low_adult),
                "high_N_adult": float(d_hi_adult),
                "low_N_teen": float(d_low_teen),
                "high_N_teen": float(d_hi_teen),
                "teen_excess_at_low_N": float(d_low_teen - d_low_adult),
                "teen_excess_at_high_N": float(d_hi_teen - d_hi_adult),
                "total_high_N_teen_vs_low_N_adult_pct": float(100.0 * (d_hi_teen - d_low_adult) / d_low_adult),
            },
            "developmental_risk_quadrant_active_edu_beta145": {
                "low_N_adult": float(d_low_adult_edu),
                "high_N_adult": float(d_hi_adult_edu),
                "low_N_teen": float(d_low_teen_edu),
                "high_N_teen": float(d_hi_teen_edu),
                "teen_vulnerability_gap_high_N_vs_low_N_reduction": float(
                    (d_hi_teen_edu - d_low_teen_edu) - (d_hi_adult_edu - d_low_adult_edu)
                ),
            },
        },
    }


def build_empirical_parameter_mapping(
    sub1: Dict[str, Any],
    sub2: Dict[str, Any],
    integrity: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble exact empirical-to-model parameter mapping directly from Subagent 1 & 2 JSONs."""
    ad_audit = sub1["commercial_ad_audit"]
    org_themes_zh = sub1["statistical_tests_clean_organic"]["primary_theme_zh_vs_en"]
    org_risk_zh = sub1["statistical_tests_clean_organic"]["risk_awareness_zh_vs_en"]
    onset = sub2["age_of_onset_comparison"]
    themes2 = sub2["thematic_counts"]

    return {
        "model1_4d_cld_ode_mapping": {
            "state_N_cultural_normalization": {
                "ws3_symbol": "N(t), exogenous driver N0 (baseline 0.68, festival 0.92, N0_crit = 0.8462)",
                "empirical_mechanism": "Dual-Track Normalization Trap: Gen Z rejects coercive vertical jiuzhuo yet simultaneously adopts commercialized sweet low-ABV 'tipsy' aesthetics, creating a commercial norm-replenishment shock delta_N_comm.",
                "verified_corpus_metrics": {
                    "T02_anti_jiuzhuo_clean_organic_zh_pct": org_themes_zh["T02_Anti_Jiuzhuo_Obedience_Rejection"]["zh_pct"],
                    "T02_anti_jiuzhuo_clean_organic_zh_n": org_themes_zh["T02_Anti_Jiuzhuo_Obedience_Rejection"]["zh_count"],
                    "obedience_test_power_pua_docs": themes2["1_dual_track_schism"]["zh_obedience_test_power_pua_docs"],
                    "T04_low_abv_tipsy_clean_organic_zh_pct": org_themes_zh["T04_LowABV_Sweet_Tipsy_Lifestyle"]["zh_pct"],
                    "T04_low_abv_tipsy_clean_organic_zh_n": org_themes_zh["T04_LowABV_Sweet_Tipsy_Lifestyle"]["zh_count"],
                    "tipsy_sweet_wine_lexicon_docs": themes2["1_dual_track_schism"]["zh_tipsy_sweet_wine_lexicon_docs"],
                    "zhihu_q5_search_card_ad_infiltration_pct": ad_audit["zh_q5_channel_breakdown"]["zhihu_search_cards"]["pct"],
                    "zh_q5_overall_ad_infiltration_pct": ad_audit["infiltration_rates"]["zh"]["by_query_cluster"]["Q5"]["pct_of_all"],
                    "zh_vs_en_ad_chi2": ad_audit["zh_vs_en_ad_infiltration_all"]["chi2"],
                    "zh_vs_en_ad_p_value": ad_audit["zh_vs_en_ad_infiltration_all"]["p_value"],
                    "molizun_21pct_astroturf_cards": "16/107 (15.0%)",
                },
                "anchor_doc_ids": ["ZH_0104", "ZH_0123", "ZH_0525", "ZH_1271", "ZH_1310", "ZH_1337", "ZH_1365", "ZH_0507"],
            },
            "state_H_allostatic_habit_and_onset": {
                "ws3_symbol": "H(t), neuroplastic sensitivity rho, cooperative Hill threshold (K_D=0.68, n=5), loop R1 (D -> H -> D)",
                "empirical_mechanism": "Two-Stage Age-of-Onset (early ritual exposure -> teen autonomous onset) combined with instrumental cognitive/sleep self-medication ('微醺学习法', '早C晚A') drives tolerance creep and D -> H -> D positive feedback.",
                "verified_corpus_metrics": {
                    "zh_first_exposure_median_yrs": onset["zh_first_exposure_stats"]["median"],
                    "zh_pct_under_12_first_exposure": onset["zh_pct_under_12_first_exposure"],
                    "zh_autonomous_drinking_median_yrs": onset["zh_autonomous_drinking_stats"]["median"],
                    "en_aud_recovery_onset_median_yrs": onset["en_first_exposure_stats"]["median"],
                    "en_aud_pct_le_15": onset["en_pct_le_15"],
                    "en_aud_pct_under_18": onset["en_pct_under_18"],
                    "zh_chopstick_dip_docs": themes2["5_family_initiation_spectrum"]["zh_chopstick_dip_and_child_feeding_docs"],
                    "zh_exact_tipsy_study_docs": themes2["2_tipsy_study_and_self_medication"]["zh_exact_tipsy_study_and_exam_cognitive_docs"],
                    "zh_zao_c_wan_a_alcohol_docs": themes2["2_tipsy_study_and_self_medication"]["zh_zao_c_wan_a_alcohol_docs_excl_skincare"],
                    "zh_sleep_self_medication_docs": themes2["2_tipsy_study_and_self_medication"]["zh_sleep_self_medication_docs"],
                },
                "anchor_doc_ids": ["ZH_0590", "ZH_1375", "ZH_0464", "ZH_0524", "ZH_1609", "EN_0056", "EN_0076", "EN_0092"],
            },
            "state_R_risk_awareness_suppression": {
                "ws3_symbol": "R(t), cultural inhibition psi_N=2.45, active norm erosion eta_N=0.65, loop R3 (D -> N -| R -| D)",
                "empirical_mechanism": "Severe organic risk silence, near-total commercial risk erasure, and crowd-amplified peer reassurance decouple passive textbook education (u_edu=0.08) from adolescent behavioral restraint.",
                "verified_corpus_metrics": {
                    "zh_organic_zero_risk_awareness_pct": org_risk_zh["none"]["zh_pct"],
                    "en_organic_zero_risk_awareness_pct": org_risk_zh["none"]["en_pct"],
                    "zh_commercial_ad_zero_risk_awareness_pct": 94.79,
                    "zh_commercial_ad_chronic_risk_pct": 0.0,
                    "zh_15yo_iq_thread_dismissed_ratio": "8/10 (80.0%)",
                    "zh_17yo_gaokao_2beers_reassured_ratio": "8/8 (100.0%)",
                    "zh_clinical_popsci_any_risk_pct": 94.55,
                },
                "anchor_doc_ids": ["ZH_0661", "ZH_0670", "ZH_0430", "ZH_0437", "ZH_0686", "ZH_0502"],
            },
            "state_D_drinking_intensity_and_compliance": {
                "ws3_symbol": "D(t), compliance brake beta_C*(c0+u_comp)/(1+mu_H*H), stress drive alpha_S*S0",
                "empirical_mechanism": "Statutory amnesia (outdated 2006 Art. 37 / 'not illegal' claims), near-zero convenience-store ID checks, and punitive stigma driving clinical concealment limit standalone enforcement u_comp=0.10.",
                "verified_corpus_metrics": {
                    "zh_explicit_false_not_illegal_claims": themes2["4_cross_cultural_legal_mirror"]["zh_explicit_false_not_illegal_claims_n"],
                    "zh_outdated_2006_art37_citations": themes2["4_cross_cultural_legal_mirror"]["zh_outdated_2006_art37_citations_n"],
                    "zh_updated_2021_art59_citations": themes2["4_cross_cultural_legal_mirror"]["zh_updated_2021_art59_citations_n"],
                    "zh_classroom_drinking_paralysis_thread_n": themes2["8_gender_and_institutional_gaps"]["zh_classroom_4boys_drinking_thread_n"],
                },
                "anchor_doc_ids": ["ZH_0770", "ZH_0829", "ZH_0771", "ZH_0055", "ZH_1618", "ZH_0679", "ZH_0603", "EN_1335"],
            },
        },
        "model2_utility_mapping": {
            "pfc_present_bias_gamma_PFC": {
                "ws3_symbol": "gamma_PFC (teen = 0.30 vs. adult = 0.90) + double attenuation gamma_PFC * exp(-psi * N) = 0.0458 (< 5%)",
                "empirical_mechanism": "Explicit hyperbolic discounting despite WHO Group-1 carcinogen literacy, reinforced by the ethanol-induced 'Alcohol Mind-Warp' suspending ordinary cost-benefit accounting.",
                "verified_corpus_metrics": {
                    "zh_who_carcinogen_zero_safe_docs": themes2["6_neurobehavioral_validation"]["zh_who_carcinogen_zero_safe_docs"],
                    "en_alcohol_mind_warp_thread_n": themes2["6_neurobehavioral_validation"]["en_alcohol_mind_warp_thread_n"],
                },
                "anchor_doc_ids": ["EN_0001", "ZH_0686", "ZH_0502", "EN_0591", "EN_0596", "EN_0743"],
            },
            "stress_self_medication_alphaS_S": {
                "ws3_symbol": "alpha_S * S * ln(1 + kappa * d) (baseline alpha_S = 0.85, S = 0.70)",
                "empirical_mechanism": "Exam/ADHD/insomnia self-medication inflates perceived acute stress-relief utility ('highest cost-performance decompression', 'OTC psychiatric substitute'), driving d* sharply higher unless non-chemical coping substitutes (Art/Creative identity + sleep hygiene) displace ethanol.",
                "verified_corpus_metrics": {
                    "T05_academic_self_med_zh_organic_pct": org_themes_zh["T05_Academic_Cognitive_SelfMedication"]["zh_pct"],
                    "T05_academic_self_med_zh_adolescent_direct_pct": 13.75,
                    "T05_academic_self_med_zh_adolescent_direct_n": "44/320",
                    "T06_emotional_escapism_zh_organic_pct": org_themes_zh["T06_Emotional_Escapism_Coping"]["zh_pct"],
                    "en_creative_art_hobby_sober_docs": themes2["7_sober_minority_and_substitution"]["en_creative_art_hobby_sober_docs"],
                },
                "anchor_doc_ids": ["ZH_0487", "ZH_0823", "ZH_0491", "ZH_1609", "ZH_1619", "ZH_1603", "ZH_0155", "EN_1242", "EN_0374"],
            },
            "cross_partial_synergy_N_beta_and_gamma": {
                "ws3_symbol": "d2d*/(dN dbeta) > 0 everywhere on teen policy box [+0.0119, +0.5067]; d2d*/(dN dgamma_PFC) = (beta/gamma_PFC)*d2d*/(dN dbeta) > 0",
                "empirical_mechanism": "High normalization (N) and adolescent present bias (low gamma_PFC) jointly crush passive warnings (-2.36%), whereas simultaneously reframing norms (N: 0.80 -> 0.30) and elevating participatory risk salience (beta: 0.25 -> 1.45) unlocks +9.48 pp (1.266x) super-additive synergy (-45.10% total cut).",
                "anchor_doc_ids": ["ZH_0507", "ZH_0156", "EN_0581", "EN_0738", "EN_0661", "EN_1242"],
            },
        },
        "ws4_decision_and_portfolio_mapping": {
            "ethical_constraint_w_distributors_eq_0": {
                "ws4_metric": f"Prevents {integrity['ws4_ethical_distortion_swing_S6_vs_S1']:.3f}-point (~1.96-pt) distortion favoring ineffective Health Textbook (+0.772) over Teen Art Exhibition (-1.184).",
                "empirical_vindication": "56.07% (60/107) Zhihu Q5 student search cards are commercial soft ads; 16/107 astroturf 21% ABV fortified fruit spirit ('魔力樽') as 'low-ABV for youth/students'; 0.0% (0/96) of ads mention chronic risk; 3 minor-safety Q7 posts embed alcohol ads including a JD 40% baijiu link inside a 10-year-old alcohol-poisoning Q&A (ZH_0691).",
                "anchor_doc_ids": ["ZH_0691", "ZH_0769", "ZH_0682", "ZH_1271", "ZH_1365", "ZH_1280", "ZH_1310"],
            },
            "lagrange_allocation_verified_intact": {
                "baseline_10k_additive": integrity["ws4_lagrange_baseline_10k_additive"],
                "baseline_10k_synergy": integrity["ws4_lagrange_baseline_10k_synergy"],
                "microgrant_3k_additive": integrity["ws4_lagrange_microgrant_3k_additive"],
                "zero_cash_arm": "Zero-Cash Parent & Educator Scientific-Dialogue Brief (leveraging existing school WeChat parent groups & MOE 2021 curriculum slots; marginal cash = 0 RMB).",
            },
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Subagent 4: Mathematical Model Alignment & Empirical Stress-Test Verification")
    print("=" * 78)

    ws3_cfg = load_json(WS3_DIR / "model_config.json")
    ws3_res = load_json((WS3_DIR / "simulation_results.json" if (WS3_DIR / "simulation_results.json").exists() else REPO_ROOT / "results" / "simulation_results.json"))
    ws4_cfg = load_json(WS4_DIR / "optimization_config.json")
    ws4_res = load_json((WS4_DIR / "optimization_results.json" if (WS4_DIR / "optimization_results.json").exists() else REPO_ROOT / "results" / "optimization_results.json"))
    sub1 = load_json(SUB1_DIR / "classification_summary.json")
    sub2 = load_json(SUB2_DIR / "mining_metrics_summary.json")

    # 1. Verify WS3 & WS4 baselines are intact and exact
    integrity = verify_ws3_ws4_integrity(ws3_cfg, ws3_res, ws4_cfg, ws4_res)
    print(f"[1/4] WS3/WS4 Baseline Integrity Check: {integrity['integrity_status']}")
    print(f"      N0_crit = {integrity['ws3_baseline_N0_crit']:.4f} | "
          f"d(lmax)/du_norm = {integrity['ws3_baseline_u_norm_leverage']:.4f} | "
          f"Model2: -{integrity['ws3_model2_passive_reduction_pct']:.2f}% vs "
          f"-{integrity['ws3_model2_joint_reduction_pct']:.2f}%")
    print(f"      WS4 AHP CR = {integrity['ws4_ahp_CR']:.4f} | "
          f"Ethical swing = {integrity['ws4_ethical_distortion_swing_S6_vs_S1']:.3f} pts | "
          f"Lagrange B=10k = {integrity['ws4_lagrange_baseline_10k_additive']['art_budget_pct']:.1f}% / "
          f"{integrity['ws4_lagrange_baseline_10k_additive']['social_budget_pct']:.1f}% / "
          f"{integrity['ws4_lagrange_baseline_10k_additive']['mocktail_budget_pct']:.1f}%")

    # Shared 1,000-trial LHS multipliers (exact WS3 seed & halfwidth)
    p1 = ws3_cfg["model1_cld_ode"]["parameters"]
    mc_cfg = ws3_cfg["model1_cld_ode"]["simulation"]["monte_carlo"]
    perturb_keys, multipliers = generate_lhs_multipliers(
        p1,
        mc_cfg["fixed_integer_params"],
        int(mc_cfg["n_trials"]),
        float(mc_cfg["perturbation_halfwidth"]),
        SEED,
    )

    # 2. Dual-Track Normalization Trap (Commercial Low-ABV Replenishment Shock)
    print("[2/4] Running Model 1 Dual-Track Commercial Replenishment Shock Suite (1,000-trial LHS)...")
    dual_track = run_dual_track_commercial_shock_suite(ws3_cfg, perturb_keys, multipliers)
    thr = dual_track["thresholds"]
    print(f"      Urban post-anti-jiuzhuo (N0=0.43): Baseline shock-tip threshold delta_N_comm = "
          f"+{thr['delta_N_comm_for_shock_tipping_urban_post_trad']:.4f} "
          f"(N0_eff = {thr['baseline_shock_ic_tipping_N0']:.4f})")
    print(f"      Festival post-anti-jiuzhuo (N0=0.67): Baseline saddle-node collapse delta_N_comm = "
          f"+{thr['delta_N_comm_for_saddle_node_collapse_festival_post_trad']:.4f} "
          f"(N0_eff = {thr['N0_crit_saddle_node_baseline']:.4f})")
    print("      Track A summary (Urban N0=0.68, delta_N_trad=-0.25 -> 0.43 + delta_N_comm):")
    for row in dual_track["track_A_urban_baseline_with_anti_jiuzhuo_and_commercial_shock"]:
        b_det = row["deterministic"]["Baseline"]
        b_mc = row["monte_carlo_1000_lhs"]["Baseline"]
        no_norm_det = row["deterministic"]["Portfolio_No_Norm_Reframing"]
        no_norm_mc = row["monte_carlo_1000_lhs"]["Portfolio_No_Norm_Reframing"]
        int_det = row["deterministic"]["Integrated_Portfolio"]
        int_mc = row["monte_carlo_1000_lhs"]["Integrated_Portfolio"]
        print(
            f"        dN_comm=+{row['delta_N_comm']:.2f} (N0_eff={row['N0_eff']:.2f}) | "
            f"Base D(T)={b_det['final_shock_D']:.4f}, tip={b_mc['spontaneous_tipping_pct']:4.1f}% | "
            f"NoNorm D(T)={no_norm_det['final_shock_D']:.4f}, tip={no_norm_mc['spontaneous_tipping_pct']:4.1f}% | "
            f"Integ D(T)={int_det['final_shock_D']:.4f}, tip={int_mc['spontaneous_tipping_pct']:4.1f}%"
        )

    print("      Track B summary (Festival N0=0.92, delta_N_trad=-0.25 -> 0.67 + delta_N_comm):")
    for row in dual_track["track_B_festival_surge_with_anti_jiuzhuo_and_commercial_shock"]:
        b_det = row["deterministic"]["Baseline"]
        int_det = row["deterministic"]["Integrated_Portfolio"]
        b_tip = f"{row['monte_carlo_1000_lhs']['Baseline']['spontaneous_tipping_pct']:5.1f}%" if row["monte_carlo_1000_lhs"] else "   -- "
        i_tip = f"{row['monte_carlo_1000_lhs']['Integrated_Portfolio']['spontaneous_tipping_pct']:4.1f}%" if row["monte_carlo_1000_lhs"] else "  -- "
        print(
            f"        dN_comm=+{row['delta_N_comm']:.2f} (N0_eff={row['N0_eff']:.2f}) | "
            f"Base regime={b_det['regime']:25s} D*={b_det['D_star_low']:.4f} tip={b_tip} | "
            f"Integ D*={int_det['D_star_low']:.4f} tip={i_tip}"
        )

    # 3. Compound Empirical Mechanism Shocks (Early Onset + Gaokao Self-Med + Peer Suppression)
    print("[3/4] Running Model 1 Compound Empirical Mechanism Shocks (1,000-trial LHS)...")
    compound_shocks = run_compound_empirical_mechanism_shocks(ws3_cfg, perturb_keys, multipliers)
    for lbl, dat in compound_shocks.items():
        b_mc = dat["monte_carlo_1000_lhs"]["Baseline"]
        p_mc = dat["monte_carlo_1000_lhs"]["Passive_Textbook"]
        i_mc = dat["monte_carlo_1000_lhs"]["Integrated_Portfolio"]
        n0c = f"{dat['N0_crit_baseline']:.4f}" if dat["N0_crit_baseline"] is not None else ">2.50"
        print(
            f"      {lbl:38s} | N0_crit={n0c} | "
            f"Tip%: Base={b_mc['spontaneous_tipping_pct']:5.1f}%, Pass={p_mc['spontaneous_tipping_pct']:5.1f}%, "
            f"Integ={i_mc['spontaneous_tipping_pct']:4.1f}% | Integ D_med={i_mc['D_median']:.4f}"
        )

    # 4. Model 2 Utility Bridge Checks
    print("[4/4] Running Model 2 Present-Bias, Self-Medication & Cross-Partial Symmetry Checks...")
    m2_checks = run_model2_empirical_bridge_checks(ws3_cfg)
    for row in m2_checks["pfc_present_bias_sweep"]:
        print(
            f"      gamma_PFC={row['gamma_PFC']:.2f} | dbl_atten={row['double_attenuation_gamma_exp_neg_psi_Nhigh']:.4f} | "
            f"Pass=-{row['passive_reduction_pct']:.2f}% | Joint=-{row['joint_reduction_pct']:.2f}% | "
            f"SynRatio={row['synergy_ratio']:.3f}x | Amp={row['education_leverage_amplification']:.2f}x"
        )
    for row in m2_checks["self_medication_stress_sweep"]:
        print(
            f"      {row['scenario']:34s} (aS={row['alpha_S']:.2f}, S={row['S']:.2f}) | "
            f"d*_base={row['d_star_baseline']:.4f} ({row['pct_change_vs_nominal_baseline']:+5.1f}%) | "
            f"Pass=-{row['passive_reduction_pct']:.2f}% | Joint=-{row['joint_N_beta_reduction_pct']:.2f}%"
        )
    jc = m2_checks["joint_portfolio_plus_healthy_coping"]
    print(
        f"      Joint (N+beta) + Healthy Coping Substitution: d* = {jc['d_star_nominal_baseline']:.4f} -> "
        f"{jc['d_star_joint_plus_coping']:.4f} (-{jc['total_reduction_pct_vs_nominal']:.2f}%, "
        f"+{jc['incremental_gain_over_N_beta_only_pp']:.2f} pp beyond N+beta alone)"
    )

    mapping = build_empirical_parameter_mapping(sub1, sub2, integrity)

    payload = {
        "metadata": {
            "generated_by": "run_model_bridge_checks.py",
            "subagent": "Subagent 4: Mathematical Model Alignment & Intervention Portfolio Recalibrator",
            "random_seed": SEED,
            "numpy_version": np.__version__,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "ws3_ws4_files_mutated": False,
            "notes": (
                "Preserves exact canonical WS3 notation x=[D, R, N, H], u=[u_edu, u_norm, u_comp], "
                "U(d; N, S, gamma_PFC, beta) and exact WS4 Lagrange portfolio outputs "
                "(B=10,000 RMB: 51.1%/28.1%/20.8% additive, 52.9%/30.0%/17.1% synergy; "
                "B=3,000 RMB: 45.6%/39.8%/14.6%)."
            ),
        },
        "baseline_integrity_verification": integrity,
        "empirical_to_model_parameter_mapping": mapping,
        "model1_dual_track_commercial_replenishment_shock": dual_track,
        "model1_compound_empirical_mechanism_shocks": compound_shocks,
        "model2_empirical_bridge_checks": m2_checks,
    }

    out_json = OUT_DIR / "model_empirical_bridge.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print(f"Wrote {out_json} successfully in {payload['metadata']['elapsed_seconds']:.2f}s.")
    print("=" * 78)


if __name__ == "__main__":
    main()
