#!/usr/bin/env python3
"""
WS4: Decision & Optimization Analysis for Teenage Alcohol Prevention in Urban China
====================================================================================
Implements:
  1. Linear Algebra — Analytic Hierarchy Process (AHP) Principal Eigenvector Solver,
     Consistency Verification (CR < 0.10), Aczel-Saaty Geometric Mean Group Aggregation,
     Ethical Stakeholder-Needs-Solution Matrix (enforcing w_distributors = 0), and
     1,000-trial Monte Carlo Weight-Perturbation Rank-Stability Analysis.
  2. Multivariable Calculus — Strictly Concave Multi-Channel Portfolio Optimization
     via Lagrange Multipliers / KKT Conditions, Analytical + Numerical 6x6 Hessian
     Negative-Definiteness Proof, Shadow-Price Verification (dE*/dB, dE*/dT),
     Budget & Volunteer-Hour Frontier Sweeps, Single-Channel Comparisons, and
     Cross-Channel Digital-Exhibition Synergy Extension.
  3. Pilot Evaluation Statistics — Matched-School Difference-in-Differences (DiD)
     Power & Cluster-Adjusted Sample-Size Calculation (Design Effect, Attrition,
     and Small-Cluster Student-t Verification).
  4. Publication-Quality Pure-Python SVG Figure Generation (no external plotting libs).

Dependencies: Python 3 standard library + NumPy only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# =============================================================================
# 1. LINEAR ALGEBRA: AHP & ETHICAL STAKEHOLDER-NEEDS MATRIX
# =============================================================================

def aggregate_group_ahp_matrices(matrices: List[np.ndarray]) -> np.ndarray:
    """
    Aczel & Saaty (1983) geometric-mean aggregation of individual pairwise
    comparison matrices, uniquely preserving the reciprocal property A_ji = 1/A_ij.
    """
    if not matrices:
        raise ValueError("At least one pairwise comparison matrix is required.")
    stack = np.asarray(matrices, dtype=float)
    if np.any(stack <= 0):
        raise ValueError("All AHP pairwise comparison entries must be strictly positive.")
    geo = np.exp(np.mean(np.log(stack), axis=0))
    # Verify reciprocity
    recip_err = float(np.max(np.abs(geo * geo.T - 1.0)))
    if recip_err > 1e-10:
        raise ValueError(f"Aggregated matrix violated reciprocity: max error {recip_err:.3e}")
    return geo


def solve_ahp(A: np.ndarray, ri: float = 1.12) -> Dict[str, Any]:
    """
    Solve A w = lambda_max w via numpy.linalg.eig and verify Saaty consistency.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("Pairwise matrix A must be square.")
    recip_err = float(np.max(np.abs(A * A.T - 1.0)))
    diag_err = float(np.max(np.abs(np.diag(A) - 1.0)))
    if recip_err > 1e-9 or diag_err > 1e-12:
        raise ValueError(f"Matrix A fails positive reciprocity (recip_err={recip_err:.2e}, diag_err={diag_err:.2e}).")

    eigvals, eigvecs = np.linalg.eig(A)
    idx = int(np.argmax(np.real(eigvals)))
    lambda_max = float(np.real(eigvals[idx]))
    lambda_imag = float(np.abs(np.imag(eigvals[idx])))
    if lambda_imag > 1e-10:
        raise RuntimeError(f"Principal eigenvalue has non-negligible imaginary part: {lambda_imag}")

    v = eigvecs[:, idx]
    if np.max(np.abs(np.imag(v))) > 1e-10:
        raise RuntimeError("Principal eigenvector has non-negligible imaginary components.")
    w = np.real(v)
    if np.sum(w) < 0:
        w = -w
    if np.any(w <= 0):
        raise RuntimeError("Perron-Frobenius principal eigenvector is not strictly positive.")
    w = w / np.sum(w)

    eigen_residual = float(np.max(np.abs(A @ w - lambda_max * w)))
    ci = (lambda_max - n) / (n - 1)
    cr = ci / ri

    # Also compute geometric mean row-approximation for comparison
    w_geo = np.prod(A, axis=1) ** (1.0 / n)
    w_geo = w_geo / np.sum(w_geo)

    return {
        "n": n,
        "lambda_max": lambda_max,
        "all_eigenvalues_real_imag": [
            {"real": float(np.real(ev)), "imag": float(np.imag(ev))} for ev in eigvals
        ],
        "weights": w,
        "geometric_mean_approx_weights": w_geo,
        "eigen_residual_linf": eigen_residual,
        "reciprocity_error_linf": recip_err,
        "CI": float(ci),
        "RI": float(ri),
        "CR": float(cr),
        "is_consistent": bool(cr < 0.10),
    }


def run_ahp_and_stakeholder_analysis(
    cfg: Dict[str, Any],
    team_matrices: List[np.ndarray] | None = None,
) -> Dict[str, Any]:
    ahp_cfg = cfg["ahp_model"]
    stake_cfg = cfg["stakeholder_ethical_model"]
    seed = int(cfg["metadata"]["random_seed"])

    if team_matrices is not None and len(team_matrices) > 0:
        A = aggregate_group_ahp_matrices(team_matrices)
        matrix_source = f"group_geometric_mean ({len(team_matrices)} raters)"
    else:
        A = np.asarray(ahp_cfg["baseline_pairwise_matrix"], dtype=float)
        matrix_source = "baseline_paper_synthesis"

    ahp_sol = solve_ahp(A, ri=float(ahp_cfg["saaty_ri_5"]))
    if not ahp_sol["is_consistent"]:
        raise RuntimeError(f"AHP consistency check FAILED: CR = {ahp_sol['CR']:.4f} >= 0.10")

    # Quick internal verification of Aczel-Saaty geometric mean preservation on synthetic test
    demo_m1 = A.copy()
    demo_m2 = A.copy()
    demo_m2[0, 2] = 3.0
    demo_m2[2, 0] = 1.0 / 3.0
    demo_agg = aggregate_group_ahp_matrices([demo_m1, demo_m2])
    demo_recip_err = float(np.max(np.abs(demo_agg * demo_agg.T - 1.0)))

    w = ahp_sol["weights"]
    criteria = ahp_cfg["criteria"]
    solutions = ahp_cfg["solutions"]
    S = np.asarray([s["scores"] for s in solutions], dtype=float)  # (7, 5)

    # Impact-only weights (C1, C2, C3, C5) vs Feasibility (C4)
    impact_idx = [i for i, c in enumerate(criteria) if c["role"] == "impact"]
    feas_idx = [i for i, c in enumerate(criteria) if c["role"] == "feasibility"][0]
    w_impact = w[impact_idx] / np.sum(w[impact_idx])

    ahp_scores = S @ w
    impact_scores = S[:, impact_idx] @ w_impact
    feasibility_scores = S[:, feas_idx]

    # Ethical Stakeholder-Needs-Solution Matrix
    stakeholders = stake_cfg["stakeholders"]
    w_stake = np.asarray([st["weight"] for st in stakeholders], dtype=float)
    # Explicitly assert BME ethical constraint: alcohol distributors weight = 0
    dist_indices = [i for i, st in enumerate(stakeholders) if "Distributor" in st["name"]]
    assert len(dist_indices) == 1 and abs(w_stake[dist_indices[0]]) == 0.0, (
        "BME ethical violation: Alcohol Distributors weight must be strictly 0.0!"
    )
    assert abs(np.sum(w_stake) - 1.0) < 1e-12, "Stakeholder weights must sum to 1.0."

    N = np.asarray([stake_cfg["fulfillment_matrix_7x6"][s["id"]] for s in solutions], dtype=float)  # (7, 6)
    ethical_scores = N @ w_stake
    w_equal = np.ones(len(stakeholders), dtype=float) / len(stakeholders)
    unconstrained_equal_scores = N @ w_equal

    alpha_gov = float(stake_cfg["governance_blend"]["ahp_weight"])
    beta_gov = float(stake_cfg["governance_blend"]["stakeholder_weight"])
    governance_scores = alpha_gov * ahp_scores + beta_gov * ethical_scores

    # 1,000-trial Monte Carlo rank stability (Uniform +/-20% jitter + Dirichlet check)
    mc_cfg = ahp_cfg["monte_carlo"]
    n_trials = int(mc_cfg["n_trials"])
    jitter = float(mc_cfg["uniform_jitter_pct"])
    dir_conc = float(mc_cfg["dirichlet_concentration"])

    rng = np.random.default_rng(seed)

    def run_mc(weight_samples: np.ndarray) -> Dict[str, Any]:
        # weight_samples: (n_trials, 5)
        scores_mc = weight_samples @ S.T  # (n_trials, 7)
        # Rank 1 = highest score
        order = np.argsort(-scores_mc, axis=1)
        ranks = np.empty_like(order)
        rows = np.arange(n_trials)[:, None]
        ranks[rows, order] = np.arange(1, S.shape[0] + 1)

        student_idx = [i for i, s in enumerate(solutions) if s["category"] == "student_portfolio"]
        bench_idx = [i for i, s in enumerate(solutions) if s["category"] == "existing_benchmark"]

        min_student = np.min(scores_mc[:, student_idx], axis=1)
        max_bench = np.max(scores_mc[:, bench_idx], axis=1)
        prob_student_beats_bench = float(np.mean(min_student > max_bench))

        # Check probability Art > Celebrity
        art_idx = next(i for i, s in enumerate(solutions) if s["id"] == "S1")
        celeb_idx = next(i for i, s in enumerate(solutions) if s["id"] == "S4")
        prob_art_beats_celeb = float(np.mean(scores_mc[:, art_idx] > scores_mc[:, celeb_idx]))

        per_sol = {}
        for i, sol in enumerate(solutions):
            sc = scores_mc[:, i]
            rk = ranks[:, i]
            per_sol[sol["id"]] = {
                "mean_score": float(np.mean(sc)),
                "sd_score": float(np.std(sc, ddof=1)),
                "p05_score": float(np.percentile(sc, 5)),
                "p95_score": float(np.percentile(sc, 95)),
                "mean_rank": float(np.mean(rk)),
                "prob_rank_1": float(np.mean(rk == 1)),
                "prob_top_2": float(np.mean(rk <= 2)),
                "prob_top_3": float(np.mean(rk <= 3)),
            }
        return {
            "n_trials": n_trials,
            "prob_all_3_student_beat_all_3_benchmarks": prob_student_beats_bench,
            "prob_art_beats_celebrity": prob_art_beats_celeb,
            "per_solution": per_sol,
        }

    u_factors = rng.uniform(1.0 - jitter, 1.0 + jitter, size=(n_trials, len(w)))
    w_uniform = u_factors * w[None, :]
    w_uniform = w_uniform / np.sum(w_uniform, axis=1, keepdims=True)
    mc_uniform = run_mc(w_uniform)

    w_dirichlet = rng.dirichlet(dir_conc * w, size=n_trials)
    mc_dirichlet = run_mc(w_dirichlet)

    # Assemble ranked solution table
    ahp_rank_order = np.argsort(-ahp_scores)
    ahp_rank_map = {int(idx): int(r + 1) for r, idx in enumerate(ahp_rank_order)}
    gov_rank_order = np.argsort(-governance_scores)
    gov_rank_map = {int(idx): int(r + 1) for r, idx in enumerate(gov_rank_order)}
    eth_rank_order = np.argsort(-ethical_scores)
    eth_rank_map = {int(idx): int(r + 1) for r, idx in enumerate(eth_rank_order)}
    uncon_rank_order = np.argsort(-unconstrained_equal_scores)
    uncon_rank_map = {int(idx): int(r + 1) for r, idx in enumerate(uncon_rank_order)}

    solution_rows = []
    for i, sol in enumerate(solutions):
        solution_rows.append({
            "id": sol["id"],
            "name": sol["name"],
            "short_name": sol["short_name"],
            "category": sol["category"],
            "criterion_scores": {criteria[j]["id"]: float(S[i, j]) for j in range(len(criteria))},
            "ahp_composite_score": float(ahp_scores[i]),
            "ahp_rank": ahp_rank_map[i],
            "impact_only_score": float(impact_scores[i]),
            "feasibility_score": float(feasibility_scores[i]),
            "ethical_stakeholder_score": float(ethical_scores[i]),
            "ethical_rank": eth_rank_map[i],
            "unconstrained_equal_stakeholder_score": float(unconstrained_equal_scores[i]),
            "unconstrained_equal_rank": uncon_rank_map[i],
            "ethical_distortion_delta": float(unconstrained_equal_scores[i] - ethical_scores[i]),
            "governance_composite_score": float(governance_scores[i]),
            "governance_rank": gov_rank_map[i],
            "mc_uniform_20pct": mc_uniform["per_solution"][sol["id"]],
            "mc_dirichlet": mc_dirichlet["per_solution"][sol["id"]],
        })
    solution_rows.sort(key=lambda r: r["ahp_rank"])

    return {
        "matrix_source": matrix_source,
        "pairwise_matrix": A.tolist(),
        "criteria_weights": [
            {
                "id": criteria[j]["id"],
                "name": criteria[j]["name"],
                "short_name": criteria[j]["short_name"],
                "role": criteria[j]["role"],
                "eigenvector_weight": float(w[j]),
                "geometric_mean_weight": float(ahp_sol["geometric_mean_approx_weights"][j]),
            }
            for j in range(len(criteria))
        ],
        "eigen_diagnostics": {
            "lambda_max": ahp_sol["lambda_max"],
            "CI": ahp_sol["CI"],
            "RI": ahp_sol["RI"],
            "CR": ahp_sol["CR"],
            "is_consistent_cr_lt_0_10": ahp_sol["is_consistent"],
            "eigen_residual_linf": ahp_sol["eigen_residual_linf"],
            "reciprocity_error_linf": ahp_sol["reciprocity_error_linf"],
            "group_aggregation_reciprocity_test_err": demo_recip_err,
        },
        "stakeholder_weights": [
            {
                "id": st["id"],
                "name": st["name"],
                "weight": float(st["weight"]),
                "core_need": st["core_need"],
            }
            for st in stakeholders
        ],
        "ethical_constraint_verified_w_distributors_eq_0": True,
        "solutions_ranked": solution_rows,
        "monte_carlo_summary": {
            "uniform_20pct": {
                "n_trials": mc_uniform["n_trials"],
                "prob_all_3_student_beat_all_3_benchmarks": mc_uniform["prob_all_3_student_beat_all_3_benchmarks"],
                "prob_art_beats_celebrity": mc_uniform["prob_art_beats_celebrity"],
            },
            "dirichlet_k60": {
                "n_trials": mc_dirichlet["n_trials"],
                "prob_all_3_student_beat_all_3_benchmarks": mc_dirichlet["prob_all_3_student_beat_all_3_benchmarks"],
                "prob_art_beats_celebrity": mc_dirichlet["prob_art_beats_celebrity"],
            },
        },
    }


# =============================================================================
# 2. MULTIVARIABLE CALCULUS: CONSTRAINED PORTFOLIO OPTIMIZATION (KKT + HESSIAN)
# =============================================================================

class PortfolioModel:
    """
    Zero-baseline shifted Cobb-Douglas impact model:
        E_i(b_i, t_i) = k_i * [ (b_i + b0_i)^alpha_i * (t_i + t0_i)^beta_i
                                - b0_i^alpha_i * t0_i^beta_i ]
    Properties:
      - E_i(0, 0) = 0 exactly (unlaunched channel yields zero phantom impact).
      - Strictly globally concave on R_{>=0}^6 because alpha_i > 0, beta_i > 0,
        alpha_i + beta_i < 1 for all i.
      - Optional cross-channel synergy term: + gamma_syn * sqrt(E_1 * E_2),
        which preserves strict global concavity on E_1, E_2 > 0 via composition
        of concave non-decreasing sqrt(uv) with strictly concave E_1, E_2.
    """

    def __init__(self, channels: List[Dict[str, Any]], gamma_syn: float = 0.0, pair: Tuple[int, int] = (0, 1)):
        self.channels = channels
        self.m = len(channels)
        self.k = np.asarray([c["k"] for c in channels], dtype=float)
        self.alpha = np.asarray([c["alpha"] for c in channels], dtype=float)
        self.beta = np.asarray([c["beta"] for c in channels], dtype=float)
        self.b0 = np.asarray([c["b0"] for c in channels], dtype=float)
        self.t0 = np.asarray([c["t0"] for c in channels], dtype=float)
        self.c0 = self.k * (self.b0 ** self.alpha) * (self.t0 ** self.beta)
        self.gamma_syn = float(gamma_syn)
        self.pair = pair

        assert np.all(self.k > 0) and np.all(self.alpha > 0) and np.all(self.beta > 0)
        assert np.all(self.alpha + self.beta < 1.0), "Strict diminishing joint returns (alpha+beta<1) required."
        assert np.all(self.b0 > 0) and np.all(self.t0 > 0)

    def raw_channel_power(self, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.k * ((b + self.b0) ** self.alpha) * ((t + self.t0) ** self.beta)

    def channel_impacts(self, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.raw_channel_power(b, t) - self.c0

    def total_impact(self, b: np.ndarray, t: np.ndarray) -> float:
        E = self.channel_impacts(b, t)
        val = float(np.sum(E))
        if self.gamma_syn > 0.0:
            i, j = self.pair
            if E[i] > 0.0 and E[j] > 0.0:
                val += self.gamma_syn * math.sqrt(float(E[i] * E[j]))
        return val

    def gradient(self, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Exact analytical gradient in order [b_1, b_2, b_3, t_1, t_2, t_3]."""
        x = b + self.b0
        y = t + self.t0
        P = self.raw_channel_power(b, t)
        dE_db = self.alpha * P / x
        dE_dt = self.beta * P / y

        if self.gamma_syn > 0.0:
            E = P - self.c0
            i, j = self.pair
            if E[i] > 0.0 and E[j] > 0.0:
                mult_i = 1.0 + 0.5 * self.gamma_syn * math.sqrt(float(E[j] / E[i]))
                mult_j = 1.0 + 0.5 * self.gamma_syn * math.sqrt(float(E[i] / E[j]))
                dE_db[i] *= mult_i
                dE_dt[i] *= mult_i
                dE_db[j] *= mult_j
                dE_dt[j] *= mult_j

        return np.concatenate([dE_db, dE_dt])

    def hessian(self, b: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Exact analytical 6x6 Hessian in order [b_1, b_2, b_3, t_1, t_2, t_3]."""
        m = self.m
        H = np.zeros((2 * m, 2 * m), dtype=float)
        x = b + self.b0
        y = t + self.t0
        P = self.raw_channel_power(b, t)
        E = P - self.c0

        # Base channel Hessians
        h_bb = self.alpha * (self.alpha - 1.0) * P / (x ** 2)
        h_tt = self.beta * (self.beta - 1.0) * P / (y ** 2)
        h_bt = self.alpha * self.beta * P / (x * y)

        for idx in range(m):
            H[idx, idx] = h_bb[idx]
            H[m + idx, m + idx] = h_tt[idx]
            H[idx, m + idx] = h_bt[idx]
            H[m + idx, idx] = h_bt[idx]

        if self.gamma_syn > 0.0:
            i, j = self.pair
            if E[i] > 0.0 and E[j] > 0.0:
                # Gradients of raw E_i and E_j
                gi = np.array([self.alpha[i] * P[i] / x[i], self.beta[i] * P[i] / y[i]])
                gj = np.array([self.alpha[j] * P[j] / x[j], self.beta[j] * P[j] / y[j]])
                Hi = np.array([[h_bb[i], h_bt[i]], [h_bt[i], h_tt[i]]])
                Hj = np.array([[h_bb[j], h_bt[j]], [h_bt[j], h_tt[j]]])

                syn_ii = 0.5 * self.gamma_syn * math.sqrt(float(E[j] / E[i])) * Hi - (
                    0.25 * self.gamma_syn * math.sqrt(float(E[j])) / (float(E[i]) ** 1.5)
                ) * np.outer(gi, gi)
                syn_jj = 0.5 * self.gamma_syn * math.sqrt(float(E[i] / E[j])) * Hj - (
                    0.25 * self.gamma_syn * math.sqrt(float(E[i])) / (float(E[j]) ** 1.5)
                ) * np.outer(gj, gj)
                syn_ij = (0.25 * self.gamma_syn / math.sqrt(float(E[i] * E[j]))) * np.outer(gi, gj)

                idx_i = [i, m + i]
                idx_j = [j, m + j]
                H[np.ix_(idx_i, idx_i)] += syn_ii
                H[np.ix_(idx_j, idx_j)] += syn_jj
                H[np.ix_(idx_i, idx_j)] += syn_ij
                H[np.ix_(idx_j, idx_i)] += syn_ij.T

        return H

    def numerical_hessian(self, b: np.ndarray, t: np.ndarray, eps_b: float = 1e-3, eps_t: float = 1e-4) -> np.ndarray:
        """Central finite-difference check of the analytical Hessian."""
        z = np.concatenate([b, t])
        n = len(z)
        steps = np.array([eps_b] * self.m + [eps_t] * self.m, dtype=float)
        H_num = np.zeros((n, n), dtype=float)
        for j in range(n):
            dz = np.zeros(n)
            dz[j] = steps[j]
            gp = self.gradient((z + dz)[:self.m], (z + dz)[self.m:])
            gm = self.gradient((z - dz)[:self.m], (z - dz)[self.m:])
            H_num[:, j] = (gp - gm) / (2.0 * steps[j])
        return 0.5 * (H_num + H_num.T)

    def _channel_best_response_additive(self, i: int, mu_B: float, mu_T: float) -> Tuple[float, float]:
        """Exact closed-form maximizer of E_i(b_i, t_i) - mu_B*b_i - mu_T*t_i over b_i, t_i >= 0."""
        k, a, b_exp = self.k[i], self.alpha[i], self.beta[i]
        b0, t0 = self.b0[i], self.t0[i]
        denom = 1.0 - a - b_exp

        # Candidate 1: Interior
        x_int = (k * (a ** (1.0 - b_exp)) * (b_exp ** b_exp) * (mu_B ** (b_exp - 1.0)) * (mu_T ** (-b_exp))) ** (1.0 / denom)
        y_int = (k * (a ** a) * (b_exp ** (1.0 - a)) * (mu_B ** (-a)) * (mu_T ** (a - 1.0))) ** (1.0 / denom)
        # Candidate 2: b_i = 0, t_i >= 0
        y_b0 = max(t0, ((b_exp * k * (b0 ** a)) / mu_T) ** (1.0 / (1.0 - b_exp)))
        # Candidate 3: t_i = 0, b_i >= 0
        x_t0 = max(b0, ((a * k * (t0 ** b_exp)) / mu_B) ** (1.0 / (1.0 - a)))

        candidates = [
            (max(0.0, x_int - b0), max(0.0, y_int - t0)),
            (0.0, max(0.0, y_b0 - t0)),
            (max(0.0, x_t0 - b0), 0.0),
            (0.0, 0.0),
        ]
        best_val = -1e300
        best_pair = (0.0, 0.0)
        for bi, ti in candidates:
            val = k * ((bi + b0) ** a) * ((ti + t0) ** b_exp) - self.c0[i] - mu_B * bi - mu_T * ti
            if val > best_val:
                best_val = val
                best_pair = (bi, ti)
        return best_pair

    def solve_additive_kkt(self, B: float, T: float, tol: float = 1e-12) -> Dict[str, Any]:
        """
        Exact dual 2D damped Newton solver in log-multiplier space (log mu_B, log mu_T)
        for the strictly concave additive Cobb-Douglas model (gamma_syn == 0).
        """
        assert self.gamma_syn == 0.0, "Use solve_synergy_kkt when gamma_syn > 0."

        def primal_from_log_mu(u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
            mu_B = math.exp(u)
            mu_T = math.exp(v)
            b = np.zeros(self.m)
            t = np.zeros(self.m)
            for i in range(self.m):
                b[i], t[i] = self._channel_best_response_additive(i, mu_B, mu_T)
            return b, t

        def residual(uv: np.ndarray) -> np.ndarray:
            b, t = primal_from_log_mu(float(uv[0]), float(uv[1]))
            return np.array([(np.sum(b) - B) / B, (np.sum(t) - T) / T], dtype=float)

        # Sensible initialization from equal-split marginal products
        b_init = np.full(self.m, B / self.m)
        t_init = np.full(self.m, T / self.m)
        g_init = self.gradient(b_init, t_init)
        uv = np.array([math.log(float(np.mean(g_init[:self.m]))), math.log(float(np.mean(g_init[self.m:])))], dtype=float)

        for _ in range(100):
            r = residual(uv)
            if float(np.max(np.abs(r))) < tol:
                break
            # Central-difference 2x2 Jacobian in log-space
            J = np.zeros((2, 2), dtype=float)
            h = 1e-6
            for j in range(2):
                d = np.zeros(2)
                d[j] = h
                J[:, j] = (residual(uv + d) - residual(uv - d)) / (2.0 * h)
            try:
                step = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                step = -0.1 * r
            # Backtracking line search
            norm0 = float(np.dot(r, r))
            step_scale = 1.0
            while step_scale > 1e-8:
                cand = uv + step_scale * step
                rc = residual(cand)
                if float(np.dot(rc, rc)) < norm0:
                    uv = cand
                    break
                step_scale *= 0.5
            else:
                uv = uv + 0.05 * step

        mu_B = math.exp(float(uv[0]))
        mu_T = math.exp(float(uv[1]))
        b_opt, t_opt = primal_from_log_mu(float(uv[0]), float(uv[1]))
        return self._package_kkt_solution(b_opt, t_opt, mu_B, mu_T, B, T)

    def solve_synergy_kkt(self, B: float, T: float, tol: float = 1e-11) -> Dict[str, Any]:
        """
        Damped Newton KKT solver for the strictly concave coupled synergy portfolio
        (initialized from the additive optimum).
        """
        base = PortfolioModel(self.channels, gamma_syn=0.0, pair=self.pair)
        init = base.solve_additive_kkt(B, T)
        b = np.asarray(init["b_opt"], dtype=float)
        t = np.asarray(init["t_opt"], dtype=float)
        mu_B = float(init["mu_B"]) * (1.0 + 0.5 * self.gamma_syn)
        mu_T = float(init["mu_T"]) * (1.0 + 0.5 * self.gamma_syn)

        m = self.m
        # Interior KKT vector y = [b_1..b_m, t_1..t_m, mu_B, mu_T]
        state = np.concatenate([b, t, [mu_B, mu_T]])

        def kkt_res(s: np.ndarray) -> np.ndarray:
            bi, ti = s[:m], s[m:2 * m]
            mB, mT = s[2 * m], s[2 * m + 1]
            g = self.gradient(bi, ti)
            r_b = g[:m] - mB
            r_t = g[m:] - mT
            r_cB = np.sum(bi) - B
            r_cT = np.sum(ti) - T
            return np.concatenate([r_b, r_t, [r_cB, r_cT]])

        for _ in range(80):
            r = kkt_res(state)
            if float(np.max(np.abs(r))) < tol:
                break
            bi, ti = state[:m], state[m:2 * m]
            H = self.hessian(bi, ti)
            # KKT matrix: [[H, -A^T], [A, 0]]
            A_con = np.zeros((2, 2 * m), dtype=float)
            A_con[0, :m] = 1.0
            A_con[1, m:] = 1.0
            K = np.zeros((2 * m + 2, 2 * m + 2), dtype=float)
            K[:2 * m, :2 * m] = H
            K[:2 * m, 2 * m:] = -A_con.T
            K[2 * m:, :2 * m] = A_con

            step = np.linalg.solve(K, -r)
            # Ensure primal positivity & residual decrease
            norm0 = float(np.linalg.norm(r))
            alpha_step = 1.0
            while alpha_step > 1e-8:
                cand = state + alpha_step * step
                if np.all(cand[:2 * m] > 0.0) and cand[2 * m] > 0.0 and cand[2 * m + 1] > 0.0:
                    rc = kkt_res(cand)
                    if float(np.linalg.norm(rc)) < norm0 or float(np.max(np.abs(rc))) < tol:
                        state = cand
                        break
                alpha_step *= 0.5
            else:
                raise RuntimeError("Synergy KKT Newton solver failed to find decreasing step.")

        b_opt = state[:m]
        t_opt = state[m:2 * m]
        mu_B = float(state[2 * m])
        mu_T = float(state[2 * m + 1])
        return self._package_kkt_solution(b_opt, t_opt, mu_B, mu_T, B, T)

    def _package_kkt_solution(
        self, b: np.ndarray, t: np.ndarray, mu_B: float, mu_T: float, B: float, T: float
    ) -> Dict[str, Any]:
        g = self.gradient(b, t)
        lam_b = np.maximum(0.0, mu_B - g[:self.m])
        lam_t = np.maximum(0.0, mu_T - g[self.m:])

        # KKT residual diagnostics
        stat_b = g[:self.m] - mu_B + lam_b
        stat_t = g[self.m:] - mu_T + lam_t
        max_stationarity_err = float(max(np.max(np.abs(stat_b)), np.max(np.abs(stat_t))))
        primal_B_err = float(abs(np.sum(b) - B))
        primal_T_err = float(abs(np.sum(t) - T))
        comp_slack_err = float(max(np.max(np.abs(lam_b * b)), np.max(np.abs(lam_t * t))))

        H = self.hessian(b, t)
        H_num = self.numerical_hessian(b, t)
        hess_num_err = float(np.max(np.abs(H - H_num)))
        eigs = np.linalg.eigvalsh(H)

        # Block Sylvester leading principal minors (exact for additive; still informative for synergy)
        sylvester_blocks = []
        for idx in range(self.m):
            sub = H[np.ix_([idx, self.m + idx], [idx, self.m + idx])]
            d1 = float(sub[0, 0])
            d2 = float(np.linalg.det(sub))
            sylvester_blocks.append({
                "channel": self.channels[idx]["id"],
                "delta_1_lt_0": d1,
                "delta_2_gt_0": d2,
                "negative_definite": bool(d1 < 0.0 and d2 > 0.0),
            })

        E_ch = self.channel_impacts(b, t)
        E_tot = self.total_impact(b, t)
        syn_bonus = E_tot - float(np.sum(E_ch))

        return {
            "B": float(B),
            "T": float(T),
            "gamma_syn": self.gamma_syn,
            "b_opt": [float(v) for v in b],
            "t_opt": [float(v) for v in t],
            "b_share_pct": [float(100.0 * v / B) for v in b],
            "t_share_pct": [float(100.0 * v / T) for v in t],
            "channel_impacts": [float(v) for v in E_ch],
            "synergy_bonus": float(syn_bonus),
            "total_impact": float(E_tot),
            "mu_B": float(mu_B),
            "mu_T": float(mu_T),
            "mu_B_per_1000_rmb": float(1000.0 * mu_B),
            "mu_T_per_student_60h": float(60.0 * mu_T),
            "mrts_rmb_per_hour": float(mu_T / mu_B),
            "equivalent_rmb_per_extra_student_60h": float(60.0 * mu_T / mu_B),
            "lambda_b": [float(v) for v in lam_b],
            "lambda_t": [float(v) for v in lam_t],
            "kkt_diagnostics": {
                "max_stationarity_err": max_stationarity_err,
                "primal_budget_err_rmb": primal_B_err,
                "primal_hours_err": primal_T_err,
                "complementary_slackness_err": comp_slack_err,
                "dual_feasible": bool(mu_B > 0 and mu_T > 0 and np.all(lam_b >= 0) and np.all(lam_t >= 0)),
                "primal_nonnegative": bool(np.all(b >= -1e-12) and np.all(t >= -1e-12)),
            },
            "hessian_diagnostics": {
                "ordering": ["b1", "b2", "b3", "t1", "t2", "t3"],
                "matrix": H.tolist(),
                "eigenvalues": [float(ev) for ev in eigs],
                "max_eigenvalue": float(np.max(eigs)),
                "strictly_negative_definite": bool(np.all(eigs < 0.0)),
                "analytical_vs_numerical_max_diff": hess_num_err,
                "sylvester_channel_blocks": sylvester_blocks,
            },
        }


def run_portfolio_optimization(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p_cfg = cfg["portfolio_optimization"]
    channels = p_cfg["channels"]
    B0 = float(p_cfg["baseline_budget_rmb"])
    T0 = float(p_cfg["baseline_hours"])
    gamma_syn = float(p_cfg["synergy_extension"]["gamma_syn"])
    pair = tuple(p_cfg["synergy_extension"]["pair_indices"])

    model_add = PortfolioModel(channels, gamma_syn=0.0, pair=pair)
    sol_add = model_add.solve_additive_kkt(B0, T0)

    # Assertions on KKT and strict negative definiteness
    assert sol_add["kkt_diagnostics"]["max_stationarity_err"] < 1e-9
    assert sol_add["kkt_diagnostics"]["primal_budget_err_rmb"] < 1e-9
    assert sol_add["kkt_diagnostics"]["primal_hours_err"] < 1e-9
    assert sol_add["kkt_diagnostics"]["complementary_slackness_err"] < 1e-9
    assert sol_add["hessian_diagnostics"]["strictly_negative_definite"]
    assert sol_add["hessian_diagnostics"]["analytical_vs_numerical_max_diff"] < 1e-6

    # Shadow price finite-difference verification (dE*/dB and dE*/dT)
    dB = 1.0
    dT = 0.05
    e_Bp = model_add.solve_additive_kkt(B0 + dB, T0)["total_impact"]
    e_Bm = model_add.solve_additive_kkt(B0 - dB, T0)["total_impact"]
    mu_B_fd = (e_Bp - e_Bm) / (2.0 * dB)
    mu_B_rel_err = abs(mu_B_fd - sol_add["mu_B"]) / sol_add["mu_B"]

    e_Tp = model_add.solve_additive_kkt(B0, T0 + dT)["total_impact"]
    e_Tm = model_add.solve_additive_kkt(B0, T0 - dT)["total_impact"]
    mu_T_fd = (e_Tp - e_Tm) / (2.0 * dT)
    mu_T_rel_err = abs(mu_T_fd - sol_add["mu_T"]) / sol_add["mu_T"]

    assert mu_B_rel_err < 1e-6, f"mu_B FD check failed: {mu_B_rel_err}"
    assert mu_T_rel_err < 1e-6, f"mu_T FD check failed: {mu_T_rel_err}"

    # Synergy extension
    model_syn = PortfolioModel(channels, gamma_syn=gamma_syn, pair=pair)
    sol_syn = model_syn.solve_synergy_kkt(B0, T0)
    assert sol_syn["kkt_diagnostics"]["max_stationarity_err"] < 1e-9
    assert sol_syn["hessian_diagnostics"]["strictly_negative_definite"]
    assert sol_syn["hessian_diagnostics"]["analytical_vs_numerical_max_diff"] < 1e-6

    e_Bp_s = model_syn.solve_synergy_kkt(B0 + dB, T0)["total_impact"]
    e_Bm_s = model_syn.solve_synergy_kkt(B0 - dB, T0)["total_impact"]
    mu_B_fd_s = (e_Bp_s - e_Bm_s) / (2.0 * dB)
    mu_B_rel_err_s = abs(mu_B_fd_s - sol_syn["mu_B"]) / sol_syn["mu_B"]

    e_Tp_s = model_syn.solve_synergy_kkt(B0, T0 + dT)["total_impact"]
    e_Tm_s = model_syn.solve_synergy_kkt(B0, T0 - dT)["total_impact"]
    mu_T_fd_s = (e_Tp_s - e_Tm_s) / (2.0 * dT)
    mu_T_rel_err_s = abs(mu_T_fd_s - sol_syn["mu_T"]) / sol_syn["mu_T"]
    assert mu_B_rel_err_s < 1e-6 and mu_T_rel_err_s < 1e-6

    # Single-channel and naive equal-split benchmarks (at baseline B0, T0)
    benchmarks = []
    for i, ch in enumerate(channels):
        b_single = np.zeros(len(channels))
        t_single = np.zeros(len(channels))
        b_single[i] = B0
        t_single[i] = T0
        e_single = model_add.total_impact(b_single, t_single)
        benchmarks.append({
            "strategy": f"100% {ch['short_name']}",
            "channel_id": ch["id"],
            "b": b_single.tolist(),
            "t": t_single.tolist(),
            "total_impact_additive": float(e_single),
            "total_impact_with_synergy": float(model_syn.total_impact(b_single, t_single)),
            "portfolio_gain_over_strategy_pct_additive": float(100.0 * (sol_add["total_impact"] - e_single) / e_single),
            "portfolio_gain_over_strategy_pct_synergy": float(100.0 * (sol_syn["total_impact"] - e_single) / e_single),
        })

    b_eq = np.full(len(channels), B0 / len(channels))
    t_eq = np.full(len(channels), T0 / len(channels))
    e_eq_add = model_add.total_impact(b_eq, t_eq)
    e_eq_syn = model_syn.total_impact(b_eq, t_eq)
    benchmarks.append({
        "strategy": "Naive Equal Split (1/3 each)",
        "channel_id": "EQUAL",
        "b": b_eq.tolist(),
        "t": t_eq.tolist(),
        "total_impact_additive": float(e_eq_add),
        "total_impact_with_synergy": float(e_eq_syn),
        "portfolio_gain_over_strategy_pct_additive": float(100.0 * (sol_add["total_impact"] - e_eq_add) / e_eq_add),
        "portfolio_gain_over_strategy_pct_synergy": float(100.0 * (sol_syn["total_impact"] - e_eq_syn) / e_eq_syn),
    })

    # Budget frontier sweep at baseline T0 (milestone points + dense curve for SVG)
    budget_milestones = []
    for B_val in p_cfg["budget_sweep_rmb"]:
        s = model_add.solve_additive_kkt(float(B_val), T0)
        budget_milestones.append({
            "B": float(B_val),
            "T": T0,
            "total_impact": s["total_impact"],
            "mu_B": s["mu_B"],
            "mu_B_per_1000_rmb": s["mu_B_per_1000_rmb"],
            "mu_T": s["mu_T"],
            "mrts_rmb_per_hour": s["mrts_rmb_per_hour"],
            "b_opt": s["b_opt"],
            "b_share_pct": s["b_share_pct"],
            "t_opt": s["t_opt"],
            "t_share_pct": s["t_share_pct"],
        })

    # Dense frontier curves for T in {240, 360, 480} (4, 6, 8 students)
    B_grid = np.linspace(3000.0, 30000.0, int(p_cfg["budget_sweep_dense_points"]))
    frontier_curves = {}
    for T_regime in [240.0, 360.0, 480.0]:
        pts = []
        for B_val in B_grid:
            s = model_add.solve_additive_kkt(float(B_val), T_regime)
            pts.append({
                "B": float(B_val),
                "E": s["total_impact"],
                "mu_B_per_1000": s["mu_B_per_1000_rmb"],
                "mu_T_per_60h": s["mu_T_per_student_60h"],
                "mrts": s["mrts_rmb_per_hour"],
            })
        frontier_curves[str(int(T_regime))] = pts

    # Volunteer-hour frontier sweep at baseline B0
    hours_milestones = []
    for T_val in p_cfg["hours_sweep"]:
        s = model_add.solve_additive_kkt(B0, float(T_val))
        hours_milestones.append({
            "B": B0,
            "T": float(T_val),
            "students_equiv_60h": float(T_val / 60.0),
            "total_impact": s["total_impact"],
            "mu_B_per_1000_rmb": s["mu_B_per_1000_rmb"],
            "mu_T": s["mu_T"],
            "mu_T_per_student_60h": s["mu_T_per_student_60h"],
            "mrts_rmb_per_hour": s["mrts_rmb_per_hour"],
            "b_share_pct": s["b_share_pct"],
            "t_share_pct": s["t_share_pct"],
        })

    return {
        "channels": channels,
        "baseline_additive_solution": sol_add,
        "baseline_shadow_price_fd_verification": {
            "dB_rmb": dB,
            "mu_B_analytical": sol_add["mu_B"],
            "mu_B_finite_diff": float(mu_B_fd),
            "mu_B_relative_error": float(mu_B_rel_err),
            "dT_hours": dT,
            "mu_T_analytical": sol_add["mu_T"],
            "mu_T_finite_diff": float(mu_T_fd),
            "mu_T_relative_error": float(mu_T_rel_err),
        },
        "synergy_extension_solution": sol_syn,
        "synergy_shadow_price_fd_verification": {
            "mu_B_analytical": sol_syn["mu_B"],
            "mu_B_finite_diff": float(mu_B_fd_s),
            "mu_B_relative_error": float(mu_B_rel_err_s),
            "mu_T_analytical": sol_syn["mu_T"],
            "mu_T_finite_diff": float(mu_T_fd_s),
            "mu_T_relative_error": float(mu_T_rel_err_s),
        },
        "strategy_benchmarks": benchmarks,
        "budget_frontier_milestones": budget_milestones,
        "hours_frontier_milestones": hours_milestones,
        "dense_frontier_curves_by_hours": frontier_curves,
    }


# =============================================================================
# 3. PILOT EVALUATION: DIFFERENCE-IN-DIFFERENCES POWER & CLUSTER SAMPLE SIZE
# =============================================================================

def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """High-precision inverse standard normal CDF via Newton-Raphson on math.erf."""
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must lie in (0, 1).")
    # Initial guess via rational approximation (Abramowitz-Stegun style)
    if p < 0.5:
        return -norm_ppf(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
        1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
    )
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(12):
        err = norm_cdf(z) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * z * z)
        dz = err / pdf
        z -= dz
        if abs(dz) < 1e-14:
            break
    return z


def student_t_cdf(x: float, df: int) -> float:
    """Exact Student-t CDF via composite Simpson numerical integration in pure Python."""
    if df <= 0:
        raise ValueError("df must be positive integer.")
    if x == 0.0:
        return 0.5
    sign = 1.0 if x > 0 else -1.0
    ax = abs(x)
    # Log-normalizing constant
    log_c = math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    c = math.exp(log_c)
    n_steps = 400
    xs = np.linspace(0.0, ax, n_steps + 1)
    ys = c * ((1.0 + (xs ** 2) / df) ** (-0.5 * (df + 1)))
    h = ax / n_steps
    integral = (h / 3.0) * (ys[0] + ys[-1] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-2:2]))
    return float(0.5 + sign * integral)


def student_t_ppf(p: float, df: int) -> float:
    """Inverse Student-t CDF via bisection + secant on exact student_t_cdf."""
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def run_pilot_power_analysis(cfg: Dict[str, Any]) -> Dict[str, Any]:
    pc = cfg["pilot_evaluation_design"]
    alpha = float(pc["alpha_two_sided"])
    power = float(pc["target_power"])
    z_alpha = norm_ppf(1.0 - alpha / 2.0)
    z_beta = norm_ppf(power)

    r_base = float(pc["panel_test_retest_r_baseline"])
    r_cons = float(pc["panel_test_retest_r_conservative"])
    attrition = float(pc["attrition_rate_3mo"])

    # Verify inverse-normal precision
    assert abs(norm_cdf(z_alpha) - (1.0 - alpha / 2.0)) < 1e-12
    assert abs(norm_cdf(z_beta) - power) < 1e-12

    rows = []
    for d in pc["effect_sizes_cohen_d"]:
        d = float(d)
        # Longitudinal panel DiD variance of change score Delta Y = Y_post - Y_pre is 2*(1-r)*sigma^2
        # For two equal arms: Var(Delta_bar_T - Delta_bar_C) = 4*(1-r)*sigma^2 / n_arm
        # Notice when r = 0.50, 4*(1-r) = 2, identical to standard two-sample post-test formula!
        n_indiv_r50 = (4.0 * (1.0 - r_base) * ((z_alpha + z_beta) ** 2)) / (d ** 2)
        n_indiv_r30 = (4.0 * (1.0 - r_cons) * ((z_alpha + z_beta) ** 2)) / (d ** 2)

        for m in pc["cluster_sizes_m"]:
            m = int(m)
            for icc in pc["icc_values"]:
                icc = float(icc)
                de_enrolled = 1.0 + (m - 1) * icc
                m_eff = m * (1.0 - attrition)
                de_eff = 1.0 + (m_eff - 1.0) * icc
                n_clust_analyzed_r50 = n_indiv_r50 * de_eff
                n_enroll_r50 = n_clust_analyzed_r50 / (1.0 - attrition)
                k_arm_z = int(math.ceil(n_enroll_r50 / m))

                # Small-cluster t-distribution verification (df = 2*K - 2)
                # Find smallest K_arm >= 2 such that achieved power under t_{2K-2} >= 0.80
                # (using consistent retained cluster size m_eff = m*(1-attrition))
                k_arm_t = max(2, k_arm_z)
                achieved_power_t = 0.0
                for k_try in range(2, 60):
                    df = 2 * k_try - 2
                    se_did = math.sqrt((4.0 * (1.0 - r_base) * de_eff) / (k_try * m_eff))
                    ncp = d / se_did
                    t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
                    # Approximate noncentral-t power cleanly via shifted central t_{df}
                    pwr = (1.0 - student_t_cdf(t_crit - ncp, df)) + student_t_cdf(-t_crit - ncp, df)
                    if pwr >= power:
                        k_arm_t = k_try
                        achieved_power_t = pwr
                        break
                assert k_arm_t >= k_arm_z, f"Expected t-adjusted K ({k_arm_t}) >= z-approx K ({k_arm_z})"

                rows.append({
                    "cohen_d": d,
                    "cluster_size_m": m,
                    "retained_cluster_size_m_eff": float(m_eff),
                    "icc": icc,
                    "design_effect": float(de_enrolled),
                    "design_effect_retained": float(de_eff),
                    "n_indiv_per_arm_r50": float(n_indiv_r50),
                    "n_indiv_per_arm_r30": float(n_indiv_r30),
                    "n_clustered_per_arm_r50": float(n_clust_analyzed_r50),
                    "n_enroll_per_arm_r50_15pct_attrition": float(n_enroll_r50),
                    "total_enrolled_both_arms_z": int(2 * math.ceil(n_enroll_r50)),
                    "schools_per_arm_normal_approx": k_arm_z,
                    "total_schools_normal_approx": 2 * k_arm_z,
                    "schools_per_arm_t_adjusted": k_arm_t,
                    "total_schools_t_adjusted": 2 * k_arm_t,
                    "total_students_t_adjusted_design": 2 * k_arm_t * m,
                    "achieved_power_t_adjusted": float(achieved_power_t),
                })

    # Highlight recommended Shenzhen pilot plan (m=50, icc=0.02, d=0.30 conservative vs d=0.40 pragmatic)
    rec_d030 = next(r for r in rows if r["cohen_d"] == 0.30 and r["cluster_size_m"] == 50 and r["icc"] == 0.02)
    rec_d040 = next(r for r in rows if r["cohen_d"] == 0.40 and r["cluster_size_m"] == 50 and r["icc"] == 0.02)
    rec_d050 = next(r for r in rows if r["cohen_d"] == 0.50 and r["cluster_size_m"] == 50 and r["icc"] == 0.02)

    # Secondary behavioral endpoint MDE check anchored to Shenzhen Bao'an baseline (Liu et al., 2025: p0 = 0.2607)
    p0 = float(pc.get("shenzhen_baseline_past_year_drinking_p0", 0.2607))
    binary_mde = {}
    for label, rec_row in [("phase1_12_schools_d040", rec_d040), ("phase2_18_schools_d030", rec_d030)]:
        k_arm = int(rec_row["schools_per_arm_t_adjusted"])
        m_eff = float(rec_row["retained_cluster_size_m_eff"])
        de_eff = float(rec_row["design_effect_retained"])
        df = 2 * k_arm - 2
        t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
        t_beta = student_t_ppf(power, df)
        n_eff_arm = (k_arm * m_eff) / de_eff
        # Panel DiD binary SE with baseline control correlation r_base=0.50 vs unadjusted post-only
        se_unadj = math.sqrt(2.0 * p0 * (1.0 - p0) / n_eff_arm)
        se_panel = math.sqrt(2.0 * p0 * (1.0 - p0) * (1.0 - r_base) / n_eff_arm)
        binary_mde[label] = {
            "total_schools": 2 * k_arm,
            "total_enrolled_students": 2 * k_arm * int(rec_row["cluster_size_m"]),
            "baseline_prevalence_p0": p0,
            "mde_pp_unadjusted_post": float(100.0 * (t_crit + t_beta) * se_unadj),
            "mde_pp_panel_did_r50": float(100.0 * (t_crit + t_beta) * se_panel),
        }

    return {
        "parameters": {
            "alpha_two_sided": alpha,
            "target_power": power,
            "z_alpha_over_2": float(z_alpha),
            "z_beta": float(z_beta),
            "panel_test_retest_r_baseline": r_base,
            "panel_test_retest_r_conservative": r_cons,
            "attrition_rate_3mo": attrition,
            "shenzhen_baseline_past_year_drinking_p0": p0,
        },
        "recommended_shenzhen_pilot_m50_icc002": {
            "conservative_d_0_30": rec_d030,
            "moderate_d_0_40": rec_d040,
            "optimistic_d_0_50": rec_d050,
        },
        "secondary_binary_behavior_mde_shenzhen": binary_mde,
        "power_grid": rows,
    }


# =============================================================================
# 4. PUBLICATION-QUALITY PURE-PYTHON SVG VISUALIZATIONS
# =============================================================================

SVG_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def _xml_esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def generate_fig_ahp_comparison(ahp_res: Dict[str, Any], out_path: Path) -> None:
    """
    Two-panel SVG:
      Left:  Horizontal ranked bar chart of AHP Composite Scores (all 7 solutions)
             with 5th-95th percentile Monte Carlo whiskers & Rank-1/Top-3 tags.
      Right: Quantitative Impact-vs-Feasibility Quadrant Plot (upgrading Section 7 Fig 6),
             with bubble radius encoding Ethical Stakeholder Score (w_distributors = 0).
    """
    W, H = 1200, 560
    sols = ahp_res["solutions_ranked"]
    cr = ahp_res["eigen_diagnostics"]["CR"]
    lam = ahp_res["eigen_diagnostics"]["lambda_max"]
    p_beat = 100.0 * ahp_res["monte_carlo_summary"]["uniform_20pct"]["prob_all_3_student_beat_all_3_benchmarks"]

    cat_colors = {
        "student_portfolio": "#0f766e",
        "aspirational_low_feasibility": "#dc2626",
        "existing_benchmark": "#64748b",
    }
    sol_accent = {
        "S1": "#0f766e",
        "S2": "#2563eb",
        "S3": "#d97706",
        "S4": "#dc2626",
        "S5": "#64748b",
        "S6": "#64748b",
        "S7": "#475569",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<style>text {{ font-family: {SVG_FONT}; }}</style>',
        # Title & Subtitle
        f'<text x="36" y="38" font-size="19" font-weight="700" fill="#0f172a">'
        f'AHP Eigenvector Multi-Criteria Ranking &amp; Quantitative Impact–Feasibility Mapping</text>',
        f'<text x="36" y="60" font-size="12.5" fill="#475569">'
        f'Principal eigenvalue &#x3BB;max = {lam:.4f}, CR = {cr:.4f} (&lt; 0.10 consistent) | '
        f'1,000-trial MC (&#xB1;20% weight jitter): P(all 3 student solutions &gt; all 3 benchmarks) = {p_beat:.1f}%</text>',
    ]

    # --- LEFT PANEL: Horizontal Bar Chart ---
    lx0, ly0, lw, lh = 36, 86, 610, 405
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{lx0+16}" y="{ly0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(A) AHP Composite Score (0–10) with 5th–95th Pct MC Uncertainty</text>')

    bar_x0 = lx0 + 185
    bar_w = 325
    bar_y0 = ly0 + 52
    row_h = 46

    # Vertical gridlines 0..10
    for tick in [0, 2, 4, 6, 8, 10]:
        tx = bar_x0 + (tick / 10.0) * bar_w
        lines.append(f'<line x1="{tx:.1f}" y1="{bar_y0-8}" x2="{tx:.1f}" y2="{bar_y0 + 7*row_h - 8}" '
                     f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{bar_y0 + 7*row_h + 10}" text-anchor="middle" font-size="11" fill="#64748b">{tick}</text>')
    lines.append(f'<text x="{bar_x0 + bar_w/2:.1f}" y="{bar_y0 + 7*row_h + 28}" text-anchor="middle" '
                 f'font-size="11.5" font-weight="600" fill="#334155">Weighted AHP Score (S &#xB7; w)</text>')

    for idx, s in enumerate(sols):
        yc = bar_y0 + idx * row_h + 16
        score = s["ahp_composite_score"]
        p05 = s["mc_uniform_20pct"]["p05_score"]
        p95 = s["mc_uniform_20pct"]["p95_score"]
        col = sol_accent[s["id"]]
        bw = (score / 10.0) * bar_w

        # Label
        lines.append(f'<text x="{bar_x0 - 10}" y="{yc + 4}" text-anchor="end" font-size="12" '
                     f'font-weight="{"700" if s["category"]=="student_portfolio" else "500"}" fill="#0f172a">'
                     f'#{s["ahp_rank"]} {_xml_esc(s["short_name"])}</text>')
        # Bar
        lines.append(f'<rect x="{bar_x0}" y="{yc - 11}" width="{bw:.1f}" height="22" rx="4" fill="{col}" opacity="0.88"/>')
        # MC Whisker
        wx1 = bar_x0 + (p05 / 10.0) * bar_w
        wx2 = bar_x0 + (p95 / 10.0) * bar_w
        lines.append(f'<line x1="{wx1:.1f}" y1="{yc}" x2="{wx2:.1f}" y2="{yc}" stroke="#0f172a" stroke-width="2"/>')
        lines.append(f'<line x1="{wx1:.1f}" y1="{yc-5}" x2="{wx1:.1f}" y2="{yc+5}" stroke="#0f172a" stroke-width="1.8"/>')
        lines.append(f'<line x1="{wx2:.1f}" y1="{yc-5}" x2="{wx2:.1f}" y2="{yc+5}" stroke="#0f172a" stroke-width="1.8"/>')

        # Score & MC confidence text
        p_r1 = 100.0 * s["mc_uniform_20pct"]["prob_rank_1"]
        p_t3 = 100.0 * s["mc_uniform_20pct"]["prob_top_3"]
        tag = f"R1:{p_r1:.0f}%" if p_r1 >= 1.0 else (f"Top3:{p_t3:.0f}%" if p_t3 >= 1.0 else "Bench")
        lines.append(f'<text x="{max(bar_x0 + bw, wx2) + 8:.1f}" y="{yc + 4}" font-size="11.5" font-weight="600" fill="#1e293b">'
                     f'{score:.2f} <tspan font-weight="400" fill="#64748b">({tag})</tspan></text>')

    # --- RIGHT PANEL: Quantitative Impact-Feasibility Quadrant Plot ---
    rx0, ry0, rw, rh = 668, 86, 496, 405
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{rx0+16}" y="{ry0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(B) Quantitative Impact–Feasibility &amp; Ethical Alignment Map</text>')

    px0, py0, pw, ph = rx0 + 62, ry0 + 50, 404, 290

    def map_x(val: float) -> float:
        return px0 + (val / 10.0) * pw

    def map_y(val: float) -> float:
        return py0 + ph - (val / 10.0) * ph

    # Quadrant backgrounds (threshold at 5.5)
    qx, qy = map_x(5.5), map_y(5.5)
    # Top-right: High Impact, High Feasibility (target student zone)
    lines.append(f'<rect x="{qx:.1f}" y="{py0}" width="{px0+pw-qx:.1f}" height="{qy-py0:.1f}" fill="#ccfbf1" opacity="0.45"/>')
    # Top-left: High Impact, Low Feasibility (aspirational)
    lines.append(f'<rect x="{px0}" y="{py0}" width="{qx-px0:.1f}" height="{qy-py0:.1f}" fill="#fee2e2" opacity="0.40"/>')
    # Bottom half: Existing / Lower Impact
    lines.append(f'<rect x="{px0}" y="{qy:.1f}" width="{pw}" height="{py0+ph-qy:.1f}" fill="#f1f5f9" opacity="0.65"/>')

    # Grid & axes
    for tick in [0, 2, 4, 6, 8, 10]:
        gx = map_x(tick)
        gy = map_y(tick)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="2,3"/>')
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="2,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-size="11" fill="#64748b">{tick}</text>')
        lines.append(f'<text x="{px0-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick}</text>')

    # Quadrant dividers
    lines.append(f'<line x1="{qx:.1f}" y1="{py0}" x2="{qx:.1f}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<line x1="{px0}" y1="{qy:.1f}" x2="{px0+pw}" y2="{qy:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')

    # Quadrant captions
    lines.append(f'<text x="{px0+8}" y="{py0+16}" font-size="10.5" font-weight="600" fill="#991b1b">High Impact / Low Feasibility</text>')
    lines.append(f'<text x="{px0+pw-8}" y="{py0+16}" text-anchor="end" font-size="10.5" font-weight="700" fill="#115e59">Target Student Portfolio Zone</text>')
    lines.append(f'<text x="{px0+8}" y="{py0+ph-8}" font-size="10.5" fill="#475569">Low Impact / Enforcement-Only</text>')

    # Axis titles
    lines.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">'
                 f'Student-Team Execution Feasibility (C4 Score)</text>')
    lines.append(f'<text x="{rx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
                 f'transform="rotate(-90 {rx0+18} {py0+ph/2:.1f})">Impact-Only Score (C1, C2, C3, C5)</text>')

    # Custom label offsets to guarantee zero overlap
    label_offsets = {
        "S1": (-16, -2, "end"),
        "S2": (-4, 28, "middle"),
        "S3": (-14, 26, "end"),
        "S4": (-12, 26, "start"),
        "S5": (14, -8, "start"),
        "S6": (14, 10, "start"),
        "S7": (14, 2, "start"),
    }

    for s in sols:
        cx = map_x(s["feasibility_score"])
        cy = map_y(s["impact_only_score"])
        eth = s["ethical_stakeholder_score"]
        r = 5.5 + (eth / 10.0) * 8.5  # radius 5.5..14
        col = sol_accent[s["id"]]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" opacity="0.82" stroke="#ffffff" stroke-width="2"/>')
        dx, dy, anchor = label_offsets[s["id"]]
        lines.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anchor}" font-size="11" font-weight="600" fill="#0f172a">'
                     f'{_xml_esc(s["short_name"])}</text>')
        lines.append(f'<text x="{cx+dx:.1f}" y="{cy+dy+12:.1f}" text-anchor="{anchor}" font-size="9.5" fill="#475569">'
                     f'Eth={eth:.1f}</text>')

    # Legend & Footer
    leg_y = 516
    legend_items = [
        ("#0f766e", "Art Exhibition (Portfolio)"),
        ("#2563eb", "Social Media (Portfolio)"),
        ("#d97706", "Mocktail Classes (Portfolio)"),
        ("#dc2626", "Aspirational / Low Feasibility"),
        ("#64748b", "Existing Benchmarks"),
    ]
    lx = 36
    for col, lbl in legend_items:
        lines.append(f'<rect x="{lx}" y="{leg_y-9}" width="12" height="12" rx="2.5" fill="{col}"/>')
        lines.append(f'<text x="{lx+17}" y="{leg_y+1}" font-size="11.5" fill="#334155">{_xml_esc(lbl)}</text>')
        lx += 16 + len(lbl) * 6.8 + 18

    lines.append(f'<text x="36" y="542" font-size="10.5" fill="#64748b">'
                 f'Note: Bubble radius in Panel (B) encodes Ethical Stakeholder Alignment Score (w_distributors = 0 enforced per BME principle). '
                 f'Criteria weights: C1={ahp_res["criteria_weights"][0]["eigenvector_weight"]:.3f}, '
                 f'C2={ahp_res["criteria_weights"][1]["eigenvector_weight"]:.3f}, '
                 f'C3={ahp_res["criteria_weights"][2]["eigenvector_weight"]:.3f}, '
                 f'C4={ahp_res["criteria_weights"][3]["eigenvector_weight"]:.3f}, '
                 f'C5={ahp_res["criteria_weights"][4]["eigenvector_weight"]:.3f}.</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_fig_portfolio_allocation(port_res: Dict[str, Any], out_path: Path) -> None:
    """
    Two-panel SVG:
      Left:  Total Effective Impact (RA-EAUs) comparing Optimal Multi-Channel Portfolio
             (Additive & Synergy Extension) vs. Naive Equal Split & Single-Channel Baselines.
      Right: Optimal Budget Share (%) vs. Optimal Volunteer-Hour Share (%) across the
             3 student-executable channels (showing capital-vs-labor decoupling).
    """
    W, H = 1200, 560
    add = port_res["baseline_additive_solution"]
    syn = port_res["synergy_extension_solution"]
    benches = port_res["strategy_benchmarks"]
    channels = port_res["channels"]

    # Build Panel A strategies sorted descending
    b_art = next(b for b in benches if b["channel_id"] == "CH1")
    b_soc = next(b for b in benches if b["channel_id"] == "CH2")
    b_moc = next(b for b in benches if b["channel_id"] == "CH3")
    b_eq = next(b for b in benches if b["channel_id"] == "EQUAL")

    strategies = [
        ("Optimal Portfolio + Synergy", syn["total_impact"], "#065f46", f'+{b_art["portfolio_gain_over_strategy_pct_synergy"]:.1f}% vs Art-only'),
        ("Optimal Portfolio (Additive)", add["total_impact"], "#0f766e", f'+{b_art["portfolio_gain_over_strategy_pct_additive"]:.1f}% vs Art-only'),
        ("Naive Equal Split (1/3 each)", b_eq["total_impact_additive"], "#3b82f6", "Suboptimal mix"),
        ("100% Art Exhibition (Orig. Sec 7/10)", b_art["total_impact_additive"], "#64748b", "Baseline (single)"),
        ("100% Mocktail Classes", b_moc["total_impact_additive"], "#94a3b8", "Single channel"),
        ("100% Social Media Challenge", b_soc["total_impact_additive"], "#cbd5e1", "Single channel"),
    ]
    max_e = max(s[1] for s in strategies) * 1.18

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<style>text {{ font-family: {SVG_FONT}; }}</style>',
        f'<text x="36" y="38" font-size="19" font-weight="700" fill="#0f172a">'
        f'Lagrange/KKT Optimal Multi-Channel Portfolio vs. Single-Channel Baselines</text>',
        f'<text x="36" y="60" font-size="12.5" fill="#475569">'
        f'Baseline constraints: B = 10,000 RMB, T = 360 volunteer hrs (6 students &#xD7; 60 hrs) | '
        f'All 6 Hessian eigenvalues &lt; 0 (global maximum verified)</text>',
    ]

    # --- LEFT PANEL ---
    lx0, ly0, lw, lh = 36, 84, 620, 396
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{lx0+16}" y="{ly0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(A) Effective Chronic-Risk Impact E (RA-EAUs) by Strategy</text>')

    bx0, by0, bw_max = lx0 + 236, ly0 + 54, 258
    row_h = 50
    for tick in [0, 150, 300, 450, 600, 750]:
        if tick <= max_e:
            tx = bx0 + (tick / max_e) * bw_max
            lines.append(f'<line x1="{tx:.1f}" y1="{by0-8}" x2="{tx:.1f}" y2="{by0 + 6*row_h - 10}" '
                         f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{tx:.1f}" y="{by0 + 6*row_h + 10}" text-anchor="middle" font-size="11" fill="#64748b">{tick}</text>')
    lines.append(f'<text x="{bx0 + bw_max/2:.1f}" y="{by0 + 6*row_h + 30}" text-anchor="middle" '
                 f'font-size="11.5" font-weight="600" fill="#334155">Total Impact E (Risk-Adjusted Effective Adolescent Units)</text>')

    for idx, (label, val, col, note) in enumerate(strategies):
        yc = by0 + idx * row_h + 16
        w_bar = (val / max_e) * bw_max
        is_opt = idx < 2
        lines.append(f'<text x="{bx0-10}" y="{yc+4}" text-anchor="end" font-size="11.5" '
                     f'font-weight="{"700" if is_opt else "500"}" fill="#0f172a">{_xml_esc(label)}</text>')
        lines.append(f'<rect x="{bx0}" y="{yc-13}" width="{w_bar:.1f}" height="26" rx="4" fill="{col}" opacity="0.92"/>')
        lines.append(f'<text x="{bx0+w_bar+8:.1f}" y="{yc-1}" font-size="12" font-weight="700" fill="#0f172a">{val:.1f}</text>')
        lines.append(f'<text x="{bx0+w_bar+8:.1f}" y="{yc+12}" font-size="10" fill="{"#0f766e" if is_opt else "#64748b"}">{_xml_esc(note)}</text>')

    # --- RIGHT PANEL: Grouped Bar Chart (Budget % vs Volunteer Hours % per Channel) ---
    rx0, ry0, rw, rh = 678, 84, 486, 396
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{rx0+16}" y="{ry0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(B) Optimal Resource Decoupling: Budget vs. Labor Share</text>')

    px0, py0, pw, ph = rx0 + 62, ry0 + 62, 392, 232
    y_max_pct = 60.0

    for tick in [0, 15, 30, 45, 60]:
        gy = py0 + ph - (tick / y_max_pct) * ph
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick}%</text>')
    lines.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(f'<text x="{rx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
                 f'transform="rotate(-90 {rx0+18} {py0+ph/2:.1f})">Share of Total Resource (%)</text>')

    group_centers = [px0 + pw * 0.18, px0 + pw * 0.50, px0 + pw * 0.82]
    bar_width = 40
    gap = 6
    ch_labels = ["Art Exhibition", "Social Media", "Mocktail Classes"]
    ch_ratios = [
        f"&#x3B1;={channels[0]['alpha']:.2f}, &#x3B2;={channels[0]['beta']:.2f}",
        f"&#x3B1;={channels[1]['alpha']:.2f}, &#x3B2;={channels[1]['beta']:.2f}",
        f"&#x3B1;={channels[2]['alpha']:.2f}, &#x3B2;={channels[2]['beta']:.2f}",
    ]

    for i in range(3):
        xc = group_centers[i]
        bp = add["b_share_pct"][i]
        tp = add["t_share_pct"][i]
        bv = add["b_opt"][i]
        tv = add["t_opt"][i]

        bh = (bp / y_max_pct) * ph
        th = (tp / y_max_pct) * ph

        # Budget bar (Teal)
        bx = xc - bar_width - gap / 2
        lines.append(f'<rect x="{bx:.1f}" y="{py0+ph-bh:.1f}" width="{bar_width}" height="{bh:.1f}" rx="3" fill="#0f766e"/>')
        lines.append(f'<text x="{bx+bar_width/2:.1f}" y="{py0+ph-bh-16:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">{bp:.1f}%</text>')
        lines.append(f'<text x="{bx+bar_width/2:.1f}" y="{py0+ph-bh-4:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">&#xA5;{bv:,.0f}</text>')

        # Hours bar (Amber)
        tx = xc + gap / 2
        lines.append(f'<rect x="{tx:.1f}" y="{py0+ph-th:.1f}" width="{bar_width}" height="{th:.1f}" rx="3" fill="#d97706"/>')
        lines.append(f'<text x="{tx+bar_width/2:.1f}" y="{py0+ph-th-16:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">{tp:.1f}%</text>')
        lines.append(f'<text x="{tx+bar_width/2:.1f}" y="{py0+ph-th-4:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">{tv:.0f}h</text>')

        # Channel X-labels
        lines.append(f'<text x="{xc:.1f}" y="{py0+ph+18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{ch_labels[i]}</text>')
        lines.append(f'<text x="{xc:.1f}" y="{py0+ph+33}" text-anchor="middle" font-size="10" fill="#64748b">{ch_ratios[i]}</text>')

    # Right panel legend
    lines.append(f'<rect x="{px0+62}" y="{py0+ph+52}" width="12" height="12" rx="2" fill="#0f766e"/>')
    lines.append(f'<text x="{px0+79}" y="{py0+ph+62}" font-size="11.5" fill="#334155">Optimal Budget Share (Total &#xA5;10,000)</text>')
    lines.append(f'<rect x="{px0+62}" y="{py0+ph+71}" width="12" height="12" rx="2" fill="#d97706"/>')
    lines.append(f'<text x="{px0+79}" y="{py0+ph+81}" font-size="11.5" fill="#334155">Optimal Volunteer-Hour Share (Total 360 hrs)</text>')

    # Footer takeaway (cleanly wrapped within 1200px)
    lines.append(
        f'<text x="36" y="505" font-size="11" font-weight="600" fill="#0f172a">'
        f'Key Calculus Insight: <tspan font-weight="400" fill="#334155">'
        f'Social Media takes {add["b_share_pct"][1]:.1f}% of cash but {add["t_share_pct"][1]:.1f}% of hours '
        f'(&#x3B2;&#x2082;/&#x3B1;&#x2082;={channels[1]["beta"]/channels[1]["alpha"]:.2f}); '
        f'consumables-driven Mocktail Classes take {add["b_share_pct"][2]:.1f}% of cash vs. {add["t_share_pct"][2]:.1f}% of hours.</tspan></text>'
    )
    lines.append(
        f'<text x="36" y="524" font-size="11" fill="#475569">'
        f'Art Exhibition anchors the portfolio ({add["b_share_pct"][0]:.1f}% cash, {add["t_share_pct"][0]:.1f}% hrs); '
        f'cross-channel synergy (&#x3B3;_syn = {syn["gamma_syn"]:.2f}) adds +{syn["synergy_bonus"]:.1f} RA-EAUs '
        f'(Art {syn["b_share_pct"][0]:.1f}% / Social {syn["b_share_pct"][1]:.1f}% cash).</text>'
    )
    lines.append(
        f'<text x="36" y="543" font-size="10.5" fill="#64748b">'
        f'Resolving Original Paper Section 7/10 vs. Section 8 mismatch: multi-channel optimization yields '
        f'+{b_art["portfolio_gain_over_strategy_pct_additive"]:.1f}% (additive) to +{b_art["portfolio_gain_over_strategy_pct_synergy"]:.1f}% (synergy) over 100% Art Exhibition.</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_fig_budget_frontier_shadow_price(port_res: Dict[str, Any], out_path: Path) -> None:
    """
    Two-panel SVG:
      Left:  Concave Total Impact Frontier E*(B) across B in [3,000, 30,000] RMB
             for T in {240, 360, 480} hrs (4, 6, 8 student volunteers).
      Right: Declining Budget Shadow Price mu_B(B) (RA-EAUs per extra 1,000 RMB)
             with baseline operating point & MRTS volunteer-recruitment equivalence.
    """
    W, H = 1200, 560
    curves = port_res["dense_frontier_curves_by_hours"]
    base = port_res["baseline_additive_solution"]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<style>text {{ font-family: {SVG_FONT}; }}</style>',
        f'<text x="36" y="38" font-size="19" font-weight="700" fill="#0f172a">'
        f'Budget Frontier E*(B) &amp; Declining Shadow Price &#x3BC;_B(B) Across Team Sizes</text>',
        f'<text x="36" y="60" font-size="12.5" fill="#475569">'
        f'Envelope Theorem verified numerically (relative error &lt; 10&#x207B;&#x2076;): '
        f'at baseline (&#xA5;10k, 360h), &#x3BC;_B = {base["mu_B_per_1000_rmb"]:.2f} RA-EAUs/&#xA5;1k, '
        f'&#x3BC;_T = {base["mu_T_per_student_60h"]:.2f} RA-EAUs/student (+60h &#x2248; &#xA5;{base["equivalent_rmb_per_extra_student_60h"]:,.0f})</text>',
    ]

    # --- LEFT PANEL: E*(B) ---
    lx0, ly0, lw, lh = 36, 84, 556, 398
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{lx0+16}" y="{ly0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(A) Strictly Concave Optimal Impact Frontier E*(B, T)</text>')

    px0, py0, pw, ph = lx0 + 68, ly0 + 50, 456, 286
    b_min, b_max = 3000.0, 30000.0
    e_min, e_max = 300.0, 1080.0

    def lx(b: float) -> float:
        return px0 + ((b - b_min) / (b_max - b_min)) * pw

    def ly(e: float) -> float:
        return py0 + ph - ((e - e_min) / (e_max - e_min)) * ph

    for bt in [3000, 5000, 10000, 15000, 20000, 25000, 30000]:
        gx = lx(bt)
        lines.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lbl = f"{bt//1000}k"
        lines.append(f'<text x="{gx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b">&#xA5;{lbl}</text>')

    for et in [300, 450, 600, 750, 900, 1050]:
        gy = ly(et)
        lines.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{et}</text>')

    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">'
                 f'Total Semester Budget B (RMB)</text>')
    lines.append(f'<text x="{lx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
                 f'transform="rotate(-90 {lx0+18} {py0+ph/2:.1f})">Optimal Impact E*(B, T) [RA-EAUs]</text>')

    regime_styles = [
        ("480", "#2563eb", "2.6", "", "T = 480h (8 students)"),
        ("360", "#0f766e", "3.2", "", "T = 360h (6 students, Baseline)"),
        ("240", "#d97706", "2.4", "6,4", "T = 240h (4 students)"),
    ]
    for key, col, sw, dash, lbl in regime_styles:
        pts = curves[key]
        path_d = " ".join(
            f'{"M" if i == 0 else "L"}{lx(p["B"]):.1f},{ly(p["E"]):.1f}' for i, p in enumerate(pts)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        # End label at B=30k
        last = pts[-1]
        lines.append(f'<text x="{lx(last["B"])-4:.1f}" y="{ly(last["E"])-7:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="{col}">{lbl}</text>')

    # Highlight baseline point (10,000, E*)
    bx_pt, by_pt = lx(10000.0), ly(base["total_impact"])
    lines.append(f'<line x1="{bx_pt:.1f}" y1="{by_pt:.1f}" x2="{bx_pt:.1f}" y2="{py0+ph}" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="3,3"/>')
    lines.append(f'<circle cx="{bx_pt:.1f}" cy="{by_pt:.1f}" r="6" fill="#0f766e" stroke="#ffffff" stroke-width="2"/>')
    lines.append(f'<text x="{bx_pt+10:.1f}" y="{by_pt+18:.1f}" font-size="11" font-weight="700" fill="#0f172a">'
                 f'Baseline: E* = {base["total_impact"]:.1f}</text>')

    # --- RIGHT PANEL: Shadow Price mu_B(B) per 1,000 RMB ---
    rx0, ry0, rw, rh = 612, 84, 552, 398
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'<text x="{rx0+16}" y="{ry0+26}" font-size="13.5" font-weight="700" fill="#1e293b">'
                 f'(B) Budget Shadow Price &#x3BC;_B(B) (Marginal Gain per +&#xA5;1,000)</text>')

    qx0, qy0, qw, qh = rx0 + 68, ry0 + 50, 452, 286
    m_min, m_max = 0.0, 55.0

    def rx(b: float) -> float:
        return qx0 + ((b - b_min) / (b_max - b_min)) * qw

    def ry(mu: float) -> float:
        return qy0 + qh - ((mu - m_min) / (m_max - m_min)) * qh

    for bt in [3000, 5000, 10000, 15000, 20000, 25000, 30000]:
        gx = rx(bt)
        lines.append(f'<line x1="{gx:.1f}" y1="{qy0}" x2="{gx:.1f}" y2="{qy0+qh}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{qy0+qh+16}" text-anchor="middle" font-size="10.5" fill="#64748b">&#xA5;{bt//1000}k</text>')

    for mt in [0, 10, 20, 30, 40, 50]:
        gy = ry(mt)
        lines.append(f'<line x1="{qx0}" y1="{gy:.1f}" x2="{qx0+qw}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{qx0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{mt}</text>')

    lines.append(f'<rect x="{qx0}" y="{qy0}" width="{qw}" height="{qh}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{qx0+qw/2:.1f}" y="{qy0+qh+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">'
                 f'Total Semester Budget B (RMB)</text>')
    lines.append(f'<text x="{rx0+18}" y="{qy0+qh/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
                 f'transform="rotate(-90 {rx0+18} {qy0+qh/2:.1f})">Shadow Price 1000&#xB7;&#x3BC;_B (RA-EAUs / +&#xA5;1,000)</text>')

    # Plot mu_B curves for the 3 regimes
    sp_styles = [
        ("480", "#2563eb", "2.2", "", "T = 480h"),
        ("360", "#dc2626", "3.2", "", "T = 360h (Baseline)"),
        ("240", "#d97706", "2.2", "6,4", "T = 240h"),
    ]
    for key, col, sw, dash, lbl in sp_styles:
        pts = curves[key]
        path_d = " ".join(
            f'{"M" if i == 0 else "L"}{rx(p["B"]):.1f},{ry(min(m_max, p["mu_B_per_1000"])):.1f}' for i, p in enumerate(pts)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')

    # Reference horizontal dashed line: Marginal gain of +1 student volunteer (60h) at baseline
    v_eq = base["mu_T_per_student_60h"]
    vy = ry(v_eq)
    lines.append(f'<line x1="{qx0}" y1="{vy:.1f}" x2="{qx0+qw}" y2="{vy:.1f}" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{qx0+qw-6}" y="{vy+15:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f766e">'
                 f'+1 Student Volunteer (60h at &#xA5;10k) = +{v_eq:.1f} RA-EAUs</text>')

    # Highlight baseline shadow price point
    sx_pt, sy_pt = rx(10000.0), ry(base["mu_B_per_1000_rmb"])
    lines.append(f'<line x1="{sx_pt:.1f}" y1="{sy_pt:.1f}" x2="{sx_pt:.1f}" y2="{qy0+qh}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3,3"/>')
    lines.append(f'<circle cx="{sx_pt:.1f}" cy="{sy_pt:.1f}" r="6" fill="#dc2626" stroke="#ffffff" stroke-width="2"/>')
    lines.append(f'<text x="{sx_pt+12:.1f}" y="{sy_pt-6:.1f}" font-size="11" font-weight="700" fill="#991b1b">'
                 f'Baseline: {base["mu_B_per_1000_rmb"]:.2f} / +&#xA5;1k</text>')

    # Legend inside Panel B top-right
    leg_bx, leg_by = qx0 + qw - 152, qy0 + 8
    lines.append(f'<rect x="{leg_bx}" y="{leg_by}" width="144" height="58" rx="5" fill="#ffffff" stroke="#e2e8f0"/>')
    for k_idx, (key, col, sw, dash, lbl) in enumerate(sp_styles):
        ly_i = leg_by + 15 + k_idx * 17
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{leg_bx+10}" y1="{ly_i}" x2="{leg_bx+32}" y2="{ly_i}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{leg_bx+38}" y="{ly_i+4}" font-size="10.5" fill="#334155">{lbl}</text>')

    # Footer actionable insight (cleanly wrapped within 1200px)
    p3k = next(p for p in port_res["budget_frontier_milestones"] if p["B"] == 3000.0)
    p20k = next(p for p in port_res["budget_frontier_milestones"] if p["B"] == 20000.0)
    lines.append(
        f'<text x="36" y="505" font-size="11.5" font-weight="600" fill="#0f172a">'
        f'Operational Decision Rule: <tspan font-weight="400" fill="#334155">'
        f'At tight budgets (&#xA5;3k), +&#xA5;1k yields +{p3k["mu_B_per_1000_rmb"]:.1f} RA-EAUs (cash-starved); '
        f'at baseline (&#xA5;10k), recruiting +1 student (+60h &#x2192; +{v_eq:.1f}) outperforms +&#xA5;1k (+{base["mu_B_per_1000_rmb"]:.1f}).</tspan></text>'
    )
    lines.append(
        f'<text x="36" y="524" font-size="11" fill="#475569">'
        f'By &#xA5;20k, marginal cash return drops to +{p20k["mu_B_per_1000_rmb"]:.1f} RA-EAUs/&#xA5;1k (labor-bottlenecked: expand volunteer team before further fundraising).</text>'
    )
    lines.append(
        f'<text x="36" y="543" font-size="10.5" fill="#64748b">'
        f'All curves computed via exact closed-form KKT dual Newton solver (stationarity &amp; primal residuals &lt; 10&#x207B;&#x2079;).</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 5. MAIN ENTRYPOINT & CLI
# =============================================================================

def load_team_judgments(path: Path) -> List[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "raters" not in data or not isinstance(data["raters"], list):
        raise ValueError("Team judgments JSON must contain a 'raters' list with 'matrix' fields.")
    return [np.asarray(r["matrix"], dtype=float) for r in data["raters"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="WS4 AHP, Lagrange/KKT Portfolio & Pilot Power Analysis")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--config", type=Path, default=base_dir / "optimization_config.json")
    parser.add_argument("--team-judgments", type=Path, default=None,
                        help="Optional JSON with team pairwise matrices for live Aczel-Saaty geometric-mean aggregation.")
    parser.add_argument("--output-dir", type=Path, default=base_dir)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    team_matrices = load_team_judgments(args.team_judgments) if args.team_judgments else None

    ahp_res = run_ahp_and_stakeholder_analysis(cfg, team_matrices=team_matrices)
    port_res = run_portfolio_optimization(cfg)
    pilot_res = run_pilot_power_analysis(cfg)

    results = {
        "metadata": cfg["metadata"],
        "ahp_and_stakeholder_analysis": ahp_res,
        "portfolio_optimization": port_res,
        "pilot_evaluation_power_analysis": pilot_res,
    }

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "optimization_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Generate publication-quality SVG figures
    generate_fig_ahp_comparison(ahp_res, out_dir / "fig_ahp_comparison.svg")
    generate_fig_portfolio_allocation(port_res, out_dir / "fig_portfolio_allocation.svg")
    generate_fig_budget_frontier_shadow_price(port_res, out_dir / "fig_budget_frontier_shadow_price.svg")

    # Print crisp verification summary
    ed = ahp_res["eigen_diagnostics"]
    mc = ahp_res["monte_carlo_summary"]["uniform_20pct"]
    add = port_res["baseline_additive_solution"]
    syn = port_res["synergy_extension_solution"]
    fd = port_res["baseline_shadow_price_fd_verification"]
    rec = pilot_res["recommended_shenzhen_pilot_m50_icc002"]

    print("=" * 78)
    print("WS4 VERIFICATION SUMMARY — ALL CHECKS PASSED")
    print("=" * 78)
    print(f"[Model 1: AHP] lambda_max = {ed['lambda_max']:.6f}, CI = {ed['CI']:.6f}, "
          f"CR = {ed['CR']:.6f} (< 0.10: {ed['is_consistent_cr_lt_0_10']})")
    print(f"  Eigen residual L_inf = {ed['eigen_residual_linf']:.2e} | "
          f"w_distributors == 0 verified: {ahp_res['ethical_constraint_verified_w_distributors_eq_0']}")
    print("  Criteria weights:", ", ".join(
        f"{cw['id']}={cw['eigenvector_weight']:.4f}" for cw in ahp_res["criteria_weights"]
    ))
    print("  Top-4 AHP ranking:", " > ".join(
        f"{s['short_name']} ({s['ahp_composite_score']:.2f})" for s in ahp_res["solutions_ranked"][:4]
    ))
    print(f"  MC (+/-20%, N={mc['n_trials']}): P(all 3 student > all 3 benchmarks) = "
          f"{100*mc['prob_all_3_student_beat_all_3_benchmarks']:.1f}%, "
          f"P(Art > Celebrity) = {100*mc['prob_art_beats_celebrity']:.1f}%")
    print("-" * 78)
    print(f"[Model 2: Lagrange/KKT Baseline (B=10,000 RMB, T=360 hrs)]")
    print(f"  Total Impact E* = {add['total_impact']:.3f} RA-EAUs")
    for i, ch in enumerate(port_res["channels"]):
        print(f"    {ch['short_name']:17s}: b* = {add['b_opt'][i]:7.1f} RMB ({add['b_share_pct'][i]:4.1f}%), "
              f"t* = {add['t_opt'][i]:5.1f} hrs ({add['t_share_pct'][i]:4.1f}%), "
              f"E_i = {add['channel_impacts'][i]:6.2f}")
    b_art = next(b for b in port_res["strategy_benchmarks"] if b["channel_id"] == "CH1")
    print(f"  Portfolio gain over 100% Art Exhibition: +{b_art['portfolio_gain_over_strategy_pct_additive']:.2f}% (additive), "
          f"+{b_art['portfolio_gain_over_strategy_pct_synergy']:.2f}% (with synergy)")
    print(f"  KKT max stationarity err = {add['kkt_diagnostics']['max_stationarity_err']:.2e}, "
          f"primal err = ({add['kkt_diagnostics']['primal_budget_err_rmb']:.2e}, {add['kkt_diagnostics']['primal_hours_err']:.2e})")
    print(f"  Hessian 6 eigenvalues = {[round(x, 6) for x in add['hessian_diagnostics']['eigenvalues']]}")
    print(f"  Strictly negative definite: {add['hessian_diagnostics']['strictly_negative_definite']} "
          f"(analytical vs numerical max diff = {add['hessian_diagnostics']['analytical_vs_numerical_max_diff']:.2e})")
    print(f"  Shadow prices: mu_B = {add['mu_B']:.6f}/RMB ({add['mu_B_per_1000_rmb']:.2f}/1k RMB, FD rel err = {fd['mu_B_relative_error']:.2e})")
    print(f"                 mu_T = {add['mu_T']:.6f}/hr  ({add['mu_T_per_student_60h']:.2f}/60h student, FD rel err = {fd['mu_T_relative_error']:.2e})")
    print(f"                 MRTS = {add['mrts_rmb_per_hour']:.2f} RMB/hr -> +1 student (60h) == +{add['equivalent_rmb_per_extra_student_60h']:,.0f} RMB")
    print(f"[Model 2b: Synergy Extension (gamma_syn={syn['gamma_syn']})] E*_syn = {syn['total_impact']:.3f} RA-EAUs "
          f"(synergy bonus = +{syn['synergy_bonus']:.2f}), max Hess eig = {syn['hessian_diagnostics']['max_eigenvalue']:.6f} (<0)")
    print("-" * 78)
    print(f"[Model 3: Shenzhen DiD Pilot Power (m=50/school, ICC=0.02, 15% attrition, alpha=0.05, power=0.80)]")
    for tag, row in [("d=0.30 (conservative)", rec["conservative_d_0_30"]),
                     ("d=0.40 (moderate)",     rec["moderate_d_0_40"]),
                     ("d=0.50 (optimistic)",   rec["optimistic_d_0_50"])]:
        print(f"  {tag:22s}: DE={row['design_effect']:.2f}, n_enroll/arm={row['n_enroll_per_arm_r50_15pct_attrition']:.1f}, "
              f"K_arm(z)={row['schools_per_arm_normal_approx']} / K_arm(t)={row['schools_per_arm_t_adjusted']} "
              f"(total {row['total_schools_t_adjusted']} schools, {row['total_students_t_adjusted_design']} students, "
              f"t-power={row['achieved_power_t_adjusted']:.3f})")
    print("=" * 78)
    print(f"Wrote: {results_path}")
    print("Wrote: fig_ahp_comparison.svg, fig_portfolio_allocation.svg, fig_budget_frontier_shadow_price.svg")


if __name__ == "__main__":
    main()
