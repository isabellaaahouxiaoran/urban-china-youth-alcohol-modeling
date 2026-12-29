#!/usr/bin/env python3
"""
verify_reproducibility.py
=========================
One-command verification suite confirming that all core quantitative models
in this repository run cleanly using ONLY Python 3 stdlib + NumPy and reproduce
the published Working Paper headline metrics to machine/numerical precision.

Usage:
    python3 code/verify_reproducibility.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"


def check(label: str, actual: float, expected: float, tol: float = 1e-4) -> None:
    err = abs(actual - expected)
    status = "PASS" if err <= tol else "FAIL"
    print(f"  [{status}] {label}: actual={actual:.6f}, expected={expected:.6f}, |err|={err:.2e}")
    if err > tol:
        raise AssertionError(f"Mismatch on {label}: {actual} vs {expected}")


def main() -> None:
    print("=" * 72)
    print("REPRODUCIBILITY VERIFICATION SUITE (Pure Python 3 + NumPy)")
    print("=" * 72)

    # 1. Verify Archived Bilingual Corpus & SVD Aggregate Outputs
    print("\n[1/4] Checking archived bilingual screening & 9D SVD results...")
    merge_audit = json.loads((RES / "merge_audit.json").read_text(encoding="utf-8"))
    cls_sum = json.loads((RES / "classification_summary.json").read_text(encoding="utf-8"))
    svd_sum = json.loads((RES / "large_svd_results_summary.json").read_text(encoding="utf-8"))

    check("Stage-0 raw collected total", merge_audit["stage0_raw_counts"]["raw_all_total"], 5755, 0)
    check("Stage-1 merged deduplicated total", merge_audit["stage1_merged_counts"]["all_total"], 5656, 0)
    check("Stage-2 clean organic total", cls_sum["prisma_funnel"]["stage2_retained_clean_organic"]["total"], 3622, 0)
    check("Zhihu Q5 search-card commercial ad %", cls_sum["commercial_ad_audit"]["zh_q5_channel_breakdown"]["zhihu_search_cards"]["pct"], 56.07, 0.05)
    check("9D cross-cultural centroid angle (deg)", svd_sum["cross_cultural_models"]["primary_upgraded_9d"]["centroid_separation"]["angular_distance_deg"], 39.22, 0.05)
    check("Tripartite CN driver (D2+D8+D9) Cohen's d", svd_sum["cross_cultural_models"]["primary_upgraded_9d"]["composite_tests"]["winetable_plus_youth_D2_D8_D9"]["cohens_d"], 1.408, 0.01)

    # 2. Live Execution: WS3 4D CLD ODE & Multivariable Utility Model
    print("\n[2/4] Running live 4D nonlinear ODE & utility simulations (simulate_models.py)...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Copy config + script to isolated temp dir so repo files are never mutated
        ws3_src = REPO / "code/02_dynamical_and_utility_models"
        (tmp / "model_config.json").write_text((ws3_src / "model_config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "simulate_models.py").write_text((ws3_src / "simulate_models.py").read_text(encoding="utf-8"), encoding="utf-8")
        res = subprocess.run([sys.executable, str(tmp / "simulate_models.py")], cwd=str(tmp), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"simulate_models.py failed:\n{res.stderr}")
        sim_live = json.loads((tmp / "simulation_results.json").read_text(encoding="utf-8"))
        sim_ref = json.loads((RES / "simulation_results.json").read_text(encoding="utf-8"))
        check("ODE baseline critical threshold N0_crit", sim_live["model1_cld_ode"]["baseline_environment_N0_0.68"]["Baseline"]["N0_crit"], sim_ref["model1_cld_ode"]["baseline_environment_N0_0.68"]["Baseline"]["N0_crit"], 1e-6)
        check("Eigenvector norm-reframing leverage", sim_live["model1_cld_ode"]["eigenvalue_sensitivity_at_baseline_casual_eq"]["channels"]["u_norm"]["d_lmax_du_total"], sim_ref["model1_cld_ode"]["eigenvalue_sensitivity_at_baseline_casual_eq"]["channels"]["u_norm"]["d_lmax_du_total"], 1e-6)
        check("Adolescent joint utility reduction (%)", sim_live["model2_utility"]["cohorts"]["adolescent"]["reductions"]["joint_portfolio_pct"], sim_ref["model2_utility"]["cohorts"]["adolescent"]["reductions"]["joint_portfolio_pct"], 1e-6)
        check("Integrated Portfolio LHS MC tipping (%)", sim_live["model1_cld_ode"]["monte_carlo_robustness"]["scenarios"]["Integrated Portfolio"]["spontaneous_tipping_pct"], 0.0, 1e-6)

    # 3. Live Execution: WS4 AHP, KKT/Lagrange Portfolio & Shenzhen DiD Power
    print("\n[3/4] Running live AHP, Lagrange KKT & DiD power optimization (optimize_portfolio.py)...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ws4_src = REPO / "code/03_ahp_and_lagrange_optimization"
        (tmp / "optimization_config.json").write_text((ws4_src / "optimization_config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "optimize_portfolio.py").write_text((ws4_src / "optimize_portfolio.py").read_text(encoding="utf-8"), encoding="utf-8")
        res = subprocess.run([sys.executable, str(tmp / "optimize_portfolio.py")], cwd=str(tmp), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"optimize_portfolio.py failed:\n{res.stderr}")
        opt_live = json.loads((tmp / "optimization_results.json").read_text(encoding="utf-8"))
        opt_ref = json.loads((RES / "optimization_results.json").read_text(encoding="utf-8"))
        check("AHP Consistency Ratio (CR)", opt_live["ahp_and_stakeholder_analysis"]["eigen_diagnostics"]["CR"], opt_ref["ahp_and_stakeholder_analysis"]["eigen_diagnostics"]["CR"], 1e-6)
        check("KKT optimal additive impact (RA-EAUs)", opt_live["portfolio_optimization"]["baseline_additive_solution"]["total_impact"], opt_ref["portfolio_optimization"]["baseline_additive_solution"]["total_impact"], 1e-5)
        check("KKT shadow price MRTS (RMB/hr)", opt_live["portfolio_optimization"]["baseline_additive_solution"]["mrts_rmb_per_hour"], opt_ref["portfolio_optimization"]["baseline_additive_solution"]["mrts_rmb_per_hour"], 1e-5)
        check("Shenzhen 12-school DiD t-adjusted power", opt_live["pilot_evaluation_power_analysis"]["recommended_shenzhen_pilot_m50_icc002"]["moderate_d_0_40"]["achieved_power_t_adjusted"], opt_ref["pilot_evaluation_power_analysis"]["recommended_shenzhen_pilot_m50_icc002"]["moderate_d_0_40"]["achieved_power_t_adjusted"], 1e-5)

    # 4. Verify Dual-Track Empirical Bridge Outputs
    print("\n[4/4] Checking Dual-Track commercial replenishment & compound storm outputs...")
    br_ref = json.loads((RES / "model_empirical_bridge.json").read_text(encoding="utf-8"))
    check("Compound storm N0_crit collapse", br_ref["model1_compound_empirical_mechanism_shocks"]["compound_empirical_risk_storm"]["N0_crit_baseline"], 0.369432, 1e-4)
    check("Compound storm Baseline MC tipping (%)", br_ref["model1_compound_empirical_mechanism_shocks"]["compound_empirical_risk_storm"]["monte_carlo_1000_lhs"]["Baseline"]["spontaneous_tipping_pct"], 70.7, 0.1)
    check("Compound storm Integrated MC tipping (%)", br_ref["model1_compound_empirical_mechanism_shocks"]["compound_empirical_risk_storm"]["monte_carlo_1000_lhs"]["Integrated_Portfolio"]["spontaneous_tipping_pct"], 0.0, 1e-6)

    print("\n" + "=" * 72)
    print("ALL REPRODUCIBILITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
