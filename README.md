# Cultural Normalization, Neurobehavioral Tipping Points, and Optimal Intervention Portfolios for Teenage Alcohol Use in Urban China

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25754681.svg)](https://doi.org/10.5281/zenodo.25754681)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20(NumPy%20only)-333333?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-555555?style=flat-square)](LICENSE)
[![Manuscript: CC-BY-4.0](https://img.shields.io/badge/Manuscript%20%26%20Figures-CC--BY--4.0-777777?style=flat-square)](LICENSE)

**Authors:** Isabella Hou\* ([ORCID](https://orcid.org/0009-0007-5803-4640)) and Yin Ching Zhao ([ORCID](https://orcid.org/0009-0004-3865-3311))  
**Affiliation:** BASIS Bilingual School Shenzhen, China  
**Working Paper (Preprint v1.0):** [Download PDF](manuscript/Working_Paper_Urban_China_Adolescent_Alcohol_2026.pdf) · [Download Word (.docx)](manuscript/Working_Paper_Urban_China_Adolescent_Alcohol_2026.docx)  
**Corresponding Author Portfolio:** [https://xiaoranhou.com/](https://xiaoranhou.com/) · **Concept DOI:** [10.5281/zenodo.25754681](https://doi.org/10.5281/zenodo.25754681)

---

## Overview

Although past-30-day adolescent drunkenness is markedly lower in China (**1.6%**) than in North America or Europe, nationally representative Chinese surveillance ($N = 57{,}336$) reveals an overlooked **epidemiological paradox**: **31.2%** of Chinese secondary students initiate drinking at or before age 13—more than double the U.S. rate (13.3%)—predominantly inside family gatherings (**51.0%**) and private homes (**68.9%**). Because early initiation elevates lifetime Alcohol Use Disorder (AUD) risk four- to fivefold, preventing casual adolescent drinking from escalating into dependence represents a critical urban public-health priority.

This repository archives the full Working Paper, 12 monochrome *Nature*-style 300-DPI figures, Manifest V3 PII-redacting collection tool, pure-Python/NumPy modeling code, and PII-free aggregate statistical outputs across four integrated quantitative workstreams:

1. **Large-Scale Bilingual Social Media Screening, 5-Layer Taxonomy & 9D SVD ($N = 5{,}755 \to 3{,}622$ clean organic):**
   - Built a custom PIPL-compliant Chrome clipper (`code/04_chrome_clipper_extension/`) to curate **5,755** Zhihu, Xiaohongshu, and Reddit records (**5,656** deduplicated & PII-redacted; **3,622** clean organic after removing 1,882 off-topic rows, 96 commercial soft ads, and 56 clinical explainers; **97.0% / 96.7%** held-out Layer-1 precision across dual $N = 100$ & $N = 60$ audits).
   - Exposed **56.07%** (60/107) commercial soft-ad infiltration on Zhihu student-targeted low-ABV searches vs. **0.00%** (0/3,989) on English Reddit ($\chi^2 = 233.69, p = 9.36 \times 10^{-53}$)—including coordinated astroturfing of a **21%-ABV fortified fruit spirit** as *"low-ABV for students"* with **0.0%** chronic-risk disclosure.
   - Identified a **Tripartite Chinese Youth Driver** across all three robustness panels (Clean Organic [$N=3{,}622$], General-Community excluding `r/stopdrinking` [$N=2{,}133$], and Adolescent-Direct [$N=694$]): **Wine-Table & Face (`D2`)**, **Low-ABV Sweet "Tipsy" Aesthetics (`D8`)**, and **Academic/Sleep Self-Medication (`D9`, #1 teen-vs-teen effect $d = +0.680$)** (composite $d = +1.408 / +1.138 / +0.812$, all 10,000-permutation $p = 0.0001$), alongside restored Western **Peer & Party (`D3`)** dominance ($d = -0.321$ in teens), a **Dual-Track Generational Schism**, and **8.5-year** Zhihu median first exposure via elder *chopstick-dipping* (`58.3% < 12 yrs`).
2. **4D Nonlinear Dynamical Systems, Jacobian Bifurcation & Dual-Track Empirical Stress Testing:**
   - Formalizes an 8-loop Causal Loop Diagram on $[0, 1]^4$ (analytical-vs.-numerical Jacobian error $3.90 \times 10^{-9}$), locating exact saddle-node collapse at $N_0^{\text{crit}} = 0.8462$ and ranking cultural norm reframing #1 via nonlinear eigenvector sensitivity ($d\lambda_{\max}/du_{\text{norm}} = -1.6369$).
   - Proves the **Dual-Track Normalization Trap**: even when Gen Z rejects traditional *jiuzhuo* coercion ($\Delta N_{\text{trad}} = -0.25$), commercial low-ABV replenishment above $\Delta N_{\text{comm}} > +0.1762$ re-triggers collapse during festival/graduation peaks, while a **Compound Empirical Risk Storm** cuts $N_0^{\text{crit}}$ by **$-56.3\%$** ($0.8462 \to 0.3694$). Across 1,000 Latin Hypercube Monte Carlo worlds, only an **Integrated Portfolio** maintains **0.0%** spontaneous tipping (vs. **70.7%** baseline, **66.4%** passive textbooks).
3. **Allostasis & Prefrontal-Discounting Decision Calculus:**
   - Proves a closed-form **Mixed Cross-Partial Synergy Theorem** ($\partial^2 d^*/\partial N \partial \beta > 0$) explaining why passive textbooks fail in adolescents (**$-2.36\%$**) while pairing active creation with norm reframing achieves **$-45.10\%$** ($1.266\times$ super-additive synergy; **$-60.52\%$** when coupled with healthy creative/sleep coping substitutes).
4. **Ethically Constrained AHP, KKT/Lagrange Portfolio Optimization & Shenzhen DiD Pilot Design:**
   - Enforces $w_{\text{distributors}} = 0$ (blocking a 1.96-point commercial capture bias; $CR = 0.0159$), proves global concavity via the $6 \times 6$ Hessian, allocates **51.1% Art Exhibition / 28.1% Social Media / 20.8% Botanical Zero-Proof Mocktail Workshops** (**+21.60%** additive / **+29.34%** synergy gain over Art alone), and powers a **12-school (600-student)** Shenzhen matched-school DiD pilot (85.4% $t$-adjusted power).

---

## Visual Highlights

| Cross-Cultural 9D SVD & Six-Platform Separation (Fig. 2) | Commercial Soft-Ad Infiltration & Onset Age (Fig. 4) |
| :---: | :---: |
| ![Fig 2](figures/fig02_9d_svd_biplot_platforms.png) | ![Fig 4](figures/fig04_commercial_ads_age_of_onset.png) |

| Dual-Track Commercial Replenishment & Compound Risk Storm (Fig. 8) | KKT-Optimal Multi-Channel Portfolio (Fig. 11) |
| :---: | :---: |
| ![Fig 8](figures/fig08_dual_track_commercial_stress.png) | ![Fig 11](figures/fig11_kkt_portfolio_allocation.png) |

---

## Quickstart: One-Command Reproducibility Verification

Zero heavy external dependencies—requires only **Python 3.10+** and **NumPy**:

```bash
pip install -r requirements.txt
python3 code/verify_reproducibility.py
```

To run individual modeling pipelines directly:

```bash
# 4D Nonlinear ODE, Jacobian Stability, 1,000-Trial LHS Monte Carlo & Multivariable Utility
python3 code/02_dynamical_and_utility_models/simulate_models.py

# AHP Principal Eigenvector, KKT/Lagrange Constrained Portfolio & Shenzhen DiD Power
python3 code/03_ahp_and_lagrange_optimization/optimize_portfolio.py

# Dual-Track Commercial Replenishment & Compound Empirical Mechanism Stress Tests
python3 code/02_dynamical_and_utility_models/run_model_bridge_checks.py
```

---

## Repository Structure

```text
├── manuscript/
│   ├── Working_Paper_Urban_China_Adolescent_Alcohol_2026.pdf
│   └── Working_Paper_Urban_China_Adolescent_Alcohol_2026.docx
├── figures/                                # 12 unified Nature-style monochrome 300-DPI PNGs
├── code/
│   ├── verify_reproducibility.py           # One-command automated verification suite
│   ├── 01_text_pipeline/                   # Deduplication, PII redaction, 5-layer taxonomy & 9D SVD
│   ├── 02_dynamical_and_utility_models/    # 4D CLD ODE, Jacobian, utility calculus & dual-track stress tests
│   ├── 03_ahp_and_lagrange_optimization/   # AHP eigenvector, KKT/Lagrange portfolio & DiD power
│   └── 04_chrome_clipper_extension/        # Manifest V3 PIPL-compliant research browser clipper
├── results/                                # PII-free aggregate statistical & simulation JSONs
├── docs/
│   ├── DATA_COLLECTION_AND_ETHICS_PROTOCOL.md
│   ├── corpus_schema_template.csv          # Header-only schema template (zero scraped text)
│   └── team_ahp_scoring_sheet.md           # Blind multi-rater AHP replication instrument
├── CITATION.cff                            # GitHub native citation metadata
├── .zenodo.json                            # Automatic Zenodo DOI record metadata
├── requirements.txt
└── LICENSE                                 # MIT (Code) + CC-BY-4.0 (Manuscript & Figures)
```

---

## Data Privacy & Ethical Compliance

To comply with China's Personal Information Protection Law (PIPL) and platform Terms of Service (Zhihu, Xiaohongshu, Reddit), **raw third-party social media post texts and personal URLs are intentionally excluded from this public archive**. All preprocessing code, deterministic 5-layer classification rules, bilingual SVD lexicons, and exact aggregate statistical outputs (`results/*.json`) are openly provided for full methodological transparency. See [docs/DATA_COLLECTION_AND_ETHICS_PROTOCOL.md](docs/DATA_COLLECTION_AND_ETHICS_PROTOCOL.md).

---

## Acknowledgments & Author Contributions

The foundational qualitative problem framing (empathy mapping, listening sessions, stakeholder interviews, and initial conceptual Causal Loop Diagram) originated in Pioneer Academics' Global Problem-Solving Institute (GPSI), mentored by Instructor David O'Neill and developed collaboratively with GPSI teammates Karina Wang, Nicole Zheng, QiQi Lin, and Victor Li. All large-scale primary bilingual social media collection ($N = 5{,}755$), 5-layer taxonomy auditing, 9-dimension SVD, 4D nonlinear dynamical systems modeling, multivariable utility calculus, AHP-Lagrange portfolio optimization, software engineering, and manuscript authorship were conceived, executed, and authored independently by **Isabella Hou** (First & Corresponding Author) and **Yin Ching Zhao** (Second Author).

---

## Citation

Use GitHub's **"Cite this repository"** button or cite via BibTeX (Concept DOI permanently resolves to the latest version):

```bibtex
@misc{hou2026urbanchinaalcohol,
  author       = {Hou, Isabella and Zhao, Yin Ching},
  title        = {Cultural Normalization, Neurobehavioral Tipping Points, and Optimal Intervention Portfolios for Teenage Alcohol Use in Urban China},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.1},
  doi          = {10.5281/zenodo.25754681},
  url          = {https://doi.org/10.5281/zenodo.25754681}
}
```
