# BASIS Shenzhen Team AHP Pairwise Scoring Sheet & Live Group Aggregation Protocol

**Purpose:** Replace the baseline synthesized AHP matrix in `optimization_config.json` with primary, empirically collected pairwise priority judgments from participating **student researchers** (e.g., Xiaoran Hou, Yin Ching Zhao, and pilot-school student panelists), **faculty advisor** (David O'Neill), and **consulting school/adolescent psychologist**.  
**Aggregation Method:** Aczél & Saaty (1983) **elementwise geometric mean** — mathematically proven to be the unique aggregation operator that preserves matrix reciprocity ($A^{\text{group}}_{ji} = 1 / A^{\text{group}}_{ij}$).

---

## 1. Instructions for Each Rater (5–8 Minutes, Independent Blind Scoring)

1. Complete this sheet **independently** (before group discussion) to avoid anchoring bias.
2. You will make **10 pairwise comparisons** across our 5 evaluation criteria ($C_1$–$C_5$) for solving our V3 problem statement:
   > *"How might we better inform Chinese urban teenagers about the chronic health risks of alcohol consumption to prevent casual alcohol use from escalating into full-blown alcoholism?"*
3. Use Saaty's **1–9 Fundamental Ratio Scale**:

| Intensity | Definition | Explanation |
| :---: | :--- | :--- |
| **1** | Equal importance | Both criteria contribute equally to achieving our V3 goal |
| **3** | Moderate importance | Experience & evidence slightly favor one criterion over the other |
| **5** | Strong importance | Experience & evidence strongly favor one criterion over the other |
| **7** | Very strong importance | One criterion is strongly dominant in practice |
| **9** | Extreme importance | Highest possible order of preference |
| **2, 4, 6, 8** | Intermediate values | Compromises between adjacent scale points |

- **How to mark each row:** Circle/write whether **Criterion A (Left)** or **Criterion B (Right)** is more important, and record the integer $k \in \{1, \dots, 9\}$.
  - If **Left ($C_i$) is $k\times$ more important than Right ($C_j$)**: enter $a_{ij} = k$ (and the script automatically sets $a_{ji} = 1/k$).
  - If **Right ($C_j$) is $k\times$ more important than Left ($C_i$)**: enter $a_{ij} = 1/k$ (e.g., `0.5` for $1/2$, `0.3333` for $1/3$, `0.2` for $1/5$).

---

## 2. Criterion Definitions Reference

- **$C_1$ — Chronic Health Risk Salience:** Effectively communicates long-term chronic & neurodevelopmental alcohol harms (prefrontal brain development, hepatic risk, dependence escalation), not merely superficial prohibition.
- **$C_2$ — Cultural & Social-Norm Resonance:** Respectfully engages and reframes Chinese urban family-gathering and *yingchou* (socializing) drinking normalization.
- **$C_3$ — Youth Active Engagement & Peer Diffusion:** Converts adolescents from passive listeners into active creators and peer norm-diffusers.
- **$C_4$ — Student-Team Execution Feasibility:** Practically executable by a 6-student high school team within realistic budget (~10,000 RMB), time (~360 hrs/semester), and authority.
- **$C_5$ — Continuity & Long-Term Persistence:** Sustains awareness and behavioral reinforcement beyond a single-day event.

---

## 3. Individual Rater Ballot (Copy One Per Rater)

**Rater Name / Role:** `___________________________`  **Date:** `2026-__-__`

| Pair # | Criterion A (Left) | More Important? (`A` / `Equal` / `B`) | Saaty Score (1–9) | Recorded Matrix Entry $a_{ij}$ | Criterion B (Right) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **$C_1$ Chronic Risk Salience** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{12} = $ `______` | **$C_2$ Cultural Resonance** |
| 2 | **$C_1$ Chronic Risk Salience** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{13} = $ `______` | **$C_3$ Youth Engagement** |
| 3 | **$C_1$ Chronic Risk Salience** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{14} = $ `______` | **$C_4$ Team Feasibility** |
| 4 | **$C_1$ Chronic Risk Salience** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{15} = $ `______` | **$C_5$ Long-Term Continuity** |
| 5 | **$C_2$ Cultural Resonance** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{23} = $ `______` | **$C_3$ Youth Engagement** |
| 6 | **$C_2$ Cultural Resonance** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{24} = $ `______` | **$C_4$ Team Feasibility** |
| 7 | **$C_2$ Cultural Resonance** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{25} = $ `______` | **$C_5$ Long-Term Continuity** |
| 8 | **$C_3$ Youth Engagement** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{34} = $ `______` | **$C_4$ Team Feasibility** |
| 9 | **$C_3$ Youth Engagement** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{35} = $ `______` | **$C_5$ Long-Term Continuity** |
| 10 | **$C_4$ Team Feasibility** | `[ ] A  [ ] =  [ ] B` | `___` | $a_{45} = $ `______` | **$C_5$ Long-Term Continuity** |

### Consistency Self-Check Guidelines
- Check transitivity before submitting: if you judged $C_1$ to be $2\times$ more important than $C_3$ and $C_3$ to be $2\times$ more important than $C_5$, then $C_1$ vs. $C_5$ should be roughly $3$–$4$ (not $1$ or $9$).
- Each individual matrix AND the group geometric-mean matrix will be checked automatically by `optimize_portfolio.py` to ensure Saaty's Consistency Ratio satisfies **$CR < 0.10$**. If any individual ballot yields $CR \ge 0.10$, review the largest inconsistent triad and revise before final aggregation.

---

## 4. Optional Team Solution-Scoring Rubric (0–10 Scale)

If the team also wishes to replace the baseline $7 \times 5$ solution scores in `optimization_config.json`, each rater may score each of the 7 candidate/benchmark solutions from **0** (*fails criterion completely*) to **10** (*ideal fulfillment*), then average across raters:

| Solution | $C_1$ Chronic Risk | $C_2$ Cultural Norm | $C_3$ Youth Agency | $C_4$ Team Feasibility | $C_5$ Continuity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| S1. Teen Art Competition & Exhibition | `___` | `___` | `___` | `___` | `___` |
| S2. Social Media Peer Challenge | `___` | `___` | `___` | `___` | `___` |
| S3. Mocktail Mixology Classes | `___` | `___` | `___` | `___` | `___` |
| S4. Influencer & Celebrity Partnerships | `___` | `___` | `___` | `___` | `___` |
| S5. Parent Modeling Campaigns | `___` | `___` | `___` | `___` | `___` |
| S6. Health Textbook (*Life Safety & Health Education*) | `___` | `___` | `___` | `___` | `___` |
| S7. Community KTV/Bar Spot Checks | `___` | `___` | `___` | `___` | `___` |

---

## 5. Turnkey JSON Template & Live Re-Run Command

Transcribe all completed ballots into a file named `team_judgments.json` in this directory (filling the upper triangle $a_{ij}$ and setting $a_{ji} = 1/a_{ij}$):

```json
{
  "collection_date": "2026-05-01",
  "raters": [
    {
      "name": "Xiaoran Hou",
      "role": "Student Author",
      "matrix": [
        [1.0,    1.0,    2.0,    2.0,    3.0],
        [1.0,    1.0,    1.0,    2.0,    2.0],
        [0.5,    1.0,    1.0,    1.0,    2.0],
        [0.5,    0.5,    1.0,    1.0,    2.0],
        [0.3333333333, 0.5, 0.5, 0.5,    1.0]
      ]
    },
    {
      "name": "Yin Ching Zhao",
      "role": "Student Author",
      "matrix": [
        [1.0,    2.0,    2.0,    3.0,    4.0],
        [0.5,    1.0,    1.0,    2.0,    3.0],
        [0.5,    1.0,    1.0,    1.0,    2.0],
        [0.3333333333, 0.5, 1.0, 1.0,    2.0],
        [0.25,   0.3333333333, 0.5, 0.5, 1.0]
      ]
    }
  ]
}
```
*(Add one entry inside `"raters"` for each participating student researcher, David O'Neill, and the consulting psychologist.)*

### Execute Live Group Aggregation & Regenerate All Figures
```bash
python3 optimize_portfolio.py --team-judgments team_judgments.json
```

The script automatically:
1. Computes the **Aczél–Saaty geometric mean** matrix $A^{\text{group}}$ and asserts strict reciprocity ($|A_{ij}A_{ji}-1| < 10^{-10}$).
2. Solves $A^{\text{group}}\mathbf{w} = \lambda_{\max}\mathbf{w}$ and asserts **$CR < 0.10$**.
3. Re-runs the **1,000-trial Monte Carlo rank-stability check**, updates `optimization_results.json`, and regenerates `fig_ahp_comparison.svg` cleanly.
