# Data Collection, Screening, and Ethics Protocol

## 1. Ethical & Legal Compliance (PIPL & Platform ToS)
- **Zero Personally Identifiable Information (PII):** Our Manifest V3 browser clipper (`code/04_chrome_clipper_extension/`) automatically strips author handles, emails, phone numbers, and contact IDs during capture; Stage-1 preprocessing (`code/01_text_pipeline/clean_and_merge_raw.py`) additionally strips 842 Zhihu search-card author prefixes and masks 18 inline contact/handle tokens.
- **Public Archive Scope:** To respect third-party user privacy, China's Personal Information Protection Law (PIPL), and platform Terms of Service (Zhihu, Xiaohongshu, Reddit), **raw third-party post texts and source URLs are withheld from the public GitHub/Zenodo repository**.
- **Full Computational Transparency:** All cleaning scripts, deterministic 5-layer taxonomy rules, bilingual SVD lexicons, simulation configurations, and complete aggregate statistical outputs (`results/*.json`) are openly published.

## 2. Seven Parallel Bilingual Query Clusters (`Q1`–`Q7`)
| Cluster | Analytical Target | Chinese Platforms | English Communities |
| :--- | :--- | :--- | :--- |
| `Q1` | Adolescent drinking motives & age of initiation | Zhihu, Xiaohongshu | `r/teenagers`, `r/AskReddit`, `r/stopdrinking` |
| `Q2` | Family gatherings, Spring Festival & parental modeling | Zhihu, Xiaohongshu | `r/teenagers`, `r/stopdrinking`, `r/Parenting` |
| `Q3` | Adult wine-table (*jiuzhuo*) norms & social pressure | Zhihu, Xiaohongshu | `r/AskReddit`, `r/Parenting` |
| `Q4` | Peer/KTV conformity & refusal strategies | Zhihu, Xiaohongshu | `r/teenagers`, `r/AskReddit`, `r/Parenting` |
| `Q5` | Low-ABV sweet fruit wine (*weixun*) & alcopop marketing | Zhihu, Xiaohongshu | `r/teenagers`, `r/stopdrinking`, `r/Parenting` |
| `Q6` | Academic stress (*Gaokao*), sleep & emotional coping | Zhihu, Xiaohongshu | `r/stopdrinking` |
| `Q7` | Chronic neurodevelopmental risk & legal enforcement | Zhihu, Xiaohongshu | `r/teenagers` |

## 3. PRISMA-Style Two-Stage Screening Summary
- **Stage 0 Raw Harvest:** `5,755` records (`1,743` ZH across two waves; `4,012` EN across four Reddit communities).
- **Stage 1 Deduplicated Master:** `5,656` records (`-99` URL/text/substring/bot/image-only drops; 842 author prefixes stripped + 52 inline PII tokens masked; full-text verified-date records prioritized over search cards).
- **Stage 2 5-Layer Orthogonal Classification** (dual held-out audit precision: `97.0% / 96.7%` content type, `94.0% / 95.2%` age focus, `92.9% / 95.2%` 12-class theme, `85.7% / 83.3%` stance, `92.9% / 90.5%` risk awareness):
  - `1,882` off-topic noise records excluded (`146` ZH, `1,736` EN)
  - `96` commercial soft-ad records quarantined for separate infiltration analysis (`96` ZH [`5.76%`], `0` EN [`0.00%`])
  - `56` clinical/popular-science explainers separated (`55` ZH, `1` EN)
  - **`3,622` Clean Organic Alcohol Discourse records** retained (`1,370` ZH + `2,252` EN) for primary SVD & cross-cultural inference.
