# Project Guide — NS-Residual Yield Curve Forecasting

**Author:** G E U Perera | 239169C | Dept. of CSE, University of Moratuwa  
**Model:** NS-Residual LSTM (Variant B) — Hybrid DNS + LSTM for Sri Lanka Yield Curve Forecasting

---

## Project Overview

This project forecasts the Sri Lanka government bond yield curve using a hybrid Dynamic Nelson-Siegel (DNS) + LSTM model. The LSTM predicts only the DNS residual; the final forecast is `ŷ_DNS + r̂_LSTM`. Nine maturities are used (3M–10Y), filtered from 2010-01-01 onwards to exclude civil-war-era distortions.

Key files:
- `NS_Residual_VB_Walkthrough.ipynb` — main walkthrough notebook (Variant B)
- `train_ns_augmented.py` — standalone training script for all forecast horizons
- `NS_Residual_VB_Architecture.md` — full Mermaid architecture diagram
- `model_output_ns/` — saved model weights and results JSON

## Documentation

- `documentation/Mid_Submissions/` — mid-project submission artefacts:
  - `239169C_PG_Dip_Report.pdf` — PG Diploma interim report
  - `DG_Dip_Fixed_ByEra.pptx.pdf` — mid-submission presentation slides
- `documentation/TODO_BE_SUBMITTED/SAMPLE/` — **target submission samples** to use as style/structure references when creating the final report and presentation:
  - `THESIS.pdf` — sample final thesis report to match in format and structure
  - `PRESENTATION.pdf` — sample final presentation to match in style and slide layout

## LaTeX Thesis Files

All `.tex` files for the thesis are stored in `thesis_latex/`. **Always save new LaTeX files to this folder.**

Current files:
- `thesis_latex/abstract.tex` — thesis abstract (~135 words)
- `thesis_latex/introduction_chapter.tex` — Chapter 1: Introduction
- `thesis_latex/background_chapter.tex` — Chapter 2: Background and Related Work
- `thesis_latex/methodology_chapter.tex` — Chapter 3: Methodology
- `thesis_latex/results_chapter.tex` — Chapter 4: Results (includes DM test section)
- `thesis_latex/discussion_chapter.tex` — Chapter 5: Discussion
- `thesis_latex/limitations_chapter.tex` — Chapter 6: Limitations and Next Steps
- `thesis_latex/references.bib` — BibTeX bibliography (19 entries covering all \cite{} keys used across chapters)
- `thesis_latex/appendix.tex` — Appendix chapter: data availability, training convergence table, PCA ablation full results, latent factor alignment analysis

Use `\input{thesis_latex/<filename>}` to include chapters in a main `.tex` file.

---

## Changelog

This project maintains a `CHANGELOG.md` at the repo root following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

### How it works

A **Stop hook** in `.claude/settings.json` fires automatically at the end of every Claude Code session. The hook asks a Claude model to inspect what changed and append an entry to `CHANGELOG.md` if anything meaningful happened.

### Manual entries (if hook is disabled or fails)

If you make changes and the hook did not fire, **append an entry manually before finishing**:

1. Open `CHANGELOG.md`
2. Add your bullet(s) under `## [Unreleased]`, using the appropriate subsection:
   - `### Added` — new features, files, scripts
   - `### Changed` — modifications to existing behaviour or code
   - `### Fixed` — bug fixes
   - `### Removed` — deleted files or removed features
3. Format: one concise bullet per logical change, describing *what* and *why* — not a file list
4. Append today's date in ISO format `(YYYY-MM-DD)` at the end of each bullet

**Example:**
```markdown
## [Unreleased]

### Changed
- Restricted maturities to 9 PCA-paper bonds (3M–10Y) and filtered data from 2010-01-01 to remove civil-war-era distortion (2026-05-23)

### Fixed
- Corrected hardcoded `n_maturities=12` in NSAugModel demo instantiation that caused a shape mismatch at inference (2026-05-23)
```

### Rules

- **Never rewrite or delete past entries** — only append
- **One bullet per logical change**, not per file edited
- **Describe the why**, not just the what
- When the user says "cut a release" or similar: move all `[Unreleased]` items under a new versioned heading with today's date, e.g. `## [1.0.0] — 2026-05-24`

### Disabling the hook

To disable the automatic changelog hook for a session, add `"disableAllHooks": true` to `.claude/settings.local.json`. Remove it afterwards to re-enable.

---

## Data Conventions

- **Maturities:** 3M (0.25Y) · 6M (0.50Y) · 1Y · 2Y · 3Y · 4Y · 5Y · 6Y · 10Y
- **Date range:** 2010-01-01 → latest available in CSVs
- **Missing data:** cubic spline imputation (per-day cross-maturity)
- **Train/test split:** 80% / 20%, strict temporal order, no shuffling
- **All scalers fit on training data only**

## Model Conventions

- `λ = 0.4276` (fixed, grid-searched on training set)
- Look-back window: 30 trading days
- LSTM input: 12 features (9 scaled yields + 3 NS factors)
- Latent bottleneck: 3 factors in (−1, +1) via Tanh
- Loss: MSE on StandardScaler-scaled residuals
- Grad clipping: max_norm = 1.0