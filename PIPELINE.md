# Analysis pipeline

The repository contains the complete code path required for the manuscript analyses.

| Script | Main input | Main output | Purpose |
|---|---|---|---|
| `01_select_ica_components.py` | Raw EDF recordings and event TXT files | `config/ica_components.csv` | Reviews ICA components and records the selected components for each participant and frequency branch. |
| `02_preprocess_eeg.py` | Raw recordings, event files, and ICA configuration | `output/processed/` | Applies channel standardization, filtering, ICA correction, amplitude-based cleaning, event segmentation, and band extraction. |
| `03_compute_band_power.py` | Cleaned event-by-band arrays | `output/results/band_power.csv` | Computes global and regional power measures and descriptive summaries. |
| `04_factorial_analysis.py` | `band_power.csv` | Factorial-analysis tables | Performs repeated-measures Condition × Region analyses by frequency band. |
| `05_posthoc_analysis.py` | Long-format factorial-analysis table | Post-hoc tables | Performs paired comparisons with Holm correction, rank-biserial effect sizes, and bootstrap confidence intervals. |
| `06_generate_topomaps.py` | Cleaned event-by-band arrays | Topographic figures and summaries | Produces descriptive channel-level maps and condition contrasts. |
| `07_questionnaire_effects.py` | `band_power.csv` and private questionnaire groups | Effect-size tables and heatmaps | Examines experience and food-preference group effects. |

Scripts 01–05 form the main sequential analysis. Scripts 06 and 07 are complementary branches for visualization and questionnaire-group analyses.

All paths are relative to the repository root. Output directories are created automatically and excluded from Git tracking.
