# Analysis pipeline

The repository contains the complete code path required for the manuscript analyses.

| Script | Main input | Main output | Purpose |
|---|---|---|---|
| `01_select_ica_components.py` | Raw EDF recordings and event TXT files | `config/ica_components.csv` | Reviews ICA components and records the selected components for each participant and frequency branch. |
| `02_preprocess_eeg.py` | Raw recordings, event files, and ICA configuration | `output/processed/` | Applies channel standardization, filtering, ICA correction, amplitude-based cleaning, event segmentation, and band extraction. |
| `03_compute_band_power.py` | Cleaned event-by-band arrays | `output/results/band_power.csv` | Computes global and regional power measures and descriptive summaries. |
| `04_factorial_analysis.py` | `data/eeg_band_power.csv` | Factorial-analysis tables | Performs repeated-measures Condition × Region analyses by frequency band. |
| `05_posthoc_analysis.py` | `data/eeg_band_power.csv` | Post-hoc tables | Performs paired comparisons with Holm correction, rank-biserial effect sizes, and bootstrap confidence intervals. |
| `06_generate_topomaps.py` | Cleaned event-by-band arrays | Topographic figures and summaries | Produces descriptive channel-level maps and condition contrasts. |
| `07_questionnaire_effects.py` | `data/eeg_band_power.csv` and `data/questionnaire_responses.csv` | Effect-size tables and heatmaps | Examines experience and food-preference group effects separately by region for the three available conditions. |

Scripts 04, 05, and 07 run independently using the public CSVs. The shared `scripts/data_inputs.py` loader validates the EEG table, maps condition labels to the internal identifiers, and preserves the supplied power and log-power values. Script 07 uses `experience_group` and `video_preference` for grouping and corrects p-values across conditions within each band and region.

Scripts 01–03 form the private raw-data workflow. Script 06 uses the channel-level arrays from script 02; regional CSV values cannot replace these arrays. The wide-format table produced by script 03 is separate from the public CSVs and is not automatically consumed by scripts 04, 05, or 07.

All paths are relative to the repository root. Output directories are created automatically and excluded from Git tracking.
