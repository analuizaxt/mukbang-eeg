# Electrophysiological correlates of young adults' exposure to Mukbang ASMR videos

This repository contains the EEG analysis pipeline used in the manuscript **“Electrophysiological correlates of young adults' exposure to Mukbang ASMR videos.”** The `data/` directory includes processed EEG band-power values, questionnaire responses identified by anonymous participant IDs, and a data dictionary. Raw EEG recordings and intermediate arrays are intentionally excluded.

## Reproducibility scope

The repository includes every script required to reproduce the analysis workflow. The ICA review step produces `config/ica_components.csv`, which is consumed by the preprocessing step.

The workflow consists of the following scripts:

1. `01_select_ica_components.py` reviews ICA components and creates `config/ica_components.csv`.
2. `02_preprocess_eeg.py` reads raw EDF recordings, event-order TXT files, and the ICA configuration; it writes cleaned band/event arrays under `output/processed/`.
3. `03_compute_band_power.py` reads those arrays and writes `output/results/band_power.csv`.
4. `04_factorial_analysis.py` reads `data/eeg_band_power.csv` and performs repeated-measures Condition × Region analyses.
5. `05_posthoc_analysis.py` reads `data/eeg_band_power.csv` and performs paired post-hoc comparisons with Holm correction, rank-biserial effects, and bootstrap confidence intervals.
6. `06_generate_topomaps.py` produces descriptive channel-level maps from the cleaned arrays.
7. `07_questionnaire_effects.py` combines `data/eeg_band_power.csv` with `data/questionnaire_responses.csv` and produces effect-size tables and heatmaps separately for each scalp region.

Scripts 04, 05, and 07 run directly on the included CSVs, independently of scripts 01–03. Scripts 01–03 require private raw recordings or intermediate arrays; script 06 also requires the channel-level arrays produced by script 02.

## Included data and availability

The `data/` directory contains:

- `eeg_band_power.csv`: processed EEG band-power values and their logarithmic transformation, organized by participant, condition, scalp region, and frequency band.
- `questionnaire_responses.csv`: questionnaire responses, derived scores, and experience classifications, identified by anonymous participant IDs.
- `codebook.csv`: descriptions of the variables, values or units, and derivation notes for both datasets.

The raw EEG dataset is not distributed in this repository. If raw recordings or additional private inputs are needed to reproduce the full pipeline, please request them from the authors. During anonymous peer review, requests should be routed through the journal's editorial office.

## Expected private inputs

Do not commit these files. Arrange locally as follows:

```text
data/raw/
├── P01/
│   ├── recording.edf
│   └── events.txt
└── P02/
    └── ...
```

Each event TXT file must list ordered events and durations in minutes. The parser accepts the format used in the study, such as `1 - Basal - 2 min`. Portuguese study labels are mapped internally to the public English identifiers: `baseline`, `savory_mukbang`, `red_cross_1`, `control_video`, `red_cross_2`, and `sweet_mukbang`.

Script 07 reads `experience_group` and `video_preference` directly from the public questionnaire CSV; no private questionnaire workbook is required.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the pipeline

Run the analyses using the included data from the repository root:

```bash
python scripts/04_factorial_analysis.py
python scripts/05_posthoc_analysis.py
python scripts/07_questionnaire_effects.py
```

To recompute power from private recordings or generate channel-level maps, run the following after obtaining the private inputs:

```bash
python scripts/01_select_ica_components.py
python scripts/02_preprocess_eeg.py
python scripts/03_compute_band_power.py
python scripts/06_generate_topomaps.py
```

Script 03 writes a separate wide-format table under `output/results/band_power.csv`. Scripts 04, 05, and 07 use the distributed CSVs in `data/`; they do not automatically switch to this recomputed table.

Review the constants near the top of each script before execution. The preprocessing thresholds and random seeds match those used in the manuscript analyses. Outputs are created under `output/`, which is ignored by Git.

## Important methodological note

The public EEG table contains three conditions and regional power values, without global power or channel-level signals. Script 07 therefore compares questionnaire groups separately within each region using untransformed `power`, with FDR correction across the three conditions within each band and region. These outputs are regional comparisons, rather than the original six-event global-power comparisons. Scripts 04 and 05 retain the supplied `log_power` values.

Topographic maps are descriptive at channel level. The manuscript's primary inference is the region-level repeated-measures Condition × Region analysis.

## Pipeline documentation

`PIPELINE.md` documents the role, input, and output of each analysis script.

## Use and citation

This repository is provided as analysis code accompanying the manuscript and to support editorial and peer-review requirements. If referring to or reusing the analysis workflow, please cite the accompanying article. 

Only the data described above are distributed in this repository; raw EEG recordings are excluded.
