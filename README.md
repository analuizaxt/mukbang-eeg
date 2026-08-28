# Electrophysiological correlates of young adults' exposure to Mukbang ASMR videos

This repository contains the EEG analysis pipeline used in the manuscript **“Electrophysiological correlates of young adults' exposure to Mukbang ASMR videos.”** Raw recordings, questionnaire files, intermediate arrays, and participant-level outputs are intentionally excluded.

## Authors and affiliations

- Clara Gonçalves de Morais Gomes¹ \* — corresponding author
- Fernando Allan de Farias Rocha¹˒²
- Bruno Duarte Gomes²
- Lane Viana Krejcova¹˒²
- Ana Luiza Souza Tavares²
- Carla Cristina Paiva Paracampo¹

¹ Graduate Program in Neuroscience and Behavior, Federal University of Pará, Belém, Brazil
² Laboratory of Neurophysiology Eduardo Oswaldo Cruz, Institute of Biological Sciences, Federal University of Pará, Belém, Brazil

\* Correspondence: Clara Gonçalves de Morais Gomes — [clara.gomes@ifch.ufpa.br](mailto:clara.gomes@ifch.ufpa.br)

## Reproducibility scope

The repository includes every script required to reproduce the analysis workflow. The ICA review step produces `config/ica_components.csv`, which is consumed by the preprocessing step.

The executable dependency chain is:

1. `01_select_ica_components.py` reviews ICA components and creates `config/ica_components.csv`.
2. `02_preprocess_eeg.py` reads raw EDF recordings, event-order TXT files, and the ICA configuration; it writes cleaned band/event arrays under `output/processed/`.
3. `03_compute_band_power.py` reads those arrays and writes `output/results/band_power.csv`.
4. `04_factorial_analysis.py` performs repeated-measures Condition × Region analyses.
5. `05_posthoc_analysis.py` performs paired post-hoc comparisons with Holm correction, rank-biserial effects, and bootstrap confidence intervals.
6. `06_generate_topomaps.py` produces descriptive channel-level maps from the cleaned arrays.
7. `07_questionnaire_effects.py` combines `band_power.csv` with the questionnaire grouping file and produces effect-size tables and heatmaps.

Scripts 06 and 07 are optional branches after preprocessing/power computation.

## Expected private inputs

Do not commit these files. Arrange locally as follows:

```text
data/
├── raw/
│   ├── P01/
│   │   ├── recording.edf
│   │   └── events.txt
│   └── P02/
│       └── ...
└── participant_groups.xlsx   # only needed by script 07
```

Each event TXT file must list ordered events and durations in minutes. The parser accepts the format used in the study, such as `1 - Basal - 2 min`. Portuguese study labels are mapped internally to the public English identifiers: `baseline`, `savory_mukbang`, `red_cross_1`, `control_video`, `red_cross_2`, and `sweet_mukbang`.

The questionnaire workbook format expected by script 07 is documented in `config/README.md`.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the pipeline

Run commands from the repository root:

```bash
python scripts/01_select_ica_components.py
python scripts/02_preprocess_eeg.py
python scripts/03_compute_band_power.py
python scripts/04_factorial_analysis.py
python scripts/05_posthoc_analysis.py
python scripts/06_generate_topomaps.py
python scripts/07_questionnaire_effects.py
```

Review the constants near the top of each script before execution. The preprocessing thresholds and random seeds match those used in the manuscript analyses. Outputs are created under `output/`, which is ignored by Git.

## Important methodological note

Topographic maps are descriptive at channel level. The manuscript's primary inference is the region-level repeated-measures Condition × Region analysis.

## Pipeline documentation

`PIPELINE.md` documents the role, input, and output of each analysis script.

## Use and citation

This repository is provided as analysis code accompanying the manuscript and to support editorial and peer-review requirements. If referring to or reusing the analysis workflow, please cite the accompanying article. 

No participant data are distributed in this repository.
