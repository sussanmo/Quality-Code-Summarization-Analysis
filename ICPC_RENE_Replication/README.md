# ICPC RENE replication

## Research workflow

The approved workflow has one shared preparation stage followed by task-level
and programmer-level analyses. Preparation is complete:

1. [Reconstruct original inputs](01_data_preparation/01_data_preparation.ipynb): ratings,
   gaze features, semantic categories, exclusions, and the 629-row task cohort.
   The outputs are in `01_data_preparation/outputs/`.
2. [Aggregate participant features](01_data_preparation/participant_aggregation.ipynb):
   construct and validate all 27 participant records. The dataset and
   preparation figure are in `01_data_preparation/results/` and
   `01_data_preparation/figures/`.

3. [Task-level analysis](02_task_level_analysis/task_level_analysis.ipynb):
   fit the null and joint crossed LMERs in R and inspect diagnostics.
4. [Programmer-level analysis](03_programmer_level_analysis/programmer_level_analysis.ipynb):
   fit four regressions and examine sensitivity and diagnostics.

Run the four notebooks in the order above. Each analysis uses the reconstructed
preparation output; historical datasets and model tables are validation targets
only. Reruns verify and reuse identical outputs, but never overwrite differing
files. See the [preparation guide](01_data_preparation/README.md) for the
preparation tables.

This study examines programmer visual attention during Java code
summarization and its relationship with continuous summary quality.

## Data

The analysis contains 629 participant–method summaries from 27 participants.
The original ratings, annotated gaze, token fixation files, semantic mapping,
and related source data are in this package's `data/` directory.
Keep this package inside the original repository: task-level validation uses
`replication_package/old_data/fd_zero_convention_validation/analysis_cohort_corrected_fd.csv`
as a reference outside this package. The participant reference is in
`data/preprocessing_data/participant_level_analysis/participant_level_corrected_dataset.csv`.
Obtain the original dataset from the study authors or public source under its
applicable access and reuse terms. The 14 zero-total-fixation records remain
in the data. A coded zero indicates no recorded duration, not proof of no gaze.
The preparation notebook independently reconstructs token FC and FD from all
629 raw gaze files and checks every token against the stored matrices.
Feature construction uses the reconstructed values. Historical metric files
are also needed to reproduce the original availability-based eligibility rule;
their values are not used to construct the new features.
The extraction reproduces the state machine in the [original public
implementation](https://github.com/largehappygroup/codesummary_eyetracking/blob/278d1ff4b12073a5be0f95b4078e524bf6d3f98c/analysis/fixationCountAndDuration.py).
This establishes agreement for the retained records, not the historical
identity of the program that produced the stored files. The repository's
later `step2_statisticalAnalysis/fixationCountAndDuration.py` differs in
sampling, timestamp, scanpath filtering, and end-of-file behavior, and is
not used as a substitute.

## Software

Use Python 3.13 with `pip install -r requirements.txt` and a Jupyter Python
kernel. The task-level analysis requires R with `lme4` and `lmerTest` (tested with
R 4.4.2, lme4 1.1.37, lmerTest 3.1.3).

## Processing scripts

- `processing/stage1_feature_extraction.py`, `process_fixation_data.py`,
  `semantic_switches.py`, and `metric_exclusions.py` reconstruct the analysis
  cohort from the source data.
- `processing/preparation_outputs.py` verifies existing outputs and writes
  missing outputs without replacing differing files.
- `processing/task_level_rebuilt.R` and `regression_models.py` support the
  task- and programmer-level analysis notebooks.
- `processing/create_paper_figures.py` generates the paper figures, including
  the programmer-quality boxplot, from the final datasets and model outputs.

Unused exploratory and superseded processing scripts have been removed.
Historical analyses and outputs outside `processing/` are retained as
references and are not inputs to the current workflow.

## Notebooks and results

Run all four notebooks in the order listed above. Preparation outputs and
figures are described in the preparation guide. Task-level tables and figures
are in `02_task_level_analysis/results/` and `02_task_level_analysis/figures/`;
programmer-level tables and figures are in `03_programmer_level_analysis/results/`
and `03_programmer_level_analysis/figures/`. Each notebook displays and
explains its outputs. Existing generated files are verified on rerun;
differing files are not overwritten.

The earlier token-switch correlation table and scatterplot, if present in
the programmer-level results and figures folders, are historical exploratory
outputs. The current notebook neither generates nor uses them. Token switches
remain a predictor in the joint models and in the consistent sensitivity
analysis across all participants.

The older notebooks in `notebooks/` and tables in `results/` are historical
references and may refer to old paths or specifications. They are not inputs
to the new model fits.
Original historical scripts and exploratory analyses remain unchanged.
