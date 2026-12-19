# Data preparation

Run the notebooks in this order:

1. `01_data_preparation.ipynb` reconstructs ratings and task-level features
   from the original ratings, gaze and semantic mapping, then validates them.
2. `participant_aggregation.ipynb` reads those reconstructed outputs,
   computes participant features, and checks the corrected reference.

Run from this directory or another directory inside the replication package.
An identical existing output is verified and reused. If an output differs,
execution stops without replacing it; review the difference before changing
or relocating an existing file.

## Outputs

`outputs/` contains task-level results and intermediate tables:

| File | One row represents | Contents |
|---|---|---|
| `summary_quality.csv` | One source rating | 744 ratings, including records subsequently excluded |
| `analysis_cohort.csv` | One retained participant–method | Final 629 task records and reconstructed task-level features |
| `token_fixation_counts.csv`, `token_fixation_durations.csv` | One retained participant–method–token | Recorded FC and mean event FD; unfixated token FD is coded 0 |
| `token_switches.csv`, `code_summary_switches.csv` | One retained participant–method | Original reported switch counts, including the initial active AOI |
| `semantic_token_fixations.csv` | One retained participant–method–category–token | Mapped token FC and FD; a token can belong to multiple categories |
| `semantic_fixation_counts.csv`, `semantic_fixation_durations.csv` | One retained participant–method–category | Category FC and FC-weighted FD; absent category is NA |
| `semantic_switches.csv` | One retained participant–method–category | Departures to a different recognized category |
| `semantic_availability.csv` | One normalized method–category | Presence and number of mapped token AOIs |

`results/participant_level_dataset.csv` has one row per participant, with
the final overall and eight-category normalized features for 27 participants.
`figures/` contains the data-quality and semantic-availability figure.
The task and participant datasets are the inputs for the later statistical
analyses; neither directory contains the historical reference datasets.
