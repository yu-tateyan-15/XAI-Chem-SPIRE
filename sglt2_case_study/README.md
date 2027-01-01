# SGLT2 case study

Run all notebooks from the repository root. Each directory contains the inputs or results for one part of the study.

| Directory | Contents |
|---|---|
| [sglt2_data](sglt2_data/) | The 1,259 compounds, fixed folds, [pair counts and coverage](sglt2_data/00_data_executed.ipynb), matched pairs, seven descriptors and reference atom contributions. |
| [gnn_model](gnn_model/) | [Regularized](gnn_model/01_training_R.ipynb) and [unregularized](gnn_model/01_training_U.ipynb) training, settings, checkpoints, predictions, WISP and ablation results. |
| [ridge_regression](ridge_regression/) | [Local Ridge reconstruction](ridge_regression/02_reconstruction.ipynb) and descriptor effects for the matched pairs. |
| [md_simulation](md_simulation/) | Bound and solvated systems, simulation settings and selected frames. |
| [others](others/) | Manuscript tables, DFT comparisons and the COCONUT screen. |

The GNN notebooks read `gnn_model/configs/sglt2_R.json` or `gnn_model/configs/sglt2_U.json` in this folder. The subdirectories of `configs/` document the selected runs. Download the shared [CheMeleon encoder](https://zenodo.org/records/15460715) to `checkpoints/chemeleon_mp.pt` at the repository root before training. Each notebook writes generated files under its own `output/` directory.

## Refits and original results

The executed training notebooks refit the selected U and R settings on all five folds with the CPU environment in [requirements.txt](../requirements.txt). They use the same fold IDs as the tables. Both models may share the frozen embedding cache. Start from an empty output directory for a fresh pair of fits. To repeat the run, move the previous output aside first. In a mounted checkout, set `XAI_CHEM_ROOT` to the repository root.

The saved manuscript predictions and atom contributions are the reference for the table and reconstruction notebooks. A fresh fit can select a different epoch and produce different values. Paths inside archived configurations and checkpoints document the original fits. The current notebooks read the files in this case study.

## Recalculate the tables

The [table notebook](others/03_reproduce_jcim_tables.ipynb) recalculates Tables 2–4 and selected Supporting Information results from saved outputs. See the [executed notebook](others/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb).

Run from the repository root with NumPy, pandas, Papermill, and a Jupyter Python kernel.

```bash
mkdir -p sglt2_case_study/others/output/executed_notebooks
papermill sglt2_case_study/others/03_reproduce_jcim_tables.ipynb \
    sglt2_case_study/others/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb
```

| Manuscript | Files |
|---|---|
| Table 2 and Table S3 | [Five-fold predictions](gnn_model/data/fold_predictions.csv.gz) and [selected settings](gnn_model/configs/). Fold numbers start at zero. Paths under `original_run/` identify archived runs. |
| Table 3 | [WISP validation pairs](gnn_model/data/wisp/validation_pairs.csv.gz), [fold summaries](gnn_model/data/wisp/), and [R/U atom contributions](gnn_model/data/ru_atom_contributions.csv.gz). |
| Table 4 and Tables S5–S7 | [R/U fits for 23,029 pairs](ridge_regression/data/), sensitivity analyses, and dapagliflozin descriptor effects. The Ridge notebook uses the [R/U reference inputs](sglt2_data/README.md). |
| Tables S2 and S4 | [Loss ablation settings and results](gnn_model/data/ablation/) for 16 conditions across five folds. |
| Tables S8–S9 and Fig. S7 | [Seven descriptors](sglt2_data/sglt2_descriptors.csv.gz) and [DFT reference data and metrics](others/data/dft/). |
| Tables S11–S12 | [COCONUT scores and IDs for 694 primary hits](others/data/coconut/candidates.csv) and [screening settings and library summary](others/data/coconut/). |
| Fig. 10 and SI Section 7 | [MD starting structures, run settings, and selected frames](md_simulation/) for six systems. |

The corresponding author can provide the full COCONUT prediction ledger and MD trajectories, topologies, and analysis files on request.

Load the [R fold-0](gnn_model/checkpoints/R_fold_0.pt), [U fold-0](gnn_model/checkpoints/U_fold_0.pt), or [COCONUT screening](gnn_model/checkpoints/COCONUT_full_fit.pt) checkpoint with `xai_chem.training.load_fold_checkpoint(path, device="cpu")`. The checkpoints take embeddings from the [CheMeleon encoder](https://zenodo.org/records/15460715). For refitting, use the [training and Ridge notebooks](../README.md#run-the-sglt2-case-study).

The [MIT license](../LICENSE) covers original SPIRE code. See the [data notices](sglt2_data/README.md) for upstream materials. Contact the corresponding author about reuse of the study checkpoints and MD files.
