# Manuscript reproducibility

The [table notebook](../notebooks_for_sglt2/03_reproduce_jcim_tables.ipynb) recalculates Tables 2–4 and selected Supporting Information results from saved outputs. See the [executed notebook](../notebooks_for_sglt2/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb).

Run from the repository root with NumPy, pandas, Papermill, and a Jupyter Python kernel.

```bash
mkdir -p output/executed_notebooks
papermill notebooks_for_sglt2/03_reproduce_jcim_tables.ipynb \
    output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb
```

| Manuscript | Files |
|---|---|
| Table 2 and Table S3 | [Five-fold predictions](data/fold_predictions.csv.gz) and [selected settings](configs/). Fold numbers start at zero. Paths under `original_run/` identify archived runs. |
| Table 3 | [WISP validation pairs](data/wisp/validation_pairs.csv.gz), [fold summaries](data/wisp/), and [R/U atom contributions](data/ru_atom_contributions.csv.gz). |
| Table 4 and Tables S5–S7 | [R/U fits for 23,029 pairs](data/ridge/), sensitivity analyses, and dapagliflozin descriptor effects. The Ridge notebook uses the [R/U reference inputs](../sglt2_data/README.md). |
| Tables S2 and S4 | [Loss ablation settings and results](data/ablation/) for 16 conditions across five folds. |
| Tables S8–S9 and Fig. S7 | [Seven descriptors](../sglt2_data/sglt2_descriptors.csv.gz) and [DFT reference data and metrics](data/dft/). |
| Tables S11–S12 | [COCONUT scores and IDs for 694 primary hits](data/coconut/candidates.csv) and [screening settings and library summary](data/coconut/). |
| Fig. 10 and SI Section 7 | [MD starting structures, run settings, and selected frames](md/) for six systems. |

The corresponding author can provide the full COCONUT prediction ledger and MD trajectories, topologies, and analysis files on request.

Load the [R fold-0](checkpoints/R_fold_0.pt), [U fold-0](checkpoints/U_fold_0.pt), or [COCONUT screening](checkpoints/COCONUT_full_fit.pt) checkpoint with `xai_chem.training.load_fold_checkpoint(path, device="cpu")`. The checkpoints take embeddings from the [CheMeleon encoder](https://zenodo.org/records/15460715). For refitting, use the [training and Ridge notebooks](../README.md#run-the-sglt2-case-study).

The [MIT license](../LICENSE) covers original SPIRE code. See the [data notices](../sglt2_data/README.md) for upstream materials. Contact the corresponding author about reuse of the study checkpoints and MD files.
