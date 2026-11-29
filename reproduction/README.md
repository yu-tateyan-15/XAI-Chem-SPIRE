# Manuscript reproducibility

These files accompany *Physicochemical Interpretation of Atom Contributions to Molecular Property Predictions*. They preserve the selected runs for the SGLT2 case study. Fold labels in the files are zero-based.

## Run the notebook

From the repository root, use an environment with NumPy, pandas, Papermill, and a Jupyter Python kernel. The dependency versions for training and reconstruction are listed in [requirements.txt](../requirements.txt).

```bash
mkdir -p output/executed_notebooks
papermill notebooks_for_sglt2/03_reproduce_jcim_tables.ipynb \
    output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb
```

The [archived execution](../notebooks_for_sglt2/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb) records the recalculation from saved predictions, matched-pair inputs, and Ridge fits. The [training and reconstruction notebooks](../README.md#run-the-sglt2-case-study) provide separate workflows for refitting.

| Manuscript location | Deposited evidence |
| --- | --- |
| Table 2 and Table S3 | [25 model-by-fold prediction sets](data/fold_predictions.csv.gz) for R, U, H, Uni-Mol2, and Mol-AE. Select validation rows for Table 2 and both splits for native completeness in Table S3. [Model and fold settings](configs/) retain scientific parameters from the selected runs. Paths beginning with `original_run/` record the original run layout. The public training notebooks use the top-level [configs](../configs/). |
| Table 3 | [Fold-normalized matched validation pairs](data/wisp/validation_pairs.csv.gz) for R and U native ACs and H-model integrated gradients, GradientSHAP, and KernelSHAP. [WISP fold results and parity record](data/wisp/) retain the normalization scale and headless completeness. [R/U atom contributions across all five folds](data/ru_atom_contributions.csv.gz) give the raw and standardized ACs and both atom-index conventions. |
| Table 4 and Tables S5a–S5b | [R and U per-pair fit evidence and summaries](data/ridge/) cover all 23,029 pairs for each model. The [reconstruction notebook](../notebooks_for_sglt2/02_reconstruction.ipynb) fits the seven-descriptor Ridge model using the public descriptors, fixed MMP tables, and [R](../sglt2_data/reference_R_ac.csv.gz) or [U](../sglt2_data/reference_U_ac.csv.gz) fold-0 reference ACs. Set `ATOM_CONTRIBUTIONS_PATH` to `sglt2_data/reference_U_ac.csv.gz` for U. |
| Tables S2 and S4 | [Factorial design and fold results](data/ablation/) for the matched 16-condition, five-fold analysis, including the effective loss weights and fragment-population audit. The notebook re-aggregates the recorded fold-level outputs. |
| Tables S6–S7 | [Saved Ridge sensitivity, descriptor-share, and dapagliflozin comparison tables](data/ridge/) include the publication-balanced descriptor summary and signed contrast effects. |
| Tables S8–S9 and Fig. S7 | The [seven descriptors](../sglt2_data/sglt2_descriptors.csv.gz) and the [PySCF/AIMNet2-NSE benchmark inputs and metrics](data/dft/) contain the fixed values underlying the tables. The comparison uses 16 compounds for molecular energies and 237 atoms for the charge comparison. See Supporting Information Section 6 for descriptor generation and quantum-chemical settings. |
| Tables S11–S12 | [COCONUT candidate records and scores](data/coconut/candidates.csv) include all 694 primary hits from the February 2026 collection, their original record IDs, pIC50, heavy-atom counts, LE* scores, and selection flags. The corresponding library aggregate, settings, and full-data inference checkpoint are included. The complete per-molecule prediction ledger needed for the full background of Fig. S11 is available on request from the corresponding author. See the [COCONUT collection](https://coconut.naturalproducts.net/download). |
| Fig. 10 and SI Section 7 | [MD examples](md/) contain the six initial coordinate sets, run parameters, and selected frames. The corresponding author can provide the full trajectory, topology, and analysis files on reasonable request. |

## Checkpoints

- [R fold 0](checkpoints/R_fold_0.pt) and [U fold 0](checkpoints/U_fold_0.pt) are the selected downstream graph predictors used for the Ridge comparisons.
- [The full-data COCONUT checkpoint](checkpoints/COCONUT_full_fit.pt) is a separate model trained on all SGLT2 molecules for screening.
- Load these checkpoints with `xai_chem.training.load_fold_checkpoint(path, device="cpu")`. They retain the architecture, scaler, and selected parameter tensors. These predictors take frozen CheMeleon atom embeddings. Obtain `chemeleon_mp.pt` separately from [Zenodo record 15460715](https://zenodo.org/records/15460715).

## License

The [MIT License](../LICENSE) applies to the original SPIRE source code and original notebook code. Use the provider terms for third-party materials. For reuse terms for the study checkpoints or MD deposits, contact the corresponding author. See [data sources and licenses](../sglt2_data/README.md) for ChEMBL and external examples.
