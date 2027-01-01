# XAI-Chem-SPIRE

SPIRE (Surrogate-based Physicochemical Interpretation of Regularized Evidence) explains molecular property predictions in terms of atomic physicochemical descriptors. A graph neural network first assigns contributions to individual atoms. Chemical regularization encourages consistent contributions on shared structures. SPIRE then uses local Ridge regression to reconstruct differences in atom contributions between matched molecules and express them as signed descriptor effects.

## SGLT2 example

The case study compares dapagliflozin with two analogs. The panels show atom contributions, conformational flexibility, and local electron acceptance. In the contribution maps, red marks positive contributions and blue marks negative contributions. The pIC₅₀ labels give experimental activities.

![Atom contributions and descriptor maps for dapagliflozin and two analogs](assets/atom_contributions_and_descriptors.png)

## Run the SGLT2 case study

Run the notebooks from the repository root. [Requirements](requirements.txt) lists the software versions.

| Task | Start here |
|---|---|
| Count matched pairs and covered molecules | [SGLT2 data](sglt2_case_study/sglt2_data/00_data_executed.ipynb) · [ESOL example](test_sample/esol/00_mmp_data_executed.ipynb) |
| Reproduce manuscript tables from saved results | [Reproducibility guide](sglt2_case_study/README.md) · [Executed notebook](sglt2_case_study/others/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb) |
| Refit the local Ridge models | [Reconstruction notebook](sglt2_case_study/ridge_regression/02_reconstruction.ipynb) · [Reference data](sglt2_case_study/sglt2_data/README.md) |
| Retrain the graph predictors | [Regularized R](sglt2_case_study/gnn_model/01_training_R.ipynb) · [Unregularized U](sglt2_case_study/gnn_model/01_training_U.ipynb) |

For retraining, download the [CheMeleon encoder](https://zenodo.org/records/15460715) to `checkpoints/chemeleon_mp.pt`. The [reproducibility guide](sglt2_case_study/README.md) also links the selected model weights, COCONUT screening results, and MD files.

## Other molecular properties

[Eight benchmarks](test_sample/README.md) cover calculated log P, solubility, mutagenicity and synthetic tasks with atom labels. Each example includes the input data and executed notebooks for the split and matched pairs. The training and analysis notebooks specify two-stage optimization across five folds, attribution plots for ten pairs using the first model, and ablations. About 80% of the development molecules train the model and 20% form the validation fold. Where the provider defines a separate test set, it stays outside these folds.

[Five earlier examples](test_sample/others/) use the original training settings on one seeded split per dataset. Open the executed notebooks to view the results without retraining.

## How to read the results

The SGLT2 tables use the saved study results. The training notebooks show fresh CPU fits with the same fold assignments. Stochastic training and implementation differences can change the selected epoch and predictions. The Ridge example uses saved reference contributions, independently of the fresh fits.

## Identifiers and cache checks

Git records the source history. In `xai_chem/mmp.py`, the suffix of a pair ID distinguishes alternative cores and substituents for the same two molecules. In `xai_chem/representations.py`, checksums verify the downloaded CheMeleon weights, the graph and atom ordering of each input, and the integrity of the embedding arrays and their metadata. The notebook supplies the cache directory explicitly. These identifiers belong to the data and do not select a code version.

## License and citation

[MIT license](LICENSE) for original SPIRE code · [Data sources and terms](sglt2_case_study/sglt2_data/README.md)

Yusuke Tateishi, Junwei Shen, Masayoshi Aritsugi, and Shinichiro Nakamura. *Physicochemical Interpretation of Atom Contributions to Molecular Property Predictions*. Manuscript.
