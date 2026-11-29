# XAI-Chem-SPIRE

SPIRE (Surrogate-based Physicochemical Interpretation of Regularized Evidence) explains molecular property predictions in terms of atomic physicochemical descriptors. A graph neural network first assigns contributions to individual atoms. Chemical regularization encourages consistent contributions on shared structures. SPIRE then uses local Ridge regression to reconstruct differences in atom contributions between matched molecules and express them as signed descriptor effects.

## SGLT2 example

The case study compares dapagliflozin with two analogs. The panels show atom contributions, conformational flexibility, and local electron acceptance. In the contribution maps, red marks positive contributions and blue marks negative contributions. The pIC₅₀ labels give experimental activities.

![Atom contributions and descriptor maps for dapagliflozin and two analogs](assets/atom_contributions_and_descriptors.png)

## Run the SGLT2 case study

Run the notebooks from the repository root. [Requirements](requirements.txt) lists the software versions.

| Task | Start here |
|---|---|
| Reproduce manuscript tables from saved results | [Reproducibility guide](reproduction/README.md) · [Executed notebook](notebooks_for_sglt2/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb) |
| Refit the local Ridge models | [Reconstruction notebook](notebooks_for_sglt2/02_reconstruction.ipynb) · [Reference data](sglt2_data/README.md) |
| Retrain the graph predictors | [Regularized R](notebooks_for_sglt2/01_training_R.ipynb) · [Unregularized U](notebooks_for_sglt2/01_training_U.ipynb) |

For retraining, download the [CheMeleon encoder](https://zenodo.org/records/15460715) to `checkpoints/chemeleon_mp.pt`. The [reproducibility guide](reproduction/README.md) also links the selected model weights, COCONUT screening results, and MD files.

## License and citation

[MIT license](LICENSE) for original SPIRE code · [Data sources and terms](sglt2_data/README.md)

Yusuke Tateishi, Junwei Shen, Masayoshi Aritsugi, and Shinichiro Nakamura. *Physicochemical Interpretation of Atom Contributions to Molecular Property Predictions*. Manuscript.
