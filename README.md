# XAI-Chem-SPIRE

SPIRE (Surrogate-based Physicochemical Interpretation of Regularized Evidence) explains atom-level contributions to molecular property predictions using physicochemical descriptors.

## Run the SGLT2 case study

Run from the repository root with the [listed dependencies](requirements.txt).

- [Reproduce the manuscript tables](reproduction/README.md).
- [Reconstruct R or U atom contributions with Ridge](notebooks_for_sglt2/02_reconstruction.ipynb).
- Retrain the [regularized model (R)](notebooks_for_sglt2/01_training_R.ipynb) or [unregularized model (U)](notebooks_for_sglt2/01_training_U.ipynb). Save the [CheMeleon encoder](https://zenodo.org/records/15460715) as `checkpoints/chemeleon_mp.pt`.

[MIT license](LICENSE) for SPIRE code · [Data sources and terms](sglt2_data/README.md)

**Citation:** Yusuke Tateishi, Junwei Shen, Masayoshi Aritsugi, and Shinichiro Nakamura. *Physicochemical Interpretation of Atom Contributions to Molecular Property Predictions*. Manuscript.
