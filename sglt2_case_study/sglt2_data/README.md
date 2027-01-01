# Data and interpretation

The SGLT2 data come from [ChEMBL 37](https://www.ebi.ac.uk/chembl/) (CHEMBL3884, 2026-07-29, CC BY-SA 3.0). The bundle contains 1,259 molecules, five activity-balanced folds (seed 42), two matched molecular pair tables (23,029 pairs each), and seven descriptors for 39,530 heavy atoms.

The [data notebook](00_data_executed.ipynb) preserves the document groups and counts each candidate once across sources. It finds 981,755 records (24,623 single cuts and 957,132 double cuts) for 33,580 distinct molecule pairs. Of the 140,612 records that pass the filters, one representative per molecule pair remains. The 23,029 retained pairs comprise 7,064 single cuts and 15,965 double cuts.

Coverage falls from 1,254 of 1,259 molecules (99.6%) to 1,242 (98.6%). The notebook also reports each fold separately. In fold 0, 15,186 pairs have both endpoints in the training set and cover 987 of its 1,005 molecules.

The descriptors are weighted CREST displacement, Hessian RMSF, Fukui f⁺/f⁻, squared neutral charge, and OpenFF Lennard–Jones ε/σ.

Use the [Ridge notebook](../ridge_regression/02_reconstruction.ipynb) with the [R fold-0 reference](reference_R_ac.csv.gz). To use the [U reference](reference_U_ac.csv.gz), set `ATOM_CONTRIBUTIONS_PATH` to `sglt2_case_study/sglt2_data/reference_U_ac.csv.gz`. Atom contributions sum with an affine baseline to give the prediction. Ridge fidelity measures in-sample fit to those contributions within each pair.

- [CheMeleon code](https://github.com/JacksonBurns/chemeleon) · [Pretrained weights](https://zenodo.org/records/15460715).
- [FreeSolv v0.52](../../test_sample/others/freesolv/README.md) ([license](../../test_sample/others/freesolv/LICENSE)), [LD50](../../test_sample/others/ld50_toxicity/README.md), and [example descriptor inputs](../../test_sample/others/README.md).
