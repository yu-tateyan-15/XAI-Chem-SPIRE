# Data and interpretation

The SGLT2 data come from [ChEMBL 37](https://www.ebi.ac.uk/chembl/) (CHEMBL3884, 2026-07-29, CC BY-SA 3.0). The bundle contains 1,259 molecules, five activity-balanced folds (seed 42), two matched molecular pair tables (23,029 pairs each), and seven descriptors for 39,530 heavy atoms.

The descriptors are weighted CREST displacement, Hessian RMSF, Fukui f⁺/f⁻, squared neutral charge, and OpenFF Lennard–Jones ε/σ.

Use the [Ridge notebook](../notebooks_for_sglt2/02_reconstruction.ipynb) with the [R fold-0 reference](reference_R_ac.csv.gz). To use the [U reference](reference_U_ac.csv.gz), set `ATOM_CONTRIBUTIONS_PATH` to `sglt2_data/reference_U_ac.csv.gz`. Atom contributions sum with an affine baseline to give the prediction. Ridge fidelity measures in-sample fit to those contributions within each pair.

- [CheMeleon code](https://github.com/JacksonBurns/chemeleon) · [Pretrained weights](https://zenodo.org/records/15460715).
- [FreeSolv v0.52](../test_sample/input_data/freesolv/README.md) ([license](../test_sample/input_data/freesolv/LICENSE)), [LD50](../test_sample/input_data/ld50/README.md), and [example descriptor inputs](../test_sample/input_data/README.md).
