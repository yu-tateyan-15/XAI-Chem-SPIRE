# XAI-Chem-SPIRE

**Surrogate-based Physicochemical Interpretation of Regularized Evidence**

SPIRE explains molecular property predictions in physicochemical terms. A graph neural network assigns a contribution to each atom; chemical regularization encourages consistent contributions for shared structures. A descriptor-based surrogate then approximates these contributions to relate prediction evidence to properties such as electronic character and molecular flexibility.

Developed and tested using **Google Colab** and **macOS**. Dependency versions are listed in [requirements.txt](requirements.txt).

## Run the SGLT2 case study

Run the notebooks from the repository root. The [reproducibility guide](reproduction/README.md) maps the manuscript and Supporting Information to the exact inputs, settings, and archived outputs.

| Goal | Notebook | What it uses |
|---|---|---|
| Recalculate manuscript tables | [Source](notebooks_for_sglt2/03_reproduce_jcim_tables.ipynb) · [Executed record](notebooks_for_sglt2/output/executed_notebooks/03_reproduce_jcim_tables_executed.ipynb) | Saved predictions, matched-pair results, and descriptor fits. Uses NumPy and pandas. |
| Fit the local Ridge models | [Reference reconstruction](notebooks_for_sglt2/02_reconstruction.ipynb) | [Public descriptors, MMPs, and R/U reference atom contributions](sglt2_data/README.md). |
| Retrain the SGLT2 predictors | [Regularized R](notebooks_for_sglt2/01_training_R.ipynb) · [Unregularized U](notebooks_for_sglt2/01_training_U.ipynb) | ChEMBL 37 fixed folds and a separately downloaded [CheMeleon encoder](https://zenodo.org/records/15460715). Save the encoder as `checkpoints/chemeleon_mp.pt`. |

### Repository layout

| Path | Contents |
|---|---|
| [`xai_chem/`](xai_chem/) and [`configs/`](configs/) | SPIRE implementation and public R/U training configurations |
| [`sglt2_data/`](sglt2_data/) | Curated activity, fixed folds, MMPs, descriptors, and fold-0 R/U reference atom contributions |
| [`reproduction/`](reproduction/) | Manuscript evidence, selected checkpoints, and [MD inputs and snapshots](reproduction/md/) |
| [`assets/`](assets/) and [`test_sample/`](test_sample/) | README figures and notebooks for additional prediction tasks |

SPIRE's original source and notebook code are available under the [MIT License](LICENSE). See the [data notices](sglt2_data/README.md) for upstream materials.

## Atom contributions and their interpretation

An **atom contribution (AC)** is an atom's signed contribution to the model prediction. The contributions and a separate affine baseline sum to the prediction. The maps compare dapagliflozin with Analog 1 (1214) and Analog 2 (1244) using the fold-0 regularized CheMeleon model. Their experimental pIC₅₀ values are 8.89, 5.05, and 4.59, respectively. Pair 2 is a two-cut structural comparison.

![Atom contributions, conformational flexibility, and local electron acceptance for both dapagliflozin–analog pairs](assets/atom_contributions_and_descriptors.png)

*Figure 9. In the AC maps (a, d), red indicates positive contributions and blue indicates negative contributions. Values next to the compound names are experimental pIC₅₀.*

A local surrogate reconstructs the model's ACs from atomic physicochemical descriptors. The bars show each descriptor's signed contribution to the reconstructed changed-region AC difference (analog minus dapagliflozin).

![Signed descriptor contributions to the reconstructed changed-region atom contribution difference for both pairs](assets/descriptor_effects.png)

*Figure 8. Negative contributions lower the reconstructed sum for the analog.*

## SGLT2-bound poses after 100 ns

![Dapagliflozin, Analog 1, and Analog 2 bound to SGLT2 at 100 ns, in the same view](assets/md_binding_poses_100ns.png)

*Figure 10a. The panels show the final frame of one bound-state trajectory per ligand, aligned on the same 27 SGLT2 binding-site Cα atoms and rendered in ChimeraX at the same orientation and magnification.*

## Additional examples

The same workflow is also illustrated on other molecular prediction tasks.

| Executed notebook | Purpose | Data source |
|---|---|---|
| [FreeSolv](test_sample/freesolv.ipynb) | Hydration free energy | [FreeSolv v0.52](https://github.com/MobleyLab/FreeSolv) |
| [LD50](test_sample/ld50_toxicity.ipynb) | Acute oral toxicity | [TDC / Zhu et al.](https://tdcommons.ai/single_pred_tasks/tox/#acute-toxicity-ld50) |
| [Lipophilicity](test_sample/lipophilicity.ipynb) | Lipophilicity (logD) | [TDC / AstraZeneca](https://tdcommons.ai/single_pred_tasks/adme/#lipophilicity-astrazeneca) |
| [Caco-2](test_sample/caco2.ipynb) | Intestinal permeability | [TDC / Wang et al.](https://tdcommons.ai/single_pred_tasks/adme/#caco-2-cell-effective-permeability-wang-et-al) |
| [Mayr / DCM](test_sample/mayr_dcm.ipynb) | Nucleophilicity | [BNNLab / Mayr](https://github.com/BNNLab/Nucleophilicity) |

[Data sources and licenses](sglt2_data/README.md)


## Citation

If you use SPIRE or this code in your research, please cite the accompanying manuscript:

> Yusuke Tateishi, Junwei Shen, Masayoshi Aritsugi, and Shinichiro Nakamura. *Physicochemical Interpretation of Atom Contributions to Molecular Property Predictions*. Unpublished manuscript.
