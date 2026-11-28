# XAI-Chem-SPIRE

**Surrogate-based Physicochemical Interpretation of Regularized Evidence**

SPIRE explains molecular property predictions in physicochemical terms. A graph neural network assigns a contribution to each atom; chemical regularization encourages consistent contributions for shared structures. A descriptor-based surrogate then approximates these contributions to relate prediction evidence to properties such as electronic character and molecular flexibility.

Developed and tested using **Google Colab** and **macOS**. Dependency versions are listed in [requirements.txt](requirements.txt).

<p align="center">
  <img src="assets/graphical_abstract.jpg" width="760" alt="SPIRE links atom-level attribution to physicochemical interpretation">
</p>

## Atom contributions and their interpretation

An **atom contribution (AC)** is an atom's signed contribution to the model prediction. The contributions and a separate affine baseline sum to the prediction. The maps compare dapagliflozin with Analog 1 (1214) and Analog 2 (1244) using the fold-0 regularized CheMeleon model. Their experimental pIC₅₀ values are 8.89, 5.05, and 4.59, respectively. Pair 2 is a two-cut structural comparison.

![Atom contributions, conformational flexibility, and local electron acceptance for both dapagliflozin–analog pairs](assets/atom_contributions_and_descriptors.png)

*Figure 9. In the AC maps (a, d), red indicates positive contributions and blue indicates negative contributions. Values next to the compound names are experimental pIC₅₀.*

A local surrogate reconstructs the model's ACs from atomic physicochemical descriptors. The bars show each descriptor's signed contribution to the reconstructed changed-region AC difference (analog minus dapagliflozin).

![Signed descriptor contributions to the reconstructed changed-region atom contribution difference for both pairs](assets/descriptor_effects.png)

*Figure 8. Negative contributions lower the reconstructed sum for the analog.*

## SGLT2-bound poses after 100 ns

![Dapagliflozin, Analog 1, and Analog 2 bound to SGLT2 at 100 ns, in the same view](assets/md_binding_poses_100ns.png)

*Figure S11. The panels show the final frame of one bound-state trajectory per ligand, aligned on the same 27 SGLT2 binding-site Cα atoms and rendered in ChimeraX at the same orientation and magnification.*

## SGLT2 case study

| Executed notebook | Purpose | Data source |
|---|---|---|
| [Training R](notebooks_for_sglt2/01_training_R.ipynb) · [U](notebooks_for_sglt2/01_training_U.ipynb) | SGLT2 model training and AC regularization | [ChEMBL 37](https://www.ebi.ac.uk/chembl/), CHEMBL3884 |
| [Reference reconstruction](notebooks_for_sglt2/02_reconstruction.ipynb) | In-sample reconstruction of reference R ACs | [This study](sglt2_data/README.md): reference ACs and computed descriptors |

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

DOI: *** (to be assigned).
