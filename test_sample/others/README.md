# Five fixed-setting examples

Each folder contains its inputs, a data notebook (`00_data_executed.ipynb`) and the executed model notebook. The data notebook reports single-cut counts and molecule coverage before and after filtering for the dataset, training rows and validation rows. The double-cut count is zero by design. Its outputs stay under `output/mmp_coverage/`. Open a notebook to inspect the stored results or run it from the repository root. The [CheMeleon checkpoint](https://zenodo.org/records/15460715/files/chemeleon_mp.pt) belongs in `checkpoints/chemeleon_mp.pt`. These notebooks used the [SPIRE packages](../../requirements.txt) with RDKit 2024.09.3.

| Endpoint | Training | Validation | Source |
|---|---:|---:|---|
| [Caco-2 permeability](caco2/caco2_executed.ipynb) | 717 | 180 | [Wang et al.](caco2/README.md) |
| [Hydration free energy](freesolv/freesolv_executed.ipynb) | 513 | 129 | [FreeSolv](freesolv/README.md) |
| [Acute toxicity](ld50_toxicity/ld50_toxicity_executed.ipynb) | 819 | 205 | [LD50, Zhu et al.](ld50_toxicity/README.md) |
| [Lipophilicity](lipophilicity/lipophilicity_executed.ipynb) | 3,358 | 840 | [AstraZeneca](lipophilicity/README.md) |
| [Nucleophilicity in dichloromethane](mayr_dcm/mayr_dcm_executed.ipynb) | 282 | 71 | [Mayr data](mayr_dcm/README.md) |

These examples retain the original random split with seed 42 and validation fold 0. A two-layer GCN with 32 hidden units uses frozen CheMeleon features. U fits the prediction loss alone. R adds matched-pair, fragment positivity and fragment consistency penalties. Both networks use the final epoch of a 100-epoch run. No hyperparameter search is performed. These results describe a single validation split for each task.

## Seven descriptors for the selected examples

Each `paper_atom_descriptors.csv` covers only the endpoints of the three displayed validation MMPs. The seven descriptors match the SGLT2 study: Fukui f⁺/f⁻ (net-charge differences), neutral charge squared, Hessian RMSF, Boltzmann-weighted CREST displacement, and OpenFF LJ ε/σ.

Calculations use GFN-FF/CREST final minima within 20 kcal/mol, AIMNet2-NSE optimized and Hessian-validated neutral geometries, harmonic RMSF at 300 K, conformer weights at 298.15 K, and OpenFF Sage 2.3.0. Each value is averaged over an explicit heavy atom and its bonded hydrogens; charge squaring precedes averaging. A single observed CREST minimum gives zero observed interconformer displacement.

`graph_id` is the zero-based curated dataset row and `atom_idx` follows the input SMILES heavy-atom order. The loader verifies exact SMILES, atom coverage and symbols. These descriptors are reconstruction inputs; the U/R training data and models are unchanged. Mayr examples were reselected within the same validation split for complete Sage assignments before ranking by experimental target difference. No missing descriptor is replaced with a 2D surrogate or a guessed value.

Computed on macOS with Python 3.11.15, PyTorch 2.12.0, AIMNet 0.2.0, ASE 3.28.0 and OpenFF Toolkit 0.18.0. The CREST 3.0.2 build passed an explicit 20 kcal/mol energy-window control before sampling.
